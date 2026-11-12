"""
Unified Training Script for Concept Bottleneck Models and End-to-End Baseline (CSE 4385)
Calibrated Concept-Based Feedback Model

Supported Schemes:
  1. end2end: ResNet backbone + 200-way species classification head (Baseline B1).
  2. joint: Joint end-to-end training (L_total = L_task + lambda * L_concept).
  3. independent:
     - Stage A: Trains ConceptEncoder with Concept BCE loss.
     - Stage B: Trains TaskHead on Ground-Truth class-level concept vectors (fast, no images).
  4. sequential:
     - Stage A: Trains ConceptEncoder (or loads existing checkpoint).
     - Stage B: Freezes ConceptEncoder and trains TaskHead on predicted concept probabilities.

Guarantees:
  - Strictly isolates the test set (never pass allow_test_split=True).
  - Validation split used exclusively for model selection and early stopping.
  - Atomic checkpoint management with Colab Google Drive resilience.
  - Comprehensive logging of task accuracy, concept accuracy, and active-concept macro-F1.
"""

import argparse
import csv
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple, Union
import yaml

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.dataset import create_cub_dataloaders
from src.models.cbm import (
    CBMOutput,
    ConceptBottleneckModel,
    ConceptEncoder,
    EndToEndResNet,
    TaskHead,
    set_requires_grad,
)
from src.models.cbm_factory import build_cbm, build_end2end
from src.training.cbm_losses import (
    concept_bce_loss,
    joint_cbm_loss,
    task_ce_loss,
)
from src.training.checkpoint_manager import CheckpointManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_cbm")


def set_seed(seed: int) -> None:
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit_hash() -> str:
    """Returns current git commit hash if available."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def compute_binary_macro_f1(preds_bin: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Computes macro F1-score across concept dimensions.
    preds_bin: [N, C] binary (0 or 1)
    targets:   [N, C] binary (0 or 1)
    """
    preds_np = preds_bin.cpu().numpy().astype(int)
    targets_np = targets.cpu().numpy().astype(int)
    num_concepts = preds_np.shape[1]
    f1s = []

    for c in range(num_concepts):
        p = preds_np[:, c]
        t = targets_np[:, c]
        tp = np.sum((p == 1) & (t == 1))
        fp = np.sum((p == 1) & (t == 0))
        fn = np.sum((p == 0) & (t == 1))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)

    return float(np.mean(f1s))


def evaluate_end2end(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluates an EndToEndResNet model on the validation split."""
    model.eval()
    total_samples = 0
    total_loss = 0.0
    correct_species = 0

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            species_targets = batch["species_label"].to(device)
            bs = images.size(0)

            logits = model(images)
            loss = F.cross_entropy(logits, species_targets)

            total_loss += loss.item() * bs
            preds = logits.argmax(dim=-1)
            correct_species += (preds == species_targets).sum().item()
            total_samples += bs

    return {
        "val_loss": total_loss / total_samples if total_samples > 0 else 0.0,
        "val_task_accuracy": correct_species / total_samples if total_samples > 0 else 0.0,
        "val_concept_accuracy_all": 0.0,
        "val_concept_accuracy_active": 0.0,
        "val_concept_macro_f1_all": 0.0,
        "val_concept_macro_f1_active": 0.0,
    }


def evaluate_cbm(
    model: ConceptBottleneckModel,
    val_loader: DataLoader,
    device: torch.device,
    active_mask: np.ndarray,
    joint_lambda: float = 0.5,
) -> Dict[str, float]:
    """Evaluates a ConceptBottleneckModel on the validation split."""
    model.eval()
    total_samples = 0
    total_loss = 0.0
    total_task_loss = 0.0
    total_concept_loss = 0.0
    correct_species = 0

    all_concept_preds = []
    all_concept_targets = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            species_targets = batch["species_label"].to(device)
            concept_targets = batch["concept_labels"].to(device)
            bs = images.size(0)

            out = model(images)
            loss_dict = joint_cbm_loss(
                out, species_targets, concept_targets, lam=joint_lambda
            )

            total_loss += loss_dict["total_loss"].item() * bs
            total_task_loss += loss_dict["task_loss"].item() * bs
            total_concept_loss += loss_dict["concept_loss"].item() * bs

            preds_s = out.species_logits.argmax(dim=-1)
            correct_species += (preds_s == species_targets).sum().item()
            total_samples += bs

            preds_c_bin = (out.concept_probs > 0.5).float()
            all_concept_preds.append(preds_c_bin.cpu())
            all_concept_targets.append(concept_targets.cpu())

    if total_samples == 0:
        return {}

    preds_c_all = torch.cat(all_concept_preds, dim=0)
    targets_c_all = torch.cat(all_concept_targets, dim=0)

    # Concept Accuracies
    acc_all = (preds_c_all == targets_c_all).float().mean().item()
    mask_tensor = torch.from_numpy(active_mask)
    acc_active = (preds_c_all[:, mask_tensor] == targets_c_all[:, mask_tensor]).float().mean().item()

    # Macro F1
    f1_all = compute_binary_macro_f1(preds_c_all, targets_c_all)
    f1_active = compute_binary_macro_f1(preds_c_all[:, mask_tensor], targets_c_all[:, mask_tensor])

    return {
        "val_loss": total_loss / total_samples,
        "val_task_loss": total_task_loss / total_samples,
        "val_concept_loss": total_concept_loss / total_samples,
        "val_task_accuracy": correct_species / total_samples,
        "val_concept_accuracy_all": acc_all,
        "val_concept_accuracy_active": acc_active,
        "val_concept_macro_f1_all": f1_all,
        "val_concept_macro_f1_active": f1_active,
    }


def train_cbm(args: argparse.Namespace) -> None:
    # 1. Setup paths and seed
    set_seed(args.seed)

    config_path = Path(args.config)
    if not config_path.exists():
        config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Device selection
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Determine hyperparameters
    scheme = args.scheme.lower()
    backbone = args.backbone or cfg.get("model", {}).get("backbone", "resnet50")
    if args.smoke:
        backbone = "resnet18"
        epochs = 1
        batch_size = 16
        pretrained = False
        output_dir = PROJECT_ROOT / "outputs" / "smoke_cbm" / scheme
    else:
        epochs = args.epochs or cfg.get("training", {}).get("num_epochs", 20)
        batch_size = args.batch_size or cfg.get("training", {}).get("batch_size", 32)
        pretrained = cfg.get("model", {}).get("pretrained", True)
        default_name = f"{scheme}_{backbone}_seed{args.seed}"
        output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / "cbm" / default_name

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Scheme: {scheme} | Backbone: {backbone} | Epochs: {epochs} | Batch size: {batch_size}")
    logger.info(f"Output directory: {output_dir}")

    # Load active concept mask
    mask_path = PROJECT_ROOT / "outputs" / "active_concept_mask.npy"
    if mask_path.exists():
        active_mask = np.load(mask_path)
    else:
        table_path = PROJECT_ROOT / "outputs" / "class_concept_table_train_vote.npy"
        active_mask = (np.load(table_path).sum(axis=0) > 0)
    logger.info(f"Active concepts: {int(active_mask.sum())} / {len(active_mask)}")

    # 2. Build DataLoaders
    concept_label_mode = cfg.get("data", {}).get("concept_label_mode", "class_level")
    loaders = create_cub_dataloaders(
        config=cfg,
        batch_size=batch_size,
        splits=("train", "val"),
        concept_label_mode=concept_label_mode,
        allow_test_split=False,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # In smoke mode: restrict to 64 train images and 32 validation images
    if args.smoke:
        logger.info("SMOKE MODE: Restricting to 64 train images and 32 validation images.")
        train_ds = train_loader.dataset
        val_ds = val_loader.dataset
        train_sub = Subset(train_ds, range(min(64, len(train_ds))))
        val_sub = Subset(val_ds, range(min(32, len(val_ds))))
        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)

    # 3. Build Model
    task_input = cfg.get("model", {}).get("task_input", "probabilities")
    joint_lambda = args.joint_lambda or cfg.get("cbm", {}).get("joint_lambda", 0.5)
    lr = args.lr or cfg.get("training", {}).get("learning_rate", 1e-4)
    weight_decay = cfg.get("training", {}).get("weight_decay", 1e-4)

    if scheme == "end2end":
        model = build_end2end(cfg, backbone_name=backbone, pretrained=pretrained)
    else:
        model = build_cbm(
            cfg,
            backbone_name=backbone,
            pretrained=pretrained,
            task_input=task_input,
        )
    model.to(device)

    # Setup CheckpointManager
    # On Google Colab, CloudCheckpointManager can mirror to Drive if drive is mounted
    is_colab = Path("/content").exists()
    colab_drive_dir = Path("/content/drive/MyDrive/CalibratedBirdRecognition/checkpoints") / output_dir.name
    if is_colab and colab_drive_dir.parent.exists():
        from src.cloud.cloud_checkpoint_manager import CloudCheckpointManager
        ckpt_mgr = CloudCheckpointManager(
            local_dir=output_dir,
            drive_dir=colab_drive_dir,
            experiment_id=scheme,
        )
        logger.info(f"Using CloudCheckpointManager syncing to: {colab_drive_dir}")
    else:
        ckpt_mgr = CheckpointManager(
            checkpoint_dir=output_dir,
            experiment_id=scheme,
        )

    # Save initial metadata & config snapshot
    with open(output_dir / "config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    metadata = {
        "scheme": scheme,
        "backbone": backbone,
        "seed": args.seed,
        "task_input": task_input,
        "joint_lambda": joint_lambda,
        "smoke": args.smoke,
        "git_commit": get_git_commit_hash(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "device": str(device),
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    csv_log_path = output_dir / "training_history.csv"
    json_log_path = output_dir / "training_log.json"
    csv_fields = [
        "epoch", "train_loss", "val_loss", "val_task_accuracy",
        "val_concept_accuracy_all", "val_concept_accuracy_active",
        "val_concept_macro_f1_all", "val_concept_macro_f1_active",
        "learning_rate", "epoch_time_sec"
    ]
    with open(csv_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

    history: List[Dict] = []
    best_val_score = -float("inf") if scheme != "independent_stage_a" else float("inf")

    # Use AMP scaler only on CUDA
    use_amp = (device.type == "cuda") and cfg.get("training", {}).get("use_amp", True)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # =========================================================================
    # SCHEME-SPECIFIC EXECUTION PATHS
    # =========================================================================

    if scheme in ("end2end", "joint"):
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            total_train_samples = 0

            for batch in train_loader:
                images = batch["image"].to(device)
                species_targets = batch["species_label"].to(device)
                concept_targets = batch["concept_labels"].to(device)
                bs = images.size(0)

                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_amp):
                    if scheme == "end2end":
                        logits = model(images)
                        loss = task_ce_loss(logits, species_targets)
                    else:  # joint
                        out = model(images)
                        loss_dict = joint_cbm_loss(
                            out, species_targets, concept_targets, lam=joint_lambda
                        )
                        loss = loss_dict["total_loss"]

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                running_loss += loss.item() * bs
                total_train_samples += bs

            scheduler.step()
            epoch_time = time.time() - t0
            train_epoch_loss = running_loss / total_train_samples if total_train_samples > 0 else 0.0

            # Validation
            if scheme == "end2end":
                val_metrics = evaluate_end2end(model, val_loader, device)
            else:
                val_metrics = evaluate_cbm(model, val_loader, device, active_mask, joint_lambda=joint_lambda)

            val_score = val_metrics["val_task_accuracy"]
            is_best = val_score > best_val_score
            if is_best:
                best_val_score = val_score

            log_entry = {
                "epoch": epoch,
                "train_loss": train_epoch_loss,
                "val_loss": val_metrics["val_loss"],
                "val_task_accuracy": val_metrics["val_task_accuracy"],
                "val_concept_accuracy_all": val_metrics["val_concept_accuracy_all"],
                "val_concept_accuracy_active": val_metrics["val_concept_accuracy_active"],
                "val_concept_macro_f1_all": val_metrics["val_concept_macro_f1_all"],
                "val_concept_macro_f1_active": val_metrics["val_concept_macro_f1_active"],
                "learning_rate": scheduler.get_last_lr()[0],
                "epoch_time_sec": epoch_time,
                "is_best": is_best,
            }
            history.append(log_entry)

            with open(csv_log_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=csv_fields)
                writer.writerow({k: v for k, v in log_entry.items() if k in csv_fields})

            with open(json_log_path, "w", encoding="utf-8") as f:
                json.dump({"history": history, "best_val_score": best_val_score}, f, indent=2)

            # Checkpoint save
            ckpt_mgr.save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_metric=val_score,
                is_best=is_best,
                extra_metadata={"metrics": val_metrics, "val_loss": val_metrics["val_loss"]},
            )

            logger.info(
                f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {train_epoch_loss:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | Val Acc: {val_score*100:.2f}% | "
                f"Active F1: {val_metrics['val_concept_macro_f1_active']*100:.2f}% ({epoch_time:.1f}s)"
            )

    elif scheme == "independent":
        # Stage A: Train ConceptEncoder on images -> concept_targets
        logger.info("=== STAGE A: Training ConceptEncoder on Concept BCE Loss ===")
        enc_optimizer = optim.AdamW(model.concept_encoder.parameters(), lr=lr, weight_decay=weight_decay)
        enc_scheduler = optim.lr_scheduler.CosineAnnealingLR(enc_optimizer, T_max=epochs)

        best_concept_loss = float("inf")
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.concept_encoder.train()
            running_c_loss = 0.0
            total_samples = 0

            for batch in train_loader:
                images = batch["image"].to(device)
                concept_targets = batch["concept_labels"].to(device)
                bs = images.size(0)

                enc_optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model.concept_encoder(images)
                    loss = concept_bce_loss(logits, concept_targets)

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(enc_optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    enc_optimizer.step()

                running_c_loss += loss.item() * bs
                total_samples += bs

            enc_scheduler.step()
            val_metrics = evaluate_cbm(model, val_loader, device, active_mask, joint_lambda=0.0)
            is_best_c = val_metrics["val_concept_loss"] < best_concept_loss
            if is_best_c:
                best_concept_loss = val_metrics["val_concept_loss"]
                torch.save(model.concept_encoder.state_dict(), output_dir / "stage_a_best_encoder.pth")

            logger.info(
                f"[Stage A] Epoch {epoch:2d}/{epochs:2d} | Train Concept BCE: {running_c_loss/total_samples:.4f} | "
                f"Val Concept BCE: {val_metrics['val_concept_loss']:.4f} | "
                f"Active F1: {val_metrics['val_concept_macro_f1_active']*100:.2f}%"
            )

        # Load best Stage A encoder
        model.concept_encoder.load_state_dict(torch.load(output_dir / "stage_a_best_encoder.pth", weights_only=True))

        # Stage B: Train TaskHead ONLY on Ground-Truth Class-Level Concept Vectors
        logger.info("=== STAGE B: Training TaskHead on Ground-Truth Concept Vectors ===")
        # Extract ground-truth concept vectors from train_loader (no image forward pass needed!)
        gt_concepts_list = []
        gt_species_list = []
        for batch in train_loader:
            gt_concepts_list.append(batch["concept_labels"])
            gt_species_list.append(batch["species_label"])
        all_gt_concepts = torch.cat(gt_concepts_list, dim=0)
        all_gt_species = torch.cat(gt_species_list, dim=0)

        gt_dataset = TensorDataset(all_gt_concepts, all_gt_species)
        gt_loader = DataLoader(gt_dataset, batch_size=batch_size, shuffle=True)

        task_optimizer = optim.AdamW(model.task_head.parameters(), lr=lr, weight_decay=weight_decay)
        task_scheduler = optim.lr_scheduler.CosineAnnealingLR(task_optimizer, T_max=epochs)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.task_head.train()
            running_t_loss = 0.0
            total_samples = 0

            for c_batch, y_batch in gt_loader:
                c_batch = c_batch.to(device)
                y_batch = y_batch.to(device)
                bs = c_batch.size(0)

                task_optimizer.zero_grad()
                logits = model.task_from_concepts(c_batch)
                loss = task_ce_loss(logits, y_batch)
                loss.backward()
                task_optimizer.step()

                running_t_loss += loss.item() * bs
                total_samples += bs

            task_scheduler.step()
            epoch_time = time.time() - t0

            # Evaluate full CBM end-to-end on validation split
            val_metrics = evaluate_cbm(model, val_loader, device, active_mask, joint_lambda=0.0)
            val_score = val_metrics["val_task_accuracy"]
            is_best = val_score > best_val_score
            if is_best:
                best_val_score = val_score

            log_entry = {
                "epoch": epoch,
                "train_loss": running_t_loss / total_samples,
                "val_loss": val_metrics["val_loss"],
                "val_task_accuracy": val_metrics["val_task_accuracy"],
                "val_concept_accuracy_all": val_metrics["val_concept_accuracy_all"],
                "val_concept_accuracy_active": val_metrics["val_concept_accuracy_active"],
                "val_concept_macro_f1_all": val_metrics["val_concept_macro_f1_all"],
                "val_concept_macro_f1_active": val_metrics["val_concept_macro_f1_active"],
                "learning_rate": task_scheduler.get_last_lr()[0],
                "epoch_time_sec": epoch_time,
                "is_best": is_best,
            }
            history.append(log_entry)

            ckpt_mgr.save_checkpoint(
                model=model,
                optimizer=task_optimizer,
                epoch=epoch,
                val_metric=val_score,
                is_best=is_best,
                extra_metadata={"metrics": val_metrics, "val_loss": val_metrics["val_loss"]},
            )

            logger.info(
                f"[Stage B] Epoch {epoch:2d}/{epochs:2d} | Train Task CE: {running_t_loss/total_samples:.4f} | "
                f"Val Acc: {val_score*100:.2f}% | Active F1: {val_metrics['val_concept_macro_f1_active']*100:.2f}%"
            )

    elif scheme == "sequential":
        # Stage A: ConceptEncoder
        if args.stage_a_checkpoint:
            logger.info(f"Loading Stage A encoder checkpoint from: {args.stage_a_checkpoint}")
            ckpt = torch.load(args.stage_a_checkpoint, map_location=device, weights_only=False)
            if "model_state_dict" in ckpt:
                # Filter encoder keys
                enc_dict = {k.replace("concept_encoder.", ""): v for k, v in ckpt["model_state_dict"].items() if "concept_encoder" in k}
                model.concept_encoder.load_state_dict(enc_dict if enc_dict else ckpt["model_state_dict"])
            else:
                model.concept_encoder.load_state_dict(ckpt)
        else:
            logger.info("=== STAGE A: Training ConceptEncoder ===")
            enc_optimizer = optim.AdamW(model.concept_encoder.parameters(), lr=lr, weight_decay=weight_decay)
            enc_scheduler = optim.lr_scheduler.CosineAnnealingLR(enc_optimizer, T_max=epochs)

            best_concept_loss = float("inf")
            for epoch in range(1, epochs + 1):
                model.concept_encoder.train()
                running_c_loss = 0.0
                total_samples = 0
                for batch in train_loader:
                    images = batch["image"].to(device)
                    concept_targets = batch["concept_labels"].to(device)
                    bs = images.size(0)

                    enc_optimizer.zero_grad()
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        logits = model.concept_encoder(images)
                        loss = concept_bce_loss(logits, concept_targets)

                    if use_amp:
                        scaler.scale(loss).backward()
                        scaler.step(enc_optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        enc_optimizer.step()

                    running_c_loss += loss.item() * bs
                    total_samples += bs

                enc_scheduler.step()
                val_metrics = evaluate_cbm(model, val_loader, device, active_mask, joint_lambda=0.0)
                if val_metrics["val_concept_loss"] < best_concept_loss:
                    best_concept_loss = val_metrics["val_concept_loss"]
                    torch.save(model.concept_encoder.state_dict(), output_dir / "stage_a_best_encoder.pth")

            model.concept_encoder.load_state_dict(torch.load(output_dir / "stage_a_best_encoder.pth", weights_only=True))

        # Stage B: Freeze Encoder and Train TaskHead on Predicted Probabilities
        logger.info("=== STAGE B: Training TaskHead on Frozen Encoder Predictions ===")
        set_requires_grad(model.concept_encoder, False)
        model.concept_encoder.eval()

        task_optimizer = optim.AdamW(model.task_head.parameters(), lr=lr, weight_decay=weight_decay)
        task_scheduler = optim.lr_scheduler.CosineAnnealingLR(task_optimizer, T_max=epochs)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.task_head.train()
            running_t_loss = 0.0
            total_samples = 0

            for batch in train_loader:
                images = batch["image"].to(device)
                species_targets = batch["species_label"].to(device)
                bs = images.size(0)

                task_optimizer.zero_grad()
                with torch.no_grad():
                    concept_logits = model.concept_encoder(images)
                    concept_input = torch.sigmoid(concept_logits) if model.task_input == "probabilities" else concept_logits

                species_logits = model.task_head(concept_input)
                loss = task_ce_loss(species_logits, species_targets)
                loss.backward()
                task_optimizer.step()

                running_t_loss += loss.item() * bs
                total_samples += bs

            task_scheduler.step()
            epoch_time = time.time() - t0

            val_metrics = evaluate_cbm(model, val_loader, device, active_mask, joint_lambda=0.0)
            val_score = val_metrics["val_task_accuracy"]
            is_best = val_score > best_val_score
            if is_best:
                best_val_score = val_score

            log_entry = {
                "epoch": epoch,
                "train_loss": running_t_loss / total_samples,
                "val_loss": val_metrics["val_loss"],
                "val_task_accuracy": val_metrics["val_task_accuracy"],
                "val_concept_accuracy_all": val_metrics["val_concept_accuracy_all"],
                "val_concept_accuracy_active": val_metrics["val_concept_accuracy_active"],
                "val_concept_macro_f1_all": val_metrics["val_concept_macro_f1_all"],
                "val_concept_macro_f1_active": val_metrics["val_concept_macro_f1_active"],
                "learning_rate": task_scheduler.get_last_lr()[0],
                "epoch_time_sec": epoch_time,
                "is_best": is_best,
            }
            history.append(log_entry)

            ckpt_mgr.save_checkpoint(
                model=model,
                optimizer=task_optimizer,
                epoch=epoch,
                val_metric=val_score,
                is_best=is_best,
                extra_metadata={"metrics": val_metrics, "val_loss": val_metrics["val_loss"]},
            )

            logger.info(
                f"[Sequential Stage B] Epoch {epoch:2d}/{epochs:2d} | Train Task CE: {running_t_loss/total_samples:.4f} | "
                f"Val Acc: {val_score*100:.2f}% | Active F1: {val_metrics['val_concept_macro_f1_active']*100:.2f}%"
            )

    logger.info(f"Training complete. Best Validation Score: {best_val_score:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CBM Models or End-to-End Baseline.")
    parser.add_argument(
        "--scheme",
        type=str,
        required=True,
        choices=["end2end", "independent", "sequential", "joint"],
        help="Training scheme architecture.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--config", type=str, default="configs/cbm.yaml", help="Path to config YAML.")
    parser.add_argument("--backbone", type=str, default=None, choices=["resnet50", "resnet18"], help="Backbone.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save run outputs.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint.")
    parser.add_argument("--smoke", action="store_true", help="Smoke run: 64 train, 32 val, 1 epoch, CPU.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--stage-a-checkpoint", type=str, default=None, help="Pretrained encoder checkpoint for sequential.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override.")
    parser.add_argument("--joint-lambda", type=float, default=None, help="Joint concept loss lambda override.")
    return parser.parse_args()


if __name__ == "__main__":
    train_cbm(parse_args())
