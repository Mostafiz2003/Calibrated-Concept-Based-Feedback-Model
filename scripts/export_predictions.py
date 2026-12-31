"""
Export Model Predictions and Percentiles for Calibration and Conformal Prediction (CSE 4385)
Calibrated Concept-Based Feedback Model

Loads a trained model checkpoint from a run directory and exports inference tensors:
  - {split}_concept_logits.npy [N, 112]
  - {split}_concept_labels.npy [N, 112]
  - {split}_species_logits.npy [N, 200]
  - {split}_species_labels.npy [N]
  - {split}_image_ids.npy      [N]
  - train_concept_logit_percentiles.npy [2, 112] (5th and 95th percentiles on train)

Guarantees:
  - Evaluation transforms only (deterministic center crop, no augmentation).
  - Strictly rejects the official test split (raises PermissionError).
  - Saves percentiles for post-hoc logit replacement interventions.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple, Union
import yaml

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import create_cub_dataloaders
from src.models.cbm import ConceptBottleneckModel, EndToEndResNet
from src.models.cbm_factory import build_cbm, build_end2end

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_predictions")


def export_predictions_for_run(
    run_dir: Union[str, Path],
    splits: Tuple[str, ...] = ("train", "val", "calib"),
    device_name: str = "auto",
    limit: Optional[int] = None,
    checkpoint_name: Optional[str] = None,
) -> Path:
    """
    Exports model inference tensors for train, val, and calib partitions.

    Args:
        run_dir: Directory containing model checkpoint and metadata.
        splits: Splits to evaluate (strictly excludes 'test').
        device_name: Compute device.
        limit: Optional maximum samples per split.
        checkpoint_name: Specific checkpoint filename (defaults to best checkpoint).

    Returns:
        Path to directory where predictions were saved.
    """
    run_dir = Path(run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    # Check for test split violation
    for s in splits:
        if s.lower() == "test":
            raise PermissionError(
                "CRITICAL VIOLATION: Exporting predictions on the official test split is forbidden. "
                "The test split is locked until final benchmark evaluation."
            )

    # Determine device
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    logger.info(f"Exporting predictions using device: {device}")

    # Load metadata and config snapshot
    meta_path = run_dir / "metadata.json"
    cfg_path = run_dir / "config_snapshot.yaml"

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {}

    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    else:
        from src.config import load_config
        cfg = load_config()

    scheme = metadata.get("scheme", "joint")
    backbone = metadata.get("backbone", "resnet50")
    task_input = metadata.get("task_input", "probabilities")

    # Locate checkpoint
    if checkpoint_name:
        ckpt_path = run_dir / checkpoint_name
    else:
        candidates = list(run_dir.glob("*best*.pth"))
        if candidates:
            ckpt_path = candidates[0]
        else:
            candidates = list(run_dir.glob("*.pth"))
            if not candidates:
                raise FileNotFoundError(f"No checkpoint .pth file found in {run_dir}")
            ckpt_path = candidates[0]

    logger.info(f"Loading checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)

    # Build model
    if scheme == "end2end":
        model = build_end2end(cfg, backbone_name=backbone, pretrained=False)
    else:
        model = build_cbm(
            cfg,
            backbone_name=backbone,
            pretrained=False,
            task_input=task_input,
        )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Load dataloaders
    batch_size = 32
    loaders = create_cub_dataloaders(
        config=cfg,
        batch_size=batch_size,
        splits=splits,
        concept_label_mode=cfg.get("data", {}).get("concept_label_mode", "class_level"),
        allow_test_split=False,
    )

    out_dir = run_dir
    train_concept_logits = []

    for split in splits:
        split_lower = split.lower()
        loader = loaders[split_lower]
        ds = loader.dataset

        if limit is not None:
            split_limit = limit if split_lower == "train" else min(limit, 32)
            if split_limit < len(ds):
                logger.info(f"Applying split_limit={split_limit} to split '{split_lower}' (original {len(ds)} samples)")
                sub_ds = Subset(ds, range(split_limit))
                loader = DataLoader(sub_ds, batch_size=batch_size, shuffle=False)

        c_logits_list = []
        c_labels_list = []
        s_logits_list = []
        s_labels_list = []
        img_ids_list = []

        logger.info(f"Running inference on split: {split_lower} ({len(loader.dataset)} samples)...")
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device)
                s_targets = batch["species_label"]
                c_targets = batch["concept_labels"]
                img_ids = batch["image_id"]

                if scheme == "end2end":
                    species_logits = model(images)
                    concept_logits = torch.zeros(images.size(0), 112)
                else:
                    out = model(images)
                    concept_logits = out.concept_logits
                    species_logits = out.species_logits

                c_logits_list.append(concept_logits.cpu())
                c_labels_list.append(c_targets.cpu())
                s_logits_list.append(species_logits.cpu())
                s_labels_list.append(s_targets.cpu())
                img_ids_list.append(torch.tensor(img_ids))

        c_logits_arr = torch.cat(c_logits_list, dim=0).numpy().astype(np.float32)
        c_labels_arr = torch.cat(c_labels_list, dim=0).numpy().astype(np.float32)
        s_logits_arr = torch.cat(s_logits_list, dim=0).numpy().astype(np.float32)
        s_labels_arr = torch.cat(s_labels_list, dim=0).numpy().astype(np.int64)
        img_ids_arr = torch.cat(img_ids_list, dim=0).numpy().astype(np.int64)

        # Save per-split arrays
        np.save(out_dir / f"{split_lower}_concept_logits.npy", c_logits_arr)
        np.save(out_dir / f"{split_lower}_concept_labels.npy", c_labels_arr)
        np.save(out_dir / f"{split_lower}_species_logits.npy", s_logits_arr)
        np.save(out_dir / f"{split_lower}_species_labels.npy", s_labels_arr)
        np.save(out_dir / f"{split_lower}_image_ids.npy", img_ids_arr)

        logger.info(
            f"Saved {split_lower} outputs: concept_logits {c_logits_arr.shape}, "
            f"species_logits {s_logits_arr.shape}, image_ids {img_ids_arr.shape}"
        )

        if split_lower == "train":
            train_concept_logits = c_logits_arr

    # Compute 5th and 95th percentiles of train concept logits
    if len(train_concept_logits) > 0 and scheme != "end2end":
        # Shape: [2, 112]
        p5 = np.percentile(train_concept_logits, 5, axis=0)
        p95 = np.percentile(train_concept_logits, 95, axis=0)
        percentiles = np.stack([p5, p95], axis=0).astype(np.float32)  # [2, 112]
        pct_path = out_dir / "train_concept_logit_percentiles.npy"
        np.save(pct_path, percentiles)
        logger.info(f"Saved train concept logit percentiles [5%, 95%] to {pct_path} shape {percentiles.shape}")

    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export model predictions for calibration/conformal.")
    parser.add_argument("--run-dir", type=str, required=True, help="Directory containing run artifacts.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "calib"], help="Splits to evaluate.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device.")
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit per split.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Specific checkpoint file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_predictions_for_run(
        run_dir=args.run_dir,
        splits=tuple(args.splits),
        device_name=args.device,
        limit=args.limit,
        checkpoint_name=args.checkpoint,
    )
