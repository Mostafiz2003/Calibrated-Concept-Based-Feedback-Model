"""
Unit Tests for Concept Model Training Pipeline
Calibrated Concept-Based Feedback Model (CSE 4385)

Tests:
  - Metric computation (BCE loss, macro F1, mean accuracy, precision, recall)
  - Gradient computation, non-zero gradients, and optimizer step execution
  - Output shape [batch_size, 112] and finite loss verification
  - Checkpoint saving, serialization completeness, and state restoration
  - Smoke-test execution with limited batches
"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.concept_model import ConceptPredictor
from src.models.recognition_model import DualHeadOutput
from src.training.early_stopping import EarlyStopping
from src.training.losses import MultiTaskRecognitionLoss
from src.training.metrics import compute_concept_metrics
from src.training.trainer import ConceptTrainer, MultiTaskRecognitionTrainer


class TestTrainingPipeline(unittest.TestCase):

    def test_compute_concept_metrics_known_values(self):
        """Verifies metric computation logic on synthetic known logits and targets."""
        # 2 samples, 3 concepts
        # Sample 1: true=[1, 0, 1], logits=[10.0, -10.0, 10.0] -> probs=[1, 0, 1] (perfect match)
        # Sample 2: true=[0, 1, 0], logits=[-10.0, 10.0, 10.0] -> probs=[0, 1, 1] (1 mismatch)
        logits = torch.tensor([[10.0, -10.0, 10.0], [-10.0, 10.0, 10.0]])
        targets = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

        metrics = compute_concept_metrics(logits, targets)

        self.assertIn("loss", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("mean_accuracy", metrics)
        self.assertIn("macro_precision", metrics)
        self.assertIn("macro_recall", metrics)

        # 5 out of 6 elements are correct: mean accuracy = 5/6 = 0.8333
        self.assertAlmostEqual(metrics["mean_accuracy"], 5.0 / 6.0, places=4)
        # Exactly 1 out of 2 samples has 100% correct concepts: exact match ratio = 0.5
        self.assertEqual(metrics["exact_match_ratio"], 0.5)
        # Loss must be finite and positive
        self.assertTrue(metrics["loss"] > 0.0)

    def test_gradient_computation_and_optimizer_step(self):
        """Verifies that loss.backward() computes non-zero gradients and optimizer.step() updates weights."""
        model = ConceptPredictor(backbone_name="resnet18", num_concepts=112, pretrained=False)
        model.train()

        # Record initial weights of concept head
        initial_weight = model.concept_head.weight.clone().detach()

        optimizer = optim.SGD(model.parameters(), lr=0.01)
        criterion = nn.BCEWithLogitsLoss()

        batch_size = 4
        dummy_images = torch.randn(batch_size, 3, 224, 224)
        dummy_targets = torch.randint(0, 2, (batch_size, 112)).float()

        optimizer.zero_grad()
        logits = model(dummy_images)

        # Shape verification [batch_size, 112]
        self.assertEqual(logits.shape, torch.Size([batch_size, 112]))

        loss = criterion(logits, dummy_targets)
        self.assertTrue(torch.isfinite(loss))

        loss.backward()

        # Check gradients are computed and non-zero on concept head
        self.assertIsNotNone(model.concept_head.weight.grad)
        self.assertTrue(torch.count_nonzero(model.concept_head.weight.grad) > 0)

        optimizer.step()

        # Check weights actually changed
        updated_weight = model.concept_head.weight.detach()
        self.assertFalse(torch.equal(initial_weight, updated_weight))

    def test_checkpoint_save_and_reload_state(self):
        """Verifies that checkpoints preserve model weights, optimizer state, and metadata accurately."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            model = ConceptPredictor(backbone_name="resnet18", num_concepts=112, pretrained=False)
            optimizer = optim.AdamW(model.parameters(), lr=0.005)

            # Dummy training dataset with dict samples matching CUBConceptDataset
            class SyntheticDataset(torch.utils.data.Dataset):
                def __len__(self):
                    return 10
                def __getitem__(self, idx):
                    return {
                        "image": torch.randn(3, 224, 224),
                        "concept_labels": torch.randint(0, 2, (112,)).float(),
                        "species_label": torch.tensor(idx % 200, dtype=torch.long),
                        "image_id": idx + 1,
                        "image_path": f"synthetic_{idx}.jpg",
                    }

            train_loader = DataLoader(SyntheticDataset(), batch_size=4, shuffle=False)
            val_loader = DataLoader(SyntheticDataset(), batch_size=4, shuffle=False)

            trainer = ConceptTrainer(
                model=model,
                optimizer=optimizer,
                train_loader=train_loader,
                val_loader=val_loader,
                output_dir=tmp_path,
            )

            # Run 1 epoch
            results = trainer.fit(num_epochs=1)
            self.assertEqual(results["completed_epochs"], 1)

            best_ckpt = tmp_path / "best_concept_model.pth"
            self.assertTrue(best_ckpt.exists(), "best_concept_model.pth was not created!")
            self.assertTrue((tmp_path / "training_history.csv").exists())
            self.assertTrue((tmp_path / "training_log.json").exists())

            # Create fresh model and reload checkpoint
            new_model = ConceptPredictor(backbone_name="resnet18", num_concepts=112, pretrained=False)
            new_optimizer = optim.AdamW(new_model.parameters(), lr=0.005)
            new_trainer = ConceptTrainer(
                model=new_model,
                optimizer=new_optimizer,
                train_loader=train_loader,
                val_loader=val_loader,
                output_dir=tmp_path,
            )

            checkpoint_meta = new_trainer.load_checkpoint(best_ckpt)
            self.assertEqual(checkpoint_meta["epoch"], 1)
            self.assertEqual(checkpoint_meta["num_concepts"], 112)

            # Check that weights of new model match original model
            for p1, p2 in zip(model.parameters(), new_model.parameters()):
                self.assertTrue(torch.equal(p1, p2))


class _TinyDualHeadModel(nn.Module):
    """Lightweight synthetic dual-head model for fast trainer regression tests."""

    def __init__(self, in_dim: int = 8, num_classes: int = 4, num_concepts: int = 3):
        super().__init__()
        self.backbone = nn.Linear(in_dim, 6)
        self.species_head = nn.Linear(6, num_classes)
        self.concept_head = nn.Linear(6, num_concepts)

    def forward(self, x: torch.Tensor) -> DualHeadOutput:
        feats = torch.relu(self.backbone(x))
        return DualHeadOutput(
            concept_logits=self.concept_head(feats),
            species_logits=self.species_head(feats),
            features=feats,
        )


class _TinyDictDataset(torch.utils.data.Dataset):
    def __init__(self, n_samples: int = 12, in_dim: int = 8, num_classes: int = 4, num_concepts: int = 3):
        torch.manual_seed(0)
        self.x = torch.randn(n_samples, in_dim)
        self.y = torch.arange(n_samples) % num_classes
        self.c = torch.randint(0, 2, (n_samples, num_concepts)).float()

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return {
            "image": self.x[idx],
            "species_label": self.y[idx],
            "concept_labels": self.c[idx],
        }


class TestMultiTaskRecognitionTrainerFixes(unittest.TestCase):

    def _make_loaders(self, n_train: int = 12, n_val: int = 4, batch_size: int = 2):
        train_ds = _TinyDictDataset(n_samples=n_train)
        val_ds = _TinyDictDataset(n_samples=n_val)
        return (
            DataLoader(train_ds, batch_size=batch_size, shuffle=False),
            DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        )

    def test_metrics_use_species_top1_accuracy_and_early_stopping(self):
        """Verifies train/val metrics use species_top1_accuracy and EarlyStopping monitors it."""
        train_loader, val_loader = self._make_loaders(n_train=6, n_val=4, batch_size=2)
        model = _TinyDualHeadModel()
        # Force deterministic correct species prediction on class 0 for val sample 0 -> non-zero accuracy
        with torch.no_grad():
            model.species_head.bias.zero_()
            model.species_head.weight.zero_()
            model.species_head.bias[0] = 5.0

        optimizer = optim.SGD(model.parameters(), lr=0.01)
        early_stopping = EarlyStopping(patience=5, mode="max")
        trainer = MultiTaskRecognitionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            early_stopping=early_stopping,
        )

        train_metrics = trainer.train_one_epoch()
        self.assertIn("species_top1_accuracy", train_metrics)
        self.assertNotIn("species_top1_acc", train_metrics)

        val_metrics = trainer.evaluate()
        self.assertIn("species_top1_accuracy", val_metrics)
        self.assertGreater(val_metrics["species_top1_accuracy"], 0.0)

        results = trainer.fit(num_epochs=1, smoke_test=False)
        self.assertGreater(results["best_metric"], 0.0)
        self.assertEqual(early_stopping.best_score, results["best_metric"])

    def test_smoke_test_with_grad_accum_performs_optimizer_update_and_no_scheduler_warning(self):
        """2-batch smoke test with gradient_accumulation_steps=4 must step optimizer and not warn on scheduler."""
        train_loader, val_loader = self._make_loaders(n_train=12, n_val=4, batch_size=2)
        model = _TinyDualHeadModel()
        initial_weight = model.species_head.weight.clone().detach()

        optimizer = optim.SGD(model.parameters(), lr=0.1)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
        trainer = MultiTaskRecognitionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            gradient_accumulation_steps=4,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.fit(num_epochs=1, smoke_test=True)

        scheduler_warnings = [
            w for w in caught if "lr_scheduler.step" in str(w.message)
        ]
        self.assertEqual(len(scheduler_warnings), 0, f"Unexpected scheduler warnings: {scheduler_warnings}")
        self.assertEqual(trainer._last_epoch_optimizer_steps, 1)
        self.assertFalse(torch.equal(initial_weight, model.species_head.weight.detach()))

    def test_partial_accumulation_group_loss_scaling(self):
        """Partial accumulation group (2 batches with accum=4) must divide loss by 2, not 4."""
        train_loader, val_loader = self._make_loaders(n_train=10, n_val=2, batch_size=2)
        torch.manual_seed(123)
        model_accum4 = _TinyDualHeadModel()
        model_accum2 = _TinyDualHeadModel()
        model_accum2.load_state_dict(model_accum4.state_dict())

        opt4 = optim.SGD(model_accum4.parameters(), lr=0.1)
        opt2 = optim.SGD(model_accum2.parameters(), lr=0.1)

        trainer4 = MultiTaskRecognitionTrainer(
            model=model_accum4,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=opt4,
            gradient_accumulation_steps=4,
        )
        trainer2 = MultiTaskRecognitionTrainer(
            model=model_accum2,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=opt2,
            gradient_accumulation_steps=2,
        )

        # Both run 2 batches: partial group of size 2 under accum=4 must match exact group of size 2 under accum=2
        trainer4.train_one_epoch(max_batches=2)
        trainer2.train_one_epoch(max_batches=2)

        for p4, p2 in zip(model_accum4.parameters(), model_accum2.parameters()):
            self.assertTrue(torch.allclose(p4, p2, atol=1e-6))

    def test_scheduler_does_not_advance_when_amp_skips_optimizer_step(self):
        """If GradScaler skips optimizer step (scale drops), lr_scheduler.step() must not advance."""
        train_loader, val_loader = self._make_loaders(n_train=4, n_val=2, batch_size=2)
        model = _TinyDualHeadModel()
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        scheduler = MagicMock()
        trainer = MultiTaskRecognitionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            gradient_accumulation_steps=4,
        )

        # Simulate AMP GradScaler overflow skip where get_scale() drops from 65536.0 to 32768.0
        trainer.use_amp = True
        mock_scaler = MagicMock()
        mock_scaler.scale.side_effect = lambda loss: loss
        mock_scaler.get_scale.side_effect = [65536.0, 32768.0]
        trainer.scaler = mock_scaler

        trainer.fit(num_epochs=1, smoke_test=True)
        self.assertEqual(trainer._last_epoch_optimizer_steps, 0)
        scheduler.step.assert_not_called()

    def test_full_training_with_partial_final_group(self):
        """Full training with 5 batches and accum=4 performs 2 optimizer steps and advances scheduler."""
        train_loader, val_loader = self._make_loaders(n_train=10, n_val=4, batch_size=2)  # 5 train batches
        model = _TinyDualHeadModel()
        optimizer = optim.SGD(model.parameters(), lr=0.05)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        trainer = MultiTaskRecognitionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            gradient_accumulation_steps=4,
        )

        results = trainer.fit(num_epochs=2, smoke_test=False)
        self.assertEqual(results["completed_epochs"], 2)
        self.assertEqual(trainer._last_epoch_optimizer_steps, 2)  # 4 + 1 batches = 2 optimizer steps

    def test_resume_restores_epoch_scaler_scheduler_and_resumes_at_next_epoch(self):
        """Verifies full save -> resume cycle restores epoch, scaler, CosineAnnealingLR, and resumes at epoch+1."""
        from src.training.checkpoint_manager import CheckpointManager

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_dir = Path(tmp_dir)
            train_loader, val_loader = self._make_loaders(n_train=6, n_val=4, batch_size=2)

            # 1. Train 2 epochs and save checkpoints (epoch 2 is non-best if we force epoch 1 best, or just test latest)
            model1 = _TinyDualHeadModel()
            opt1 = optim.SGD(model1.parameters(), lr=0.1)
            sched1 = optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=10)
            ckpt_mgr1 = CheckpointManager(ckpt_dir, "tiny_resume_test")
            es1 = EarlyStopping(patience=5, mode="max")

            trainer1 = MultiTaskRecognitionTrainer(
                model=model1,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=opt1,
                lr_scheduler=sched1,
                checkpoint_manager=ckpt_mgr1,
                early_stopping=es1,
            )
            trainer1.fit(num_epochs=2, smoke_test=False)
            self.assertEqual(trainer1.current_epoch, 2)
            expected_lr_after_2 = sched1.get_last_lr()[0]
            self.assertTrue(ckpt_mgr1.latest_path.exists())

            # 2. Resume into fresh trainer
            model2 = _TinyDualHeadModel()
            opt2 = optim.SGD(model2.parameters(), lr=0.1)
            sched2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
            ckpt_mgr2 = CheckpointManager(ckpt_dir, "tiny_resume_test")
            es2 = EarlyStopping(patience=5, mode="max")

            trainer2 = MultiTaskRecognitionTrainer(
                model=model2,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=opt2,
                lr_scheduler=sched2,
                checkpoint_manager=ckpt_mgr2,
                early_stopping=es2,
            )
            loaded = ckpt_mgr2.load_latest_checkpoint(
                model=model2,
                optimizer=opt2,
                scheduler=sched2,
                scaler=trainer2.scaler,
                early_stopping=es2,
                device="cpu",
            )
            trainer2.current_epoch = int(loaded["epoch"])

            self.assertEqual(trainer2.current_epoch, 2)
            self.assertEqual(sched2.last_epoch, 2)
            self.assertAlmostEqual(sched2.get_last_lr()[0], expected_lr_after_2, places=7)

            # Fit up to epoch 3: must run ONLY epoch 3 (not restart at 1)
            res2 = trainer2.fit(num_epochs=3, smoke_test=False)
            self.assertEqual(res2["completed_epochs"], 3)
            self.assertEqual(sched2.last_epoch, 3)

    def test_run_experiment_resume_vs_fresh_run(self):
        """Verifies run_experiment.py passes scaler, sets trainer.current_epoch on --resume, and skips on fresh run."""
        from unittest.mock import patch
        from scripts import run_experiment

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            dummy_model = _TinyDualHeadModel()
            mock_trainer = MagicMock()
            mock_trainer.scaler = MagicMock()
            mock_trainer.fit.return_value = {"best_metric": 0.5}

            # Case A: --resume with existing checkpoint
            resume_argv = [
                "run_experiment.py", "--model", "vit_base_16", "--epochs", "40",
                "--device", "cpu", "--resume", "--output-root", str(tmp_path),
            ]
            with patch.object(sys, "argv", resume_argv), \
                 patch("scripts.run_experiment.build_recognition_model", return_value=dummy_model), \
                 patch("scripts.run_experiment.create_cub_dataloaders", return_value={"train": MagicMock(), "val": MagicMock()}), \
                 patch("scripts.run_experiment.CheckpointManager") as mock_ckpt_cls, \
                 patch("scripts.run_experiment.ExperimentManager"), \
                 patch("scripts.run_experiment.MultiTaskRecognitionTrainer", return_value=mock_trainer):
                mock_ckpt_cls.return_value.has_checkpoint.return_value = True
                mock_ckpt_cls.return_value.load_latest_checkpoint.return_value = {"epoch": 7}
                run_experiment.main()

            load_kwargs = mock_ckpt_cls.return_value.load_latest_checkpoint.call_args.kwargs
            self.assertIs(load_kwargs["scaler"], mock_trainer.scaler)
            self.assertEqual(mock_trainer.current_epoch, 7)

            # Case B: Fresh run (no --resume) must NOT load existing checkpoint
            mock_trainer.reset_mock()
            mock_trainer.current_epoch = 0
            fresh_argv = [
                "run_experiment.py", "--model", "vit_base_16", "--epochs", "40",
                "--device", "cpu", "--output-root", str(tmp_path),
            ]
            with patch.object(sys, "argv", fresh_argv), \
                 patch("scripts.run_experiment.build_recognition_model", return_value=dummy_model), \
                 patch("scripts.run_experiment.create_cub_dataloaders", return_value={"train": MagicMock(), "val": MagicMock()}), \
                 patch("scripts.run_experiment.CheckpointManager") as mock_ckpt_cls, \
                 patch("scripts.run_experiment.ExperimentManager"), \
                 patch("scripts.run_experiment.MultiTaskRecognitionTrainer", return_value=mock_trainer):
                mock_ckpt_cls.return_value.has_checkpoint.return_value = True
                run_experiment.main()

            mock_ckpt_cls.return_value.load_latest_checkpoint.assert_not_called()
            self.assertEqual(mock_trainer.current_epoch, 0)


if __name__ == "__main__":
    unittest.main()

