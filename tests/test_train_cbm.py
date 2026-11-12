"""
Unit Tests for CBM Training Schemes and Prediction Export (CSE 4385)
Calibrated Concept-Based Feedback Model

Tests:
  1. Independent Scheme: Stage B receives gradients only in task head, never uses images.
  2. Sequential Scheme: Stage B freezes the concept encoder.
  3. Joint Scheme: End-to-end training updates both encoder and task head parameters.
  4. Export Script: Refuses official test split with PermissionError.
  5. Checkpoint Resume: Restores model and optimizer states without corruption.
"""

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_predictions import export_predictions_for_run
from src.models.cbm import (
    ConceptBottleneckModel,
    TaskHead,
    set_requires_grad,
)
from src.models.cbm_factory import build_cbm
from src.training.cbm_losses import joint_cbm_loss, task_ce_loss
from src.training.checkpoint_manager import CheckpointManager


class TestTrainCBM(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.dummy_images = torch.randn(4, 3, 224, 224)
        self.dummy_species = torch.tensor([5, 12, 45, 180], dtype=torch.long)
        self.dummy_concepts = torch.randint(0, 2, (4, 112)).float()

    def test_1_independent_stage_b_gradients_and_no_images(self):
        """1. Independent Stage B receives gradients only in task head and takes concept vectors alone."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm.train()

        # Input to task head is purely ground truth concept vector (no images used)
        task_logits = cbm.task_from_concepts(self.dummy_concepts)
        loss = task_ce_loss(task_logits, self.dummy_species)
        loss.backward()

        # Task head MUST have non-zero gradients
        task_w_grad = cbm.task_head.net.weight.grad
        self.assertIsNotNone(task_w_grad)
        self.assertTrue((task_w_grad.abs() > 0).any())

        # Concept encoder & backbone MUST NOT have any gradients
        self.assertIsNone(cbm.concept_encoder.concept_head.weight.grad)
        for p in cbm.concept_encoder.backbone.parameters():
            self.assertIsNone(p.grad)

    def test_2_sequential_stage_b_freezes_encoder(self):
        """2. Sequential Stage B freezes encoder so backward updates only task head."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm.train()

        set_requires_grad(cbm.concept_encoder, False)

        out = cbm(self.dummy_images)
        loss = task_ce_loss(out.species_logits, self.dummy_species)
        loss.backward()

        # Task head has gradients
        self.assertIsNotNone(cbm.task_head.net.weight.grad)
        self.assertTrue((cbm.task_head.net.weight.grad.abs() > 0).any())

        # Encoder has zero grad attributes
        self.assertIsNone(cbm.concept_encoder.concept_head.weight.grad)
        for p in cbm.concept_encoder.backbone.parameters():
            self.assertIsNone(p.grad)

    def test_3_joint_scheme_updates_all_parameters(self):
        """3. Joint scheme updates both encoder and task head parameters."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm.train()

        out = cbm(self.dummy_images)
        loss_dict = joint_cbm_loss(
            out, self.dummy_species, self.dummy_concepts, lam=0.5
        )
        loss_dict["total_loss"].backward()

        # Both task head and concept head must have non-zero gradients
        self.assertIsNotNone(cbm.task_head.net.weight.grad)
        self.assertTrue((cbm.task_head.net.weight.grad.abs() > 0).any())

        self.assertIsNotNone(cbm.concept_encoder.concept_head.weight.grad)
        self.assertTrue((cbm.concept_encoder.concept_head.weight.grad.abs() > 0).any())

    def test_4_export_script_refuses_test_split(self):
        """4. Export script raises PermissionError if test split is requested."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            with self.assertRaises(PermissionError) as ctx:
                export_predictions_for_run(
                    run_dir=tmp_path,
                    splits=("train", "test"),
                )
            self.assertIn("official test split is forbidden", str(ctx.exception))

    def test_5_checkpoint_resume_state_restoration(self):
        """5. Checkpoint manager restores model and optimizer states accurately."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            mgr = CheckpointManager(checkpoint_dir=tmp_path, experiment_id="test_run")

            model_a = nn.Linear(10, 2)
            opt_a = optim.AdamW(model_a.parameters(), lr=0.005)

            # Step optimizer once to generate optimizer state (exp_avg, etc.)
            x = torch.randn(2, 10)
            loss = model_a(x).sum()
            loss.backward()
            opt_a.step()

            mgr.save_checkpoint(
                model=model_a,
                optimizer=opt_a,
                epoch=3,
                val_metric=0.85,
                is_best=True,
                extra_metadata={"val_loss": 0.45},
            )

            # Create fresh model B and restore state
            model_b = nn.Linear(10, 2)
            opt_b = optim.AdamW(model_b.parameters(), lr=0.001)

            checkpoint_info = mgr.load_latest_checkpoint(
                model=model_b,
                optimizer=opt_b,
                device="cpu",
            )
            self.assertEqual(checkpoint_info["epoch"], 3)
            self.assertEqual(checkpoint_info["val_metric"], 0.85)

            # Verify identical weights
            self.assertTrue(torch.allclose(model_a.weight, model_b.weight))
            self.assertTrue(torch.allclose(model_a.bias, model_b.bias))
            self.assertEqual(opt_b.param_groups[0]["lr"], 0.005)


if __name__ == "__main__":
    unittest.main()
