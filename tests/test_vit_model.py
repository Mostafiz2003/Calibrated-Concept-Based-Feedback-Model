"""
Unit Tests for ViT-Base/16 Dual-Head Architecture (Experiment ID: E7)
Calibrated Concept-Based Feedback Model (CSE 4385)

Offline tests (pretrained=False) verifying:
  1. Model construction and factory registration ('vit_base_16' and 'E7')
  2. Dual-head output shapes: species [B, 200], concept [B, 112], features [B, 768]
  3. Finite outputs
  4. MultiTaskRecognitionLoss computation and backward gradient flow
  5. freeze_backbone() and unfreeze_backbone()
  6. Model-specific preprocessing config and transform preservation
"""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image
import torch
import torch.optim as optim
from torchvision import transforms
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_experiment
from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, get_cub_transforms
from src.models.concept_model import PretrainedWeightsLoadError
from src.models.factory import SUPPORTED_ARCHITECTURES, build_recognition_model
from src.models.recognition_model import DualHeadOutput
from src.models.vit_model import DualHeadViTBase16
from src.training.losses import MultiTaskRecognitionLoss


class TestViTBase16(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.batch_size = 2
        self.dummy_input = torch.randn(self.batch_size, 3, 224, 224)
        self.dummy_species_targets = torch.tensor([12, 185], dtype=torch.long)
        self.dummy_concept_targets = torch.zeros(self.batch_size, 112, dtype=torch.float32)

    def test_factory_registration_and_e7_alias(self):
        self.assertIn("vit_base_16", SUPPORTED_ARCHITECTURES)
        self.assertEqual(SUPPORTED_ARCHITECTURES["vit_base_16"], "E7")

        m_name = build_recognition_model("vit_base_16", num_classes=200, num_concepts=112, pretrained=False)
        m_id = build_recognition_model("E7", num_classes=200, num_concepts=112, pretrained=False)
        self.assertIsInstance(m_name, DualHeadViTBase16)
        self.assertIsInstance(m_id, DualHeadViTBase16)
        self.assertEqual(m_name.experiment_id, "E7")
        self.assertEqual(m_name.feature_dim, 768)

    def test_forward_shapes_and_finite_outputs(self):
        model = build_recognition_model("vit_base_16", num_classes=200, num_concepts=112, pretrained=False)
        model.eval()
        outputs = model(self.dummy_input)

        self.assertIsInstance(outputs, DualHeadOutput)
        self.assertEqual(outputs.species_logits.shape, (self.batch_size, 200))
        self.assertEqual(outputs.concept_logits.shape, (self.batch_size, 112))
        self.assertEqual(outputs.features.shape, (self.batch_size, 768))
        self.assertTrue(torch.isfinite(outputs.species_logits).all())
        self.assertTrue(torch.isfinite(outputs.concept_logits).all())
        self.assertTrue(torch.isfinite(outputs.features).all())

    def test_loss_and_backward_gradient_flow(self):
        model = build_recognition_model("vit_base_16", num_classes=200, num_concepts=112, pretrained=False)
        model.train()
        criterion = MultiTaskRecognitionLoss(lambda_concept=0.2)
        outputs = model(self.dummy_input)
        loss_dict = criterion(outputs, self.dummy_species_targets, self.dummy_concept_targets)

        self.assertIn("total_loss", loss_dict)
        self.assertIn("species_loss", loss_dict)
        self.assertIn("concept_loss", loss_dict)
        self.assertTrue(torch.isfinite(loss_dict["total_loss"]))

        optimizer = optim.SGD(model.parameters(), lr=0.01)
        optimizer.zero_grad()
        loss_dict["total_loss"].backward()

        self.assertIsNotNone(model.species_head.weight.grad)
        self.assertIsNotNone(model.concept_head.weight.grad)
        self.assertFalse(torch.all(model.species_head.weight.grad == 0))
        self.assertFalse(torch.all(model.concept_head.weight.grad == 0))

    def test_freeze_and_unfreeze_backbone(self):
        model = build_recognition_model("vit_base_16", pretrained=False)
        model.freeze_backbone()
        for p in model.backbone.parameters():
            self.assertFalse(p.requires_grad)
        self.assertTrue(model.species_head.weight.requires_grad)
        self.assertTrue(model.concept_head.weight.requires_grad)

        model.unfreeze_backbone()
        for p in model.parameters():
            self.assertTrue(p.requires_grad)

    def test_vit_config_and_preprocessing_preservation(self):
        cfg_path = PROJECT_ROOT / "configs" / "models" / "vit_base_16.yaml"
        self.assertTrue(cfg_path.exists())
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.assertEqual(cfg["model"]["experiment_id"], "E7")
        self.assertEqual(cfg["model"]["feature_dim"], 768)
        self.assertEqual(cfg["training"]["batch_size"], 8)
        self.assertEqual(cfg["training"]["gradient_accumulation_steps"], 4)

        # Default ResNet transforms remain unchanged
        default_tf = get_cub_transforms("val", image_size=224)
        default_norm = [t for t in default_tf.transforms if isinstance(t, transforms.Normalize)][0]
        self.assertEqual(list(default_norm.mean), IMAGENET_MEAN)
        self.assertEqual(list(default_norm.std), IMAGENET_STD)

        # ViT-specific transforms apply custom normalization & bicubic interpolation
        vit_tf = get_cub_transforms(
            "val",
            image_size=224,
            mean=cfg["preprocessing"]["mean"],
            std=cfg["preprocessing"]["std"],
            interpolation=cfg["preprocessing"]["interpolation"],
            crop_pct=cfg["preprocessing"]["crop_pct"],
        )
        vit_norm = [t for t in vit_tf.transforms if isinstance(t, transforms.Normalize)][0]
        vit_resize = [t for t in vit_tf.transforms if isinstance(t, transforms.Resize)][0]
        self.assertEqual(list(vit_norm.mean), [0.5, 0.5, 0.5])
        self.assertEqual(list(vit_norm.std), [0.5, 0.5, 0.5])
        self.assertEqual(vit_resize.interpolation, transforms.InterpolationMode.BICUBIC)
        self.assertIsInstance(vit_resize.size, int)
        self.assertEqual(vit_resize.size, 249)

    def test_aspect_ratio_preserving_resize(self):
        for split in ("train", "val"):
            tf = get_cub_transforms(split, image_size=224, interpolation="bicubic", crop_pct=0.9)
            resize_op = [t for t in tf.transforms if isinstance(t, transforms.Resize)][0]
            self.assertIsInstance(resize_op.size, int)
            self.assertEqual(resize_op.size, 249)

            # Non-square 400x200 image -> shorter side resized to 249 => (498, 249), preserving 2:1 aspect ratio
            non_square = Image.new("RGB", (400, 200))
            resized = resize_op(non_square)
            self.assertEqual(resized.size, (498, 249))

            # Full transform produces [3, 224, 224]
            tensor = tf(non_square)
            self.assertEqual(tensor.shape, (3, 224, 224))

    def test_strict_pretrained_weights_failure_no_silent_fallback(self):
        with patch("src.models.vit_model.timm.create_model", side_effect=RuntimeError("Network disabled")) as mock_create:
            with self.assertRaises(PretrainedWeightsLoadError):
                DualHeadViTBase16(pretrained=True)
            # Must NOT retry with pretrained=False
            mock_create.assert_called_once()
            self.assertTrue(mock_create.call_args.kwargs.get("pretrained"))

    def test_cli_path_forwarding_and_output_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            dataset_root = str(tmp_path / "cub_data")
            manifest_path = str(tmp_path / "manifest.json")
            concept_path = str(tmp_path / "concepts.json")
            output_root = tmp_path / "drive_outputs"

            dummy_model = build_recognition_model("vit_base_16", pretrained=False)
            mock_trainer = MagicMock()
            mock_trainer.fit.return_value = {"best_metric": 0.5}

            test_argv = [
                "run_experiment.py",
                "--model", "vit_base_16",
                "--smoke-test",
                "--device", "cpu",
                "--dataset-root", dataset_root,
                "--manifest-path", manifest_path,
                "--concept-mapping-path", concept_path,
                "--output-root", str(output_root),
            ]

            with patch.object(sys, "argv", test_argv), \
                 patch("scripts.run_experiment.build_recognition_model", return_value=dummy_model), \
                 patch("scripts.run_experiment.create_cub_dataloaders", return_value={"train": MagicMock(), "val": MagicMock()}) as mock_loaders, \
                 patch("scripts.run_experiment.CheckpointManager") as mock_ckpt_cls, \
                 patch("scripts.run_experiment.ExperimentManager") as mock_exp_cls, \
                 patch("scripts.run_experiment.MultiTaskRecognitionTrainer", return_value=mock_trainer):
                mock_ckpt_cls.return_value.has_checkpoint.return_value = False
                run_experiment.main()

            # Verify DataLoader received explicit CLI paths and strict split isolation
            mock_loaders.assert_called_once()
            dl_kwargs = mock_loaders.call_args.kwargs
            self.assertEqual(dl_kwargs["dataset_root"], dataset_root)
            self.assertEqual(dl_kwargs["manifest_path"], manifest_path)
            self.assertEqual(dl_kwargs["concept_mapping_path"], concept_path)
            self.assertEqual(dl_kwargs["splits"], ("train", "val"))
            self.assertFalse(dl_kwargs["allow_test_split"])
            self.assertEqual(dl_kwargs["mean"], [0.5, 0.5, 0.5])
            self.assertEqual(dl_kwargs["std"], [0.5, 0.5, 0.5])
            self.assertEqual(dl_kwargs["interpolation"], "bicubic")

            # Verify CheckpointManager and ExperimentManager routed under --output-root
            mock_ckpt_cls.assert_called_once_with(output_root / "checkpoints" / "vit_base_16", "vit_base_16_cub200")
            mock_exp_cls.assert_called_once_with(output_root / "experiment_registry")


if __name__ == "__main__":
    unittest.main()
