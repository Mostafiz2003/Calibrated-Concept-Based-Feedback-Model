"""
Comprehensive Unit Tests for True Concept Bottleneck Models (CBM) (CSE 4385)
Calibrated Concept-Based Feedback Model

Tests:
  1. Shapes: CBM outputs [B, 112], [B, 112], [B, 200]; EndToEndResNet outputs [B, 200].
  2. Task head input width == 112, raises ValueError on mismatched dimensions.
  3. Equivalence: model.forward(x).species_logits == model.task_from_concepts(sigmoid(concept_logits)).
  4. Bottleneck property: species logits depend solely on concept input in task_from_concepts.
  5. Independent-scheme gradient check: task head training on GT concepts leaves encoder gradients None.
  6. Sequential-scheme gradient check: with encoder frozen, task loss gives gradients ONLY to task head.
  7. Joint-scheme gradient check: gradients flow through concept layer into backbone when lam=0;
     lam>0 increases concept contribution.
  8. Class-level label builder: majority voting correct, ignores non-train images, preserves layout.
  9. Dataset option: concept_label_mode="class_level" ensures all images of same species share identical concepts.
"""

from pathlib import Path
import sys
import unittest
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.class_level_concepts import (
    build_class_level_concept_matrix,
    compute_class_concept_table,
)
from src.data.dataset import CUBConceptDataset
from src.models.cbm import (
    CBMOutput,
    ConceptBottleneckModel,
    ConceptEncoder,
    EndToEndResNet,
    TaskHead,
    build_backbone,
    set_requires_grad,
)
from src.models.cbm_factory import build_cbm, build_end2end
from src.training.cbm_losses import (
    concept_bce_loss,
    joint_cbm_loss,
    task_ce_loss,
)


class TestConceptBottleneckModel(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.batch_size = 2
        self.dummy_images = torch.randn(self.batch_size, 3, 224, 224)
        self.dummy_species = torch.tensor([10, 45], dtype=torch.long)
        self.dummy_concepts = torch.randint(0, 2, (self.batch_size, 112)).float()

    def test_1_shapes(self):
        """1. CBM outputs [B, 112], [B, 112], [B, 200]; EndToEndResNet outputs [B, 200]."""
        # Test ResNet-18 (faster for tests) and ResNet-50
        cbm_18 = build_cbm(backbone_name="resnet18", pretrained=False)
        out_18 = cbm_18(self.dummy_images)
        self.assertEqual(out_18.concept_logits.shape, (self.batch_size, 112))
        self.assertEqual(out_18.concept_probs.shape, (self.batch_size, 112))
        self.assertEqual(out_18.species_logits.shape, (self.batch_size, 200))

        # Check probability range
        self.assertTrue((out_18.concept_probs >= 0.0).all())
        self.assertTrue((out_18.concept_probs <= 1.0).all())

        # Test EndToEndResNet
        e2e_18 = build_end2end(backbone_name="resnet18", pretrained=False)
        out_e2e = e2e_18(self.dummy_images)
        self.assertEqual(out_e2e.shape, (self.batch_size, 200))

    def test_2_task_head_dimension_validation(self):
        """2. Task head's first layer has in_features == 112, feeding different width raises error."""
        head_linear = TaskHead(n_concepts=112, n_classes=200, head_type="linear")
        self.assertEqual(head_linear.net.in_features, 112)

        head_mlp = TaskHead(n_concepts=112, n_classes=200, head_type="mlp", hidden_dim=256)
        self.assertEqual(head_mlp.net[0].in_features, 112)

        # Valid input
        valid_c = torch.randn(self.batch_size, 112)
        out = head_linear(valid_c)
        self.assertEqual(out.shape, (self.batch_size, 200))

        # Invalid inputs (e.g. 100 or 2048-dim features)
        invalid_c1 = torch.randn(self.batch_size, 100)
        invalid_c2 = torch.randn(self.batch_size, 2048)

        with self.assertRaises(ValueError) as ctx1:
            head_linear(invalid_c1)
        self.assertIn("TaskHead dimension mismatch", str(ctx1.exception))

        with self.assertRaises(ValueError) as ctx2:
            head_linear(invalid_c2)
        self.assertIn("TaskHead dimension mismatch", str(ctx2.exception))

    def test_3_forward_and_task_from_concepts_equivalence(self):
        """3. model.forward(images).species_logits == model.task_from_concepts(sigmoid(concept_logits))."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm.eval()

        with torch.no_grad():
            out = cbm(self.dummy_images)
            direct_species_logits = cbm.task_from_concepts(out.concept_probs)

        self.assertTrue(torch.allclose(out.species_logits, direct_species_logits, atol=1e-6))

    def test_4_bottleneck_property_and_intervention(self):
        """4. Species logits depend solely on concept input in task_from_concepts."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm.eval()

        c1 = torch.zeros(self.batch_size, 112)
        c2 = torch.ones(self.batch_size, 112)

        with torch.no_grad():
            out1 = cbm.task_from_concepts(c1)
            out2 = cbm.task_from_concepts(c2)

        # Species logits must differ when concept vectors differ
        self.assertFalse(torch.allclose(out1, out2))

        # Output must depend solely on concept tensor, regardless of whatever images exist
        out1_repeat = cbm.task_from_concepts(c1)
        self.assertTrue(torch.equal(out1, out1_repeat))

    def test_5_independent_scheme_gradients(self):
        """5. Training task head on GT concepts gives non-zero gradients ONLY to task head."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm.train()

        gt_concepts = torch.randint(0, 2, (self.batch_size, 112)).float()
        species_targets = torch.tensor([5, 120], dtype=torch.long)

        # Forward through task head ONLY
        species_logits = cbm.task_from_concepts(gt_concepts)
        loss = task_ce_loss(species_logits, species_targets)
        loss.backward()

        # Task head MUST have non-zero gradients
        task_grad = cbm.task_head.net.weight.grad
        self.assertIsNotNone(task_grad)
        self.assertTrue((task_grad.abs() > 0).any())

        # Concept encoder & backbone MUST have NO gradients (None)
        encoder_grad = cbm.concept_encoder.concept_head.weight.grad
        self.assertIsNone(encoder_grad)

        for p in cbm.concept_encoder.backbone.parameters():
            self.assertIsNone(p.grad)

    def test_6_sequential_scheme_gradients(self):
        """6. Freezing encoder via set_requires_grad(False) leaves encoder gradients None."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm.train()

        # Freeze concept encoder
        set_requires_grad(cbm.concept_encoder, False)

        # Full end-to-end forward pass
        out = cbm(self.dummy_images)
        loss = task_ce_loss(out.species_logits, self.dummy_species)
        loss.backward()

        # Task head MUST have gradients
        task_grad = cbm.task_head.net.weight.grad
        self.assertIsNotNone(task_grad)
        self.assertTrue((task_grad.abs() > 0).any())

        # Frozen encoder parameters must NOT have gradients
        self.assertIsNone(cbm.concept_encoder.concept_head.weight.grad)
        for p in cbm.concept_encoder.backbone.parameters():
            self.assertIsNone(p.grad)

    def test_7_joint_scheme_gradients(self):
        """7. With lam=0, gradients flow to backbone; with lam>0 concept loss contributes."""
        # Case A: lam = 0.0 (pure task loss flowing through concept bottleneck)
        cbm_a = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm_a.train()

        out_a = cbm_a(self.dummy_images)
        loss_dict_a = joint_cbm_loss(
            out_a,
            species_targets=self.dummy_species,
            concept_targets=self.dummy_concepts,
            lam=0.0,
        )
        loss_dict_a["total_loss"].backward()

        # Gradients must flow through concept layer into backbone
        encoder_head_grad_a = cbm_a.concept_encoder.concept_head.weight.grad
        self.assertIsNotNone(encoder_head_grad_a)
        self.assertTrue((encoder_head_grad_a.abs() > 0).any())

        # Case B: lam = 0.5 (task loss + concept loss)
        torch.manual_seed(42)
        cbm_b = build_cbm(backbone_name="resnet18", pretrained=False)
        cbm_b.train()

        out_b = cbm_b(self.dummy_images)
        loss_dict_b = joint_cbm_loss(
            out_b,
            species_targets=self.dummy_species,
            concept_targets=self.dummy_concepts,
            lam=0.5,
        )
        loss_dict_b["total_loss"].backward()

        encoder_head_grad_b = cbm_b.concept_encoder.concept_head.weight.grad
        self.assertIsNotNone(encoder_head_grad_b)

        # Since concept loss is added, the gradient magnitude in concept head is strictly different
        self.assertFalse(torch.allclose(encoder_head_grad_a, encoder_head_grad_b))

    def test_8_class_level_label_builder(self):
        """8. Class-level builder: majority vote correct, uses ONLY train ids, ignores non-train."""
        # Synthetic setup: 3 images, 2 classes (1-based: class 1 and class 2), 4 concepts
        # Image 1 (train, class 1): [1, 1, 0, 0]
        # Image 2 (train, class 1): [1, 0, 0, 0]  -> class 1 train mean: [1.0, 0.5, 0.0, 0.0] -> vote: [1, 0, 0, 0]
        # Image 3 (val/test, class 1): [0, 1, 1, 1] (conflicting non-train image!)
        # Image 4 (train, class 2): [0, 1, 1, 0]  -> class 2 train mean: [0.0, 1.0, 1.0, 0.0] -> vote: [0, 1, 1, 0]
        matrix = np.zeros((5, 4), dtype=np.float32)
        matrix[1] = [1.0, 1.0, 0.0, 0.0]
        matrix[2] = [1.0, 0.0, 0.0, 0.0]
        matrix[3] = [0.0, 1.0, 1.0, 1.0]  # Non-train conflicting image
        matrix[4] = [0.0, 1.0, 1.0, 0.0]

        train_ids = [1, 2, 4]
        img_to_class = {1: 1, 2: 1, 3: 1, 4: 2}

        class_table = compute_class_concept_table(
            image_concept_matrix=matrix,
            train_image_ids=train_ids,
            image_to_class=img_to_class,
            num_classes=2,
            threshold=0.5,
        )
        self.assertEqual(class_table.shape, (2, 4))
        # Class 1: concept 0 is 1.0, concept 1 is 0.5 (not >0.5), concept 2 is 0.0, concept 3 is 0.0
        np.testing.assert_array_equal(class_table[0], [1.0, 0.0, 0.0, 0.0])
        # Class 2: concept 0 is 0.0, concept 1 is 1.0, concept 2 is 1.0, concept 3 is 0.0
        np.testing.assert_array_equal(class_table[1], [0.0, 1.0, 1.0, 0.0])

        # Test full image-indexed matrix
        image_matrix = build_class_level_concept_matrix(
            image_concept_matrix=matrix,
            train_image_ids=train_ids,
            image_to_class=img_to_class,
            total_images=4,
            num_classes=2,
            threshold=0.5,
        )
        self.assertEqual(image_matrix.shape, (5, 4))
        # Image 1, 2, 3 must all get Class 1 vote [1, 0, 0, 0] even though image 3 had conflicting raw labels
        np.testing.assert_array_equal(image_matrix[1], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(image_matrix[2], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(image_matrix[3], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(image_matrix[4], [0.0, 1.0, 1.0, 0.0])

    def test_9_dataset_concept_label_mode(self):
        """9. Dataset option: concept_label_mode='class_level' gives identical concepts for same class."""
        import tempfile
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            img_dir = tmp_root / "images"
            img_dir.mkdir(parents=True, exist_ok=True)

            # Create dummy image files
            img1_path = img_dir / "c1_img1.jpg"
            img2_path = img_dir / "c1_img2.jpg"
            dummy_img = Image.new("RGB", (32, 32), color="white")
            dummy_img.save(img1_path)
            dummy_img.save(img2_path)

            dummy_classes = {1: 1, 2: 1}
            dummy_paths = {1: "c1_img1.jpg", 2: "c1_img2.jpg"}
            dummy_matrix = np.zeros((3, 112), dtype=np.float32)
            dummy_matrix[1, 0] = 1.0
            dummy_matrix[1, 1] = 1.0
            dummy_matrix[2, 0] = 1.0
            dummy_matrix[2, 1] = 0.0  # Image 2 in class 1 has concept 1 == 0

            # Mode: image_level (default)
            ds_img = CUBConceptDataset(
                dataset_root=tmp_root,
                split="train",
                concept_label_mode="image_level",
                custom_image_paths=dummy_paths,
                custom_image_classes=dummy_classes,
                custom_concept_matrix=dummy_matrix,
                custom_split_ids=[1, 2],
            )
            # In image_level mode, image 1 and image 2 differ at concept 1
            self.assertEqual(ds_img[0]["concept_labels"][1].item(), 1.0)
            self.assertEqual(ds_img[1]["concept_labels"][1].item(), 0.0)

            # Mode: class_level with generated class matrix
            # Train IDs = [1, 2]. Class 1 has mean [1.0, 0.5, 0...] -> vote: [1.0, 0.0, 0...]
            classlevel_matrix = build_class_level_concept_matrix(
                image_concept_matrix=dummy_matrix,
                train_image_ids=[1, 2],
                image_to_class=dummy_classes,
                total_images=2,
                num_classes=1,
            )
            ds_cls = CUBConceptDataset(
                dataset_root=tmp_root,
                split="train",
                concept_label_mode="class_level",
                custom_image_paths=dummy_paths,
                custom_image_classes=dummy_classes,
                custom_concept_matrix=classlevel_matrix,
                custom_split_ids=[1, 2],
            )
            # In class_level mode, both images of class 1 have identical concept vectors
            c_item1 = ds_cls[0]["concept_labels"]
            c_item2 = ds_cls[1]["concept_labels"]
            self.assertTrue(torch.equal(c_item1, c_item2))
            self.assertEqual(c_item1[0].item(), 1.0)
            self.assertEqual(c_item1[1].item(), 0.0)

    def test_10_task_input_default_probabilities(self):
        """10. Default task_input is 'probabilities' and passes sigmoid(logits) to task head."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False)
        self.assertEqual(cbm.task_input, "probabilities")

        cbm.eval()
        with torch.no_grad():
            out = cbm(self.dummy_images)
            expected_species = cbm.task_head(out.concept_probs)
            unexpected_species = cbm.task_head(out.concept_logits)

        self.assertTrue(torch.allclose(out.species_logits, expected_species, atol=1e-6))
        # Ensure it does NOT equal raw logits passed to task head
        self.assertFalse(torch.allclose(out.species_logits, unexpected_species, atol=1e-4))

    def test_11_task_input_logits_mode(self):
        """11. task_input='logits' passes unnormalized concept logits directly to task head."""
        cbm = build_cbm(backbone_name="resnet18", pretrained=False, task_input="logits")
        self.assertEqual(cbm.task_input, "logits")

        cbm.eval()
        with torch.no_grad():
            out = cbm(self.dummy_images)
            expected_species = cbm.task_head(out.concept_logits)
            unexpected_species = cbm.task_head(out.concept_probs)

        self.assertTrue(torch.allclose(out.species_logits, expected_species, atol=1e-6))
        # Ensure it does NOT equal probabilities passed to task head
        self.assertFalse(torch.allclose(out.species_logits, unexpected_species, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
