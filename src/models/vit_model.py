"""
Dual-Head Vision Transformer (ViT-Base/16) Architecture for Bird Recognition and Concept Prediction
Calibrated Concept-Based Feedback Model (CSE 4385)

Experiment ID: E7
Architecture:
- Backbone: ImageNet-21k pretrained + ImageNet-1k fine-tuned ViT-Base/16 (timm)
- Feature extractor: ViT-Base/16 CLS token representation -> 768-dimensional embedding
- Primary Head: Linear(768, 200) -> 200 bird species logits
- Auxiliary Head: Linear(768, 112) -> 112 concept logits
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import timm
import torch
import torch.nn as nn

from src.models.concept_model import PretrainedWeightsLoadError
from src.models.recognition_model import DualHeadOutput

logger = logging.getLogger(__name__)

DEFAULT_VIT_TIMM_MODEL = "vit_base_patch16_224.augreg_in21k_ft_in1k"


class DualHeadViTBase16(nn.Module):
    """
    ViT-Base/16 with dual prediction heads for species recognition and concept prediction.
    """

    def __init__(
        self,
        num_classes: int = 200,
        num_concepts: int = 112,
        pretrained: bool = True,
        timm_model_name: str = DEFAULT_VIT_TIMM_MODEL,
        weights_path: Optional[Union[str, Path]] = None,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_concepts = int(num_concepts)
        self.timm_model_name = timm_model_name
        self.model_type = "vit_base_16"
        self.experiment_id = "E7"

        # Load ViT-Base/16 backbone without classification head (num_classes=0 -> 768-dim features)
        if weights_path is not None:
            wp = Path(weights_path)
            if not wp.exists():
                raise FileNotFoundError(f"Custom weights file not found: {wp}")
            self.backbone = timm.create_model(timm_model_name, pretrained=False, num_classes=0)
            state_dict = torch.load(wp, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(state_dict)
        elif pretrained:
            try:
                self.backbone = timm.create_model(timm_model_name, pretrained=True, num_classes=0)
            except Exception as e:
                raise PretrainedWeightsLoadError(
                    f"Failed to load pretrained weights for '{timm_model_name}': {e}. "
                    "Refusing to silently fall back to random initialization."
                ) from e
        else:
            self.backbone = timm.create_model(timm_model_name, pretrained=False, num_classes=0)

        self.feature_dim = int(getattr(self.backbone, "num_features", 768))
        self.data_config: Dict[str, Any] = timm.data.resolve_model_data_config(self.backbone)

        # Dual Prediction Heads
        self.species_head = nn.Linear(self.feature_dim, self.num_classes)
        self.concept_head = nn.Linear(self.feature_dim, self.num_concepts)

        # Initialize heads
        nn.init.xavier_normal_(self.species_head.weight)
        nn.init.constant_(self.species_head.bias, 0.0)
        nn.init.xavier_normal_(self.concept_head.weight)
        nn.init.constant_(self.concept_head.bias, 0.0)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts 768-dimensional ViT representation."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> DualHeadOutput:
        """
        Forward pass returning species and concept logits.

        Args:
            x: Input image tensor [B, 3, 224, 224]

        Returns:
            DualHeadOutput(concept_logits=[B, 112], species_logits=[B, 200], features=[B, 768])
        """
        features = self.extract_features(x)
        species_logits = self.species_head(features)
        concept_logits = self.concept_head(features)

        return DualHeadOutput(
            concept_logits=concept_logits,
            species_logits=species_logits,
            features=features,
        )

    def freeze_backbone(self) -> None:
        """Freezes ViT backbone parameters while keeping dual heads trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreezes all model parameters."""
        for param in self.parameters():
            param.requires_grad = True

    def get_parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def get_preprocessing_config(self) -> Dict[str, Any]:
        """Returns the resolved timm preprocessing configuration for this checkpoint."""
        return dict(self.data_config)
