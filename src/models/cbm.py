"""
True Concept Bottleneck Model (CBM) Architecture for CUB-200-2011 (CSE 4385)
Calibrated Concept-Based Feedback Model

Strict Bottleneck Guarantee:
  Images x in R^(3 x 224 x 224) -> Backbone -> Concept Logits z_c in R^112
  -> Concept Probabilities p_c = sigmoid(z_c) in [0, 1]^112
  -> Task Head f(p_c) in R^200 (Species Logits)

NO code path provides image features directly to the task head.
Supports Independent, Sequential, and Joint training paradigms,
as well as test-time concept intervention via task_from_concepts(c).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    """
    Enables or disables gradient computation for all parameters in a module.
    Essential for Sequential (freezing concept encoder) and Independent CBM schemes.
    """
    for param in module.parameters():
        param.requires_grad = bool(flag)


def build_backbone(
    name: str = "resnet50",
    pretrained: bool = False,
    weights_path: Optional[Union[str, Path]] = None,
) -> Tuple[nn.Module, int]:
    """
    Constructs a torchvision ResNet feature extractor backbone with the classification
    head replaced by nn.Identity().

    Args:
        name: Backbone architecture name ('resnet50' or 'resnet18').
        pretrained: If True, attempts to load official pretrained weights.
                    If False, initializes without any network downloads.
        weights_path: Optional custom weights checkpoint file.

    Returns:
        Tuple of (backbone_module, feature_dimension).
    """
    name_clean = name.lower().strip()

    if name_clean == "resnet50":
        arch_fn = models.resnet50
        feat_dim = 2048
        default_weights = models.ResNet50_Weights.DEFAULT
    elif name_clean == "resnet18":
        arch_fn = models.resnet18
        feat_dim = 512
        default_weights = models.ResNet18_Weights.DEFAULT
    else:
        raise ValueError(
            f"Unsupported backbone '{name}'. Supported options are 'resnet50' and 'resnet18'."
        )

    if weights_path is not None:
        wp = Path(weights_path)
        if not wp.exists():
            raise FileNotFoundError(f"Custom weights file not found: {wp}")
        base_model = arch_fn(weights=None)
        state_dict = torch.load(wp, map_location="cpu", weights_only=True)
        base_model.load_state_dict(state_dict)
    elif pretrained:
        base_model = arch_fn(weights=default_weights)
    else:
        # Guaranteed offline initialization without network calls
        base_model = arch_fn(weights=None)

    base_model.fc = nn.Identity()
    return base_model, feat_dim


class ConceptEncoder(nn.Module):
    """
    Concept Encoder:
      Images x -> Backbone h(x) in R^feat_dim -> Linear Projection z_c in R^n_concepts
    """

    def __init__(
        self,
        backbone: nn.Module,
        feat_dim: int,
        n_concepts: int = 112,
    ):
        super().__init__()
        self.backbone = backbone
        self.feat_dim = int(feat_dim)
        self.n_concepts = int(n_concepts)
        self.concept_head = nn.Linear(self.feat_dim, self.n_concepts)

        nn.init.xavier_normal_(self.concept_head.weight)
        nn.init.constant_(self.concept_head.bias, 0.0)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts penultimate image features h(x)."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning unnormalized concept logits z_c.
        Shape: [B, n_concepts].
        """
        features = self.extract_features(x)
        return self.concept_head(features)


class TaskHead(nn.Module):
    """
    Task Predictor Head for Concept Bottleneck Models.

    STRICT BOTTLENECK CONSTRAINT:
      Takes ONLY a concept vector c in R^n_concepts (probabilities or logits).
      Raises a ValueError if the input's last dimension != n_concepts.
    """

    def __init__(
        self,
        n_concepts: int = 112,
        n_classes: int = 200,
        head_type: str = "linear",
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.n_classes = int(n_classes)
        self.head_type = str(head_type).lower().strip()

        if self.head_type == "linear":
            self.net = nn.Linear(self.n_concepts, self.n_classes)
            nn.init.xavier_normal_(self.net.weight)
            nn.init.constant_(self.net.bias, 0.0)
        elif self.head_type == "mlp":
            self.net = nn.Sequential(
                nn.Linear(self.n_concepts, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, self.n_classes),
            )
            nn.init.xavier_normal_(self.net[0].weight)
            nn.init.constant_(self.net[0].bias, 0.0)
            nn.init.xavier_normal_(self.net[2].weight)
            nn.init.constant_(self.net[2].bias, 0.0)
        else:
            raise ValueError(
                f"Unsupported task_head type '{head_type}'. Expected 'linear' or 'mlp'."
            )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            c: Concept representation tensor of shape [B, n_concepts] or [..., n_concepts].

        Returns:
            Species prediction logits of shape [B, n_classes].
        """
        if c.shape[-1] != self.n_concepts:
            raise ValueError(
                f"TaskHead dimension mismatch: expected input with last dimension {self.n_concepts}, "
                f"got shape {list(c.shape)} (dim={c.shape[-1]}). "
                "Task head can ONLY receive concept vectors."
            )
        return self.net(c)


class CBMOutput(NamedTuple):
    """Container for ConceptBottleneckModel outputs."""
    concept_logits: torch.Tensor  # [B, 112]
    concept_probs: torch.Tensor   # [B, 112]
    species_logits: torch.Tensor  # [B, 200]


class ConceptBottleneckModel(nn.Module):
    """
    True Concept Bottleneck Model.

    Pipeline:
      1. x -> ConceptEncoder -> concept_logits [B, 112]
      2. concept_probs = sigmoid(concept_logits) [B, 112]
      3. species_logits = task_head(concept_probs if task_input=='probabilities' else concept_logits) [B, 200]

    Strict Guarantee:
      The TaskHead has NO structural or computational access to backbone image features.
      Test-time interventions can be executed directly via task_from_concepts(c).
    """

    def __init__(
        self,
        concept_encoder: ConceptEncoder,
        task_head: TaskHead,
        task_input: str = "probabilities",
    ):
        super().__init__()
        self.concept_encoder = concept_encoder
        self.task_head = task_head
        self.n_concepts = concept_encoder.n_concepts
        self.n_classes = task_head.n_classes
        self.task_input = str(task_input).lower().strip()

        if self.task_input not in ("probabilities", "logits"):
            raise ValueError(
                f"Invalid task_input '{task_input}'. Expected 'probabilities' or 'logits'."
            )

    def forward(self, images: torch.Tensor) -> CBMOutput:
        """
        Full end-to-end forward pass through the concept bottleneck.

        Args:
            images: Input image batch [B, 3, 224, 224].

        Returns:
            CBMOutput containing concept_logits [B, 112], concept_probs [B, 112],
            and species_logits [B, 200].
        """
        concept_logits = self.concept_encoder(images)
        concept_probs = torch.sigmoid(concept_logits)

        if self.task_input == "logits":
            species_logits = self.task_head(concept_logits)
        else:
            species_logits = self.task_head(concept_probs)

        return CBMOutput(
            concept_logits=concept_logits,
            concept_probs=concept_probs,
            species_logits=species_logits,
        )

    def task_from_concepts(self, c: torch.Tensor) -> torch.Tensor:
        """
        Direct inference of species logits from a concept vector alone.

        Args:
            c: Concept vector tensor of shape [B, 112] (probabilities or logits).

        Returns:
            Species logits of shape [B, 200].
        """
        return self.task_head(c)


class EndToEndResNet(nn.Module):
    """
    Standard End-to-End ResNet Baseline (Baseline B1).
    Backbone -> Linear(feat_dim, 200). No concept prediction head.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feat_dim: int,
        n_classes: int = 200,
    ):
        super().__init__()
        self.backbone = backbone
        self.feat_dim = int(feat_dim)
        self.n_classes = int(n_classes)
        self.species_head = nn.Linear(self.feat_dim, self.n_classes)

        nn.init.xavier_normal_(self.species_head.weight)
        nn.init.constant_(self.species_head.bias, 0.0)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Direct classification from visual features.

        Args:
            images: Input images [B, 3, 224, 224].

        Returns:
            Species logits [B, 200].
        """
        features = self.backbone(images)
        return self.species_head(features)
