"""
Model Factory for True Concept Bottleneck Models (CBM) and End-to-End Baseline (CSE 4385)
Calibrated Concept-Based Feedback Model
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch.nn as nn

from src.config import load_config
from src.models.cbm import (
    ConceptBottleneckModel,
    ConceptEncoder,
    EndToEndResNet,
    TaskHead,
    build_backbone,
)


def build_cbm(
    config: Optional[Dict[str, Any]] = None,
    backbone_name: Optional[str] = None,
    pretrained: Optional[bool] = None,
    n_concepts: Optional[int] = None,
    n_classes: Optional[int] = None,
    head_type: Optional[str] = None,
    hidden_dim: Optional[int] = None,
    task_input: Optional[str] = None,
    weights_path: Optional[Union[str, Path]] = None,
) -> ConceptBottleneckModel:
    """
    Constructs an initialized ConceptBottleneckModel from config or keyword parameters.

    Args:
        config: Optional project config dict.
        backbone_name: Backbone identifier ('resnet50', 'resnet18').
        pretrained: If True, loads ImageNet pretrained weights.
        n_concepts: Number of concept bottleneck dimensions (default: 112).
        n_classes: Number of species classes (default: 200).
        head_type: 'linear' or 'mlp'.
        hidden_dim: Hidden dimension if head_type == 'mlp'.
        task_input: 'probabilities' (default) or 'logits'.
        weights_path: Optional local weights path.

    Returns:
        Configured ConceptBottleneckModel instance.
    """
    if config is None:
        try:
            config = load_config()
        except Exception:
            config = {}

    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    b_name = backbone_name or model_cfg.get("backbone", "resnet50")
    b_pretrained = pretrained if pretrained is not None else model_cfg.get("pretrained", False)
    concepts = n_concepts or data_cfg.get("num_concepts") or model_cfg.get("n_concepts", 112)
    classes = n_classes or data_cfg.get("num_classes") or model_cfg.get("n_classes", 200)
    h_type = head_type or model_cfg.get("task_head", "linear")
    h_dim = hidden_dim or model_cfg.get("mlp_hidden_dim", 256)
    t_input = task_input or model_cfg.get("task_input", "probabilities")

    backbone, feat_dim = build_backbone(
        name=b_name,
        pretrained=b_pretrained,
        weights_path=weights_path,
    )

    concept_encoder = ConceptEncoder(
        backbone=backbone,
        feat_dim=feat_dim,
        n_concepts=concepts,
    )

    task_head = TaskHead(
        n_concepts=concepts,
        n_classes=classes,
        head_type=h_type,
        hidden_dim=h_dim,
    )

    return ConceptBottleneckModel(
        concept_encoder=concept_encoder,
        task_head=task_head,
        task_input=t_input,
    )


def build_end2end(
    config: Optional[Dict[str, Any]] = None,
    backbone_name: Optional[str] = None,
    pretrained: Optional[bool] = None,
    n_classes: Optional[int] = None,
    weights_path: Optional[Union[str, Path]] = None,
) -> EndToEndResNet:
    """
    Constructs an EndToEndResNet baseline model (Baseline B1).

    Args:
        config: Optional project config dict.
        backbone_name: Backbone identifier ('resnet50', 'resnet18').
        pretrained: If True, loads ImageNet pretrained weights.
        n_classes: Number of species classes (default: 200).
        weights_path: Optional local weights path.

    Returns:
        Configured EndToEndResNet instance.
    """
    if config is None:
        try:
            config = load_config()
        except Exception:
            config = {}

    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    b_name = backbone_name or model_cfg.get("backbone", "resnet50")
    b_pretrained = pretrained if pretrained is not None else model_cfg.get("pretrained", False)
    classes = n_classes or data_cfg.get("num_classes") or model_cfg.get("n_classes", 200)

    backbone, feat_dim = build_backbone(
        name=b_name,
        pretrained=b_pretrained,
        weights_path=weights_path,
    )

    return EndToEndResNet(
        backbone=backbone,
        feat_dim=feat_dim,
        n_classes=classes,
    )
