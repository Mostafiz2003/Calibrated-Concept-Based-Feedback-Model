"""
Loss Formulations for True Concept Bottleneck Models (CSE 4385)
Calibrated Concept-Based Feedback Model

Supports:
  1. Concept BCE Loss: concept_bce_loss(logits, targets, pos_weight=None)
  2. Task CE Loss: task_ce_loss(logits, targets)
  3. Joint CBM Loss: joint_cbm_loss(output, species_targets, concept_targets, lam)
     L_joint = L_task_CE + lam * L_concept_BCE
"""

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cbm import CBMOutput


def concept_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Computes binary cross entropy loss with logits for concept predictions.

    Args:
        logits: Unnormalized concept logits [B, 112].
        targets: Binary concept ground truth targets [B, 112] in {0.0, 1.0}.
        pos_weight: Optional positive class weighting tensor [112].

    Returns:
        Scalar tensor loss.
    """
    return F.binary_cross_entropy_with_logits(
        logits, targets.float(), pos_weight=pos_weight
    )


def task_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """
    Computes cross entropy classification loss for bird species predictions.

    Args:
        logits: Species prediction logits [B, 200].
        targets: Ground truth species class indices [B] in [0..199].
        label_smoothing: Optional label smoothing epsilon in [0.0, 1.0).

    Returns:
        Scalar tensor loss.
    """
    return F.cross_entropy(logits, targets.long(), label_smoothing=label_smoothing)


def joint_cbm_loss(
    output: Union[CBMOutput, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    species_targets: torch.Tensor,
    concept_targets: torch.Tensor,
    lam: float = 0.5,
    pos_weight: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """
    Joint objective for end-to-end Concept Bottleneck training:
      L_joint = L_species_CE + lam * L_concept_BCE

    Args:
        output: CBMOutput or tuple containing (concept_logits, concept_probs, species_logits).
        species_targets: Ground truth species targets [B] in [0..199].
        concept_targets: Ground truth binary concept targets [B, 112] in {0.0, 1.0}.
        lam: Concept loss regularization multiplier lambda (default: 0.5).
        pos_weight: Optional positive class weighting for BCE.
        label_smoothing: Optional label smoothing for CE.

    Returns:
        Dict containing:
          - 'total_loss': L_species_CE + lam * L_concept_BCE
          - 'task_loss': L_species_CE
          - 'concept_loss': L_concept_BCE
    """
    if isinstance(output, CBMOutput):
        concept_logits = output.concept_logits
        species_logits = output.species_logits
    else:
        concept_logits = output[0]
        species_logits = output[2]

    task_loss = task_ce_loss(species_logits, species_targets, label_smoothing=label_smoothing)
    c_loss = concept_bce_loss(concept_logits, concept_targets, pos_weight=pos_weight)

    total_loss = task_loss + (float(lam) * c_loss)

    return {
        "total_loss": total_loss,
        "task_loss": task_loss,
        "concept_loss": c_loss,
    }
