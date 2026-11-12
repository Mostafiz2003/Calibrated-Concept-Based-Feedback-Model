"""
Class-Level Concept Labels Computation for CUB-200-2011 (CSE 4385)
Calibrated Concept-Based Feedback Model

Computes class-level concept labels via majority voting over training split images.
Aggregates per-image binary concept attributes for each of the 200 species,
thresholding class-level mean prevalence at > 0.5.

Guarantees:
  1. Computes majority vote using ONLY training split images (train_ids).
  2. Does not read or depend on test-split or validation-split concept labels.
  3. Returns an image-indexed matrix matching the layout of cub_112_concept_labels.npy
     (shape [total_images + 1, 112], row index = image_id).
"""

from collections import defaultdict
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


def compute_class_concept_table(
    image_concept_matrix: np.ndarray,
    train_image_ids: List[int],
    image_to_class: Dict[int, int],
    num_classes: int = 200,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Computes a [num_classes, 112] binary concept table using majority vote over TRAIN images.

    Args:
        image_concept_matrix: Array of shape [total_images + 1, 112] with per-image concept labels.
        train_image_ids: List of integer image IDs belonging strictly to the training split.
        image_to_class: Dict mapping image_id -> species class ID (1..200 or 0..199).
        num_classes: Total number of species classes (default: 200).
        threshold: Strict majority threshold for voting (default: 0.5, i.e., > 0.5 is 1.0).

    Returns:
        Binary float32 ndarray of shape [num_classes, 112].
    """
    num_concepts = image_concept_matrix.shape[1]
    class_train_ids = defaultdict(list)

    for img_id in train_image_ids:
        raw_class = image_to_class[img_id]
        # Normalize class index to 0..num_classes-1
        class_idx = raw_class - 1 if raw_class > 0 and raw_class <= num_classes else raw_class
        if not (0 <= class_idx < num_classes):
            raise ValueError(f"Class index {class_idx} out of range [0, {num_classes-1}] for image {img_id}")
        class_train_ids[class_idx].append(img_id)

    class_table = np.zeros((num_classes, num_concepts), dtype=np.float32)

    for c_idx in range(num_classes):
        img_ids = class_train_ids.get(c_idx, [])
        if len(img_ids) == 0:
            logger.warning(f"Class index {c_idx} has 0 training images; defaulting concept row to 0.")
            continue
        c_matrix = image_concept_matrix[img_ids]  # [N_c, 112]
        c_mean = c_matrix.mean(axis=0)            # [112]
        class_table[c_idx] = (c_mean > threshold).astype(np.float32)

    return class_table


def build_class_level_concept_matrix(
    image_concept_matrix: np.ndarray,
    train_image_ids: List[int],
    image_to_class: Dict[int, int],
    total_images: int = 11788,
    num_classes: int = 200,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Constructs an image-indexed class-level concept matrix [total_images + 1, 112].

    Every image (across all splits: train, val, calib, test) receives the binary concept
    row corresponding to its ground truth species class, derived entirely from train-set voting.

    Args:
        image_concept_matrix: Source image concept matrix [total_images + 1, 112].
        train_image_ids: List of integer image IDs belonging strictly to the training split.
        image_to_class: Dict mapping image_id -> class_id.
        total_images: Total number of images in dataset (default: 11788).
        num_classes: Number of species classes (default: 200).
        threshold: Voting threshold (default: 0.5).

    Returns:
        Binary float32 ndarray of shape [total_images + 1, 112], where row index = image_id.
    """
    num_concepts = image_concept_matrix.shape[1]
    class_table = compute_class_concept_table(
        image_concept_matrix=image_concept_matrix,
        train_image_ids=train_image_ids,
        image_to_class=image_to_class,
        num_classes=num_classes,
        threshold=threshold,
    )

    image_level_matrix = np.zeros((total_images + 1, num_concepts), dtype=np.float32)

    for img_id, raw_class in image_to_class.items():
        if img_id < 1 or img_id > total_images:
            continue
        class_idx = raw_class - 1 if raw_class > 0 and raw_class <= num_classes else raw_class
        image_level_matrix[img_id] = class_table[class_idx]

    return image_level_matrix


def generate_and_save_class_level_artifacts(
    project_root: Optional[Union[str, Path]] = None,
    threshold: float = 0.5,
) -> Tuple[Path, Path]:
    """
    Loads dataset assets, generates the class-concept table and image-indexed matrix,
    and saves them to outputs/class_concept_table_train_vote.npy and
    outputs/cub_112_concept_labels_classlevel.npy.

    Returns:
        Tuple of (table_path, matrix_path).
    """
    import json

    if project_root is None:
        project_root = Path.cwd()
    project_root = Path(project_root)

    manifest_path = project_root / "outputs" / "dataset_manifest.json"
    concept_cache_path = project_root / "outputs" / "cub_112_concept_labels.npy"
    classes_file = project_root / "data" / "CUB_200_2011" / "image_class_labels.txt"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not concept_cache_path.exists():
        raise FileNotFoundError(f"Concept matrix cache not found: {concept_cache_path}")
    if not classes_file.exists():
        raise FileNotFoundError(f"Class labels file not found: {classes_file}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    train_ids = manifest["train_ids"]

    image_concept_matrix = np.load(concept_cache_path)

    image_to_class = {}
    with open(classes_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                image_to_class[int(parts[0])] = int(parts[1])

    class_table = compute_class_concept_table(
        image_concept_matrix=image_concept_matrix,
        train_image_ids=train_ids,
        image_to_class=image_to_class,
        num_classes=200,
        threshold=threshold,
    )

    class_level_matrix = build_class_level_concept_matrix(
        image_concept_matrix=image_concept_matrix,
        train_image_ids=train_ids,
        image_to_class=image_to_class,
        total_images=len(image_to_class),
        num_classes=200,
        threshold=threshold,
    )

    out_dir = project_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / "class_concept_table_train_vote.npy"
    matrix_path = out_dir / "cub_112_concept_labels_classlevel.npy"

    np.save(table_path, class_table)
    np.save(matrix_path, class_level_matrix)

    logger.info(f"Saved class concept table to {table_path} shape {class_table.shape}")
    logger.info(f"Saved class-level image matrix to {matrix_path} shape {class_level_matrix.shape}")

    return table_path, matrix_path
