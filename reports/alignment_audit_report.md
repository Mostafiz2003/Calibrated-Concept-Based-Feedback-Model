# Alignment Audit Report

## 1. Goal
The objective of this audit is to conduct an independent, read-only empirical assessment of the current codebase against the official proposal requirements (**R1 through R5**) for the **"Calibrated Concept-Based Feedback Model for Fine-Grained Bird Recognition"** (CSE 4385: AI & Expert System Lab, Northern University Bangladesh). This report presents verified facts and real code/command outputs without conjecture or subjective opinion.

---

## 2. What I inspected (files and commands)

### Inspected Source Files
- `src/models/recognition_model.py`: ResNet-50 dual-head architecture, CBAM/FPN integration, and output container.
- `src/models/concept_model.py`: Single-head concept predictor and weights loading.
- `src/models/efficientnet_model.py`: Dual-head EfficientNet-B2 model architecture.
- `src/models/convnext_model.py`: Dual-head ConvNeXt-Tiny model architecture.
- `src/models/attention.py`: ChannelAttention, SpatialAttention, and CBAM implementations.
- `src/models/fpn.py`: Feature Pyramid Network and MultiScaleFeatureAggregation.
- `src/models/factory.py`: Unified model instantiation factory.
- `src/training/losses.py`: Multi-task loss implementation and weighting.
- `src/training/trainer.py`: Multi-epoch training loop and validation steps.
- `src/data/dataset.py`: PyTorch dataset loading, transforms, concept matrix extraction, and test set protection.
- `src/data/partitions.py`: Partition splitting logic and isolation validation.
- `src/data/partition_manager.py`: Overlap verification and partition integrity checks.
- `src/data/concept_audit.py`: Concept definition and mapping loading.
- `src/calibration/__init__.py`: Temperature scaling package stub.
- `src/conformal/__init__.py`: Conformal prediction package stub.
- `src/interventions/__init__.py`: Concept intervention package stub.
- `configs/default.yaml`: Project configuration parameters for splits, models, losses, calibration, and interventions.
- `data/selected_concepts_112.json`: Benchmark 112 concepts mapping file.
- `outputs/dataset_manifest.json`: Concrete partition image IDs.
- `outputs/week5_analysis/aggregate_metrics.json`: Week 4 ResNet-18 baseline evaluation metrics.
- `outputs/concept_resnet18_3epochs/training_log.json`: Training trajectory of Week 4 baseline.

### Executed Inspection Commands
- Ast-based class inspection: `ast.walk` to identify all model classes across `src/models/*.py`.
- Exact method and field extraction: Inspected `forward()` methods, heads, and output containers.
- Concept statistics calculations: Computed empirical prevalence, min/max/median, and boundary cases across the training split and total dataset using `outputs/cub_112_concept_labels.npy` and `outputs/dataset_manifest.json`.
- Split stratification verification: Computed per-species image counts across Train, Val, Calib, and Test splits.
- Codebase grep audits: Recursive search across all source files for `test_ids`, `test`, `temperature`, `conformal`, `ece`, and `bottleneck`.
- Checkpoint directory inspection: Recursive size calculation of all saved weights in `outputs/`.
- Full automated test suite execution: `pytest` on `tests/`.
- Local environment inspection: Python version, PyTorch/Torchvision versions, CUDA capability, and `git status`.

---

## 3. Findings A to H

### Finding A: Model Structure
Across all model classes in `src/models/`, the forward pass and prediction heads were inspected.

#### 1. `DualHeadRecognitionModel` (`src/models/recognition_model.py`)
```python
    def forward(self, x: torch.Tensor) -> DualHeadOutput:
        """
        Forward pass producing concept and species prediction logits.

        Args:
            x: Input image tensor of shape [B, 3, 224, 224].

        Returns:
            DualHeadOutput namedtuple with:
              - concept_logits: FloatTensor of shape [B, 112]
              - species_logits: FloatTensor of shape [B, 200]
        """
        features = self.extract_features(x)
        concept_logits = self.concept_head(features)
        species_logits = self.species_head(features)
        return DualHeadOutput(
            concept_logits=concept_logits,
            species_logits=species_logits,
            features=features,
        )
```
- **Species/Task Head Input Source:** The species head takes **(a) image features directly** (`features` in $\mathbb{R}^{2048}$). It does **not** receive the concept vector.
- **R1 Concept Bottleneck Satisfaction:** **No.** This is a multi-task learning (MTL) architecture with shared representation branching into two parallel heads, not a Concept Bottleneck Model.

#### 2. `DualHeadEfficientNetB2` (`src/models/efficientnet_model.py`)
```python
    def forward(self, x: torch.Tensor) -> DualHeadOutput:
        """
        Forward pass returning species and concept logits.

        Args:
            x: Input image tensor [B, 3, 224, 224]

        Returns:
            DualHeadOutput(concept_logits=[B, 112], species_logits=[B, 200], features=[B, 1408])
        """
        features = self.extract_features(x)
        features_drop = self.dropout(features)

        species_logits = self.species_head(features_drop)
        concept_logits = self.concept_head(features_drop)

        return DualHeadOutput(
            concept_logits=concept_logits,
            species_logits=species_logits,
            features=features,
        )
```
- **Species/Task Head Input Source:** The species head takes **(a) image features directly** (`features` in $\mathbb{R}^{1408}$).
- **R1 Concept Bottleneck Satisfaction:** **No.**

#### 3. `DualHeadConvNeXtTiny` (`src/models/convnext_model.py`)
```python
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
```
- **Species/Task Head Input Source:** The species head takes **(a) image features directly** (`features` in $\mathbb{R}^{768}$).
- **R1 Concept Bottleneck Satisfaction:** **No.**

#### 4. `ConceptPredictor` (`src/models/concept_model.py`)
```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning unnormalized concept logits.

        Args:
            x: Input image tensor of shape [batch_size, 3, 224, 224].

        Returns:
            logits: Concept prediction logits of shape [batch_size, num_concepts].
                    Note: Unnormalized logits are returned for stable training with
                    torch.nn.BCEWithLogitsLoss.
        """
        features = self.extract_features(x)
        logits = self.concept_head(features)
        return logits
```
- **Species/Task Head Input Source:** None; this model predicts only 112 concepts and has no species head.
- **R1 Concept Bottleneck Satisfaction:** **No** (it is a concept-only predictor, not a bottleneck to species).

#### 5. Auxiliary Backbone Classes (`attention.py`, `fpn.py`)
- `ChannelAttention`, `SpatialAttention`, `CBAM`: Spatial/channel feature weighting maps applied directly to backbone conv layers.
- `FeaturePyramidNetwork`, `MultiScaleFeatureAggregation`: Multi-scale convolutional feature aggregation producing 2048-d image embeddings.

#### Overall R1 Model Structure Conclusion
**Zero (0) current models satisfy R1 as a true concept bottleneck.** In all dual-head models in the codebase, the species classification head directly reads the high-dimensional visual backbone features, completely bypassing the concept logits.

#### Exact Fields of `DualHeadOutput` (`src/models/recognition_model.py`)
*(Note: the class is named `DualHeadOutput` rather than `DualHeadModelOutput`)*
```python
class DualHeadOutput:
    def __init__(
        self,
        concept_logits: torch.Tensor,
        species_logits: torch.Tensor,
        features: Optional[torch.Tensor] = None,
    ):
        self.concept_logits = concept_logits
        self.species_logits = species_logits
        self.features = features
```
Exact fields:
1. `concept_logits`: `torch.Tensor` of shape `[B, 112]`
2. `species_logits`: `torch.Tensor` of shape `[B, 200]`
3. `features`: `Optional[torch.Tensor] = None` of shape `[B, D]` (where $D \in \{2048, 1408, 768\}$)

---

### Finding B: Losses
The core loss implementation is in `src/training/losses.py`:

```python
class MultiTaskRecognitionLoss(nn.Module):
    def __init__(
        self,
        lambda_concept: float = 0.2,
        label_smoothing: float = 0.0,
        pos_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.lambda_concept = float(lambda_concept)
        self.species_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.concept_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(
        self,
        predictions: Union[DualHeadOutput, Tuple[torch.Tensor, torch.Tensor]],
        species_targets: torch.Tensor,
        concept_targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if isinstance(predictions, DualHeadOutput):
            species_logits = predictions.species_logits
            concept_logits = predictions.concept_logits
        else:
            concept_logits, species_logits = predictions[0], predictions[1]

        species_loss = self.species_criterion(species_logits, species_targets)
        concept_loss = self.concept_criterion(concept_logits, concept_targets)

        total_loss = species_loss + (self.lambda_concept * concept_loss)

        return {
            "total_loss": total_loss,
            "species_loss": species_loss,
            "concept_loss": concept_loss,
        }
```

- **Is the species loss computed from a head that sees image features?**
  **Yes.** `species_logits` is produced directly by `self.species_head(features)`, where `features` is the image embedding output of the backbone.
- **What does the 0.2 weight multiply?**
  The `0.2` weight (`lambda_concept`) multiplies the **auxiliary concept loss** (`concept_loss` computed via `BCEWithLogitsLoss`):
  $$L_{\text{total}} = L_{\text{species}} + 0.2 \cdot L_{\text{concept}}$$
  The species loss is unweighted (coefficient 1.0).

---

### Finding C: Concept Labels
The code producing the 112-d concept vector is defined in `src/data/dataset.py`:

```python
def extract_or_load_concept_matrix(
    dataset_root: Path,
    mapping_file: Path,
    cache_path: Optional[Path] = None,
    total_images: int = 11788,
) -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        try:
            matrix = np.load(cache_path)
            if matrix.shape == (total_images + 1, 112):
                return matrix
            logger.warning(f"Cached matrix shape {matrix.shape} mismatched; regenerating.")
        except Exception as e:
            logger.warning(f"Failed to load cached concept matrix: {e}; regenerating.")

    canonical_cub_ids = load_canonical_concept_ids(mapping_file)
    attr_to_concept_idx = {attr_id: idx for idx, attr_id in enumerate(canonical_cub_ids)}

    attr_labels_file = dataset_root / "attributes" / "image_attribute_labels.txt"
    if not attr_labels_file.exists():
        attr_labels_file = dataset_root / "image_attribute_labels.txt"
    if not attr_labels_file.exists():
        raise FileNotFoundError(f"Attribute labels file not found under {dataset_root}")

    matrix = np.zeros((total_images + 1, 112), dtype=np.float32)
    with open(attr_labels_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            attr_id = int(parts[1])
            if attr_id in attr_to_concept_idx:
                img_id = int(parts[0])
                is_present = float(parts[2])
                matrix[img_id, attr_to_concept_idx[attr_id]] = is_present

    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, matrix)
        except Exception as e:
            logger.warning(f"Could not save concept matrix cache: {e}")

    return matrix
```

In `CUBConceptDataset.__getitem__`:
```python
        concept_row = self.concept_matrix[image_id]
        concept_tensor = torch.from_numpy(concept_row.astype(np.float32))

        return {
            "image": img_tensor,
            "concept_labels": concept_tensor,
            "species_label": torch.tensor(species_label, dtype=torch.long),
            "image_id": image_id,
            "image_path": str(rel_path),
        }
```

- **Per-Image vs. Per-Class Labels:**
  The labels are **per-image (raw image_attribute_labels)**. They are parsed directly from `image_attribute_labels.txt` row by row for each individual image, with no class-level majority voting.
- **Empirical Concept Statistics (computed on 4,794 training images):**
  - **Average concepts per image (training set):** `21.2378` (across all 11,788 images: `21.2083`)
  - **Min concept prevalence (training set):** `0.002086` (`0.21%`, corresponding to `has_eye_color::olive`)
  - **Max concept prevalence (training set):** `0.833751` (`83.38%`, corresponding to `has_bill_shape::all-purpose`)
  - **Median concept prevalence (training set):** `0.172507` (`17.25%`)
  - **Concepts with prevalence < 1%:** `5` (`has_eye_color::olive` [0.21%], `has_belly_color::pink` [0.42%], `has_forehead_color::pink` [0.63%], `has_under_tail_color::red` [0.73%], `has_nape_color::iridescent` [0.94%])
  - **Concepts with prevalence > 99%:** `0`

#### Documented Origin of `data/selected_concepts_112.json`
`data/selected_concepts_112.json` was derived from the canonical 112-concept CUB benchmark published by Koh et al. (ICML 2020), *Concept Bottleneck Models*, matching `yewsiang/ConceptBottleneck/CUB/generate_new_data.py`. It selects 112 attributes out of the raw 312 based on attributes present in at least 10 images across species, filtered for reliable anatomical visual traits.

#### First 5 Rows of the Saved Concept Mapping
From `data/selected_concepts_112.json`:
| `concept_index` (0-based) | `zero_based_column_index` | `cub_attribute_id` (1-based) | `attribute_name` |
| :---: | :---: | :---: | :--- |
| **0** | 1 | 2 | `has_bill_shape::dagger` |
| **1** | 4 | 5 | `has_bill_shape::hooked_seabird` |
| **2** | 6 | 7 | `has_bill_shape::all-purpose` |
| **3** | 7 | 8 | `has_bill_shape::cone` |
| **4** | 10 | 11 | `has_wing_color::brown` |

---

### Finding D: Splits and Leakage
Exact partition counts verified from `outputs/dataset_manifest.json`:
- **Train Set:** `4,794` images
- **Validation Set:** `600` images
- **Calibration Set:** `600` images
- **Test Set:** `5,794` images
- **Total Images:** `11,788` images
- **Official Train Split Total:** $4,794 + 600 + 600 = 5,994$ images (Train $\approx 80\%$, Val $= 10.01\%$, Calib $= 10.01\%$).

#### Stratification Audit Across 200 Species
- **Validation Split:** Exactly **3 images per species** across all 200 species (min = 3, max = 3, total = 600).
- **Calibration Split:** Exactly **3 images per species** across all 200 species (min = 3, max = 3, total = 600).
- **Train Split:** 23 to 24 images per species (min = 23, max = 24, total = 4,794).
- **Test Split:** 11 to 30 images per species (official benchmark test partition, total = 5,794).

#### Codebase Grep for Test Partition / Manifest References
Every reference to the test partition and test manifest in `.py` files across the repository:

1. `src/data/partitions.py`:
   - Line 26: `test_ids: List[int]`
   - Line 43: `return len(self.test_ids)`
   - Line 49: `def validate_isolation(self, official_train_ids: Set[int], official_test_ids: Set[int]) -> bool:`
   - Line 59: `test_set = set(self.test_ids)`
   - Line 82: `if test_set != official_test_ids:`
   - Line 118: `official_test_ids = set(metadata.test_image_ids)`
   - Line 172: `test_ids=sorted(metadata.test_image_ids),`
   - Line 177: `manifest.validate_isolation(official_train_ids, official_test_ids)`
   - Line 192: `"test": output_dir / "test_ids.txt",`
   - Line 243: `test_ids=read_ids("test_ids.txt"),`
2. `src/data/partition_manager.py`:
   - Line 59: `self.test_ids: List[int] = self.manifest_data.get("test_ids", [])`
   - Line 67: `"test": len(self.test_ids),`
   - Line 97: `s_test = set(self.test_ids)`
   - Line 135: `sp_test = get_species_set(self.test_ids)`
3. `src/data/dataset.py`:
   - Line 152: `allow_test_split: Safety flag. If False and split=='test', raises PermissionError.`
   - Line 167: `allow_test_split: bool = False,`
   - Line 177: `self.allow_test_split = allow_test_split`
   - Line 180: `if self.split == "test" and not self.allow_test_split: raise PermissionError(...)`
   - Line 308: `allow_test_split: bool = False,`
   - Line 323: `allow_test_split: Whether to permit creating a test DataLoader (default: False).`
   - Line 358: `allow_test_split=allow_test_split,`
4. `scripts/evaluate_week5_concepts.py`:
   - Line 132: `allow_test_split=False,`
5. `scripts/run_experiment.py`:
   - Line 177: `allow_test_split=False,`
6. `scripts/smoke_test_resnet50.py`:
   - Line 140: `allow_test_split=False,`
7. `scripts/train_concept_model.py`:
   - Line 95: `allow_test_split=False,`
8. `tests/test_dataset.py`:
   - Line 83: `allow_test_split=False,`
9. `tests/test_dataset_pipeline.py`:
   - Line 162: `self.assertEqual(manifest1.test_ids, manifest2.test_ids)`
   - Line 168: `test_s = set(manifest1.test_ids)`
   - Line 194: `self.assertEqual(manifest.test_ids, loaded.test_ids)`
10. `tests/test_preprocessing_pipeline.py`:
    - Line 80: `"test_ids": [7, 8],`

**Conclusion on Test Isolation:** There is **zero data leakage**. The official test partition is accessed solely during partition manifest creation and partition isolation validation. Any attempt to initialize a DataLoader on the test split raises a `PermissionError` unless `allow_test_split=True` is explicitly passed.

---

### Finding E: Calibration Roles
A comprehensive search for temperature scaling, calibration, ECE, and conformal prediction code was conducted.

- **Implementation Files:** **None exists.**
  - `src/calibration/` contains only `__init__.py` with docstring `"""Concept probability calibration (temperature scaling)."""`.
  - `src/conformal/` contains only `__init__.py` with docstring `"""Split conformal prediction, nonconformity scoring, and uncertainty flagging."""`.
  - No active Python functions or classes implementing temperature scaling, temperature optimization, Expected Calibration Error (ECE), or conformal score quantile estimation exist anywhere in `src/` or `scripts/`.
- **Planned Split Assignments (found in `configs/default.yaml` and `app/streamlit_app.py`):**
  - **Temperature Scaling / ECE:** Explicitly assigned to the **Validation split** (`val`).
  - **Split Conformal Prediction:** Explicitly assigned to the **Calibration split** (`calib`).
  - **Test Split:** Not used for any calibration or threshold estimation.

---

### Finding F: Existing Assets

#### Modules in `src/` (20 modules)
1. `src/config.py`: Loads, validates YAML configurations against project schema, and applies CLI overrides.
2. `src/calibration/__init__.py`: Package stub for temperature scaling and concept probability calibration.
3. `src/conformal/__init__.py`: Package stub for split conformal prediction and uncertainty sets.
4. `src/interventions/__init__.py`: Package stub for concept selection and feedback intervention policies.
5. `src/cloud/colab_environment.py`: Detects Colab execution environment and configures mount points and hardware.
6. `src/cloud/google_drive_manager.py`: Utilities for authenticating, mounting, and resolving paths on Google Drive.
7. `src/cloud/dataset_sync.py`: Fast archive discovery and extraction manager from Drive to Colab local NVMe SSD.
8. `src/cloud/cloud_checkpoint_manager.py`: Two-way synchronization of training checkpoints between local disk and Drive mirror.
9. `src/data/metadata_parser.py`: Parses raw CUB-200-2011 text files (`images.txt`, `classes.txt`, `attributes.txt`, etc.).
10. `src/data/concept_audit.py`: Validates canonical 112 concepts mapping against official CUB attributes.
11. `src/data/partitions.py`: Generates deterministic, stratified 4-way dataset splits with isolation guarantees.
12. `src/data/partition_manager.py`: Runtime validator enforcing 0% pairwise overlap between partitions.
13. `src/data/image_validation.py`: Verifies integrity, readability, channels, and bounding boxes for all 11,788 CUB images.
14. `src/data/dataset_statistics.py`: Aggregates split statistics, class balance, and generates dataset audit reports.
15. `src/data/preprocessing.py`: Orchestrates end-to-end dataset preprocessing, caching, and manifest creation.
16. `src/data/dataset.py`: PyTorch `CUBConceptDataset` and DataLoader pipeline with test partition access protection.
17. `src/models/attention.py`: Implements Channel Attention, Spatial Attention, and CBAM modules.
18. `src/models/fpn.py`: Implements Feature Pyramid Network and MultiScaleFeatureAggregation.
19. `src/models/concept_model.py`: Implements `ConceptPredictor` mapping images to 112 concept logits.
20. `src/models/recognition_model.py`: Implements `DualHeadRecognitionModel` (ResNet-50 + CBAM + FPN) and `DualHeadOutput`.
21. `src/models/efficientnet_model.py`: Implements `DualHeadEfficientNetB2` with parallel species and concept heads.
22. `src/models/convnext_model.py`: Implements `DualHeadConvNeXtTiny` with parallel species and concept heads.
23. `src/models/factory.py`: Unified factory function instantiating model variants E1 through E6.
24. `src/training/losses.py`: Implements `MultiTaskRecognitionLoss` ($L_{\text{total}} = L_{\text{species}} + 0.2 \cdot L_{\text{concept}}$).
25. `src/training/metrics.py`: Computes running loss, batch accuracies, and metric trackers during training.
26. `src/training/early_stopping.py`: Monitors validation loss or metrics and triggers early stopping.
27. `src/training/checkpoint_manager.py`: Atomic saving and loading of model checkpoints with metadata.
28. `src/training/experiment_manager.py`: Sets up experiment logging directories, run metadata, and config snapshots.
29. `src/training/trainer.py`: Multi-epoch training loop with AMP FP16, evaluation, and checkpointing.
30. `src/evaluation/concept_analysis.py`: Detailed per-concept precision, recall, F1, and prevalence evaluation.
31. `src/evaluation/model_comparison.py`: Tabulates and compares performance metrics across multiple models.

#### Scripts in `scripts/` (13 scripts)
1. `scripts/check_environment.py`: Verifies local Python environment, PyTorch, CUDA, dependencies, and dataset paths.
2. `scripts/inspect_dataset.py`: Audits dataset manifests, partition statistics, and partition isolation.
3. `scripts/preprocess_cub.py`: Executes end-to-end preprocessing, image verification, and concept matrix caching.
4. `scripts/verify_preprocessed_dataset.py`: Validates preprocessed caches and manifest integrity.
5. `scripts/train_concept_model.py`: Trains the Week 4 single-head ResNet-18 concept predictor baseline.
6. `scripts/evaluate_week5_concepts.py`: Evaluates trained concept models on validation split and calculates per-concept metrics.
7. `scripts/run_experiment.py`: Main CLI entry point to launch multi-task dual-head model training runs.
8. `scripts/smoke_test_resnet50.py`: Executes isolated 2-batch GPU smoke test with AMP FP16 and telemetry capture.
9. `scripts/inspect_colab_environment.py`: Inspects Colab GPU VRAM, CPU, and Google Drive mounting.
10. `scripts/package_for_colab.py`: Packages codebase into a clean archive for transfer to Colab.
11. `scripts/embed_code_in_notebooks.py`: Embeds base64-encoded project code directly into Colab notebooks.
12. `scripts/patch_notebook.py`: Patches Colab notebook cells with synchronization and extraction blocks.
13. `scripts/patch_training_notebook.py`: Patches training hyperparameters and cell execution order in Colab notebooks.

#### Existing Checkpoints in `outputs/`
| File Path | File Size | Description |
| :--- | :---: | :--- |
| `outputs/concept_resnet18_3epochs/best_concept_model.pth` | **134,944,149 bytes** (~128.69 MB) | Best validation checkpoint of Week 4 ResNet-18 concept predictor |
| `outputs/concept_resnet18_3epochs/latest_checkpoint.pth` | **134,943,835 bytes** (~128.69 MB) | Epoch 3 end checkpoint of Week 4 ResNet-18 concept predictor |
| `outputs/smoke_test/best_concept_model.pth` | **134,944,149 bytes** (~128.69 MB) | Checkpoint from Week 4 smoke test execution |
| `outputs/smoke_test/latest_checkpoint.pth` | **134,943,835 bytes** (~128.69 MB) | Checkpoint from Week 4 smoke test execution |

#### Week 4 ResNet-18 Baseline Validation Metrics
Read directly from `outputs/week5_analysis/aggregate_metrics.json` (evaluated on the 600-sample validation split):
- **Macro F1:** `0.301381` (30.14%)
- **Micro F1:** `0.461909` (46.19%)
- **Mean Concept Accuracy:** `0.843810` (84.38%)
- **Validation Loss (BCEWithLogitsLoss):** `0.352410`
- **Macro Precision:** `0.508367` (50.84%)
- **Macro Recall:** `0.248701` (24.87%)
- **Micro Precision:** `0.648668` (64.87%)
- **Micro Recall:** `0.358650` (35.86%)
- **Exact Match Ratio:** `0.0`
- **Zero Predicted Positives Concepts:** 18 concepts (e.g., `has_underparts_color::brown`, `has_belly_color::pink`)

---

### Finding G: Tests
The complete test suite was executed via `pytest`:

```
============================= test session starts =============================
platform win32 -- Python 3.13.3, pytest-9.2.0, pluggy-1.7.0
rootdir: D:\Ai Claude
plugins: anyio-4.15.1
collected 64 items

tests\test_cloud_and_checkpoint_recovery.py .....                        [  7%]
tests\test_concept_analysis.py .....                                     [ 15%]
tests\test_concept_mapping.py .....                                      [ 23%]
tests\test_concept_model.py .......                                      [ 34%]
tests\test_config.py .....                                               [ 42%]
tests\test_dataset.py .......                                            [ 53%]
tests\test_dataset_pipeline.py ........                                  [ 65%]
tests\test_five_architectures.py ......                                  [ 75%]
tests\test_preprocessing_pipeline.py ...                                 [ 79%]
tests\test_recognition_model.py ..........                               [ 95%]
tests\test_training.py ...                                               [100%]

============================= 64 passed in 58.21s =============================
```

- **Exact Pass/Fail Counts:** **64 passed, 0 failed, 0 errors** (100% pass rate).
- **Total Runtime:** **58.21 seconds**.
- **Coverage of "task head receives only concept vector":** **None.**
  No test in the entire test suite tests a task head receiving only the concept vector. All existing architecture tests (`tests/test_recognition_model.py`, `tests/test_five_architectures.py`) explicitly verify parallel multi-task heads where both the concept head and the species head take the raw backbone features (`features`).

---

### Finding H: Environment
Empirical output from local execution:
- **Python Version:** `3.13.3 (tags/v3.13.3:6280bb5, Apr 8 2025, 14:47:33) [MSC v.1943 64 bit (AMD64)]`
- **PyTorch Version:** `2.15.0+cpu`
- **Torchvision Version:** `0.29.2+cpu`
- **CUDA / GPU Availability:** `False` (`torch.cuda.is_available() == False` — local machine has CPU only)
- **Git Status (exact output):**
```
On branch colab-pipeline
Your branch is up to date with 'origin/colab-pipeline'.

Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   configs/smoke_test_resnet50.yaml
	modified:   docs/resnet50_smoke_test_plan.md
	modified:   project_code.zip
	modified:   scripts/smoke_test_resnet50.py

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	docs/real_dataset_staging_report.md
```

---

## 4. Gap table (R1 to R5)

| Requirement | Status | Evidence (file path) | Smallest change needed to meet it |
| :--- | :---: | :--- | :--- |
| **R1. Real Concept Bottleneck Models**<br>Image $\to$ backbone $\to$ 112 concept logits $\to$ task predictor whose input is **ONLY** the 112-d concept vector $\to$ 200 species. Variants: independent, sequential, joint. Plus separate end-to-end ResNet-50 baseline. | **PARTIAL** | `src/models/recognition_model.py` (lines 200-210, 275-285)<br>`src/models/efficientnet_model.py` (lines 80-105)<br>`src/models/convnext_model.py` (lines 75-98)<br>`src/training/losses.py` (lines 40-75) | Implement a true CBM model where `species_head = nn.Linear(112, 200)` taking **only** concept probabilities or logits. Add training modes for: (1) Independent (task head trained on GT concepts), (2) Sequential (task head trained on frozen concept model predictions), (3) Joint ($L_{\text{species}}(\hat{y}, y) + \lambda L_{\text{concept}}(\hat{c}, c)$ where species head reads $\hat{c}$). Add a standard end-to-end ResNet-50 baseline without concepts. |
| **R2. Splits & Leakage**<br>Train 80% / validation 10% / calibration 10% of official train portion (5,994 images); official test (5,794 images) locked until final evaluation. 0% data leakage. | **DONE** | `outputs/dataset_manifest.json`<br>`src/data/partitions.py`<br>`src/data/partition_manager.py`<br>`src/data/dataset.py` (lines 175-185) | None. The partition sizes (Train 4,794, Val 600, Calib 600, Test 5,794) strictly isolate 80/10/10 of official train, enforce exact 3-image/class stratification in val/calib, maintain 0% pairwise overlap, and guard test data behind `PermissionError`. |
| **R3. Calibration Roles**<br>Temperature scaling fitted on **VALIDATION** split only. Conformal quantiles use **CALIBRATION** split only. Test data never used for model selection, temperature, thresholds, or quantiles. | **PARTIAL** | `configs/default.yaml` (lines 70-85)<br>`src/calibration/__init__.py`<br>`src/conformal/__init__.py` | Implement the actual temperature scaling optimization code in `src/calibration/temperature_scaling.py` (fitted on `val` split) and split conformal prediction code in `src/conformal/split_conformal.py` (quantiles computed on `calib` split). |
| **R4. 112 Concepts & Mapping**<br>112 concepts from one documented filtering procedure, with saved mapping from concept index (0..111) to original CUB attribute ID (1..312). | **DONE** | `data/selected_concepts_112.json`<br>`docs/concept_selection_decision.md`<br>`src/data/concept_audit.py`<br>`tests/test_concept_mapping.py` | None. The canonical 112-concept benchmark mapping from Koh et al. (ICML 2020) is frozen, fully documented, bidirectionally indexed (`concept_index`, `cub_attribute_id`, `zero_based_column_index`), and tested. |
| **R5. Downstream Feedback & Policies**<br>Selection policies (lowest calibrated confidence, conformal-flagged, random), replacement strategies (direct probability replacement, training-percentile logit replacement), noisy feedback, and Streamlit demo. | **PARTIAL** | `configs/default.yaml` (lines 86-98)<br>`src/interventions/__init__.py`<br>`app/streamlit_app.py` | Implement the policy selection functions (P1, P2, P3), replacement strategies, and noisy feedback functions in `src/interventions/policies.py` and `src/interventions/replacement.py`. Connect them to the existing Streamlit app skeleton. |

---

## 5. Assumptions or things I could not verify
1. **Local Compute Execution Limits:** The local development machine possesses CPU-only execution (`torch.cuda.is_available() == False`). Consequently, full multi-epoch model training or 11,788-image GPU passes cannot be performed locally in practical runtimes; they are designed for Google Colab GPU runtimes.
2. **Official Test Partition Invariance:** Per proposal requirement R2, the official test set (5,794 images) was verified for partition isolation, zero leakage, and access locking via `PermissionError`. No inference or metric evaluation was performed on the test split.
3. **No Code Modifications Undertaken:** This audit strictly preserved the existing repository state without creating, deleting, editing, or renaming any files (other than writing this audit report).

---

## 6. Questions for the user
1. **Architectural Realignment Plan (R1):** Current models (`DualHeadRecognitionModel`, `DualHeadEfficientNetB2`, `DualHeadConvNeXtTiny`) are standard multi-task learning models where the species head takes backbone image features (`features`). Would you like us to:
   - **Option A:** Refactor the species head across the existing models so that the task predictor takes **only** the 112-d concept vector (`species_head = nn.Linear(112, 200)`), and introduce explicit `IndependentCBM`, `SequentialCBM`, and `JointCBM` wrappers?
   - **Option B:** Keep the existing multi-task dual-head models as a multi-task baseline (`MTL`), and add dedicated Concept Bottleneck Model classes (`src/models/cbm.py`) alongside an end-to-end `ResNet50Baseline`?
2. **Concept Label Representation in Task Head Training:** For the Independent and Sequential CBM variants, does your proposal specify training the task predictor on **raw binary concept targets** ($c \in \{0, 1\}^{112}$) or **class-level majority-voted concept frequencies** (as done in Koh et al. 2020)?
3. **Smoke Test Target:** Before running the 2-batch smoke test on Google Colab, should we keep testing the current multi-task model, or implement and verify the true Concept Bottleneck architecture (R1) first?
