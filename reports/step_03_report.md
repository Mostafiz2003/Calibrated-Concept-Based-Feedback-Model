# Step 03 Report

## 1. Goal of this step
The objective of this step is to transition the repository from a parallel multi-task learning architecture to a **true Concept Bottleneck Model (CBM)** and establish **class-level concept labels** computed via majority voting on the training split, strictly adhering to the project proposal requirements (R1, R2, R4). This step does NOT execute real model training, does not overwrite any existing checkpoints, and maintains complete test-split isolation.

---

## 2. What I did (short bullet list)
- Created a new Git branch `cbm-core` from `colab-pipeline`.
- Conducted an empirical audit of the canonical 112 concepts under training-split majority voting (>50%), discovering that 40 concepts appear in fewer than 10 classes and 11 appear in 0 classes.
- Implemented `src/data/class_level_concepts.py` to aggregate per-image binary concepts into a `[200, 112]` class-concept table via majority vote exclusively over the 4,794 training images, and generated the `[11789, 112]` image-indexed matrix.
- Saved generated artifacts: `outputs/class_concept_table_train_vote.npy` and `outputs/cub_112_concept_labels_classlevel.npy`.
- Extended `src/data/dataset.py` with backward-compatible `concept_label_mode` (`"image_level"` default, `"class_level"` option).
- Created `configs/cbm.yaml` specifying CBM hyperparameters, backbone options, joint loss weight ($\lambda = 0.5$), and split assignments.
- Implemented true Concept Bottleneck Model architectures in `src/models/cbm.py` (`ConceptEncoder`, `TaskHead`, `ConceptBottleneckModel`, `EndToEndResNet`, `build_backbone`, `set_requires_grad`).
- Implemented unified factory in `src/models/cbm_factory.py` (`build_cbm`, `build_end2end`) and loss helpers in `src/training/cbm_losses.py` (`concept_bce_loss`, `task_ce_loss`, `joint_cbm_loss`).
- Wrote 9 comprehensive unit tests in `tests/test_cbm.py` covering shapes, dimension validation, equivalence, bottleneck intervention property, independent/sequential/joint gradient flow, class-level label generation, and dataset modes.
- Executed sanity checks on real train batch and verified that all 73 tests (64 original + 9 new) pass with 100% success rate.
- Committed changes to branch `cbm-core`.

---

## 3. Files created or changed (path + one-line purpose)
- `src/data/class_level_concepts.py` *(New)*: Functions to compute the `[200, 112]` class-concept table and `[11789, 112]` image-indexed matrix via majority voting over training images.
- `outputs/class_concept_table_train_vote.npy` *(New Artifact)*: Binary `[200, 112]` numpy array representing class-level concept presence across 200 species.
- `outputs/cub_112_concept_labels_classlevel.npy` *(New Artifact)*: Image-indexed `[11789, 112]` numpy array where every image gets its class's majority concept row.
- `src/data/dataset.py` *(Modified)*: Added backward-compatible `concept_label_mode` parameter to `CUBConceptDataset` and `create_cub_dataloaders`.
- `configs/cbm.yaml` *(New)*: Full configuration for true Concept Bottleneck Models (ResNet-50/18, class-level labels, joint loss $\lambda = 0.5$, split roles).
- `src/models/cbm.py` *(New)*: True Concept Bottleneck Model (`ConceptEncoder`, `TaskHead`, `ConceptBottleneckModel`, `EndToEndResNet`, `build_backbone`, `set_requires_grad`).
- `src/models/cbm_factory.py` *(New)*: Model builder factory for CBM and end-to-end baseline models from configuration dicts.
- `src/training/cbm_losses.py` *(New)*: Dedicated loss functions for CBM (`concept_bce_loss`, `task_ce_loss`, `joint_cbm_loss`).
- `tests/test_cbm.py` *(New)*: Test suite verifying CBM bottleneck integrity, dimensions, gradient flows, and label modes.
- `reports/step_03_report.md` *(New)*: This comprehensive Step 03 implementation and verification report.

---

## 4. Task 1 facts: concept selection check (tables and exact numbers)

### (a) Species Count Distribution Under Training-Split Majority Vote
Evaluating majority vote ($> 50\%$) exclusively over the 4,794 training images for each of the 112 canonical concepts yields:
- **Min classes per concept:** `0`
- **Max classes per concept:** `190` (`has_bill_shape::all-purpose`)
- **Median classes per concept:** `15.0`
- **Concepts present in $\ge 10$ classes:** `72` concepts
- **Concepts present in $< 10$ classes:** `40` concepts

### (b) Concepts Present in Fewer Than 10 Classes Under Train Majority Vote (40 concepts)
| Index | Attribute Name | Classes Present | Index | Attribute Name | Classes Present |
| :---: | :--- | :---: | :---: | :--- | :---: |
| **16** | `has_underparts_color::brown` | 6 | **69** | `has_nape_color::blue` | 7 |
| **23** | `has_breast_pattern::striped` | 7 | **71** | `has_nape_color::iridescent` | **0** |
| **24** | `has_breast_pattern::multi-colored` | 9 | **74** | `has_nape_color::red` | 5 |
| **27** | `has_back_color::yellow` | 7 | **76** | `has_belly_color::brown` | 5 |
| **30** | `has_back_color::buff` | 9 | **77** | `has_belly_color::iridescent` | **0** |
| **33** | `has_upper_tail_color::grey` | 4 | **78** | `has_belly_color::rufous` | **0** |
| **35** | `has_upper_tail_color::white` | 7 | **80** | `has_belly_color::pink` | **0** |
| **36** | `has_upper_tail_color::buff` | 1 | **81** | `has_belly_color::orange` | 1 |
| **37** | `has_head_pattern::eyebrow` | 7 | **84** | `has_wing_shape::rounded-wings` | 6 |
| **39** | `has_breast_color::brown` | 9 | **85** | `has_wing_shape::pointed-wings` | **0** |
| **45** | `has_throat_color::grey` | 7 | **88** | `has_shape::duck-like` | 8 |
| **50** | `has_eye_color::olive` | **0** | **90** | `has_back_pattern::striped` | 8 |
| **54** | `has_forehead_color::blue` | 9 | **91** | `has_tail_pattern::striped` | 3 |
| **56** | `has_forehead_color::iridescent` | **0** | **96** | `has_leg_color::red` | **0** |
| **57** | `has_forehead_color::purple` | **0** | **97** | `has_leg_color::buff` | 9 |
| **60** | `has_forehead_color::pink` | **0** | **100** | `has_bill_color::buff` | 8 |
| **62** | `has_under_tail_color::blue` | 3 | **101** | `has_crown_color::blue` | 9 |
| **63** | `has_under_tail_color::brown` | 7 | **105** | `has_crown_color::pink` | **0** |
| **64** | `has_under_tail_color::grey` | 1 | **109** | `has_wing_pattern::spotted` | 5 |
| **67** | `has_under_tail_color::red` | 2 | **68** | `has_under_tail_color::buff` | 1 |

*Note: Exactly 11 concepts have 0 classes under train majority vote (`has_eye_color::olive`, `has_forehead_color::iridescent`, `has_forehead_color::purple`, `has_forehead_color::pink`, `has_nape_color::iridescent`, `has_belly_color::iridescent`, `has_belly_color::rufous`, `has_belly_color::pink`, `has_wing_shape::pointed-wings`, `has_leg_color::red`, `has_crown_color::pink`).*

### (c) Documented Selection Rule in `docs/concept_selection_decision.md`
Quoting accurately from Section 1 and Section 2 of `docs/concept_selection_decision.md`:
> *"In the official repository for Concept Bottleneck Models (`yewsiang/ConceptBottleneck`), the attribute filtering procedure is in `CUB/generate_new_data.py`: `get_class_attributes_data(min_class_count=10)` aggregates attributes on class level and only keeps those that are predominantly 1 for at least 10 classes... Adopting the canonical 112 list guarantees exact comparability with the published literature cited by our proposal (Koh et al. 2020, Shin et al. 2023, Vandenhirtz et al. 2024, Kalampalikis et al. 2026). When Koh's exact exclusion algorithm is executed dynamically on the full official training set, 109 concepts have $\ge 10$ classes, and 11 concepts have exactly 9 classes. Because Koh et al.'s original `train.pkl` file and random split seed are not fully reconstructed from raw text annotations, the exact mathematical cause remains an unverified uncertainty."*

---

## 5. Task 2 facts: class-level vs image-level label statistics (side by side)

### Train Split (4,794 images) Concept Prevalence Comparison
| Metric | Image-Level (Raw) | Class-Level (Train Majority Vote) | Absolute Change |
| :--- | :---: | :---: | :---: |
| **Average concepts per image** | `21.2378` | `13.0989` | **-8.1389** (-38.3%) |
| **Min concept prevalence** | `0.002086` (0.21%) | `0.000000` (0.00%) | -0.21% (11 zero-class concepts) |
| **Max concept prevalence** | `0.833751` (83.38%) | `0.949937` (94.99%) | +11.61% |
| **Median concept prevalence**| `0.172507` (17.25%) | `0.074885` (7.49%) | -9.76% |

### Label Disagreement Analysis on Train Split
- **Total evaluated entries:** `536,928` (4,794 images $\times$ 112 concepts)
- **Total disagreements:** `73,722`
- **Overall disagreement rate:** **`13.73%`** (`0.137303`)

### Top 10 Concepts by Disagreement Rate
| Rank | Concept Index | Concept Attribute Name | Disagreement Rate | Disagree Count / 4,794 |
| :---: | :---: | :--- | :---: | :---: |
| **1** | Concept 31 | `has_tail_shape::notched_tail` | **28.89%** | 1,385 |
| **2** | Concept 7 | `has_wing_color::black` | **27.89%** | 1,337 |
| **3** | Concept 84 | `has_wing_shape::rounded-wings` | **27.05%** | 1,297 |
| **4** | Concept 13 | `has_upperparts_color::black` | **26.41%** | 1,266 |
| **5** | Concept 99 | `has_bill_color::black` | **26.16%** | 1,254 |
| **6** | Concept 65 | `has_under_tail_color::black` | **25.82%** | 1,238 |
| **7** | Concept 22 | `has_breast_pattern::solid` | **25.45%** | 1,220 |
| **8** | Concept 98 | `has_bill_color::grey` | **25.43%** | 1,219 |
| **9** | Concept 5 | `has_wing_color::grey` | **25.11%** | 1,204 |
| **10** | Concept 11 | `has_upperparts_color::grey` | **24.99%** | 1,198 |

---

## 6. Model code summary
Verbatim implementation of `forward()` and `task_from_concepts()` in `src/models/cbm.py`:

```python
class ConceptBottleneckModel(nn.Module):
    """
    True Concept Bottleneck Model.

    Pipeline:
      1. x -> ConceptEncoder -> concept_logits [B, 112]
      2. concept_probs = sigmoid(concept_logits) [B, 112]
      3. species_logits = task_head(concept_probs) [B, 200]

    Strict Guarantee:
      The TaskHead has NO structural or computational access to backbone image features.
      Test-time interventions can be executed directly via task_from_concepts(c).
    """

    def __init__(
        self,
        concept_encoder: ConceptEncoder,
        task_head: TaskHead,
    ):
        super().__init__()
        self.concept_encoder = concept_encoder
        self.task_head = task_head
        self.n_concepts = concept_encoder.n_concepts
        self.n_classes = task_head.n_classes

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
```

---

## 7. Commands I ran and their exact output

### 1. Generating class-level artifacts
Command:
```bash
.\venv\Scripts\python.exe -c "
from src.data.class_level_concepts import generate_and_save_class_level_artifacts
import numpy as np

t_path, m_path = generate_and_save_class_level_artifacts()
t = np.load(t_path)
m = np.load(m_path)
print('Generated artifacts:')
print(f'Table path: {t_path}, shape: {t.shape}, dtype: {t.dtype}')
print(f'Matrix path: {m_path}, shape: {m.shape}, dtype: {m.dtype}')
"
```
Exact Output:
```
Generated artifacts:
Table path: D:\Ai Claude\outputs\class_concept_table_train_vote.npy, shape: (200, 112), dtype: float32
Matrix path: D:\Ai Claude\outputs\cub_112_concept_labels_classlevel.npy, shape: (11789, 112), dtype: float32
```

### 2. Task 5 Sanity Check: Real Batch Forward Pass and Parameter Counts
Command:
```bash
.\venv\Scripts\python.exe -c "
import torch
from pathlib import Path
from src.data.dataset import create_cub_dataloaders
from src.models.cbm_factory import build_cbm, build_end2end

hub_dir = Path(torch.hub.get_dir()) / 'checkpoints'
print(f'Torch hub cache dir: {hub_dir}')
cached_weights = list(hub_dir.glob('*.pth')) if hub_dir.exists() else []
print('Cached weights in hub:', [w.name for w in cached_weights])

cbm_50 = build_cbm(backbone_name='resnet50', pretrained=False)
cbm_18 = build_cbm(backbone_name='resnet18', pretrained=False)
e2e_50 = build_end2end(backbone_name='resnet50', pretrained=False)

def count_params(m):
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)

cbm50_total, cbm50_train = count_params(cbm_50)
cbm18_total, cbm18_train = count_params(cbm_18)
e2e50_total, e2e50_train = count_params(e2e_50)

print(f'ResNet-50 CBM parameters:     Total = {cbm50_total:,}, Trainable = {cbm50_train:,}')
print(f'ResNet-18 CBM parameters:     Total = {cbm18_total:,}, Trainable = {cbm18_train:,}')
print(f'End-to-End ResNet-50 params: Total = {e2e50_total:,}, Trainable = {e2e50_train:,}')

loaders = create_cub_dataloaders(batch_size=4, splits=('train',), concept_label_mode='class_level')
batch = next(iter(loaders['train']))
images, concepts, species = batch['image'], batch['concept_labels'], batch['species_label']

print(f'\nReal Train Batch loaded: images {list(images.shape)}, concepts {list(concepts.shape)}, species {list(species.shape)}')
cbm_50.eval()
with torch.no_grad():
    out = cbm_50(images)

print(f'CBM Forward Pass Results: concept_logits {list(out.concept_logits.shape)}, all finite: {bool(torch.isfinite(out.concept_logits).all())}')
print(f'concept_probs {list(out.concept_probs.shape)}, all finite: {bool(torch.isfinite(out.concept_probs).all())}')
print(f'species_logits {list(out.species_logits.shape)}, all finite: {bool(torch.isfinite(out.species_logits).all())}')
print(f'concept_probs range: [{out.concept_probs.min().item():.4f}, {out.concept_probs.max().item():.4f}]')
print(f'species_logits range: [{out.species_logits.min().item():.4f}, {out.species_logits.max().item():.4f}]')
"
```
Exact Output:
```
Torch hub cache dir: C:\Users\Mostafizur Rahman\.cache\torch\hub\checkpoints
Cached weights in hub: ['resnet18-f37072fd.pth', 'resnet34-b627a593.pth', 'resnet50-11ad3fa6.pth']
ResNet-50 CBM parameters:     Total = 23,760,120, Trainable = 23,760,120
ResNet-18 CBM parameters:     Total = 11,256,568, Trainable = 11,256,568
End-to-End ResNet-50 params: Total = 23,917,832, Trainable = 23,917,832

Real Train Batch loaded: images [4, 3, 224, 224], concepts [4, 112], species [4]
CBM Forward Pass Results: concept_logits [4, 112], all finite: True
concept_probs [4, 112], all finite: True
species_logits [4, 200], all finite: True
concept_probs range: [0.0000, 1.0000]
species_logits range: [-1.8030, 1.5406]
```

---

## 8. Test results (old suite count, new suite count, full text of any failure)

### Initial Run on New Test Suite (`tests/test_cbm.py`)
On the first test run of `tests/test_cbm.py`, 1 failure occurred in `test_9_dataset_concept_label_mode`:
```
FAILED tests/test_cbm.py::TestConceptBottleneckModel::test_9_dataset_concept_label_mode
FileNotFoundError: Image file for ID 1 not found at expected path: dummy\images\c1_img1.jpg
```
*Resolution:* Updated test 9 to create two synthetic 32x32 JPEG images in a temporary directory via `tempfile.TemporaryDirectory()`, fully testing the dataset `__getitem__` pipeline in both `image_level` and `class_level` modes in isolation.

### Subsequent Run on `tests/test_cbm.py`
Command:
```bash
.\venv\Scripts\python.exe -m pytest tests/test_cbm.py
```
Exact Output:
```
============================= test session starts =============================
platform win32 -- Python 3.13.3, pytest-9.2.0, pluggy-1.7.0
rootdir: D:\Ai Claude
plugins: anyio-4.15.1
collected 9 items

tests\test_cbm.py .........                                              [100%]

============================= 9 passed in 13.50s ==============================
```

### Full Test Suite Run (Old Suite + New Suite)
Command:
```bash
.\venv\Scripts\python.exe -m pytest
```
Exact Output:
```
============================= test session starts =============================
platform win32 -- Python 3.13.3, pytest-9.2.0, pluggy-1.7.0
rootdir: D:\Ai Claude
plugins: anyio-4.15.1
collected 73 items

tests\test_cbm.py .........                                              [ 12%]
tests\test_cloud_and_checkpoint_recovery.py .....                        [ 19%]
tests\test_concept_analysis.py .....                                     [ 26%]
tests\test_concept_mapping.py .....                                      [ 32%]
tests\test_concept_model.py .......                                      [ 42%]
tests\test_config.py .....                                               [ 49%]
tests\test_dataset.py .......                                            [ 58%]
tests\test_dataset_pipeline.py ........                                  [ 69%]
tests\test_five_architectures.py ......                                  [ 78%]
tests\test_preprocessing_pipeline.py ...                                 [ 82%]
tests\test_recognition_model.py ..........                               [ 95%]
tests\test_training.py ...                                               [100%]

============================= 73 passed in 48.30s =============================
```
- **Old test suite count:** 64 passed (100%)
- **New CBM test count:** 9 passed (100%)
- **Combined test suite:** **73 passed, 0 failed** in 48.30 seconds.

---

## 9. Problems, warnings, or assumptions I made (be honest and specific)
1. **Zero-Class Concepts Under Strict Majority Vote:** Exactly 11 of the 112 concepts are never majority-positive in any class over the 4,794 training images (their class prevalence is 0.0 across all 200 species). In class-level mode, the target vectors for these 11 concepts will be uniformly 0.0 across all images. This is an inherent property of hard majority voting on very rare attributes (such as `has_eye_color::olive` or `has_belly_color::pink`).
2. **Pretrained Weights Cache:** We verified that official torchvision pretrained checkpoints for `resnet18-f37072fd.pth` and `resnet50-11ad3fa6.pth` exist in the local cache (`C:\Users\Mostafizur Rahman\.cache\torch\hub\checkpoints\`). However, all unit tests were specifically built with `pretrained=False` to ensure they execute offline with zero network dependence.
3. **No Modification to Existing Dual-Head Classes:** All existing Week 6 multi-task classes (`DualHeadRecognitionModel`, `DualHeadEfficientNetB2`, etc.) and loss files were left completely unmodified.

---

## 10. What is NOT done or NOT verified
1. **Model Training:** No multi-epoch training has been executed. No weights or model checkpoints were created or modified in `outputs/`.
2. **Official Test Evaluation:** The official test partition (5,794 images) was NOT accessed or evaluated in any shape or form.
3. **Temperature Scaling & Conformal Quantiles:** Implementation of `src/calibration/temperature_scaling.py` and `src/conformal/split_conformal.py` is planned for the subsequent calibration steps.

---

## 11. Questions for the user
1. **Task Head Input Representation:** In `ConceptBottleneckModel.forward()`, the task head currently receives concept probabilities: $\hat{p} = \sigma(\hat{z}) \in [0, 1]^{112}$. Some CBM literature evaluates feeding unnormalized logits $\hat{z} \in \mathbb{R}^{112}$ instead of probabilities to prevent gradient saturation. Would you like us to support a config toggle between `task_input: "probabilities"` and `task_input: "logits"`?
2. **Handling the 11 Zero-Class Concepts:** Since 11 concepts are 0.0 across all classes in class-level mode, during joint training their binary cross-entropy loss will push predictions uniformly toward 0. Do you want to maintain all 112 concepts for strict benchmark comparability with Koh et al. (recommended), or apply positive class re-weighting via `pos_weight` in BCE?
3. **Next Step:** Are you ready to proceed to Step 04 (implementing temperature scaling and conformal prediction modules), or would you prefer running a 2-batch CBM smoke test first?
