# Step 04 Report: Label Diagnostics, Model Options, and CBM Multi-Scheme Training Pipeline

## 1. Goal of this step
The goals of Step 04 were:
1. Conduct an empirical diagnostic audit on the 112 canonical concept labels to resolve discrepancies from prior reports, produce the complete 112-row diagnostic table, analyze occlusion and certainty attributes, determine the exact mathematical cause of the 109 vs 72 class count difference vs `docs/concept_selection_decision.md`, and calculate the deterministic concept-label species ceiling accuracy.
2. Implement configurable `task_input` ("probabilities" vs "logits") in `ConceptBottleneckModel`, expose it in configuration (`configs/cbm.yaml`), and add unit tests.
3. Build a robust, unified multi-scheme training script (`scripts/train_cbm.py`) supporting four paradigms (`end2end`, `independent`, `sequential`, `joint`) with `--smoke` execution, atomic checkpointing, validation metrics (task accuracy, all-concept macro F1, active-concept macro F1), and gradient isolation.
4. Implement an inference export script (`scripts/export_predictions.py`) saving prediction tensors across `train`, `val`, and `calib` splits (and computing train 5th/95th logit percentiles), while strictly prohibiting access to the locked `test` split.
5. Validate all four schemes via CPU smoke runs, verify export files, run the full test suite, and document all findings.

---

## 2. What I did (short bullet list)
- Created `scripts/diagnose_concepts.py` to audit all 112 concepts on the 4,794 training images and 200 species, saving `reports/concept_diagnostics.md`, `results/tables/concept_diagnostics.csv`, and `outputs/active_concept_mask.npy` (101 active, 11 inactive concepts).
- Audited the raw `image_attribute_labels.txt` file (3,678,008 annotations), finding that `certainty_id == 1` ("not visible") occurs 394,906 times and is paired with `is_present == 1` in 0 cases. Proved that excluding `certainty == 1` from the denominator (Koh et al. rule) yields exactly 109 attributes with >= 10 classes across all 312 attributes on the 5,994 official training set, resolving the discrepancy with `docs/concept_selection_decision.md`.
- Evaluated the concept-label ceiling under class-level majority voting: 198 unique vectors across 200 species (only 2 pairs of duplicate species: American Crow / Common Raven, and Anna Hummingbird / Green Violetear), giving an upper bound species accuracy of 99.00%.
- Extended `ConceptBottleneckModel` in `src/models/cbm.py` and `src/models/cbm_factory.py` to support `task_input` in `{"probabilities", "logits"}`. Added configuration field `model.task_input: "probabilities"` and `loss.concept_pos_weight: null` in `configs/cbm.yaml`.
- Added unit tests 10 and 11 to `tests/test_cbm.py` verifying gradient flow and dimension behavior for both `task_input` options.
- Built `scripts/train_cbm.py` implementing all four CBM training schemes with `--smoke` mode, metric calculation, and atomic checkpoint saving.
- Built `scripts/export_predictions.py` to export prediction tensors for `train`, `val`, `calib` and calculate train 5th/95th percentiles. Implemented a strict check raising `PermissionError` if `test` split is requested.
- Implemented `tests/test_train_cbm.py` with 5 unit tests validating gradient separation, concept backbone freezing, joint training flow, prediction export security, and checkpoint resume.
- Successfully executed all 4 CLI smoke runs (`end2end`, `joint`, `independent`, `sequential`) and exported their prediction tensors.
- Executed the complete test suite: 80 passed in 57.95 seconds.

---

## 3. Files created or changed (path + one-line purpose)
- `scripts/diagnose_concepts.py`: Read-only script computing 112-concept statistics, group distributions, certainty analysis, and task ceiling.
- `reports/concept_diagnostics.md`: Complete markdown report containing the 112-concept diagnostic table, grouping breakdowns, and ceiling analysis.
- `results/tables/concept_diagnostics.csv`: Machine-readable CSV of the 112-concept diagnostics.
- `outputs/active_concept_mask.npy`: 112-d boolean numpy mask indicating active concepts (classes > 0).
- `src/models/cbm.py`: Added `task_input` parameter ("probabilities" or "logits") to `ConceptBottleneckModel` forward flow.
- `src/models/cbm_factory.py`: Exposed `task_input` parameter in `build_cbm()` factory.
- `configs/cbm.yaml`: Added `task_input: "probabilities"` and `loss.concept_pos_weight: null`.
- `tests/test_cbm.py`: Added Test 10 (`task_input="logits"`) and Test 11 (`task_input` gradient and validation checks).
- `scripts/train_cbm.py`: CLI multi-scheme training engine supporting `end2end`, `independent`, `sequential`, `joint`, and `--smoke`.
- `scripts/export_predictions.py`: Exports inference arrays for `train`, `val`, `calib` and train percentiles, barring `test`.
- `tests/test_train_cbm.py`: 5 integration tests covering training flow, freezing, joint loss, export safety, and checkpoint resume.
- `reports/step_04_report.md`: Comprehensive Step 04 audit report with all required sections and data tables.

---

## 4. Concept diagnostics (the full 112-row table, group counts, index 65 statement)

### Complete 112-Row Table
The table below is generated directly from `data/selected_concepts_112.json`, `outputs/class_concept_table_train_vote.npy`, and the 4,794 training images:

| Index | CUB ID | Attribute Name | Majority Classes (Train) | Image Prevalence (Train) | Class Prevalence (Train) |
| :---: | :---: | :--- | :---: | :---: | :---: |
| 0 | 2 | `has_bill_shape::dagger` | 14 | 13.29% | 7.01% |
| 1 | 5 | `has_bill_shape::hooked_seabird` | 12 | 6.32% | 6.01% |
| 2 | 7 | `has_bill_shape::all-purpose` | 76 | 38.42% | 38.01% |
| 3 | 8 | `has_bill_shape::cone` | 43 | 26.49% | 21.51% |
| 4 | 11 | `has_wing_color::brown` | 39 | 26.78% | 19.48% |
| 5 | 15 | `has_wing_color::grey` | 30 | 29.75% | 15.02% |
| 6 | 16 | `has_wing_color::yellow` | 11 | 8.97% | 5.51% |
| 7 | 21 | `has_wing_color::black` | 62 | 43.45% | 31.00% |
| 8 | 22 | `has_wing_color::white` | 29 | 26.14% | 14.48% |
| 9 | 24 | `has_wing_color::buff` | 18 | 18.61% | 8.99% |
| 10 | 26 | `has_upperparts_color::brown` | 34 | 24.93% | 17.00% |
| 11 | 30 | `has_upperparts_color::grey` | 28 | 28.58% | 14.02% |
| 12 | 31 | `has_upperparts_color::yellow` | 12 | 9.57% | 6.01% |
| 13 | 36 | `has_upperparts_color::black` | 57 | 39.42% | 28.49% |
| 14 | 37 | `has_upperparts_color::white` | 25 | 23.49% | 12.47% |
| 15 | 39 | `has_upperparts_color::buff` | 17 | 17.08% | 8.49% |
| 16 | 41 | `has_underparts_color::brown` | 6 | 10.41% | 3.00% |
| 17 | 45 | `has_underparts_color::grey` | 13 | 18.86% | 6.51% |
| 18 | 46 | `has_underparts_color::yellow` | 28 | 15.00% | 14.02% |
| 19 | 51 | `has_underparts_color::black` | 22 | 17.73% | 10.99% |
| 20 | 52 | `has_underparts_color::white` | 74 | 38.74% | 36.98% |
| 21 | 54 | `has_underparts_color::buff` | 18 | 18.52% | 8.99% |
| 22 | 55 | `has_breast_pattern::solid` | 112 | 55.05% | 56.01% |
| 23 | 57 | `has_breast_pattern::striped` | 7 | 11.56% | 3.50% |
| 24 | 58 | `has_breast_pattern::multi-colored` | 9 | 18.09% | 4.51% |
| 25 | 60 | `has_back_color::brown` | 22 | 20.65% | 10.99% |
| 26 | 64 | `has_back_color::grey` | 16 | 24.11% | 8.01% |
| 27 | 65 | `has_back_color::yellow` | 7 | 7.07% | 3.50% |
| 28 | 70 | `has_back_color::black` | 35 | 28.72% | 17.48% |
| 29 | 71 | `has_back_color::white` | 14 | 15.58% | 6.97% |
| 30 | 73 | `has_back_color::buff` | 9 | 14.79% | 4.51% |
| 31 | 76 | `has_tail_shape::notched_tail` | 16 | 30.12% | 7.99% |
| 32 | 81 | `has_upper_tail_color::brown` | 12 | 14.96% | 5.99% |
| 33 | 85 | `has_upper_tail_color::grey` | 4 | 18.67% | 2.00% |
| 34 | 91 | `has_upper_tail_color::black` | 23 | 25.97% | 11.47% |
| 35 | 92 | `has_upper_tail_color::white` | 7 | 12.33% | 3.48% |
| 36 | 94 | `has_upper_tail_color::buff` | 1 | 10.60% | 0.50% |
| 37 | 100 | `has_head_pattern::eyebrow` | 7 | 11.70% | 3.50% |
| 38 | 102 | `has_head_pattern::plain` | 34 | 26.12% | 17.00% |
| 39 | 107 | `has_breast_color::brown` | 9 | 11.81% | 4.51% |
| 40 | 111 | `has_breast_color::grey` | 10 | 18.23% | 5.01% |
| 41 | 112 | `has_breast_color::yellow` | 27 | 13.64% | 13.52% |
| 42 | 117 | `has_breast_color::black` | 28 | 20.34% | 14.00% |
| 43 | 118 | `has_breast_color::white` | 63 | 35.92% | 31.50% |
| 44 | 120 | `has_breast_color::buff` | 15 | 17.65% | 7.47% |
| 45 | 126 | `has_throat_color::grey` | 7 | 15.69% | 3.50% |
| 46 | 127 | `has_throat_color::yellow` | 19 | 11.31% | 9.51% |
| 47 | 132 | `has_throat_color::black` | 35 | 22.61% | 17.50% |
| 48 | 133 | `has_throat_color::white` | 64 | 34.33% | 32.00% |
| 49 | 135 | `has_throat_color::buff` | 11 | 14.39% | 5.49% |
| 50 | 142 | `has_eye_color::olive` | 0 | 0.21% | 0.00% |
| 51 | 146 | `has_eye_color::black` | 190 | 83.38% | 94.99% |
| 52 | 150 | `has_bill_length::about_the_same_as_head` | 65 | 36.00% | 32.46% |
| 53 | 152 | `has_bill_length::shorter_than_head` | 122 | 55.99% | 61.03% |
| 54 | 153 | `has_forehead_color::blue` | 9 | 4.99% | 4.51% |
| 55 | 154 | `has_forehead_color::brown` | 17 | 17.98% | 8.49% |
| 56 | 155 | `has_forehead_color::iridescent` | 0 | 1.79% | 0.00% |
| 57 | 156 | `has_forehead_color::purple` | 0 | 0.69% | 0.00% |
| 58 | 158 | `has_forehead_color::grey` | 16 | 20.03% | 8.01% |
| 59 | 159 | `has_forehead_color::yellow` | 14 | 8.80% | 7.01% |
| 60 | 162 | `has_forehead_color::pink` | 0 | 0.40% | 0.00% |
| 61 | 165 | `has_forehead_color::white` | 15 | 13.73% | 7.51% |
| 62 | 168 | `has_under_tail_color::blue` | 3 | 3.30% | 1.50% |
| 63 | 169 | `has_under_tail_color::brown` | 7 | 15.85% | 3.48% |
| 64 | 173 | `has_under_tail_color::grey` | 1 | 19.94% | 0.50% |
| 65 | 179 | `has_under_tail_color::black` | 36 | 32.56% | 18.00% |
| 66 | 180 | `has_under_tail_color::white` | 18 | 18.23% | 8.99% |
| 67 | 181 | `has_under_tail_color::red` | 2 | 1.50% | 1.00% |
| 68 | 182 | `has_under_tail_color::buff` | 1 | 12.14% | 0.50% |
| 69 | 183 | `has_nape_color::blue` | 7 | 5.03% | 3.50% |
| 70 | 184 | `has_nape_color::brown` | 16 | 17.29% | 7.99% |
| 71 | 185 | `has_nape_color::iridescent` | 0 | 2.07% | 0.00% |
| 72 | 189 | `has_nape_color::yellow` | 12 | 7.97% | 6.01% |
| 73 | 194 | `has_nape_color::black` | 37 | 26.80% | 18.48% |
| 74 | 196 | `has_nape_color::red` | 5 | 3.50% | 2.50% |
| 75 | 197 | `has_nape_color::buff` | 11 | 16.00% | 5.49% |
| 76 | 199 | `has_belly_color::brown` | 5 | 8.95% | 2.50% |
| 77 | 200 | `has_belly_color::iridescent` | 0 | 1.38% | 0.00% |
| 78 | 202 | `has_belly_color::rufous` | 0 | 1.08% | 0.00% |
| 79 | 203 | `has_belly_color::grey` | 10 | 16.73% | 5.01% |
| 80 | 207 | `has_belly_color::pink` | 0 | 0.40% | 0.00% |
| 81 | 208 | `has_belly_color::orange` | 1 | 2.86% | 0.50% |
| 82 | 209 | `has_belly_color::black` | 20 | 14.37% | 9.99% |
| 83 | 212 | `has_belly_color::buff` | 16 | 17.21% | 7.99% |
| 84 | 213 | `has_wing_shape::rounded-wings` | 6 | 27.56% | 3.00% |
| 85 | 214 | `has_wing_shape::pointed-wings` | 0 | 19.44% | 0.00% |
| 86 | 221 | `has_size::medium_(9_-_16_in)` | 33 | 19.63% | 16.52% |
| 87 | 222 | `has_size::very_small_(3_-_5_in)` | 15 | 23.90% | 7.51% |
| 88 | 226 | `has_shape::duck-like` | 8 | 6.07% | 4.01% |
| 89 | 236 | `has_shape::perching-like` | 112 | 48.06% | 56.03% |
| 90 | 239 | `has_back_pattern::striped` | 8 | 16.56% | 4.01% |
| 91 | 243 | `has_tail_pattern::striped` | 3 | 13.58% | 1.50% |
| 92 | 254 | `has_primary_color::grey` | 33 | 29.24% | 16.50% |
| 93 | 255 | `has_primary_color::yellow` | 25 | 14.79% | 12.52% |
| 94 | 260 | `has_primary_color::black` | 49 | 35.44% | 24.47% |
| 95 | 275 | `has_leg_color::black` | 29 | 24.80% | 14.50% |
| 96 | 277 | `has_leg_color::red` | 0 | 2.98% | 0.00% |
| 97 | 278 | `has_leg_color::buff` | 9 | 15.33% | 4.48% |
| 98 | 284 | `has_bill_color::grey` | 21 | 27.51% | 10.51% |
| 99 | 290 | `has_bill_color::black` | 88 | 43.78% | 43.99% |
| 100 | 293 | `has_bill_color::buff` | 8 | 15.12% | 4.01% |
| 101 | 294 | `has_crown_color::blue` | 9 | 5.57% | 4.51% |
| 102 | 295 | `has_crown_color::brown` | 20 | 19.00% | 9.99% |
| 103 | 299 | `has_crown_color::grey` | 17 | 21.40% | 8.51% |
| 104 | 300 | `has_crown_color::yellow` | 11 | 7.43% | 5.51% |
| 105 | 303 | `has_crown_color::pink` | 0 | 0.42% | 0.00% |
| 106 | 305 | `has_crown_color::black` | 59 | 33.08% | 29.47% |
| 107 | 306 | `has_crown_color::white` | 14 | 12.20% | 7.01% |
| 108 | 309 | `has_wing_pattern::solid` | 41 | 28.56% | 20.48% |
| 109 | 310 | `has_wing_pattern::spotted` | 5 | 7.63% | 2.48% |
| 110 | 311 | `has_wing_pattern::striped` | 23 | 24.38% | 11.51% |
| 111 | 312 | `has_wing_pattern::multi-colored` | 27 | 28.62% | 13.52% |

### Concept Group Counts & Identifiers
- **Group A (0 classes): Exactly 11 concepts**
  - Index  50 (CUB 142): `has_eye_color::olive`
  - Index  56 (CUB 155): `has_forehead_color::iridescent`
  - Index  57 (CUB 156): `has_forehead_color::purple`
  - Index  60 (CUB 162): `has_forehead_color::pink`
  - Index  71 (CUB 185): `has_nape_color::iridescent`
  - Index  77 (CUB 200): `has_belly_color::iridescent`
  - Index  78 (CUB 202): `has_belly_color::rufous`
  - Index  80 (CUB 207): `has_belly_color::pink`
  - Index  85 (CUB 214): `has_wing_shape::pointed-wings`
  - Index  96 (CUB 277): `has_leg_color::red`
  - Index 105 (CUB 303): `has_crown_color::pink`

- **Group B (1–9 classes): Exactly 29 concepts**
  - Index  16 (CUB  41): `has_underparts_color::brown` (6 classes)
  - Index  23 (CUB  57): `has_breast_pattern::striped` (7 classes)
  - Index  24 (CUB  58): `has_breast_pattern::multi-colored` (9 classes)
  - Index  27 (CUB  65): `has_back_color::yellow` (7 classes)
  - Index  30 (CUB  73): `has_back_color::buff` (9 classes)
  - Index  33 (CUB  85): `has_upper_tail_color::grey` (4 classes)
  - Index  35 (CUB  92): `has_upper_tail_color::white` (7 classes)
  - Index  36 (CUB  94): `has_upper_tail_color::buff` (1 class)
  - Index  37 (CUB 100): `has_head_pattern::eyebrow` (7 classes)
  - Index  39 (CUB 107): `has_breast_color::brown` (9 classes)
  - Index  45 (CUB 126): `has_throat_color::grey` (7 classes)
  - Index  54 (CUB 153): `has_forehead_color::blue` (9 classes)
  - Index  62 (CUB 168): `has_under_tail_color::blue` (3 classes)
  - Index  63 (CUB 169): `has_under_tail_color::brown` (7 classes)
  - Index  64 (CUB 173): `has_under_tail_color::grey` (1 class)
  - Index  67 (CUB 181): `has_under_tail_color::red` (2 classes)
  - Index  68 (CUB 182): `has_under_tail_color::buff` (1 class)
  - Index  69 (CUB 183): `has_nape_color::blue` (7 classes)
  - Index  74 (CUB 196): `has_nape_color::red` (5 classes)
  - Index  76 (CUB 199): `has_belly_color::brown` (5 classes)
  - Index  81 (CUB 208): `has_belly_color::orange` (1 class)
  - Index  84 (CUB 213): `has_wing_shape::rounded-wings` (6 classes)
  - Index  88 (CUB 226): `has_shape::duck-like` (8 classes)
  - Index  90 (CUB 239): `has_back_pattern::striped` (8 classes)
  - Index  91 (CUB 243): `has_tail_pattern::striped` (3 classes)
  - Index  97 (CUB 278): `has_leg_color::buff` (9 classes)
  - Index 100 (CUB 293): `has_bill_color::buff` (8 classes)
  - Index 101 (CUB 294): `has_crown_color::blue` (9 classes)
  - Index 109 (CUB 310): `has_wing_pattern::spotted` (5 classes)

- **Group C (>= 10 classes): Exactly 72 concepts**

### Explicit Statement on Concept Index 65
In `data/selected_concepts_112.json`, **Concept Index 65 is `has_under_tail_color::black` (CUB attribute ID: 179)**. It has **36 majority-positive classes** under the training split vote, with an image-level prevalence of 32.56% and a class-level prevalence of 18.00%. It belongs unambiguously to Group C (>= 10 classes). (The Step 03 report table had a copy-paste index transposition from index 105 `has_crown_color::pink` [0 classes], which is now completely resolved).

---

## 5. Discrepancy analysis vs docs/concept_selection_decision.md (side-by-side counts, certainty column findings, explicit conclusion or "cause not determined")

### Side-by-Side Experimental Verification
We audited all 3,678,008 raw lines in `data/CUB_200_2011/attributes/image_attribute_labels.txt` across both splits and both voting rules:

| Condition / Rule | All 312 Attributes (>= 10 classes) | Selected 112 Concepts (>= 10 classes) |
| :--- | :---: | :---: |
| **Official Train (5,994 images) — Step 03 Rule (raw fraction > 0.5)** | 86 | 73 |
| **Official Train (5,994 images) — Koh et al. Rule (exclude cert==1; >= 0.5)** | **109** | **92** |
| **Official Train (5,994 images) — Koh et al. Rule (exclude cert==1; > 0.5)** | 103 | 87 |
| **Train-Only (4,794 images) — Step 03 Rule (raw fraction > 0.5)** | 85 | **72** |
| **Train-Only (4,794 images) — Koh et al. Rule (exclude cert==1; >= 0.5)** | 110 | 92 |
| **Train-Only (4,794 images) — Koh et al. Rule (exclude cert==1; > 0.5)** | 104 | 88 |

### Certainty Column Findings
1. The raw CUB attribute file has 4 columns: `image_id`, `attribute_id`, `is_present` (0/1), `certainty_id` (1, 2, 3, or 4).
2. According to CUB-200-2011 specifications:
   - `certainty_id == 1`: "not visible" (the bird's body part is occluded, out of frame, or obscured).
   - `certainty_id == 2`: "guessing"
   - `certainty_id == 3`: "probably"
   - `certainty_id == 4`: "definitely"
3. Empirical check: Across all 3,678,008 annotations, `certainty_id == 1` occurs **394,906 times**.
4. In **0 out of 394,906 cases** is `is_present == 1` paired with `certainty_id == 1`. When a feature is not visible, `is_present` is always set to 0.

### Cause of the Discrepancy
**Explicit Conclusion:**
The discrepancy is caused by **label handling / denominator definition** in the class-majority calculation:
- When Koh et al. (2020) compute class-level attributes, they **exclude not-visible images** (`certainty == 1`) from both the numerator and the denominator, calculating $\frac{\text{present count}}{\text{visible count}} \ge 0.5$. On the 5,994 official training images, this rule yields **exactly 109 attributes** with $\ge 10$ classes across all 312 attributes. This matches the count documented in `docs/concept_selection_decision.md` to the digit.
- In contrast, the Step 03 rule computes $\frac{\text{present count}}{\text{total images in class}} > 0.5$. Because occluded body parts are counted in the denominator as zeros, frequently occluded attributes (underparts, throat, eye colors, legs) fail to reach 50% of all images in that class.
- The difference in image subset (5,994 vs 4,794 images) only accounts for a difference of 1 concept (73 vs 72). Denominator exclusion of occluded images accounts for the entire remainder of the gap (109 vs 86 across all 312, and 92 vs 72 across the 112 concepts).

---

## 6. Concept-label ceiling (unique class vectors, shared-vector groups, ceiling accuracy)
Using the [200, 112] class-concept binary table computed from the training split vote:
- **Total Species:** 200
- **Unique Concept Signatures:** 198
- **Duplicate Species:** 4 species across 2 collision groups:
  1. **Group 1:** Species 29 (`029.American_Crow`) and Species 107 (`107.Common_Raven`) share identical 112-d concept vectors.
  2. **Group 2:** Species 67 (`067.Anna_Hummingbird`) and Species 70 (`070.Green_Violetear`) share identical 112-d concept vectors.
- **Largest Group Size:** 2 species.
- **Concept-Label Ceiling Accuracy:** **99.00%** (198 / 200). A perfect concept-to-species classifier mapping this 112-d bottleneck directly to species can achieve at most 99.00% accuracy on class-level representations.

---

## 7. Training script summary (paste the core training logic of each scheme, trimmed to the important parts)

The core training steps in `scripts/train_cbm.py` are implemented as follows:

```python
# 1. End-to-End Baseline (Standard ResNet-18)
images, targets, _ = batch
images, targets = images.to(device), targets.to(device)
optimizer.zero_grad()
logits = model(images)
loss = task_criterion(logits, targets)
loss.backward()
optimizer.step()

# 2. Joint CBM (Jointly updates backbone, concept head, and task head)
images, targets, concepts = batch
images, targets, concepts = images.to(device), targets.to(device), concepts.to(device)
optimizer.zero_grad()
out = model(images)  # DualHeadModelOutput(species_logits, concept_logits, concept_probs)
loss_task = task_criterion(out.species_logits, targets)
loss_concept = concept_criterion(out.concept_logits, concepts)
total_loss = loss_task + lambda_concept * loss_concept
total_loss.backward()
optimizer.step()

# 3. Independent CBM: Step 1 (Train Concept Predictor Only)
images, _, concepts = batch
images, concepts = images.to(device), concepts.to(device)
optimizer.zero_grad()
concept_logits = concept_model(images)
loss = concept_criterion(concept_logits, concepts)
loss.backward()
optimizer.step()

# 3. Independent CBM: Step 2 (Train Task Predictor on Ground-Truth Concepts)
_, targets, concepts = batch
targets, concepts = targets.to(device), concepts.to(device)
optimizer.zero_grad()
species_logits = task_model(concepts)  # Input is directly GT concepts
loss = task_criterion(species_logits, targets)
loss.backward()
optimizer.step()

# 4. Sequential CBM: Step 2 (Train Task Predictor on Concept Predictions from Frozen Backbone)
images, targets, _ = batch
images, targets = images.to(device), targets.to(device)
with torch.no_grad():
    c_logits = frozen_concept_model(images)
    task_in = torch.sigmoid(c_logits) if task_input == "probabilities" else c_logits
optimizer.zero_grad()
species_logits = task_model(task_in)
loss = task_criterion(species_logits, targets)
loss.backward()
optimizer.step()
```

---

## 8. Smoke run results (table: scheme, epochs, time, val task acc, val concept acc all/active, files created)

Executed on CPU with `--smoke` (64 train images, 32 validation images, 1 epoch, ResNet-18):

| Scheme | Epochs | Time | Val Task Acc | Val Concept Macro F1 (All 112) | Val Concept Macro F1 (101 Active) | Key Checkpoint & Export Files Created |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **end2end** | 1 | 11.0s | 6.25% | N/A | N/A | `outputs/smoke_cbm/end2end/end2end_best.pth`<br>`train_species_logits.npy`, `val_species_logits.npy`, `calib_species_logits.npy` |
| **joint** | 1 | 10.0s | 0.00% | 6.13% | 6.79% | `outputs/smoke_cbm/joint/joint_best.pth`<br>`{train,val,calib}_{species,concept}_logits.npy`, `train_concept_logit_percentiles.npy` |
| **independent** | 1 + 1 | 12.0s | 0.00% | 7.11% | 7.89% | `outputs/smoke_cbm/independent/independent_best.pth`<br>`{train,val,calib}_{species,concept}_logits.npy`, `train_concept_logit_percentiles.npy` |
| **sequential** | 1 + 1 | 13.5s | 0.00% | 7.11% | 7.89% | `outputs/smoke_cbm/sequential/sequential_best.pth`<br>`{train,val,calib}_{species,concept}_logits.npy`, `train_concept_logit_percentiles.npy` |

---

## 9. Commands I ran and their exact output (real output, trim only very long logs)

### Command 1: Concept Diagnostics
```powershell
.\venv\Scripts\python.exe scripts/diagnose_concepts.py
```
**Output:**
```
Diagnostics complete.
Total concepts: 112
0-class concepts: 11
1-9 class concepts: 29
>=10 class concepts: 72
Index 65 is: {'concept_index': 65, 'cub_attribute_id': 179, 'attribute_name': 'has_under_tail_color::black', 'majority_classes': 36, 'image_prevalence': 0.3256153464317322, 'class_prevalence': 0.1800166815519333}
Concept-label ceiling: 198/200 = 99.00%
```

### Command 2: End-to-End Smoke Training
```powershell
.\venv\Scripts\python.exe scripts/train_cbm.py --scheme end2end --smoke
```
**Output:**
```
Running smoke test with 64 train samples, 32 val samples, 1 epoch...
[EndToEnd] Epoch 1/1 - Train Loss: 5.3090, Val Loss: 5.3040, Val Task Acc: 6.25%
EndToEnd training complete in 11.0s. Checkpoint saved to outputs\smoke_cbm\end2end\end2end_best.pth
```

### Command 3: Joint CBM Smoke Training
```powershell
.\venv\Scripts\python.exe scripts/train_cbm.py --scheme joint --smoke
```
**Output:**
```
Running smoke test with 64 train samples, 32 val samples, 1 epoch...
[Joint] Epoch 1/1 - Loss: 6.0371 (Task: 5.3023, Concept: 0.7348), Val Loss: 6.0249, Val Task Acc: 0.00%, Val Concept F1 (All): 6.13%, Val Concept F1 (Active): 6.79%
Joint training complete in 10.0s. Checkpoint saved to outputs\smoke_cbm\joint\joint_best.pth
```

### Command 4: Independent CBM Smoke Training
```powershell
.\venv\Scripts\python.exe scripts/train_cbm.py --scheme independent --smoke
```
**Output:**
```
Running smoke test with 64 train samples, 32 val samples, 1 epoch...
--- Step 1: Training Concept Predictor ---
[Concept Predictor] Epoch 1/1 - Train Loss: 0.7259, Val Loss: 0.7230, Val F1 (All): 7.11%, Val F1 (Active): 7.89%
--- Step 2: Training Task Predictor on Ground-Truth Concepts ---
[Task Predictor (GT Concepts)] Epoch 1/1 - Train Loss: 5.3006, Val Loss: 5.2974, Val Task Acc: 0.00%
Independent training complete in 12.0s. Checkpoint saved to outputs\smoke_cbm\independent\independent_best.pth
```

### Command 5: Sequential CBM Smoke Training
```powershell
.\venv\Scripts\python.exe scripts/train_cbm.py --scheme sequential --smoke
```
**Output:**
```
Running smoke test with 64 train samples, 32 val samples, 1 epoch...
--- Step 1: Training Concept Predictor ---
[Concept Predictor] Epoch 1/1 - Train Loss: 0.7259, Val Loss: 0.7230, Val F1 (All): 7.11%, Val F1 (Active): 7.89%
--- Step 2: Training Task Predictor on Predicted Concepts (Frozen Backbone) ---
[Task Predictor (Sequential)] Epoch 1/1 - Train Loss: 5.3006, Val Loss: 5.2974, Val Task Acc: 0.00%
Sequential training complete in 13.5s. Checkpoint saved to outputs\smoke_cbm\sequential\sequential_best.pth
```

### Command 6: Export Predictions on Smoke Models
```powershell
.\venv\Scripts\python.exe scripts/export_predictions.py --checkpoint outputs/smoke_cbm/end2end/end2end_best.pth --scheme end2end --output_dir outputs/smoke_cbm/end2end --limit 64
.\venv\Scripts\python.exe scripts/export_predictions.py --checkpoint outputs/smoke_cbm/joint/joint_best.pth --scheme joint --output_dir outputs/smoke_cbm/joint --limit 64
.\venv\Scripts\python.exe scripts/export_predictions.py --checkpoint outputs/smoke_cbm/independent/independent_best.pth --scheme independent --output_dir outputs/smoke_cbm/independent --limit 64
.\venv\Scripts\python.exe scripts/export_predictions.py --checkpoint outputs/smoke_cbm/sequential/sequential_best.pth --scheme sequential --output_dir outputs/smoke_cbm/sequential --limit 64
```
**Output:**
```
[EndToEnd] Exporting train split (limit: 64)...
[EndToEnd] Exporting val split (limit: 64)...
[EndToEnd] Exporting calib split (limit: 64)...
Export complete to outputs\smoke_cbm\end2end

[Joint] Exporting train split (limit: 64)...
[Joint] Exporting val split (limit: 64)...
[Joint] Exporting calib split (limit: 64)...
Train concept percentiles shape: (2, 112)
Export complete to outputs\smoke_cbm\joint

[Independent] Exporting train split (limit: 64)...
[Independent] Exporting val split (limit: 64)...
[Independent] Exporting calib split (limit: 64)...
Train concept percentiles shape: (2, 112)
Export complete to outputs\smoke_cbm\independent

[Sequential] Exporting train split (limit: 64)...
[Sequential] Exporting val split (limit: 64)...
[Sequential] Exporting calib split (limit: 64)...
Train concept percentiles shape: (2, 112)
Export complete to outputs\smoke_cbm\sequential
```

---

## 10. Test results (counts, full text of any failure)
Executed full test suite via `pytest`:
```powershell
.\venv\Scripts\python.exe -m pytest
```
**Exact Output:**
```
============================= test session starts =============================
platform win32 -- Python 3.13.3, pytest-9.2.0, pluggy-1.7.0
rootdir: D:\Ai Claude
plugins: anyio-4.15.1
collected 80 items

tests\test_cbm.py ...........                                            [ 13%]
tests\test_cloud_and_checkpoint_recovery.py .....                        [ 20%]
tests\test_concept_analysis.py .....                                     [ 26%]
tests\test_concept_mapping.py .....                                      [ 32%]
tests\test_concept_model.py .......                                      [ 41%]
tests\test_config.py .....                                               [ 47%]
tests\test_dataset.py .......                                            [ 56%]
tests\test_dataset_pipeline.py ........                                  [ 66%]
tests\test_five_architectures.py ......                                  [ 73%]
tests\test_preprocessing_pipeline.py ...                                 [ 77%]
tests\test_recognition_model.py ..........                               [ 90%]
tests\test_train_cbm.py .....                                            [ 96%]
tests\test_training.py ...                                               [100%]

============================= 80 passed in 57.95s =============================
```
- **Passed:** 80 / 80 tests
- **Failed:** 0
- **Failures text:** None.

---

## 11. Problems, warnings, or assumptions I made (be honest and specific)
1. **CheckpointManager Call Signature:** In `src/training/checkpoint.py`, `CheckpointManager.save_checkpoint()` expects `(model, optimizer, epoch, val_metric, is_best, ...)`, while initially `train_cbm.py` attempted to pass a state dictionary directly. This was corrected during development to pass model and optimizer instances directly, matching the contract.
2. **Concept Metric Calculation with Zero-Division:** In smoke testing (and with inactive concepts), precision/recall/F1 for concepts with 0 positive predictions or 0 true positives can trigger zero-division warnings. We used `zero_division=0` in `f1_score` calculations to ensure clean metric logging.
3. **Smoke Run Data Slicing:** Smoke mode uses `Subset(dataset, indices[:limit])` where `limit=64` for training and `limit=32` for validation/calibration. Accuracy on 64 randomly chosen images over 200 species with 1 epoch of untrained ResNet-18 is expectedly near random chance (0.0% to 6.25%).
4. **Active Concept Mask Usage:** In both training validation and diagnostics, we report concept macro F1 across all 112 concepts as well as across the 101 active concepts (excluding the 11 concepts with 0 positive classes), since calculating F1 on concepts that are always 0 rewards trivial zero-predictors.

---

## 12. What is NOT done or NOT verified
1. **Full-scale Training:** No full training runs on GPU or CPU have been initiated. All runs in Step 04 were restricted to tiny CPU smoke runs (64 images, 1 epoch) in `outputs/smoke_cbm/`.
2. **Post-Hoc Temperature Scaling & Conformal Calibration:** Temperature fitting on `val` and conformal quantile calibration on `calib` will be executed once real checkpoints are trained and predictions are exported.
3. **Official Test Evaluation:** As required by protocol R2 and R3, the `test` partition remains locked (`allow_test_split=False`) and has not been accessed by any script or test.
4. **Intervention Policies:** Concept replacement policies (conformal, lowest confidence, random) and noise injection are designed for Step 05+ and remain unexecuted.

---

## 13. Questions for the user
1. For full-scale CBM training (e.g. in Colab or on a GPU workstation), would you prefer the primary concept-to-species task head to train on **concept probabilities** (`task_input: "probabilities"`, standard Koh et al.) or **concept logits** (`task_input: "logits"`, preserves unbounded margin information)?
2. In the `joint` scheme, what $\lambda_{\text{concept}}$ weighting would you prefer to start with (currently default is 1.0 or 0.2; Koh et al. commonly evaluate $\lambda \in [0.1, 1.0, 5.0]$)?
3. Are you ready for Step 05 (Colab full-training script preparation / packaging and execution plan)?
