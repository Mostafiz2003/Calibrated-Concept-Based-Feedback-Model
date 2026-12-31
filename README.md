# Calibrated Concept-Based Feedback Model (CUB-200-2011)

**Course:** CSE 4385 — Artificial Intelligence and Expert System Lab  
**Institution:** Northern University Bangladesh  
**Dataset:** CUB-200-2011 (11,788 images, 200 bird species, 112 canonical visual concepts)  
**Primary Backbone:** ImageNet-pretrained ResNet-50 @448×448 with dual species/concept heads and post-hoc concept calibration.

---

## Project Summary

This project evaluates whether **temperature-scaled concept probabilities** and **split conformal prediction** allow a limited human-correction budget to improve fine-grained bird recognition more efficiently than random or fixed-budget review.

All development uses a strictly isolated four-way partition (`outputs/dataset_manifest.json`, seed `42`, 0% pairwise overlap):
- **Train:** `4,794` images
- **Validation:** `600` images (3/species — model selection & temperature scaling)
- **Calibration:** `600` images (3/species — split conformal quantiles)
- **Official Test:** `5,794` images (final unbiased evaluation only)

---

## Verified Official Test Results (5,794 Images)

All values below are read directly from `./outputs/colab_metrics/*.csv` (no estimated numbers).

### Primary Three-Seed Results (Seeds 42, 1, 2; `v2_ft448_multiseed_TEST_mean_sd.csv`)

| Metric | Mean (%) | SD (%) | Ensemble (%) |
| :--- | :---: | :---: | :---: |
| Black-box ResNet-50 (@448) | **83.14** | 0.23 | 83.97 |
| CBM baseline (no feedback) | **80.94** | 0.19 | 81.98 |
| CBM concept macro-F1 | **81.16** | 0.21 | 82.17 |
| Oracle feedback P1 (`k=5`) | **88.58** | 0.23 | 89.56 |
| Oracle feedback P1 (`k=10`) | **92.65** | 0.17 | 93.37 |
| Oracle feedback P1 (`k=20`) | **97.13** | 0.22 | 97.55 |

### Single-Run Seed-42 Results (`v2_ft448_class_TEST_summary.csv`, `v2_ft448_class_TEST_bootstrap_ci.csv`)

- **Black-box accuracy:** `82.90%`
- **CBM baseline:** `81.24%` (macro-F1 `81.41%`)
- **Concept ECE (test):** `0.0022`
- **Fixed-budget `k` accuracy (S1 = S2):**
  - `k=5`: P1 `88.97%` [88.16, 89.77] | P2 `88.78%` [87.97, 89.59] | P3 random `82.26%` [81.29, 83.19]
  - `k=10`: P1 `93.22%` [92.56, 93.89] | P2 `93.06%` [92.42, 93.72] | P3 random `83.36%` [82.45, 84.25]
  - `k=20`: P1 `97.29%` [96.88, 97.67] | P2 `96.91%` [96.48, 97.34] | P3 random `85.99%` [85.21, 86.77]

### Hybrid Adaptive-Budget Policy (Seed 42; `v2_ft448_class_TEST_adaptive_budget.csv`)

| $\alpha$ | Avg. Queries/Image | Hybrid (`k_i` + P1) | P2 Flagged-Only | P1 Fixed-`k` | Random (same `k_i`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.05 | 3.94 | **90.37%** | 89.21% | 87.95% | 83.74% |
| 0.10 | 9.63 | **95.31%** | 94.34% | 93.22% | 86.39% |
| 0.20 | 20.99 | **98.29%** | 97.51% | 97.46% | 90.00% |

### Task-Head Training Scheme Comparison (3 Seeds; `v2_ft448_baseline_comparison_TEST.csv`)

| Scheme | No-Feedback Acc | Macro-F1 | P1 `k=5` | P1 `k=10` | P1 `k=20` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Independent (linear) | 80.92 ± 0.17 | 81.16 ± 0.19 | 88.57 ± 0.23 | 92.64 ± 0.15 | 97.14 ± 0.19 |
| Sequential (linear) | 80.92 ± 0.22 | 81.16 ± 0.23 | 88.55 ± 0.24 | 92.65 ± 0.12 | 97.12 ± 0.18 |
| Joint + intervention (linear) | 80.91 ± 0.20 | 81.14 ± 0.21 | 88.55 ± 0.24 | 92.63 ± 0.12 | 97.13 ± 0.19 |
| Joint + intervention (MLP-256) | 80.57 ± 0.16 | 80.75 ± 0.16 | 88.22 ± 0.19 | 92.38 ± 0.18 | 96.92 ± 0.21 |

### Noisy Feedback Robustness (3 Seeds; `v2_ft448_TEST_noise_summary.csv`)

| Policy | `k` | 0% Noise | 5% Noise | 10% Noise | 20% Noise |
| :--- | :---: | :---: | :---: | :---: | :---: |
| P1 Low-conf | 5 | 88.55 ± 0.24 | 87.49 ± 0.34 | 86.51 ± 0.30 | 84.17 ± 0.28 |
| P1 Low-conf | 10 | 92.63 ± 0.12 | 91.46 ± 0.12 | 89.91 ± 0.26 | 86.03 ± 0.27 |
| P1 Low-conf | 20 | 97.13 ± 0.19 | 95.77 ± 0.27 | 93.72 ± 0.21 | 87.08 ± 0.37 |
| P3 Random | 5 | 81.81 ± 0.12 | 81.60 ± 0.11 | 81.43 ± 0.12 | 81.11 ± 0.14 |
| P3 Random | 10 | 82.81 ± 0.19 | 82.45 ± 0.18 | 82.10 ± 0.18 | 81.37 ± 0.26 |
| P3 Random | 20 | 85.11 ± 0.16 | 84.29 ± 0.22 | 83.43 ± 0.29 | 81.71 ± 0.34 |

---

## How to Run the Interactive Streamlit Demo (CPU)

1. Place the trained backbone checkpoint `v2_ft448_lam1.0_20261217_050549_best.pth` in `./checkpoints/` (or `./outputs/colab_checkpoints/`).
   - Calibration and predictor files (`v2_ft448_class_calibration.pt`, `v2_ft448_class_predictors.pt`) are already saved in `./outputs/colab_metrics/`.
2. Run the headless one-image smoke test:
   ```powershell
   .\venv\Scripts\python.exe app/streamlit_app.py --smoke
   ```
3. Launch the interactive web app:
   ```powershell
   .\venv\Scripts\streamlit.exe run app/streamlit_app.py
   ```

---

## Repository File Map

- `app/streamlit_app.py` — CPU interactive demo (top-5 species, calibrated concepts, conformal flags, live S1 editing, `--smoke` test).
- `paper/calibrated_cbm_ieee.tex` — IEEE conference camera-ready LaTeX manuscript.
- `paper/references.bib` — BibTeX bibliography (unverified metadata marked `% UNVERIFIED`).
- `paper/figures/` — Extracted publication figures (`fig_intervention_curves.png`, `fig_baseline_comparison.png`, `fig_noisy_feedback.png`, qualitative examples).
- `outputs/colab_metrics/` — Downloaded official test CSVs, `v2_ft448_class_calibration.pt`, and `v2_ft448_class_predictors.pt`.
- `outputs/dataset_manifest.json` — Frozen 4-way stratified split manifest (4,794 / 600 / 600 / 5,794).
- `data/selected_concepts_112.json` — Canonical frozen 112-concept mapping.
- `notebooks/` — Archived Colab experiment notebooks (`calibrated_cbm_clean_v2_colab.ipynb`, `resnet50_e2_academic_colab.ipynb`, `vit_e7_e8a_colab.ipynb`).
- `src/`, `configs/`, `scripts/`, `tests/` — Modular PyTorch pipeline, model factory (E1–E7), and automated unit tests.

---

## Honest Limitations

1. **Simulated (oracle) feedback only:** Corrections come from ground-truth labels (with optional uniform random flipping). No real human-subject study was conducted.
2. **Single dataset:** Evaluated solely on CUB-200-2011; cross-domain generalization is untested.
3. **No measurable gain from intervention-aware training:** Joint + intervention linear heads match Independent and Sequential linear heads within `≤ 0.02` percentage points (negative result).
4. **Accuracy below published SOTA:** ResNet-50 @448 black-box (`83.14%`) and CBM (`80.94%`) accuracies are below published Vision Transformer and part-based CUB-200-2011 methods.
5. **No explicit dependency propagation:** Editing one concept does not automatically update correlated concepts (left for future SCBM/CREAM work).
