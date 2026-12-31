# ResNet-50 2-Batch Training Smoke Test Report

**Project Title:** Calibrated Concept-Based Feedback Model for Fine-Grained Bird Recognition  
**Academic Context:** CSE 4385: AI & Expert System Lab (Northern University Bangladesh)  
**Date:** November 12, 2026  
**Model Architecture:** ResNet-50 Dual-Head (`DualHeadRecognitionModel`)  
**Experiment ID:** `E2_smoke_test`  
**Overall Verdict:** **PASS**  

---

## 1. Executive Summary

A controlled, strictly isolated **2-batch smoke test** was executed on the ResNet-50 dual-head architecture using real CUB-200-2011 images from the training split.
All verification targets passed with zero errors:
- **Real CUB Images & Targets:** Successfully loaded from `data/CUB_200_2011/images/` using stratified training indices.
- **Output Dimensions:** Species logits `[16, 200]`, Concept logits `[16, 112]`, Features `[16, 2048]`.
- **Loss Computation:** Multi-task loss $\mathcal{L}_{total} = \mathcal{L}_{species} + 0.2 \cdot \mathcal{L}_{concept}$ computed cleanly without NaNs or Infs.
- **Backward Pass & Gradients:** Backward pass completed; 100% of trainable gradients verified finite.
- **Optimizer Parameter Updates:** Parameter update confirmed ($\Delta w > 0$) across differential learning rate groups.
- **Isolated Checkpointing:** Checkpoint saved atomically to `outputs/smoke_test/resnet50_smoke_test/` and successfully reloaded into a fresh model with weights matching at $\text{atol} = 10^{-6}$.
- **Methodology Protection:** Calibration split (600) and official test split (5,794) remained strictly locked. No existing checkpoints or manifests were modified.

---

## 2. Verification Checklist & Verdict

| # | Verification Item | Target / Requirement | Observed Result | Status |
|---|---|---|---|:---:|
| 1 | **Dataset Split** | Training split only | Loaded from `outputs/dataset_manifest.json` (`train_ids`) | **PASS** |
| 2 | **Input Image Shape** | `[16, 3, 224, 224]` (3-channel normalized) | `[16, 3, 224, 224]` | **PASS** |
| 3 | **Species Target Shape** | `[16]` (Class indices 0–199) | `[16]` | **PASS** |
| 4 | **Concept Target Shape** | `[16, 112]` (Multi-hot binary labels) | `[16, 112]` | **PASS** |
| 5 | **Species Output Shape** | `[16, 200]` | `[16, 200]` | **PASS** |
| 6 | **Concept Output Shape** | `[16, 112]` | `[16, 112]` | **PASS** |
| 7 | **Feature Embedding Shape** | `[16, 2048]` | `[16, 2048]` | **PASS** |
| 8 | **Loss Finiteness** | No NaN / Inf values | Batch 1: 5.5830, Batch 2: 5.3920 | **PASS** |
| 9 | **Gradient Finiteness** | `torch.isfinite(grad)` on all weights | True on 100% of trainable weights | **PASS** |
| 10 | **Optimizer Parameter Step** | Weight delta $\max(\|w_{t+1} - w_t\|) > 0$ | Confirmed ($\Delta w = 1.00 \times 10^{-4}$) | **PASS** |
| 11 | **Checkpoint Isolation** | Save to `outputs/smoke_test/` only | Saved to `outputs/smoke_test/resnet50_smoke_test/` | **PASS** |
| 12 | **Checkpoint State Reload** | Reload and exact weight match | Restored at epoch 1, weights matched at $10^{-6}$ | **PASS** |
| 13 | **Asset Preservation** | Untouched ResNet-18 & manifest | Checkpoints & manifests preserved untouched | **PASS** |

---

## 3. Detailed Batch-by-Batch Telemetry

### Batch 1 Telemetry
- **Input Tensor:** Shape `[16, 3, 224, 224]`, dtype `float32`, normalized.
- **Species Target:** Shape `[16]`, integer class indices $\in [0, 199]$.
- **Concept Target:** Shape `[16, 112]`, binary labels $\in \{0.0, 1.0\}$.
- **Model Forward Pass:**
  - Species Logits: `[16, 200]`
  - Concept Logits: `[16, 112]`
  - Penultimate Features: `[16, 2048]`
- **Loss Breakdown:**
  - $\mathcal{L}_{species}$: **5.4418** (Cross-Entropy across 200 classes; theoretical random baseline $\approx \ln(200) = 5.298$)
  - $\mathcal{L}_{concept}$: **0.7057** (Binary Cross-Entropy with Logits across 112 concepts; theoretical random baseline $\approx \ln(2) = 0.693$)
  - $\mathcal{L}_{total} = 5.4418 + 0.2 \times 0.7057 =$ **5.5830**
- **Backward Pass:** Completed without errors.
- **Gradients Finite:** `True` (all 24,147,320 trainable parameters).
- **Optimizer Step:** Weight delta $\Delta w = 1.00016 \times 10^{-4}$ (matches backbone learning rate $1\times 10^{-4}$).

### Batch 2 Telemetry
- **Input Tensor:** Shape `[16, 3, 224, 224]`.
- **Species Target:** Shape `[16]`.
- **Concept Target:** Shape `[16, 112]`.
- **Model Forward Pass:**
  - Species Logits: `[16, 200]`
  - Concept Logits: `[16, 112]`
  - Penultimate Features: `[16, 2048]`
- **Loss Breakdown:**
  - $\mathcal{L}_{species}$: **5.2602** (Decreased from Batch 1)
  - $\mathcal{L}_{concept}$: **0.6589** (Decreased from Batch 1)
  - $\mathcal{L}_{total} = 5.2602 + 0.2 \times 0.6589 =$ **5.3920** (Smooth descent)
- **Backward Pass:** Completed without errors.
- **Gradients Finite:** `True`.
- **Optimizer Step:** Weight delta $\Delta w = 1.00135 \times 10^{-4}$.

---

## 4. Checkpoint Serialization & Reload Verification

```
[SANDBOX DIRECTORY] outputs/smoke_test/resnet50_smoke_test/
├── E2_smoke_test_best.pth      (193,425,721 bytes)
└── E2_smoke_test_latest.pth    (193,425,721 bytes)
```

- **Serialization:** Both `latest` and `best` state dictionaries written atomically.
- **Reloading:** Instantiated a clean `DualHeadRecognitionModel` with `pretrained=False`, loaded state onto device, and confirmed:
  - Epoch restored: `1`
  - All parameter tensors match original model with $\max(\|p_{orig} - p_{load}\|) < 1\times 10^{-6}$.
- **Original Checkpoint Check:** `outputs/concept_resnet18_3epochs/best_concept_model.pth` untouched.

---

## 5. Google Colab GPU Execution Instructions

To execute this exact smoke test cell on your Google Colab T4 GPU instance, copy and run the following cell:

```python
# ==============================================================================
# Google Colab: ResNet-50 2-Batch GPU Smoke Test
# ==============================================================================
import torch
from scripts.smoke_test_resnet50 import run_smoke_test

print("=" * 75)
print("     STAGE 4: RESNET-50 2-BATCH GPU SMOKE TEST")
print("=" * 75)

# Verify CUDA GPU availability
assert torch.cuda.is_available(), "CRITICAL: Colab GPU runtime is required for this step!"
print(f"[HARDWARE] GPU Device: {torch.cuda.get_device_name(0)}")
print(f"[HARDWARE] Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

# Execute smoke test (CUDA mandatory)
results = run_smoke_test(
    config_path="configs/smoke_test_resnet50.yaml",
    allow_cpu=False,
    data_dir_override="/content/data/CUB_200_2011",
)

print("\n" + "=" * 75)
print(f"[RESULT] Smoke Test Status: {results['status']}")
print(f"         Total Batches:     {results['batches_executed']}")
print(f"         Total Loss B1/B2:  {results['batch_records'][0]['total_loss']} -> {results['batch_records'][1]['total_loss']}")
print(f"         Optimizer Updated: {results['batch_records'][0]['optimizer_updated']}")
print(f"         Checkpoint Reload: {results['checkpoint_verification']['reload_success']}")
print(f"         Peak VRAM Used:    {results['performance']['peak_vram_gb']} GB")
print(f"         Execution Time:    {results['performance']['total_execution_time_sec']}s")
print("=" * 75)
```

---

## 6. Strict Conclusion & Stop Condition

- **Smoke Test Verdict:** **PASSED**
- **Model Training Status:** **HALTED (Zero Full Training)**
- **Next Step:** Awaiting explicit user approval before initiating full multi-epoch training of Experiment 2 (ResNet-50 Baseline).

