"""
Interactive Demo: Calibrated Concept-Based Feedback Model (CUB-200-2011)

Features:
- Loads the ResNet-50 @448 dual-head checkpoint on CPU.
- Applies post-hoc temperature scaling (T) and split conformal prediction quantiles (Q)
  loaded from the saved calibration artifact (.pt).
- Allows uploading any bird image (or selecting a sample image from the local dataset).
- Displays top-5 species predictions, calibrated concept probabilities, and conformal flags.
- Lets the user toggle concept values (S1 binary replacement: 0.0 or 1.0) and immediately
  inspect the updated species prediction alongside the original prediction.
- Supports a headless CLI smoke test:
      python app/streamlit_app.py --smoke
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import get_cub_transforms
from src.models.factory import build_recognition_model


DEFAULT_CKPT_CANDIDATES = [
    PROJECT_ROOT / "checkpoints" / "v2_ft448_lam1.0_20261217_050549_best.pth",
    PROJECT_ROOT / "outputs" / "colab_checkpoints" / "v2_ft448_lam1.0_20261217_050549_best.pth",
]
DEFAULT_CAL_CANDIDATES = [
    PROJECT_ROOT / "results" / "v2_ft448_class_calibration.pt",
    PROJECT_ROOT / "outputs" / "colab_metrics" / "v2_ft448_class_calibration.pt",
]
DEFAULT_PRED_CANDIDATES = [
    PROJECT_ROOT / "results" / "v2_ft448_class_predictors.pt",
    PROJECT_ROOT / "outputs" / "colab_metrics" / "v2_ft448_class_predictors.pt",
]
CLASSES_PATH = PROJECT_ROOT / "data" / "CUB_200_2011" / "classes.txt"
CONCEPTS_PATH = PROJECT_ROOT / "data" / "selected_concepts_112.json"
IMAGE_SIZE = 448


class LinearTaskPredictor(nn.Module):
    """Matches the saved linear concept-to-species head (net.weight [200,112], net.bias [200])."""

    def __init__(self, hidden: int = 0):
        super().__init__()
        if hidden == 0:
            self.net = nn.Linear(112, 200)
        else:
            self.net = nn.Sequential(
                nn.Linear(112, hidden),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden, 200),
            )

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        return self.net(probs)


def resolve_first_existing(candidates: List[Path], label: str) -> Optional[Path]:
    """Returns the first existing path from candidates, or None if none exist."""
    for p in candidates:
        if p.exists():
            return p
    return None


def load_species_names(classes_file: Path = CLASSES_PATH) -> List[str]:
    """Loads the 200 bird species names in 0-indexed order."""
    if not classes_file.exists():
        return [f"Species {i}" for i in range(200)]
    names: Dict[int, str] = {}
    with open(classes_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                idx = int(parts[0]) - 1
                raw = parts[1]
                # Strip numeric prefix like "001." and replace underscores
                if "." in raw:
                    raw = raw.split(".", 1)[1]
                names[idx] = raw.replace("_", " ")
    return [names.get(i, f"Species {i}") for i in range(200)]


def load_concept_names(concepts_file: Path = CONCEPTS_PATH) -> List[str]:
    """Loads the canonical 112 visual concept names in strict index order (0..111)."""
    if not concepts_file.exists():
        return [f"concept_{i}" for i in range(112)]
    with open(concepts_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    concepts = sorted(data.get("concepts", []), key=lambda c: c["concept_index"])
    return [c["attribute_name"] for c in concepts]


def load_artifacts(
    ckpt_path: Optional[Path] = None,
    cal_path: Optional[Path] = None,
    pred_path: Optional[Path] = None,
) -> Tuple[nn.Module, float, Dict[float, torch.Tensor], nn.Module]:
    """Loads backbone checkpoint, temperature T, conformal quantiles Q, and task predictor on CPU."""
    resolved_ckpt = ckpt_path or resolve_first_existing(DEFAULT_CKPT_CANDIDATES, "backbone checkpoint")
    resolved_cal = cal_path or resolve_first_existing(DEFAULT_CAL_CANDIDATES, "calibration artifact")
    resolved_pred = pred_path or resolve_first_existing(DEFAULT_PRED_CANDIDATES, "task predictor artifact")

    missing = []
    if resolved_ckpt is None:
        missing.append(f"backbone checkpoint (expected at {DEFAULT_CKPT_CANDIDATES[0]})")
    if resolved_cal is None:
        missing.append(f"calibration artifact (expected at {DEFAULT_CAL_CANDIDATES[0]})")
    if resolved_pred is None:
        missing.append(f"predictor artifact (expected at {DEFAULT_PRED_CANDIDATES[0]})")
    if missing:
        raise FileNotFoundError("Missing required artifact(s): " + "; ".join(missing))

    # Load calibration parameters: keys {"T", "Q", "TAG", "LABEL_MODE"}
    cal = torch.load(resolved_cal, map_location="cpu", weights_only=False)
    temperature = float(cal["T"])
    quantiles: Dict[float, torch.Tensor] = {
        float(a): q.detach().cpu().float() for a, q in cal["Q"].items()
    }

    # Load concept-to-species task predictor: keys {"aware", "plain", "hidden", "TAG"}
    pred_ck = torch.load(resolved_pred, map_location="cpu", weights_only=False)
    hidden = int(pred_ck.get("hidden", 0))
    predictor = LinearTaskPredictor(hidden=hidden)
    predictor.load_state_dict(pred_ck["aware"])
    predictor.eval()

    # Load ResNet-50 dual-head backbone on CPU
    model = build_recognition_model(
        model_name="resnet50",
        num_classes=200,
        num_concepts=112,
        pretrained=False,
    )
    raw_ck = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
    state_dict = raw_ck["model_state_dict"] if isinstance(raw_ck, dict) and "model_state_dict" in raw_ck else raw_ck
    model.load_state_dict(state_dict)
    model.eval()

    return model, temperature, quantiles, predictor


def compute_conformal_flags(
    probs: torch.Tensor,
    q: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes split conformal prediction sets and non-singleton review flags."""
    in0 = probs <= q
    in1 = (1.0 - probs) <= q
    set_size = in0.int() + in1.int()
    flagged = set_size != 1
    return flagged, set_size, in0, in1


@torch.no_grad()
def run_inference(
    image: Image.Image,
    model: nn.Module,
    temperature: float,
    predictor: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs CPU forward pass returning calibrated concept probs, CBM species probs, and black-box probs."""
    tf = get_cub_transforms("val", image_size=IMAGE_SIZE)
    x = tf(image.convert("RGB")).unsqueeze(0)
    out = model(x)
    concept_logits = out.concept_logits.squeeze(0).double()
    calibrated_probs = torch.sigmoid(concept_logits / float(temperature)).float()
    cbm_species_probs = F.softmax(predictor(calibrated_probs.unsqueeze(0)), dim=-1).squeeze(0)
    bb_species_probs = F.softmax(out.species_logits, dim=-1).squeeze(0)
    return calibrated_probs, cbm_species_probs, bb_species_probs


@torch.no_grad()
def predict_from_concepts(probs: torch.Tensor, predictor: nn.Module) -> torch.Tensor:
    """Runs the concept-to-species head on an edited concept probability vector."""
    return F.softmax(predictor(probs.unsqueeze(0)), dim=-1).squeeze(0)


def find_sample_image() -> Optional[Path]:
    """Finds one sample image inside the local CUB-200-2011 dataset for smoke testing."""
    images_dir = PROJECT_ROOT / "data" / "CUB_200_2011" / "images"
    if not images_dir.exists():
        return None
    for p in sorted(images_dir.rglob("*.jpg")):
        return p
    return None


def run_smoke_test(
    ckpt_path: Optional[Path] = None,
    cal_path: Optional[Path] = None,
    pred_path: Optional[Path] = None,
) -> int:
    """Headless CPU smoke test validating artifact loading, inference, conformal flags, and S1 edits."""
    sample_img = find_sample_image()
    if sample_img is None:
        print("SMOKE TEST FAILED: No sample .jpg image found under data/CUB_200_2011/images/")
        return 1

    print(f"Sample image: {sample_img}")
    try:
        model, temperature, quantiles, predictor = load_artifacts(ckpt_path, cal_path, pred_path)
    except FileNotFoundError as exc:
        print(f"SMOKE TEST BLOCKED: {exc}")
        print(
            "Download v2_ft448_lam1.0_20261217_050549_best.pth into ./checkpoints/ "
            "(or pass --checkpoint PATH) and retry."
        )
        return 2

    species_names = load_species_names()
    concept_names = load_concept_names()

    with Image.open(sample_img) as img:
        cal_probs, cbm_probs, bb_probs = run_inference(img, model, temperature, predictor)

    alpha = 0.1 if 0.1 in quantiles else sorted(quantiles.keys())[0]
    flagged, set_size, _, _ = compute_conformal_flags(cal_probs, quantiles[alpha])

    top5_vals, top5_idx = torch.topk(cbm_probs, k=5)
    print(f"Temperature T: {temperature:.4f}")
    print(f"Conformal alpha={alpha}: {int(flagged.sum().item())} / 112 concepts flagged")
    print("Top-5 CBM species (before feedback):")
    for score, idx in zip(top5_vals.tolist(), top5_idx.tolist()):
        print(f"  - {species_names[idx]}: {score * 100:.2f}%")

    # Verify S1 replacement on the single lowest-confidence concept
    conf = torch.maximum(cal_probs, 1.0 - cal_probs)
    edit_idx = int(torch.argmin(conf).item())
    edited = cal_probs.clone()
    new_val = 0.0 if cal_probs[edit_idx].item() >= 0.5 else 1.0
    edited[edit_idx] = new_val
    updated_probs = predict_from_concepts(edited, predictor)
    delta = (updated_probs - cbm_probs).abs().max().item()
    print(
        f"S1 edit test on '{concept_names[edit_idx]}' "
        f"({cal_probs[edit_idx].item():.3f} -> {new_val:.1f}): max prob delta = {delta:.6f}"
    )
    print("SMOKE TEST PASSED")
    return 0


def run_streamlit_app() -> None:
    """Renders the interactive Streamlit web application."""
    import streamlit as st

    st.set_page_config(
        page_title="Calibrated Concept-Based Feedback Model",
        layout="wide",
    )
    st.title("Calibrated Concept-Based Feedback Model")
    st.caption(
        "Research prototype on CUB-200-2011 (ResNet-50 @448, 112 canonical visual concepts, "
        "temperature scaling, split conformal flagging, S1 binary concept editing). Running on CPU."
    )

    @st.cache_resource
    def _cached_load():
        return load_artifacts()

    try:
        model, temperature, quantiles, predictor = _cached_load()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            "Place `v2_ft448_lam1.0_20261217_050549_best.pth` in `./checkpoints/` and "
            "`v2_ft448_class_calibration.pt` + `v2_ft448_class_predictors.pt` in `./results/` "
            "(or `./outputs/colab_metrics/`), then refresh."
        )
        st.stop()

    species_names = load_species_names()
    concept_names = load_concept_names()

    with st.sidebar:
        st.header("Settings")
        alpha_options = sorted(quantiles.keys())
        alpha = st.selectbox("Conformal miscoverage (alpha)", alpha_options, index=min(1, len(alpha_options) - 1))
        show_only_flagged = st.checkbox("Show only conformal-flagged concepts", value=False)
        st.markdown(f"**Temperature T:** `{temperature:.4f}`")
        st.markdown(f"**Target coverage:** `{(1.0 - alpha) * 100:.0f}%`")

    uploaded = st.file_uploader("Upload a bird image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    sample_path = find_sample_image()
    use_sample = st.checkbox("Use a sample image from local CUB-200-2011", value=(uploaded is None and sample_path is not None))

    image: Optional[Image.Image] = None
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
    elif use_sample and sample_path is not None:
        image = Image.open(sample_path).convert("RGB")

    if image is None:
        st.info("Upload a bird image to start inspection and concept intervention.")
        return

    cal_probs, cbm_probs, bb_probs = run_inference(image, model, temperature, predictor)
    flagged, set_size, in0, in1 = compute_conformal_flags(cal_probs, quantiles[alpha])

    col_img, col_pred = st.columns([1, 2])
    with col_img:
        st.image(image, caption="Input image (evaluated at 448x448)", use_container_width=True)
        st.metric("Conformal-flagged concepts", f"{int(flagged.sum().item())} / 112")

    st.subheader("Interactive Concept Inspection & S1 Feedback")
    conf = torch.maximum(cal_probs, 1.0 - cal_probs)
    order = torch.argsort(conf)  # Lowest calibrated confidence first

    edited_probs = cal_probs.clone()
    edited_count = 0
    for idx_t in order:
        idx = int(idx_t.item())
        is_flagged = bool(flagged[idx].item())
        if show_only_flagged and not is_flagged:
            continue
        p_val = float(cal_probs[idx].item())
        pred_bin = 1 if p_val >= 0.5 else 0
        flag_tag = " [FLAGGED]" if is_flagged else ""
        set_members = []
        if bool(in0[idx].item()):
            set_members.append("0")
        if bool(in1[idx].item()):
            set_members.append("1")
        set_str = "{" + ", ".join(set_members) + "}"
        choice = st.radio(
            f"{concept_names[idx]}{flag_tag} — calibrated p={p_val:.3f}, set={set_str}",
            options=["Keep predicted", "Set 0 (Absent)", "Set 1 (Present)"],
            index=0,
            horizontal=True,
            key=f"concept_{idx}",
        )
        if choice == "Set 0 (Absent)":
            edited_probs[idx] = 0.0
            edited_count += 1
        elif choice == "Set 1 (Present)":
            edited_probs[idx] = 1.0
            edited_count += 1

    updated_probs = predict_from_concepts(edited_probs, predictor)

    with col_pred:
        st.subheader("Top-5 Species Predictions")
        top_before_v, top_before_i = torch.topk(cbm_probs, k=5)
        top_after_v, top_after_i = torch.topk(updated_probs, k=5)

        c_b, c_a = st.columns(2)
        with c_b:
            st.markdown("**CBM Before Feedback**")
            for score, idx in zip(top_before_v.tolist(), top_before_i.tolist()):
                st.write(f"- {species_names[idx]}: **{score * 100:.2f}%**")
        with c_a:
            st.markdown(f"**CBM After Feedback ({edited_count} S1 edit(s))**")
            for score, idx in zip(top_after_v.tolist(), top_after_i.tolist()):
                st.write(f"- {species_names[idx]}: **{score * 100:.2f}%**")

        bb_top_v, bb_top_i = torch.topk(bb_probs, k=1)
        st.caption(
            f"Reference black-box head top-1: {species_names[int(bb_top_i[0].item())]} "
            f"({float(bb_top_v[0].item()) * 100:.2f}%) — not modified by concept edits."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrated CBM Streamlit Demo")
    parser.add_argument("--smoke", action="store_true", help="Run a one-image CPU smoke test and exit.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional path to ResNet-50 @448 checkpoint.")
    parser.add_argument("--calibration", type=Path, default=None, help="Optional path to calibration .pt file.")
    parser.add_argument("--predictor", type=Path, default=None, help="Optional path to task predictor .pt file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke:
        sys.exit(run_smoke_test(args.checkpoint, args.calibration, args.predictor))
    run_streamlit_app()
