"""Local research interface for inspecting and verifying pre-aligned palm ROIs."""

import json
import sqlite3
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

from src.config import select_device
from src.database import delete_all, delete_enrollment, enroll, retrieve
from src.embeddings import embed_image
from src.evaluate import file_hash
from src.logger import get_logger
from src.matching import METRICS, accepts, compare
from src.models import MODEL_NAMES, checkpoint_path, load_checkpoint
from src.preprocessing import load_image, quality, quality_warnings
from src.roi_extraction import (CAPTURE_PROFILE, HAND_MODEL_SHA256, capture_palm, center_preview,
                                checked_roi, create_landmarker)

METRICS_ROOT = Path("artifacts/metrics")
FINE_TUNED = "mobilenet_v2_finetuned"
RUN_NAMES = (*MODEL_NAMES, FINE_TUNED)


def metrics_folder(name):
    """Return the evaluation directory for a baseline or fine-tuned run."""
    if name == FINE_TUNED:
        return Path("artifacts/finetuned_metrics/mobilenet_v2")
    return METRICS_ROOT / name


@st.cache_resource(max_entries=2, show_spinner=False)
def cached_model(name, fingerprint):
    """Load one verified checkpoint and cache it under its content hash."""
    device = select_device()
    model, checkpoint = load_checkpoint(checkpoint_path(name), device)
    if file_hash(checkpoint_path(name)) != fingerprint or checkpoint["model"] != name.removesuffix("_finetuned"):
        raise ValueError("Checkpoint changed during loading. Try again.")
    return model, device


def read_metrics(name):
    """Read the aggregate metrics for one run if it has been evaluated."""
    path = metrics_folder(name) / "metrics.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def active_model(name, metric, full_hand=False):
    """Require a measured Tongji threshold attached to the selected checkpoint."""
    path = checkpoint_path(name)
    metrics = read_metrics(name)
    if not path.is_file() or not metrics:
        raise ValueError("Train and evaluate this model before enrollment or verification.")
    fingerprint = file_hash(path)
    if metrics.get("checkpoint_sha256") != fingerprint:
        raise ValueError("Evaluate the current checkpoint to create matching calibration.")
    if metrics["training"]["data_kind"] != "tongji":
        raise ValueError("This checkpoint is marked as a synthetic smoke test.")
    if full_hand:
        capture_path = metrics_folder(name) / "capture.json"
        if not capture_path.is_file():
            raise ValueError("This checkpoint has no full-hand calibration. Use the aligned ROI mode.")
        capture = json.loads(capture_path.read_text())
        if (capture["checkpoint_sha256"] != fingerprint
                or capture["capture_profile"] != CAPTURE_PROFILE
                or capture["landmarker_sha256"] != HAND_MODEL_SHA256):
            raise ValueError("The current checkpoint requires a new full-hand calibration.")
        metrics = capture
    threshold = metrics["verification"][metric]["threshold"]
    bounds = (-1, 1) if metric == "cosine" else (0, 2)
    if not bounds[0] <= threshold <= bounds[1]:
        raise ValueError("The stored threshold is outside the matching metric's range.")
    return fingerprint, threshold


def capture_roi(mode, calibrated, section):
    """Load a palm crop from an upload or align one hand detected in a full frame."""
    if mode == "Camera capture":
        uploaded = st.camera_input("Hold one open palm in the center of the frame", key=f"{section}-camera")
    else:
        uploaded = st.file_uploader(
            "Square palm crop" if mode == "Aligned ROI upload" else "Full-hand image",
            type=["png", "bmp", "jpg", "jpeg", "tif", "tiff"], key=f"{section}-{mode}",
        )
    if uploaded is None:
        return None
    try:
        frame = load_image(uploaded)
        if mode == "Aligned ROI upload":
            image = checked_roi(frame)
        elif not calibrated:
            st.image(center_preview(frame), caption="Camera framing preview", width=260)
            return None
        else:
            with create_landmarker() as landmarker:
                image, _ = capture_palm(frame, landmarker)
    except (OSError, ValueError, RuntimeError) as error:
        st.error(str(error) if isinstance(error, ValueError) else "Local hand detection is unavailable.")
        get_logger("application").warning("Image or detector failed (%s)", type(error).__name__)
        return None
    st.image(image, caption="Submitted palm ROI", width=240)
    values = quality(image)
    st.caption(f"Brightness {values['brightness']:.1f} · Contrast {values['contrast']:.1f} · "
               f"Sharpness {values['sharpness']:.1f}")
    warnings = quality_warnings(image)
    for warning in warnings:
        st.warning(warning)
    return None if warnings else image


def run_match(name, fingerprint, model_version, metric, threshold, alias, side, image, logger):
    """Compare to the claimed template and show the score, threshold and elapsed time."""
    template = retrieve(alias, side, model_version)
    if template is None:
        st.error("Rejected · No enrollment for this claim and checkpoint")
        return
    model, device = cached_model(name, fingerprint)
    start = perf_counter()
    probe = embed_image(model, image, device)
    score = compare(probe, template, metric)
    duration = (perf_counter() - start) * 1000
    accepted = accepts(score, threshold, metric)
    if accepted:
        st.success("Accepted")
    else:
        st.error("Rejected")
    columns = st.columns(3)
    score_label = "Cosine similarity" if metric == "cosine" else "Euclidean distance"
    columns[0].metric(score_label, f"{score:.4f}")
    columns[1].metric("Threshold", f"{threshold:.4f}")
    columns[2].metric("Inference and matching", f"{duration:.1f} ms")
    logger.info("Verification ran with %s | %.1f ms", name, duration)


def interaction(enrolling, logger):
    """Render local enrollment or verification and handle expected input failures."""
    section = "enroll" if enrolling else "verify"
    st.header("Palm enrollment" if enrolling else "Palm verification")
    consent = st.checkbox(
        "I consent to enroll this palm image for local research." if enrolling
        else "I consent to use this palm image for local verification.",
        key=f"{section}-consent",
    )
    alias = st.text_input("Study alias", max_chars=40, key=f"{section}-alias")
    side = st.selectbox("Palm side", ("left", "right"), key=f"{section}-side")
    available = [name for name in RUN_NAMES if checkpoint_path(name).is_file()]
    choices = available or list(MODEL_NAMES)
    default = choices.index("resnet18") if "resnet18" in choices else 0
    name = st.selectbox("Model", choices, index=default, key=f"{section}-model")
    metric = st.selectbox("Matching metric", METRICS) if not enrolling else "cosine"
    mode = st.radio("Image source", ["Aligned ROI upload", "Full-hand upload", "Camera capture"],
                    horizontal=True, key=f"{section}-mode")
    full_hand = mode != "Aligned ROI upload"
    try:
        fingerprint, threshold = active_model(name, metric, full_hand)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.warning(str(error))
        if full_hand and consent:
            capture_roi(mode, calibrated=False, section=section)
        return
    model_version = fingerprint + (f":{CAPTURE_PROFILE}" if full_hand else ":official-roi")
    if full_hand:
        st.caption("Full-hand calibration was measured on Tongji captures. Webcam conditions may differ.")
    image = capture_roi(mode, calibrated=True, section=section) if consent else None
    replace = st.checkbox("Replace my existing template for this model") if enrolling else False
    if st.button("Save template" if enrolling else "Verify palm", type="primary",
                 disabled=not (image and consent and alias.strip())):
        try:
            if enrolling:
                model, device = cached_model(name, fingerprint)
                enroll(alias, side, model_version, embed_image(model, image, device), replace=replace)
                st.success("Palm template saved locally.")
                logger.info("Enrollment saved using %s", name)
            else:
                run_match(name, fingerprint, model_version, metric, threshold, alias, side, image, logger)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            if isinstance(error, ValueError):
                st.error(str(error))
            else:
                st.error("The local model or database could not complete this request.")
            logger.warning("Application operation failed (%s)", type(error).__name__)


def manage_templates():
    """Provide consent withdrawal independently of checkpoint availability."""
    with st.expander("Delete local templates"):
        alias = st.text_input("Alias to delete", key="delete_alias", max_chars=40)
        side = st.selectbox("Palm side to delete", ("left", "right"), key="delete_side")
        if st.button("Delete alias and side", disabled=not alias.strip()):
            try:
                st.success(f"Deleted {delete_enrollment(alias, side)} template(s).")
            except (ValueError, OSError, sqlite3.Error):
                st.error("Enter a valid study alias and check the local database.")
        confirm = st.checkbox("Confirm removal of every local enrollment")
        if st.button("Delete all templates", disabled=not confirm):
            try:
                st.success(f"Deleted {delete_all()} template(s).")
            except (ValueError, OSError, sqlite3.Error):
                st.error("The local database could not delete templates.")


def performance():
    """Display measured run summaries and their training and evaluation plots."""
    st.header("Model performance")
    available = {name: read_metrics(name) for name in RUN_NAMES}
    available = {name: metrics for name, metrics in available.items() if metrics}
    if not available:
        st.info("Evaluate a trained checkpoint to show results.")
        return
    rows = []
    for name, metrics in available.items():
        result = metrics["verification"]["cosine"]
        rows.append({"Model": name, "Data": metrics["training"]["data_kind"],
                     "Epochs": metrics["training"]["epochs"],
                     "Test accuracy": metrics["identification"]["accuracy"],
                     "FAR": result["far"], "FRR": result["frr"], "EER": result["eer"],
                     "Latency (ms)": metrics["latency_ms"],
                     "Parameters": metrics["parameters"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Verification scores use held-out palms. The operating threshold comes from calibration.")
    name = st.selectbox("Show run", list(available))
    chosen = available[name]
    history = pd.DataFrame([
        {"Epoch": item["epoch"], "Train accuracy": item["train"]["accuracy"],
         "Validation accuracy": item["validation"]["accuracy"],
         "Train loss": item["train"]["loss"], "Validation loss": item["validation"]["loss"]}
        for item in chosen["history"]
    ]).set_index("Epoch")
    st.line_chart(history[["Train accuracy", "Validation accuracy"]])
    st.line_chart(history[["Train loss", "Validation loss"]])
    metric = st.selectbox("Plot metric", METRICS)
    for suffix, caption in (("roc", "ROC"), ("errors", "FAR and FRR"), ("scores", "Score distributions")):
        path = metrics_folder(name) / f"{metric}_{suffix}.png"
        if path.is_file():
            st.image(str(path), caption=caption)


def main():
    """Render the localhost Streamlit application."""
    st.set_page_config(page_title="Contactless Palmprint Recognition", layout="centered")
    logger = get_logger("application")
    if "initialized" not in st.session_state:
        logger.info("Application session initialized")
        st.session_state["initialized"] = True
    st.title("Contactless Palmprint Recognition")
    section = st.sidebar.radio("Navigation", ["Home", "Palm enrollment", "Palm verification",
                                             "Model performance", "About the project"])
    if section == "Home":
        st.write("A local research prototype for verifying a claimed palm enrollment.")
        st.markdown("**Aligned palm ROI → quality check → CNN embedding → calibrated match**")
        st.write("Use Palm enrollment to save a consenting participant’s template under a study alias.")
    elif section == "Palm enrollment":
        interaction(True, logger)
        manage_templates()
    elif section == "Palm verification":
        interaction(False, logger)
    elif section == "Model performance":
        try:
            performance()
        except (OSError, ValueError, KeyError, TypeError):
            st.error("Evaluation output is incomplete. Run evaluation again.")
    else:
        st.header("About the project")
        st.write("This reconstruction uses Python, TorchVision, OpenCV, SQLite and Streamlit. "
                 "The Tongji release contains two sessions and 600 distinct palms.")
        st.write("Templates are sensitive biometric data. They are stored locally and can be deleted "
                 "from Palm enrollment. The prototype has no liveness detection. Capture conditions "
                 "and camera differences can affect scores. The measured threshold applies to Tongji ROIs.")
        st.markdown("[Tongji dataset](https://cslinzhang.github.io/ContactlessPalm/) · "
                    "[ROI-LAnet paper](https://arxiv.org/abs/1911.12514)")


if __name__ == "__main__":
    main()
