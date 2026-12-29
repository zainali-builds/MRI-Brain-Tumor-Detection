"""Streamlit web app: AI-Powered MRI Brain Tumor Detection.

Run:  streamlit run app.py      (or double-click run_windows.bat on Windows)

Primary result: Tumor / No Tumor. Extension: tumor-type probabilities
(glioma / meningioma / pituitary) + Grad-CAM heatmap.

Educational / research prototype only - NOT a medical diagnosis.
"""
import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import (CLASS_LABELS, CLASSES, DISCLAIMER, gradcam_overlay,
                         predict_image)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "Sample: Glioma": "sample_glioma.jpg",
    "Sample: Meningioma": "sample_meningioma.jpg",
    "Sample: Pituitary": "sample_pituitary.jpg",
    "Sample: No Tumor": "sample_notumor.jpg",
}

st.set_page_config(page_title="MRI Brain Tumor Detection", layout="centered")
st.title("🧠 AI-Powered MRI Brain Tumor Detection")
st.caption("CNN (MobileNetV2 transfer learning) + Grad-CAM explainability")
st.warning("⚠️ " + DISCLAIMER)


def load_json(name):
    path = PROJECT_ROOT / "reports" / name
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


# ---------------- input ----------------
st.subheader("1. Choose an MRI image")
uploaded = st.file_uploader("Upload a brain MRI (JPG / PNG)",
                            type=["jpg", "jpeg", "png"])
st.write("Or try a sample image:")
cols = st.columns(4)
for col, (label, fname) in zip(cols, SAMPLES.items()):
    if col.button(label, use_container_width=True):
        st.session_state["sample"] = fname
        st.session_state.pop("result", None)

image = None
image_name = None
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    image_name = uploaded.name
elif st.session_state.get("sample"):
    path = PROJECT_ROOT / "samples" / st.session_state["sample"]
    image = Image.open(path).convert("RGB")
    image_name = st.session_state["sample"]

if image is not None:
    st.image(image, caption=image_name, width=320)
    if st.button("🔍 Analyze MRI", type="primary"):
        with st.spinner("Analyzing..."):
            try:
                st.session_state["result"] = predict_image(image)
                st.session_state["result_image"] = image
            except Exception as exc:
                st.error(f"Could not analyze this image: {exc}")

# ---------------- result ----------------
result = st.session_state.get("result")
if result:
    st.subheader("2. Result")
    if result["result"] == "Tumor":
        st.error(f"🔴 **Tumor detected** — confidence "
                 f"{result['confidence_percent']:.2f}%")
        st.write(f"Most likely tumor type: "
                 f"**{CLASS_LABELS[result['most_likely_tumor_type']]}**")
    else:
        st.success(f"🟢 **No Tumor** — confidence "
                   f"{result['confidence_percent']:.2f}%")
    c1, c2 = st.columns(2)
    c1.metric("P(Tumor)", f"{result['tumor_prob_percent']:.2f}%")
    c2.metric("P(No Tumor)", f"{result['no_tumor_prob_percent']:.2f}%")

    st.subheader("Tumor-type probabilities (extension)")
    for cls in CLASSES:
        pct = result["probabilities_percent"][cls]
        st.write(f"{CLASS_LABELS[cls]}: {pct:.2f}%")
        st.progress(min(max(pct / 100.0, 0.0), 1.0))

    st.subheader("3. Grad-CAM — regions the model focused on")
    with st.spinner("Generating Grad-CAM heatmap..."):
        overlay, _ = gradcam_overlay(st.session_state["result_image"])
    if overlay is not None:
        g1, g2 = st.columns(2)
        g1.image(st.session_state["result_image"].resize((224, 224)),
                 caption="Original MRI")
        g2.image(overlay, caption="Grad-CAM overlay (red = most influential)")
    else:
        st.info("Grad-CAM heatmap could not be generated for this image.")

# ---------------- model info ----------------
st.divider()
st.subheader("Model & dataset information")
binary = load_json("binary_evaluation.json")
four = load_json("metrics_4class.json")
if binary:
    st.write(f"**Binary Tumor / No Tumor** (held-out test set, "
             f"{binary.get('test_images', '?')} images): "
             f"accuracy **{binary['accuracy']:.4f}**, "
             f"precision {binary['precision_tumor']:.4f}, "
             f"recall {binary['recall_tumor']:.4f}, "
             f"F1 {binary['f1_tumor']:.4f}.")
if four:
    st.write(f"**Tumor-type (4-class)** accuracy: "
             f"**{four['accuracy']:.4f}** on {four['test_images']} test images.")
st.markdown(
    """
- **Model:** MobileNetV2 (ImageNet transfer learning) + classifier head,
  input 224×224, trained with augmentation on the training split only.
- **Dataset:** Kaggle Brain Tumor MRI Dataset (Masoud Nickparvar, CC BY 4.0;
  figshare + SARTAJ + Br35H), 7,013 unique images after duplicate removal,
  stratified split 4,907 train / 1,050 validation / 1,056 test.
- **Primary output:** Tumor / No Tumor — P(Tumor) is the sum of the
  glioma + meningioma + pituitary probabilities.
- **Explainability:** Grad-CAM heatmap over the MRI.
- Full numbers: `reports/evaluation_report.md`.
""")
st.warning("⚠️ " + DISCLAIMER)
