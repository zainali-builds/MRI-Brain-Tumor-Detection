"""Shared model code for MRI Brain Tumor Project.

Primary output (per proposal): Tumor / No Tumor.
Extension output: tumor type (glioma / meningioma / pituitary).

The included model is a 4-class MobileNetV2 (transfer learning).
Class order is FIXED and must match training:
    0 glioma, 1 meningioma, 2 notumor, 3 pituitary
Binary rule:  P(Tumor) = P(glioma) + P(meningioma) + P(pituitary)
              P(No Tumor) = P(notumor)
Preprocessing: resize 224x224, RGB, MobileNetV2 preprocess_input.

Educational / research prototype only - NOT a medical diagnosis.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "models" / "mri_mobilenetv2_best.keras"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}
TUMOR_CLASSES = ["glioma", "meningioma", "pituitary"]
IMAGE_SIZE = (224, 224)
DISCLAIMER = ("Educational / research prototype only. This system is NOT "
              "clinically validated and must not be used to diagnose "
              "patients or make treatment decisions.")

_MODEL_CACHE = {}


def binary_from_probs(probs):
    """probs: sequence of 4 probabilities in CLASSES order.
    Returns dict with tumor / no_tumor probabilities (0-1) and label."""
    p = [float(x) for x in probs]
    if len(p) != 4:
        raise ValueError(f"Expected 4 probabilities, got {len(p)}")
    tumor = p[0] + p[1] + p[3]          # glioma + meningioma + pituitary
    no_tumor = p[2]                     # notumor
    label = "Tumor" if tumor >= 0.5 else "No Tumor"
    return {"label": label, "tumor_prob": tumor, "no_tumor_prob": no_tumor,
            "confidence": max(tumor, no_tumor)}


def load_model(model_path=DEFAULT_MODEL):
    """Load the .keras model once and cache it."""
    import tensorflow as tf
    model_path = Path(model_path)
    key = str(model_path)
    if key not in _MODEL_CACHE:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                "The trained model should be at models/mri_mobilenetv2_best.keras\n"
                "Or train it first:  python train.py  (needs a dataset in data/raw/)")
        _MODEL_CACHE[key] = tf.keras.models.load_model(model_path)
    return _MODEL_CACHE[key]


def validate_image(image_path):
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError(f"Unsupported file type '{path.suffix}'. "
                         "Please use a JPG, JPEG or PNG brain MRI image.")
    try:
        img = Image.open(path); img.verify()
        img = Image.open(path).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Could not read image '{path.name}'. The file may "
                         f"be corrupted or not a real image. ({exc})") from exc
    return img


def _to_pil(image):
    if isinstance(image, (str, Path)):
        return validate_image(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    raise ValueError("Expected a file path or a PIL Image.")


def preprocess_image(image):
    """PIL image / path -> (1, 224, 224, 3) MobileNetV2-preprocessed array."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    pil = _to_pil(image)
    arr = np.asarray(pil.resize(IMAGE_SIZE), dtype=np.float32)
    return np.expand_dims(preprocess_input(arr), axis=0)


def predict_image(image, model_path=DEFAULT_MODEL):
    """Predict one MRI. Returns binary result + tumor-type probabilities."""
    pil = _to_pil(image)
    model = load_model(model_path)
    probs = model.predict(preprocess_image(pil), verbose=0)[0]
    binary = binary_from_probs(probs)
    idx = int(np.argmax(probs))
    # Most likely tumor type (only meaningful if Tumor)
    type_idx = max((CLASSES.index(c) for c in TUMOR_CLASSES), key=lambda i: probs[i])
    return {
        "result": binary["label"],                       # "Tumor" / "No Tumor"
        "confidence_percent": round(binary["confidence"] * 100, 2),
        "tumor_prob_percent": round(binary["tumor_prob"] * 100, 2),
        "no_tumor_prob_percent": round(binary["no_tumor_prob"] * 100, 2),
        "predicted_class": CLASSES[idx],
        "most_likely_tumor_type": CLASSES[type_idx],
        "probabilities_percent": {CLASSES[i]: round(float(probs[i]) * 100, 2)
                                  for i in range(4)},
        "model_file": str(model_path),
    }


def _find_base_model(model):
    import tensorflow as tf
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    return None


def _last_conv_layer(model):
    import tensorflow as tf
    last_conv = None
    for layer in model.layers:
        if hasattr(layer, "layers"):
            for sub in layer.layers:
                if isinstance(sub, tf.keras.layers.Conv2D):
                    last_conv = sub
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer
    if last_conv is None:
        raise ValueError("No convolutional layer found - Grad-CAM not possible.")
    return last_conv


def gradcam_overlay(image, model_path=DEFAULT_MODEL):
    """Return (overlay PIL image 224x224, heatmap array) or (None, None).

    Grad-CAM: gradient of the predicted class score w.r.t. the last
    convolutional layer, weighted, colour-mapped and overlaid.
    (Same working approach as the original trained model's project:
    the last conv layer lives inside the nested MobileNetV2 base, so the
    graph is rebuilt rooted at the base model's input.)
    """
    import cv2
    import tensorflow as tf
    pil = _to_pil(image)
    try:
        model = load_model(model_path)
        last_conv = _last_conv_layer(model)
        base = _find_base_model(model)
        if base is not None:
            x = base.output
            for layer in model.layers:
                if layer is base or isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                x = layer(x)
            grad_model = tf.keras.models.Model(
                inputs=base.input, outputs=[last_conv.output, x])
        else:
            grad_model = tf.keras.models.Model(
                inputs=model.input, outputs=[last_conv.output, model.output])
        arr = preprocess_image(pil)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(arr)
            pred_index = int(tf.argmax(predictions[0]))
            class_channel = predictions[:, pred_index]
        grads = tape.gradient(class_channel, conv_outputs)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.squeeze(conv_outputs[0] @ pooled[..., tf.newaxis])
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.math.reduce_max(heatmap)
        if float(max_val) == 0:
            return None, None
        heatmap = (heatmap / max_val).numpy()
        orig = np.array(pil.resize(IMAGE_SIZE))
        heat_resized = cv2.resize(heatmap, IMAGE_SIZE)
        heat_color = cv2.applyColorMap(np.uint8(255 * heat_resized),
                                       cv2.COLORMAP_JET)
        heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(orig, 0.6, heat_color, 0.4, 0)
        return Image.fromarray(overlay), heat_resized
    except Exception as exc:  # Grad-CAM is best-effort, never crash the app
        print(f"[gradcam] Could not generate heatmap: {exc}")
        return None, None
