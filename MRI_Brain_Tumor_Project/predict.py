"""Command-line prediction for one MRI image.

Usage:
    python predict.py samples/sample_glioma.jpg
    python predict.py path/to/mri.jpg --gradcam out_heatmap.png

Educational / research prototype only - NOT a medical diagnosis.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import (CLASS_LABELS, CLASSES, DEFAULT_MODEL, DISCLAIMER,
                         gradcam_overlay, predict_image)


def main():
    parser = argparse.ArgumentParser(description="MRI Tumor / No Tumor prediction")
    parser.add_argument("image", help="Path to a brain MRI image (JPG/JPEG/PNG)")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL),
                        help="Path to .keras model (default: models/mri_mobilenetv2_best.keras)")
    parser.add_argument("--gradcam", default=None,
                        help="Save Grad-CAM overlay to this PNG path")
    args = parser.parse_args()

    try:
        result = predict_image(args.image, args.model_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    print("=" * 60)
    print(f"Image          : {args.image}")
    print(f"Result         : {result['result']}")
    print(f"Confidence     : {result['confidence_percent']:.2f}%")
    print(f"P(Tumor)       : {result['tumor_prob_percent']:.2f}%")
    print(f"P(No Tumor)    : {result['no_tumor_prob_percent']:.2f}%")
    if result["result"] == "Tumor":
        print(f"Most likely type: {CLASS_LABELS[result['most_likely_tumor_type']]}")
    print("Tumor-type probabilities (extension):")
    for cls in CLASSES:
        print(f"  {CLASS_LABELS[cls]:<12}: {result['probabilities_percent'][cls]:6.2f}%")
    print("=" * 60)
    print(DISCLAIMER)

    if args.gradcam:
        overlay, _ = gradcam_overlay(args.image, args.model_path)
        if overlay is not None:
            overlay.save(args.gradcam)
            print(f"[gradcam] Heatmap saved: {args.gradcam}")
        else:
            print("[gradcam] Heatmap could not be generated.")


if __name__ == "__main__":
    main()
