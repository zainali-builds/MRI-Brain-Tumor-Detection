"""Evaluate the current model on labelled images (REAL measured metrics).

Usage:
    # A split file: one "path<TAB>label" per line (label = glioma/meningioma/notumor/pituitary)
    python evaluate.py --split-file path/to/test.txt

    # Or a labelled folder (class sub-folders, see data/README.md)
    python evaluate.py --data-dir data/raw

Reports BOTH:
  - Binary Tumor / No Tumor metrics (proposal's primary output;
    P(Tumor) = glioma+meningioma+pituitary, threshold 0.5)
  - 4-class metrics (tumor-type extension)
Saved to reports/binary_evaluation.json, reports/evaluation_report.md,
reports/confusion_matrix_binary.png.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from PIL import Image

from dataset_utils import print_scan_summary, scan_folder
from model_utils import (CLASSES, DEFAULT_MODEL, DISCLAIMER, IMAGE_SIZE,
                         binary_from_probs, load_model)

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_split_file(path):
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.replace("\t", " ").rsplit(" ", 1)
        img_path, label = parts[0].strip(), parts[1].strip().lower()
        if label not in CLASSES:
            print(f"[WARNING] Skipping unknown label '{label}': {line}")
            continue
        records.append((img_path, label))
    return records


def batch_predict(model, paths, batch_size=32):
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    all_probs = []
    for i in range(0, len(paths), batch_size):
        batch = []
        for p in paths[i:i + batch_size]:
            img = Image.open(p).convert("RGB").resize(IMAGE_SIZE)
            batch.append(np.asarray(img, dtype=np.float32))
        arr = preprocess_input(np.stack(batch))
        all_probs.append(model.predict(arr, verbose=0))
        print(f"  predicted {min(i + batch_size, len(paths))}/{len(paths)}")
    return np.concatenate(all_probs, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Evaluate MRI model")
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    if args.split_file:
        records = load_split_file(args.split_file)
        source = f"held-out test split file ({Path(args.split_file).name})"
    elif args.data_dir:
        records, ignored, unknown = scan_folder(args.data_dir)
        print_scan_summary(records, ignored, unknown, title=args.data_dir)
        source = f"labelled folder ({Path(args.data_dir).name})"
    else:
        print("[ERROR] Give --split-file <test.txt> or --data-dir <labelled folder>.")
        print("Example: python evaluate.py --data-dir data/raw")
        sys.exit(1)

    missing = [p for p, _ in records if not Path(p).exists()]
    if missing:
        print(f"[ERROR] {len(missing)} image files not found, e.g. {missing[0]}")
        sys.exit(1)
    if not records:
        print("[ERROR] No labelled images found - nothing to evaluate.")
        sys.exit(1)

    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score, precision_score,
                                 recall_score)

    paths = [p for p, _ in records]
    y_true_cls = [CLASSES.index(lbl) for _, lbl in records]
    print(f"Evaluating on {len(records)} images from {source} ...")
    model = load_model(args.model_path)
    probs = batch_predict(model, paths)
    y_pred_cls = np.argmax(probs, axis=1)

    # ---- 4-class metrics ----
    acc4 = accuracy_score(y_true_cls, y_pred_cls)
    report4 = classification_report(y_true_cls, y_pred_cls,
                                    target_names=CLASSES, digits=4)
    cm4 = confusion_matrix(y_true_cls, y_pred_cls).tolist()

    # ---- Binary Tumor / No Tumor (1 = Tumor) ----
    y_true_bin = [0 if lbl == "notumor" else 1 for _, lbl in records]
    y_pred_bin, tumor_probs = [], []
    for row in probs:
        b = binary_from_probs(row)
        tumor_probs.append(b["tumor_prob"])
        y_pred_bin.append(1 if b["tumor_prob"] >= 0.5 else 0)
    cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).tolist()
    binary = {
        "task": "Tumor / No Tumor (P(Tumor)=glioma+meningioma+pituitary, threshold 0.5)",
        "source": source,
        "test_images": len(records),
        "accuracy": round(float(accuracy_score(y_true_bin, y_pred_bin)), 4),
        "precision_tumor": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "recall_tumor": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "f1_tumor": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "confusion_matrix_labels": ["No Tumor", "Tumor"],
        "confusion_matrix": cm_bin,  # [[TN, FP], [FN, TP]]
        "four_class_accuracy": round(float(acc4), 4),
        "four_class_confusion_matrix": cm4,
        "classes": CLASSES,
    }

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "binary_evaluation.json").write_text(
        json.dumps(binary, indent=2), encoding="utf-8")

    # Binary confusion matrix image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(np.array(cm_bin), cmap="Blues")
    ax.set_xticks([0, 1], ["Pred No Tumor", "Pred Tumor"])
    ax.set_yticks([0, 1], ["True No Tumor", "True Tumor"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_bin[i][j]), ha="center", va="center", fontsize=14)
    ax.set_title("Binary confusion matrix (Tumor / No Tumor)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix_binary.png", dpi=150)
    plt.close(fig)

    md = f"""# MRI Brain Tumor Project - Evaluation Report

Real measured results on **{len(records)} held-out test images** ({source}).
Nothing here is fabricated.

## Primary output: Tumor / No Tumor

Rule: P(Tumor) = P(glioma) + P(meningioma) + P(pituitary); threshold 0.5.

| Metric | Value |
|--------|-------|
| Accuracy | {binary['accuracy']:.4f} |
| Precision (Tumor) | {binary['precision_tumor']:.4f} |
| Recall / Sensitivity (Tumor) | {binary['recall_tumor']:.4f} |
| F1-score (Tumor) | {binary['f1_tumor']:.4f} |

Confusion matrix (rows = true, columns = predicted):

|  | Pred No Tumor | Pred Tumor |
|--|---------------|------------|
| True No Tumor | {cm_bin[0][0]} (TN) | {cm_bin[0][1]} (FP) |
| True Tumor | {cm_bin[1][0]} (FN) | {cm_bin[1][1]} (TP) |

Image: `confusion_matrix_binary.png` | Data: `binary_evaluation.json`

## Extension output: tumor type (4-class)

- Accuracy: **{acc4:.4f}** on {len(records)} images
- Classes: {", ".join(CLASSES)}

```
{report4}```

Confusion matrix image: `confusion_matrix_4class.png`
Training curves: `training_curves.png`
Dataset details: `dataset_report.md`

> {DISCLAIMER}
"""
    (REPORTS_DIR / "evaluation_report.md").write_text(md, encoding="utf-8")

    print("=" * 60)
    print(f"Binary Tumor/No Tumor accuracy : {binary['accuracy']:.4f}")
    print(f"Precision {binary['precision_tumor']:.4f} | Recall {binary['recall_tumor']:.4f} "
          f"| F1 {binary['f1_tumor']:.4f}")
    print(f"Confusion [[TN,FP],[FN,TP]]    : {cm_bin}")
    print(f"4-class accuracy               : {acc4:.4f}")
    print("Saved: reports/binary_evaluation.json, reports/evaluation_report.md, "
          "reports/confusion_matrix_binary.png")
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
