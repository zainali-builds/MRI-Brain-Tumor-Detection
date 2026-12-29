# MRI Brain Tumor Project - Evaluation Report

Real measured results on **1056 held-out test images** (held-out test split file (test.txt)).
Nothing here is fabricated.

## Primary output: Tumor / No Tumor

Rule: P(Tumor) = P(glioma) + P(meningioma) + P(pituitary); threshold 0.5.

| Metric | Value |
|--------|-------|
| Accuracy | 0.9896 |
| Precision (Tumor) | 0.9913 |
| Recall / Sensitivity (Tumor) | 0.9950 |
| F1-score (Tumor) | 0.9932 |

Confusion matrix (rows = true, columns = predicted):

|  | Pred No Tumor | Pred Tumor |
|--|---------------|------------|
| True No Tumor | 246 (TN) | 7 (FP) |
| True Tumor | 4 (FN) | 799 (TP) |

Image: `confusion_matrix_binary.png` | Data: `binary_evaluation.json`

## Extension output: tumor type (4-class)

- Accuracy: **0.9328** on 1056 images
- Classes: glioma, meningioma, notumor, pituitary

```
              precision    recall  f1-score   support

      glioma     0.9283    0.9145    0.9213       269
  meningioma     0.8745    0.8810    0.8778       269
     notumor     0.9802    0.9802    0.9802       253
   pituitary     0.9513    0.9585    0.9549       265

    accuracy                         0.9328      1056
   macro avg     0.9336    0.9336    0.9336      1056
weighted avg     0.9328    0.9328    0.9328      1056
```

Confusion matrix image: `confusion_matrix_4class.png`
Training curves: `training_curves.png`
Dataset details: `dataset_report.md`

> Educational / research prototype only. This system is NOT clinically validated and must not be used to diagnose patients or make treatment decisions.
