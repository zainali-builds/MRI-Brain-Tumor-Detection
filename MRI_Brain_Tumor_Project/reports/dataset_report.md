# MRI Brain Tumor Project - Dataset Report

Source: Kaggle Brain Tumor MRI Dataset (masoudnickparvar/brain-tumor-mri-dataset)
Mirror used: Hugging Face BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset (CC BY 4.0)
Original sources combined by the dataset author: figshare, SARTAJ, Br35H.

## Images per class (after removing corrupted + duplicate files)

| Class | Images |
|-------|--------|
| glioma | 1786 |
| meningioma | 1784 |
| notumor | 1681 |
| pituitary | 1762 |
| **Total** | **7013** |

- Corrupted images removed: 0
- Duplicate images removed (MD5 hash): 187

## Split (stratified, by file, no leakage - verified by MD5 hash)

| Split | glioma | meningioma | notumor | pituitary | Total |
|-------|--------|------------|---------|-----------|-------|
| train | 1250 | 1248 | 1176 | 1233 | 4907 |
| val | 267 | 267 | 252 | 264 | 1050 |
| test | 269 | 269 | 253 | 265 | 1056 |

- Preprocessing: resize 224x224, model-specific normalization (MobileNetV2 / EfficientNet preprocess_input).
- Augmentation (training only): horizontal/vertical flip, brightness, contrast, random crop zoom. Validation/test: resize + normalize only.

> Educational / research prototype only. Not clinically validated.

> Educational / research prototype only. Not clinically validated.
