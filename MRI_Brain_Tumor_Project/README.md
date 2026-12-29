# AI-Powered MRI Brain Tumor Detection

A deep-learning system that analyzes a brain MRI image and gives a primary
result of **Tumor / No Tumor** with a confidence score, plus an extension
output showing the most likely **tumor type** (glioma / meningioma /
pituitary) and a **Grad-CAM** heatmap explaining which regions of the MRI
influenced the prediction.

> ⚠️ **Educational / research prototype only.** This system is NOT
> clinically validated and must not be used to diagnose patients or make
> treatment decisions.

**Course:** BS Artificial Intelligence, 5th Semester
**Supervisor:** Mr. Haseeb Ali
**Team:** Najeeb ur Rahman, Chand Abdullah, Zain Ali, Missam Abbas, Ayesha Abbas
**Proposal:** `docs/Project_Proposal.pdf`

## Results (real, measured on a held-out test set of 1,056 images)

| Task | Accuracy | Precision | Recall | F1 |
|------|----------|-----------|--------|----|
| **Tumor / No Tumor** (primary) | **0.9896** | 0.9913 | 0.9950 | 0.9932 |
| Tumor type, 4-class (extension) | 0.9328 | 0.9336 (macro) | 0.9336 (macro) | 0.9336 (macro) |

Binary confusion matrix: TN=246, FP=7, FN=4, TP=799.
Full report: `reports/evaluation_report.md`.

## How it works

- **Model:** MobileNetV2 (ImageNet transfer learning) + classifier head
  (GlobalAveragePooling → Dropout → Dense 128 → Dropout → Dense 4 softmax).
  Input 224×224 RGB, MobileNetV2 `preprocess_input`.
- **Classes (fixed order):** glioma, meningioma, notumor, pituitary.
- **Primary output rule:** P(Tumor) = P(glioma) + P(meningioma) +
  P(pituitary); P(No Tumor) = P(notumor); threshold 0.5.
- **Explainability:** Grad-CAM over the last convolutional layer.
- **Dataset:** Kaggle Brain Tumor MRI Dataset by Masoud Nickparvar
  (CC BY 4.0; figshare + SARTAJ + Br35H), 7,013 unique images after
  duplicate removal, stratified split 4,907 train / 1,050 validation /
  1,056 test, augmentation on the training split only.
  See `reports/dataset_report.md` and `docs/DATASET_NOTE.md`.

## Project structure

```
MRI_Brain_Tumor_Project/
  app.py                  Streamlit web app (upload / samples / Grad-CAM)
  predict.py              Command-line prediction for one image
  model_utils.py          Shared load / preprocess / predict / Grad-CAM
  dataset_utils.py        Dataset scanning + class-folder mapping
  train.py                Retrain MobileNetV2 from data/raw/
  evaluate.py             Real metrics on a labelled test set
  prepare_dataset.py      Inspect a dataset zip/folder before training
  run_windows.bat         Double-click launcher (Windows)
  requirements.txt        Python dependencies (Python 3.12 required)
  models/mri_mobilenetv2_best.keras   Trained model (included, ready to use)
  samples/                4 sample MRIs (one per class)
  reports/                Evaluation report, metrics, confusion matrices, curves
  docs/                   Project_Proposal.pdf, DATASET_NOTE.md
  data/README.md          Where to put a dataset for retraining
  tests/test_project.py   Automated tests
  .vscode/                VS Code interpreter + launch configs
```

## Requirements

- **Python 3.12** (required — TensorFlow 2.19 has no Python 3.15 wheels).
  If your PC has both 3.12 and 3.15, always use the 3.12 one (`py -3.12`).
- Windows 10/11 (also runs on Linux/macOS with the same commands using
  `.venv/bin/python` instead of `.venv\Scripts\python.exe`).
- Internet only for the first library install; afterwards fully offline.

## Option 1 — Easiest (Windows, double-click)

1. Extract the project zip to a **new folder**, e.g. `D:\MRI_Brain_Tumor_Project`.
2. Double-click **`run_windows.bat`**.
3. First run only: it creates `.venv` with Python 3.12 and installs the
   libraries (needs internet, a few minutes). If Python 3.12 is missing it
   stops and tells you exactly what to install.
4. The app opens in your browser (usually http://localhost:8501).
5. Click a sample image (or upload an MRI) → **Analyze MRI**.
6. To stop: close the black window or press Ctrl+C in it.

## Option 2 — VS Code (Windows), step by step

1. Install **Python 3.12** and **VS Code** (with the Python extension).
2. Extract the project zip to a new folder, e.g. `D:\MRI_Brain_Tumor_Project`.
3. Open VS Code → **File → Open Folder…** → select `MRI_Brain_Tumor_Project`.
4. Open the terminal: **Terminal → New Terminal**.
5. Create the virtual environment with Python 3.12 (exact command):
   ```
   py -3.12 -m venv .venv
   ```
6. Install the libraries using the venv python (never bare `pip`):
   ```
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
7. Select the interpreter: press **Ctrl+Shift+P** → type
   `Python: Select Interpreter` → choose
   `.venv\Scripts\python.exe` (the one inside this project folder).
   (`.vscode/settings.json` already points to it.)
8. Run the web app from the VS Code terminal:
   ```
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
   Then open http://localhost:8501 in your browser if it does not open itself.
9. Or press **F5** and choose **"Run Streamlit App"** (launch config included).
10. Test one image from the terminal:
    ```
    .venv\Scripts\python.exe predict.py samples\sample_glioma.jpg --gradcam gradcam_sample.png
    ```
11. Run the automated tests:
    ```
    .venv\Scripts\python.exe -m unittest discover -s tests -v
    ```

## Retraining on your own dataset (optional)

The included model is already trained. To retrain (e.g. on BrainDx10 if you
obtain its actual images — read `docs/DATASET_NOTE.md` first):

1. Check the dataset: `.venv\Scripts\python.exe prepare_dataset.py path\to\dataset.zip`
2. Extract it into `data\raw\` keeping class folders (layouts in `data\README.md`).
3. Back up `models\mri_mobilenetv2_best.keras` (training overwrites it).
4. Train: `.venv\Scripts\python.exe train.py`
5. Evaluate: `.venv\Scripts\python.exe evaluate.py --split-file data\splits\test.txt`

## Limitations

- Trained on one public dataset; performance on scans from other hospitals,
  scanners, or MRI sequences is not guaranteed.
- Tumor-type classification (especially glioma vs meningioma) is harder
  than the binary Tumor / No Tumor task — see the confusion matrices.
- Grad-CAM shows regions that influenced the model; it is not a tumor
  segmentation and not a clinical finding.
- Not a medical device. Never use for patient diagnosis or treatment.
