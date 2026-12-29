# Dataset Note — please read (important, honest explanation)

## About the notebook file that was shared

The file `BrainDx10_Generative_Oversampling_0_lc43.ipynb` is **not a dataset**
and it contains **no trained model weights**. It is a Google Colab notebook
written by different students (Hadia Tahir and Talha Bilal, University of
Lahore) about a 10-class dataset called **BrainDx10** (25,963 images,
about 469.86 MB as a zip on *their* Google Drive) and generative
oversampling methods (WGAN-GP, StyleGAN2-ADA, VAE, DDPM). Its classes are:
AD Mild, AD Moderate, AD Very Mild, BT Glioma, BT Meningioma, BT Pituitary,
Brain Stroke, Multiple Sclerosis, Normal, Parkinson.

That notebook is **incomplete** (it ends with VAE training readiness still
pending and CUDA unavailable) and it is **not this team's work**, so it is
not presented as part of this project and no model from it is used here.

## What this project actually uses

The included trained model (`models/mri_mobilenetv2_best.keras`, MobileNetV2
transfer learning) was trained and evaluated on the public **Kaggle Brain
Tumor MRI Dataset** by Masoud Nickparvar (CC BY 4.0, combining figshare,
SARTAJ and Br35H images; Hugging Face mirror used for download):
7,013 unique images after duplicate removal, stratified split
4,907 train / 1,050 validation / 1,056 held-out test.
Real measured results are in `reports/evaluation_report.md`.

## If you later get the actual BrainDx10 images

If the real BrainDx10 zip/folder is provided later, this project can use it
for retraining without code changes:

1. Check it first: `python prepare_dataset.py path/to/braindx10.zip`
2. Extract it into `data/raw/` keeping the class folders.
3. Run `python train.py`.

Mapping used (this proposal's scope is Tumor / No Tumor + tumor type):

| BrainDx10 folder | Used as |
|------------------|---------|
| BT Glioma | glioma (Tumor) |
| BT Meningioma | meningioma (Tumor) |
| BT Pituitary | pituitary (Tumor) |
| Normal | notumor (No Tumor) |
| AD Mild / AD Moderate / AD Very Mild / Brain Stroke / Multiple Sclerosis / Parkinson | **ignored**, with a printed warning (out of scope for this proposal) |

> Educational / research prototype only. Not clinically validated; must not
> be used to diagnose patients or make treatment decisions.
