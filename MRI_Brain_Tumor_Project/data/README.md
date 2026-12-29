# Where to put the dataset (only needed for retraining)

The project already includes a trained model, so **no dataset is needed to
run the app or predictions**. A dataset is only needed if you want to
retrain with `python train.py`. Put it inside `data/raw/` in ONE of these
layouts:

## Layout (a) — simple class folders
```
data/raw/
  glioma/       *.jpg / *.png
  meningioma/   *.jpg / *.png
  notumor/      *.jpg / *.png
  pituitary/    *.jpg / *.png
```

## Layout (b) — BrainDx10 style
```
data/raw/
  BT Glioma/  BT Meningioma/  BT Pituitary/  Normal/
  (AD Mild, Brain Stroke, Parkinson, ... are ignored with a warning)
```

## Layout (c) — Training / Testing
```
data/raw/
  Training/glioma/ ... Training/notumor/ ...
  Testing/glioma/  ... Testing/notumor/  ...
```
(All images are pooled and re-split stratified 70/15/15 by train.py.)

## Steps
1. Check the dataset first (copies nothing):
   `python prepare_dataset.py path/to/dataset.zip`  (or a folder path)
2. Extract/copy it into `data/raw/` keeping the class folders.
3. Train: `python train.py`
4. Evaluate: `python evaluate.py --split-file data/splits/test.txt`

See `docs/DATASET_NOTE.md` for the full honest note about datasets.
