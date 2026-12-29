"""Train / retrain the MobileNetV2 model from a dataset in data/raw/.

The project already includes a trained model
(models/mri_mobilenetv2_best.keras) - you only need this script if you
want to retrain, e.g. on the BrainDx10 dataset if you get its actual
images. See data/README.md and docs/DATASET_NOTE.md.

Supported dataset layouts in data/raw/ (see data/README.md):
  (a) glioma/ meningioma/ notumor/ pituitary/
  (b) BT Glioma/ BT Meningioma/ BT Pituitary/ Normal/   (BrainDx10 style;
      other BrainDx10 classes are ignored with a warning)
  (c) Training/ + Testing/ containing layout (a)

Method: stratified 70/15/15 train/val/test split, augmentation on the
training set only, MobileNetV2 (ImageNet) transfer learning, frozen base
+ classifier head, Adam, categorical cross-entropy, early stopping +
best-checkpoint saving. Saves models/mri_mobilenetv2_best.keras and
reports/training_summary.json + reports/training_curves.png.
NOTE: retraining overwrites the included model - keep a backup copy first.

Usage:
    python train.py
    python train.py --epochs 12 --batch-size 16
    python train.py --data-dir path/to/dataset
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def fail_no_dataset(data_dir):
    print("=" * 70)
    print("[ERROR] No usable dataset found - training cannot start.")
    print(f"Looked in: {data_dir}")
    print()
    print("Please put the dataset images inside data/raw/ like this:")
    print("  data/raw/glioma/       <- glioma MRI images (.jpg/.png)")
    print("  data/raw/meningioma/   <- meningioma MRI images")
    print("  data/raw/notumor/      <- normal brain MRI images")
    print("  data/raw/pituitary/    <- pituitary MRI images")
    print()
    print("BrainDx10 style also works:")
    print("  data/raw/BT Glioma/  data/raw/BT Meningioma/")
    print("  data/raw/BT Pituitary/  data/raw/Normal/")
    print("  (other BrainDx10 classes are ignored with a warning)")
    print()
    print("Check a dataset first with:  python prepare_dataset.py <zip-or-folder>")
    print("The included trained model already works without retraining:")
    print("  python predict.py samples/sample_glioma.jpg")
    print("=" * 70)
    sys.exit(1)


def build_model(num_classes=4):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    base = MobileNetV2(weights="imagenet", include_top=False,
                       input_shape=(224, 224, 3))
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="mri_mobilenetv2")


def make_dataset(records, batch_size, augment):
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from model_utils import CLASSES, IMAGE_SIZE
    paths = [p for p, _ in records]
    labels = [CLASSES.index(lbl) for _, lbl in records]

    def load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMAGE_SIZE)
        return img, label

    def augment_fn(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, max_delta=0.15)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.image.resize_with_crop_or_pad(img, 240, 240)
        img = tf.image.random_crop(img, size=[224, 224, 3])
        return img, label

    def normalize(img, label):
        return preprocess_input(tf.cast(img, tf.float32)), tf.one_hot(label, 4)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if augment:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description="Train MRI MobileNetV2 model")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    from dataset_utils import print_scan_summary, scan_folder
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        fail_no_dataset(data_dir)
    records, ignored, unknown = scan_folder(data_dir)
    counts = print_scan_summary(records, ignored, unknown, title=str(data_dir))
    if not records or any(counts.get(c, 0) < 10 for c in
                           ("glioma", "meningioma", "notumor", "pituitary")):
        print("\n[ERROR] Every class needs at least 10 images to train.")
        fail_no_dataset(data_dir)

    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                            ReduceLROnPlateau)

    labels = [lbl for _, lbl in records]
    train_recs, temp_recs = train_test_split(
        records, test_size=0.30, stratify=labels, random_state=42)
    val_recs, test_recs = train_test_split(
        temp_recs, test_size=0.50,
        stratify=[lbl for _, lbl in temp_recs], random_state=42)
    print(f"Split: train={len(train_recs)} val={len(val_recs)} test={len(test_recs)}")

    # Save the test split so evaluate.py can score the retrained model
    splits_dir = PROJECT_ROOT / "data" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, recs in (("train", train_recs), ("val", val_recs), ("test", test_recs)):
        (splits_dir / f"{name}.txt").write_text(
            "\n".join(f"{p}\t{lbl}" for p, lbl in recs), encoding="utf-8")

    train_ds = make_dataset(train_recs, args.batch_size, augment=True)
    val_ds = make_dataset(val_recs, args.batch_size, augment=False)

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    ckpt = MODELS_DIR / "mri_mobilenetv2_best.keras"
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=3,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(ckpt), monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2,
                          min_lr=1e-6, verbose=1),
    ]
    t0 = time.time()
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=args.epochs, callbacks=callbacks, verbose=1)
    minutes = (time.time() - t0) / 60
    summary = {
        "model": "mobilenetv2", "epochs_run": len(history.history["accuracy"]),
        "batch_size": args.batch_size, "train_images": len(train_recs),
        "val_images": len(val_recs), "test_images": len(test_recs),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "best_val_loss": float(min(history.history["val_loss"])),
        "training_minutes": round(minutes, 1),
        "checkpoint": "models/mri_mobilenetv2_best.keras",
        "loss": "categorical_crossentropy", "optimizer": "Adam",
    }
    (REPORTS_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy"); axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png", dpi=150)

    print(f"\n[train] Done in {minutes:.1f} min. Best model: {ckpt}")
    print("Now evaluate on the held-out test split:")
    print("  python evaluate.py --split-file data/splits/test.txt")


if __name__ == "__main__":
    main()
