"""Inspect a dataset zip or folder BEFORE training (copies nothing).

Usage:
    python prepare_dataset.py path/to/dataset.zip
    python prepare_dataset.py path/to/dataset_folder
    python prepare_dataset.py            (defaults to data/raw/)

Prints class counts, the Tumor / No Tumor mapping, and warnings for
ignored / unknown class folders.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_utils import print_scan_summary, scan_folder, scan_zip

PROJECT_ROOT = Path(__file__).resolve().parent


def main():
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "data" / "raw"
    if not target.exists():
        print(f"[ERROR] Not found: {target}")
        print("Put your dataset folder/zip path as an argument, or place the "
              f"dataset inside: {PROJECT_ROOT / 'data' / 'raw'}")
        sys.exit(1)
    if target.is_file() and target.suffix.lower() == ".zip":
        records, ignored, unknown = scan_zip(target)
    elif target.is_dir():
        records, ignored, unknown = scan_folder(target)
    else:
        print(f"[ERROR] Expected a .zip file or a folder, got: {target}")
        sys.exit(1)

    print_scan_summary(records, ignored, unknown, title=f"Dataset: {target}")
    if not records:
        print("\nNo usable images found. Expected class sub-folders named:")
        print("  glioma / meningioma / notumor / pituitary")
        print("  OR BrainDx10 style: BT Glioma / BT Meningioma / BT Pituitary / Normal")
        sys.exit(1)
    print("\nTo train on this dataset, extract/copy it into data/raw/ "
          "(keeping the class folders), then run:  python train.py")


if __name__ == "__main__":
    main()
