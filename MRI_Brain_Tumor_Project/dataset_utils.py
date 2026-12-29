"""Dataset folder scanning + class mapping (shared by train / prepare / evaluate).

Supported layouts (images in class sub-folders, any depth, e.g. Training/...):
  (a) glioma / meningioma / notumor / pituitary
  (b) BrainDx10 style: BT Glioma / BT Meningioma / BT Pituitary / Normal
      (the other BrainDx10 classes are IGNORED with a warning, because this
      proposal's scope is only Tumor / No Tumor + tumor type)
  (c) Training/ + Testing/ sub-folders containing layout (a)
"""
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from model_utils import CLASSES

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# folder name (lowercase, trimmed) -> our class
FOLDER_TO_CLASS = {
    "glioma": "glioma", "bt glioma": "glioma", "bt_glioma": "glioma",
    "meningioma": "meningioma", "bt meningioma": "meningioma",
    "bt_meningioma": "meningioma",
    "pituitary": "pituitary", "bt pituitary": "pituitary",
    "bt_pituitary": "pituitary",
    "notumor": "notumor", "no tumor": "notumor", "no_tumor": "notumor",
    "normal": "notumor",
}

# Known out-of-scope classes (BrainDx10) - ignored with a warning
IGNORED_FOLDERS = {
    "ad mild", "ad moderate", "ad very mild", "brain stroke",
    "multiple sclerosis", "parkinson", "alzheimer", "stroke",
}


def map_folder_name(name):
    """Return our class name, 'ignored', or None (unknown folder)."""
    key = name.strip().lower()
    if key in FOLDER_TO_CLASS:
        return FOLDER_TO_CLASS[key]
    if key in IGNORED_FOLDERS:
        return "ignored"
    return None


def scan_folder(root):
    """Walk a folder. Returns (records, ignored_counts, unknown_counts).
    records: list of (path_str, class_name)."""
    root = Path(root)
    records, ignored, unknown = [], Counter(), Counter()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VALID_EXTENSIONS:
            continue
        mapped = map_folder_name(path.parent.name)
        if mapped in CLASSES:
            records.append((str(path), mapped))
        elif mapped == "ignored":
            ignored[path.parent.name] += 1
        else:
            unknown[path.parent.name] += 1
    return records, ignored, unknown


def scan_zip(zip_path):
    """Inspect a .zip without extracting. Same return shape as scan_folder,
    but record paths are names inside the zip."""
    records, ignored, unknown = [], Counter(), Counter()
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            p = Path(name)
            if p.suffix.lower() not in VALID_EXTENSIONS:
                continue
            mapped = map_folder_name(p.parent.name)
            if mapped in CLASSES:
                records.append((name, mapped))
            elif mapped == "ignored":
                ignored[p.parent.name] += 1
            else:
                unknown[p.parent.name] += 1
    return records, ignored, unknown


def print_scan_summary(records, ignored, unknown, title="Dataset"):
    counts = Counter(cls for _, cls in records)
    tumor = sum(counts[c] for c in ("glioma", "meningioma", "pituitary"))
    print(f"=== {title} ===")
    for cls in CLASSES:
        print(f"  {cls:<12}: {counts.get(cls, 0)} images")
    print(f"  {'TOTAL used':<12}: {len(records)} images")
    print(f"  Binary mapping: Tumor = {tumor} "
          f"(glioma+meningioma+pituitary), No Tumor = {counts.get('notumor', 0)}")
    for folder, n in sorted(ignored.items()):
        print(f"  [WARNING] Ignored out-of-scope class folder '{folder}': "
              f"{n} images (not part of this Tumor/No Tumor proposal)")
    for folder, n in sorted(unknown.items()):
        print(f"  [WARNING] Unknown folder '{folder}': {n} images ignored. "
              "Rename it to glioma/meningioma/notumor/pituitary if it should be used.")
    return counts
