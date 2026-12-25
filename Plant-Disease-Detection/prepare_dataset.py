"""Prepare the PlantVillage dataset.

What this script does
  1. Locates the PlantVillage "color" images (see --source / auto-detection).
  2. Copies them to dataset/PlantVillage/<class_name>/ (skips files already copied).
  3. Checks every image and excludes corrupted / unreadable ones.
  4. Builds a stratified 70 : 15 : 15 train / validation / test split and saves
     it to dataset/splits.csv. Class labels are taken from the folder names.
  5. Writes reports/dataset_summary.json with the real counts.

Usage:  python prepare_dataset.py [--source PATH_TO_color_FOLDER]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from utils import (BASE_DIR, DATASET_DIR, IMAGE_EXTENSIONS, REPORTS_DIR,
                   SPLITS_CSV)

SEED = 42

DOWNLOAD_HELP = """
PlantVillage dataset not found.

Download it and configure it like this:
  1. Open https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
     and download / extract the archive (or: kaggle datasets download -d abdallahalidev/plantvillage-dataset).
  2. The archive contains the folders  color/, grayscale/, segmented/.
     Use the 'color' folder (one sub-folder per class).
  3. Either copy the class folders into   dataset/PlantVillage/<class_name>/
     or run:  python prepare_dataset.py --source "path/to/plantvillage dataset/color"
"""


def has_class_folders(path):
    """True if `path` contains sub-folders that hold images."""
    if not path.is_dir():
        return False
    return any(
        d.is_dir() and any(f.suffix.lower() in IMAGE_EXTENSIONS for f in d.iterdir())
        for d in path.iterdir()
    )


def find_source(cli_source):
    """Return the folder holding the class sub-folders, or None."""
    if cli_source:
        candidates = [cli_source]
    else:
        candidates = [
            DATASET_DIR,
            BASE_DIR / "plantvillage dataset" / "color",
            BASE_DIR.parent / "plantvillage dataset" / "color",
            BASE_DIR / "plantvillage-dataset" / "color",
        ]
    for c in candidates:
        c = Path(c).resolve()
        if has_class_folders(c):
            return c
        if has_class_folders(c / "color"):
            return c / "color"
    return None


def copy_dataset(source):
    if source == DATASET_DIR.resolve():
        print(f"Dataset already in place: {DATASET_DIR}")
        return
    print(f"Copying images from {source} -> {DATASET_DIR}")
    for class_dir in sorted(d for d in source.iterdir() if d.is_dir()):
        target = DATASET_DIR / class_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for f in class_dir.iterdir():
            if f.suffix.lower() in IMAGE_EXTENSIONS and not (target / f.name).exists():
                shutil.copy2(f, target / f.name)


def is_valid_image(path):
    """An image is valid if PIL can fully decode it."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.convert("RGB").load()
        return True
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", help="Folder with one sub-folder per class (the Kaggle 'color' folder)")
    args = parser.parse_args()

    source = find_source(args.source)
    if source is None:
        print(DOWNLOAD_HELP)
        sys.exit(1)
    copy_dataset(source)

    rows, corrupted = [], []
    class_dirs = sorted(d for d in DATASET_DIR.iterdir() if d.is_dir())
    for class_dir in class_dirs:
        files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
        for f in files:
            if is_valid_image(f):
                rows.append((f.relative_to(BASE_DIR).as_posix(), class_dir.name))
            else:
                corrupted.append(f.relative_to(BASE_DIR).as_posix())
        print(f"  {class_dir.name:55s} {len(files):5d} images")

    if not rows:
        print("No valid images found.")
        sys.exit(1)

    df = pd.DataFrame(rows, columns=["filepath", "label"])
    # 70 % train, then the remaining 30 % is halved into 15 % val / 15 % test.
    train_df, rest_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val_df, test_df = train_test_split(rest_df, test_size=0.50, stratify=rest_df["label"], random_state=SEED)
    train_df, val_df, test_df = (d.assign(split=s) for d, s in
                                 ((train_df, "train"), (val_df, "val"), (test_df, "test")))
    splits = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(SPLITS_CSV, index=False)

    summary = {
        "source": str(source),
        "num_classes": int(df["label"].nunique()),
        "class_names": sorted(df["label"].unique().tolist()),
        "valid_images": int(len(df)),
        "corrupted_images_excluded": corrupted,
        "split_counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "images_per_class": df["label"].value_counts().sort_index().to_dict(),
        "random_seed": SEED,
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nClasses: {summary['num_classes']}   Valid images: {len(df)}   Corrupted (excluded): {len(corrupted)}")
    print(f"Split -> train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)}")
    print(f"Saved {SPLITS_CSV} and reports/dataset_summary.json")


if __name__ == "__main__":
    main()
