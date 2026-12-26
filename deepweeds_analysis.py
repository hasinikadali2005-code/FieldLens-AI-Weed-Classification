from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LABELS_PATH = ROOT / "dataset" / "archive (1)" / "labels" / "labels.csv"
IMAGES_DIR = ROOT / "dataset" / "archive (1)" / "images"


def load_dataset():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Labels file not found: {LABELS_PATH}")
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}")

    rows = []
    with LABELS_PATH.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "filename": row["Filename"].strip(),
                "label": int(row["Label"]),
                "species": row["Species"].strip(),
            })
    return rows


def main():
    rows = load_dataset()

    total_images = len(rows)
    class_counts = Counter(row["label"] for row in rows)
    species_by_label = {row["label"]: row["species"] for row in rows}

    missing_files = []
    for row in rows:
        image_path = IMAGES_DIR / row["filename"]
        if not image_path.exists():
            missing_files.append(row["filename"])

    print("DeepWeeds dataset analysis")
    print("=" * 32)
    print(f"Total labeled images: {total_images}")
    print(f"Number of classes: {len(class_counts)}")
    print()
    print("Images per class:")
    for label in sorted(class_counts):
        species = species_by_label[label]
        count = class_counts[label]
        print(f"  Class {label}: {species} -> {count} images")

    print()
    print(f"Missing image files: {len(missing_files)}")
    if missing_files:
        for filename in missing_files[:20]:
            print(f"  - {filename}")
        if len(missing_files) > 20:
            print(f"  ... and {len(missing_files) - 20} more")
    else:
        print("  None")


if __name__ == "__main__":
    main()
