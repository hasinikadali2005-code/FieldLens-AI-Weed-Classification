from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parent
LABELS_PATH = ROOT / "dataset" / "archive (1)" / "labels" / "labels.csv"
IMAGES_DIR = ROOT / "dataset" / "archive (1)" / "images"
RESULTS_DIR = ROOT / "results"
OUTPUT_PATH = RESULTS_DIR / "deepweeds_sample_grid.png"


def main():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Labels file not found: {LABELS_PATH}")
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}")

    class_to_files = {}
    with LABELS_PATH.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row["Filename"].strip()
            label = int(row["Label"])
            species = row["Species"].strip()
            image_path = IMAGES_DIR / filename
            if image_path.exists():
                class_to_files.setdefault(label, []).append((species, image_path))

    sorted_labels = sorted(class_to_files)
    if len(sorted_labels) != 9:
        raise ValueError(f"Expected 9 classes, found {len(sorted_labels)}")

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    fig.suptitle("DeepWeeds Sample Images by Class", fontsize=18, y=0.98)

    for ax, label in zip(axes.flat, sorted_labels):
        species, image_path = class_to_files[label][0]
        image = Image.open(image_path)
        ax.imshow(image)
        ax.set_title(f"{label}: {species}", fontsize=10)
        ax.axis("off")

    for ax in axes.flat[len(sorted_labels):]:
        ax.axis("off")

    RESULTS_DIR.mkdir(exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved sample grid to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
