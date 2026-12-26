from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
LABELS_PATH = ROOT / "dataset" / "archive (1)" / "labels" / "labels.csv"
RESULTS_DIR = ROOT / "results"
OUTPUT_PATH = RESULTS_DIR / "deepweeds_class_distribution.png"


def main():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Labels file not found: {LABELS_PATH}")

    label_to_species = {}
    counts = Counter()

    with LABELS_PATH.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = int(row["Label"])
            species = row["Species"].strip()
            label_to_species[label] = species
            counts[label] += 1

    RESULTS_DIR.mkdir(exist_ok=True)

    labels = [label_to_species[i] for i in sorted(counts)]
    values = [counts[i] for i in sorted(counts)]

    plt.figure(figsize=(12, 7))
    bars = plt.bar(labels, values, color=["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B", "#EECA3B", "#B279A2", "#FF9DA6", "#79706E"])
    plt.title("DeepWeeds Class Distribution")
    plt.xlabel("Class / Species")
    plt.ylabel("Number of images")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 20, str(value), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300)
    plt.close()

    print(f"Saved class distribution chart to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()