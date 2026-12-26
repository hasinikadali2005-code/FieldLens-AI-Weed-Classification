from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from predict import (
    DEFAULT_CHECKPOINT,
    get_class_names,
    load_model,
    predict,
    resolve_path,
    select_device,
)


ROOT = Path(__file__).resolve().parent
EXTERNAL_TEST_DIR = ROOT / "external_test_images"
OUTPUT_DIR = ROOT / "results" / "external_evaluation"
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve_actual_class(folder_name: str, class_names: list[str]) -> int:
    normalized_folder = normalize_name(folder_name)
    matches = [
        class_id
        for class_id, class_name in enumerate(class_names)
        if normalize_name(class_name) == normalized_folder
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Cannot map folder '{folder_name}' to exactly one class name "
            f"in {class_names}."
        )
    return matches[0]


def find_external_images(test_dir: Path) -> list[tuple[Path, int]]:
    if not test_dir.is_dir():
        raise FileNotFoundError(f"External test directory not found: {test_dir}")

    class_names = get_class_names()
    samples: list[tuple[Path, int]] = []

    folders = sorted(
        (path for path in test_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name.lower(),
    )
    if not folders:
        raise ValueError(f"No species folders found in: {test_dir}")

    for folder in folders:
        actual_class = resolve_actual_class(folder.name, class_names)
        image_paths = sorted(
            (
                path
                for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ),
            key=lambda path: path.name.lower(),
        )
        for image_path in image_paths:
            samples.append((image_path, actual_class))

    if not samples:
        raise ValueError(f"No supported images found in: {test_dir}")

    return samples


def generate_report(
    samples: list[tuple[Path, int]],
    class_names: list[str],
    model,
    device,
    output_dir: Path,
) -> dict[str, object]:
    num_classes = len(class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_class_counts = Counter(actual for _, actual in samples)
    report_rows: list[dict[str, object]] = []

    for image_path, actual_class in samples:
        probabilities = predict(image_path, model, device)
        predicted_class = int(probabilities.argmax().item())
        confidence = float(probabilities[predicted_class].item()) * 100.0
        top_indices = np.argsort(probabilities.numpy())[::-1][:3]

        top_three = []
        for rank, class_id in enumerate(top_indices, start=1):
            top_three.append(
                {
                    f"top_{rank}_class_id": int(class_id),
                    f"top_{rank}_class": class_names[int(class_id)],
                    f"top_{rank}_confidence_percent": round(
                        float(probabilities[int(class_id)].item()) * 100.0, 2
                    ),
                }
            )

        is_correct = predicted_class == actual_class
        confusion[actual_class, predicted_class] += 1
        report_rows.append(
            {
                "image": str(image_path),
                "filename": image_path.name,
                "actual_class_id": actual_class,
                "actual_class": class_names[actual_class],
                "predicted_class_id": predicted_class,
                "predicted_class": class_names[predicted_class],
                "confidence_percent": round(confidence, 2),
                "correct_incorrect": "correct" if is_correct else "incorrect",
                **top_three[0],
                **top_three[1],
                **top_three[2],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "external_evaluation_results.csv"
    fieldnames = [
        "image",
        "filename",
        "actual_class_id",
        "actual_class",
        "predicted_class_id",
        "predicted_class",
        "confidence_percent",
        "correct_incorrect",
        "top_1_class_id",
        "top_1_class",
        "top_1_confidence_percent",
        "top_2_class_id",
        "top_2_class",
        "top_2_confidence_percent",
        "top_3_class_id",
        "top_3_class",
        "top_3_confidence_percent",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)

    per_class_rows = []
    for class_id, class_name in enumerate(class_names):
        support = int(per_class_counts[class_id])
        correct = int(confusion[class_id, class_id])
        accuracy = (correct / support * 100.0) if support else None
        per_class_rows.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "correct": correct,
                "support": support,
                "accuracy_percent": round(accuracy, 2) if accuracy is not None else None,
            }
        )

    per_class_path = output_dir / "external_evaluation_per_class.csv"
    with per_class_path.open("w", newline="", encoding="utf-8") as per_class_file:
        writer = csv.DictWriter(
            per_class_file,
            fieldnames=["class_id", "class_name", "correct", "support", "accuracy_percent"],
        )
        writer.writeheader()
        writer.writerows(per_class_rows)

    confusion_path = output_dir / "external_evaluation_confusion_matrix.csv"
    with confusion_path.open("w", newline="", encoding="utf-8") as confusion_file:
        writer = csv.writer(confusion_file)
        writer.writerow(["actual\\predicted", *class_names])
        for class_id, class_name in enumerate(class_names):
            writer.writerow([class_name, *confusion[class_id].tolist()])

    negative_class_id = next(
        (
            class_id
            for class_id, class_name in enumerate(class_names)
            if normalize_name(class_name) == "negative"
        ),
        None,
    )
    target_weeds_as_negative = 0
    if negative_class_id is not None:
        target_weeds_as_negative = int(
            sum(
                confusion[class_id, negative_class_id]
                for class_id in range(num_classes)
                if class_id != negative_class_id
            )
        )

    total_correct = int(np.trace(confusion))
    total_images = len(samples)
    overall_accuracy = total_correct / total_images * 100.0

    summary = {
        "total_images": total_images,
        "total_correct": total_correct,
        "total_incorrect": total_images - total_correct,
        "overall_accuracy_percent": round(overall_accuracy, 2),
        "per_class_accuracy": per_class_rows,
        "target_weeds_incorrectly_classified_as_negative": target_weeds_as_negative,
        "report_csv": str(report_path),
        "per_class_csv": str(per_class_path),
        "confusion_matrix_csv": str(confusion_path),
    }
    summary_path = output_dir / "external_evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)

    summary["summary_json"] = str(summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate labelled external species folders with the FieldLens model."
    )
    parser.add_argument(
        "external_test_dir",
        nargs="?",
        default=str(EXTERNAL_TEST_DIR),
        help="Folder containing one species-named subfolder per class.",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Checkpoint to evaluate. Defaults to the active FieldLens checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory for CSV and JSON evaluation reports.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device.",
    )
    args = parser.parse_args()

    test_dir = resolve_path(args.external_test_dir)
    checkpoint_path = resolve_path(args.checkpoint)
    output_dir = resolve_path(args.output_dir)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    class_names = get_class_names()
    samples = find_external_images(test_dir)
    device = select_device(args.device)
    model = load_model(checkpoint_path, device)
    summary = generate_report(samples, class_names, model, device, output_dir)

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print(f"Evaluated images: {summary['total_images']}")
    print(f"Overall accuracy: {summary['overall_accuracy_percent']:.2f}%")
    print("Per-class accuracy:")
    for row in summary["per_class_accuracy"]:
        accuracy = row["accuracy_percent"]
        accuracy_text = f"{accuracy:.2f}% " if accuracy is not None else "N/A "
        print(
            f"  {row['class_name']}: {accuracy_text}"
            f"({row['correct']}/{row['support']})"
        )
    print(
        "Target weeds incorrectly classified as Negative: "
        f"{summary['target_weeds_incorrectly_classified_as_negative']}"
    )
    print(f"Results CSV: {summary['report_csv']}")
    print(f"Per-class CSV: {summary['per_class_csv']}")
    print(f"Confusion matrix CSV: {summary['confusion_matrix_csv']}")
    print(f"Summary JSON: {summary['summary_json']}")


if __name__ == "__main__":
    main()
