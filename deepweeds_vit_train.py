from __future__ import annotations

import argparse
import csv
import copy
import json
import random
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deepweeds_vit_preprocess import (
    build_dataloaders,
    build_vitb16_deepweeds_model,
    build_weighted_loss,
    get_split_csvs,
    verify_no_data_leakage,
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_examples = 0
    total_correct = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_examples += labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()

    avg_loss = total_loss / max(total_examples, 1)
    avg_accuracy = total_correct / max(total_examples, 1)
    return avg_loss, avg_accuracy


def evaluate_with_predictions(model, data_loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    total_examples = 0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_examples += labels.size(0)
            for true_label, predicted_label in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
                confusion[true_label, predicted_label] += 1

    true_positive = np.diag(confusion).astype(np.float64)
    actual = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted != 0)
    recall = np.divide(true_positive, actual, out=np.zeros_like(true_positive), where=actual != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(true_positive), where=(precision + recall) != 0)
    support = actual.astype(np.int64)
    total = max(total_examples, 1)

    metrics = {
        "loss": total_loss / total,
        "accuracy": float(true_positive.sum() / total),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)) if support.sum() else 0.0,
    }
    per_class = [
        {
            "class_id": class_id,
            "precision": float(precision[class_id]),
            "recall": float(recall[class_id]),
            "f1": float(f1[class_id]),
            "support": int(support[class_id]),
        }
        for class_id in range(num_classes)
    ]
    return metrics, per_class, confusion


def get_class_names(num_classes):
    class_names = [str(class_id) for class_id in range(num_classes)]
    labels_path = Path(__file__).resolve().parent / "dataset" / "archive (1)" / "labels" / "labels.csv"
    with labels_path.open("r", newline="", encoding="utf-8") as labels_file:
        for row in csv.DictReader(labels_file):
            class_id = int(row["Label"])
            if 0 <= class_id < num_classes:
                class_names[class_id] = row["Species"].strip()
    return class_names


def save_test_results(results_dir, metrics, per_class, confusion, class_names):
    with (results_dir / "deepweeds_vitb16_test_metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    with (results_dir / "deepweeds_vitb16_per_class_results.csv").open("w", newline="", encoding="utf-8") as per_class_file:
        writer = csv.DictWriter(per_class_file, fieldnames=["class_id", "class_name", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for row in per_class:
            writer.writerow({**row, "class_name": class_names[row["class_id"]]})

    np.savetxt(results_dir / "deepweeds_vitb16_confusion_matrix.csv", confusion, fmt="%d", delimiter=",")
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xlabel="Predicted class",
        ylabel="True class",
        title="DeepWeeds ViT-B/16 Test Confusion Matrix",
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = confusion.max() / 2 if confusion.size else 0
    for row_index in range(confusion.shape[0]):
        for column_index in range(confusion.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(confusion[row_index, column_index]),
                ha="center",
                va="center",
                color="white" if confusion[row_index, column_index] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(results_dir / "deepweeds_vitb16_confusion_matrix.png", dpi=300)
    plt.close(figure)


def train_one_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_examples = 0
    total_correct = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_examples += labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

    avg_loss = total_loss / max(total_examples, 1)
    avg_accuracy = total_correct / max(total_examples, 1)
    return avg_loss, avg_accuracy


def save_history_csv(history, target_path):
    rows = [
        ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"],
    ]

    for epoch_idx in range(len(history["train_loss"])):
        rows.append(
            [
                epoch_idx + 1,
                history["train_loss"][epoch_idx],
                history["train_acc"][epoch_idx],
                history["val_loss"][epoch_idx],
                history["val_acc"][epoch_idx],
            ]
        )

    with open(target_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Train a ViT-B/16 model on the DeepWeeds dataset.")
    parser.add_argument("--fold-index", type=int, default=0, help="DeepWeeds fold index to use for train/val/test subsets.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size for training and validation.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Base learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.05, help="Weight decay for AdamW.")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device to run training on.")
    parser.add_argument("--save-dir", type=str, default="results", help="Directory where training artifacts are saved.")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze the ViT backbone and train only the classifier head.")
    parser.add_argument("--early-stopping-patience", type=int, default=3, help="Number of epochs without validation improvement before stopping.")
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0, help="Minimum improvement needed in validation accuracy to reset early stopping.")
    args = parser.parse_args()

    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    train_csvs, val_csvs, test_csvs = get_split_csvs(fold_index=args.fold_index)
    verify_no_data_leakage(train_csvs, val_csvs, test_csvs)

    train_loader, val_loader, test_loader = build_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        fold_index=args.fold_index,
    )

    model = build_vitb16_deepweeds_model(pretrained=True, num_classes=9)
    model.to(device)

    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if "head" not in name and "fc" not in name:
                param.requires_grad = False

    criterion, class_weights, class_counts = build_weighted_loss(train_csvs, num_classes=9)
    criterion = criterion.to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = save_dir / "deepweeds_vitb16_best.pt"
    history_path_json = save_dir / "deepweeds_vitb16_history.json"
    history_path_csv = save_dir / "deepweeds_vitb16_history.csv"

    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        scheduler.step()

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc + args.early_stopping_min_delta:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                "epoch": epoch,
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "class_counts": dict(sorted(class_counts.items())),
                "class_weights": class_weights.tolist(),
                "args": vars(args),
            }
        else:
            epochs_without_improvement += 1

        with open(history_path_json, "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)
        save_history_csv(history, history_path_csv)

        if epochs_without_improvement >= args.early_stopping_patience:
            print(
                f"Early stopping triggered at epoch {epoch} after {epochs_without_improvement} epochs without validation improvement."
            )
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid best checkpoint.")

    torch.save(best_state, checkpoint_path)
    model.load_state_dict(best_state["model_state_dict"])

    print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
    print(f"Saved best model checkpoint to: {checkpoint_path}")

    class_names = get_class_names(num_classes=9)
    test_metrics, per_class, confusion = evaluate_with_predictions(
        model, test_loader, criterion, device, num_classes=9
    )
    save_test_results(save_dir, test_metrics, per_class, confusion, class_names)
    print(f"Test metrics: {json.dumps(test_metrics, sort_keys=True)}")
    print(f"Saved test results to: {save_dir}")


if __name__ == "__main__":
    main()
