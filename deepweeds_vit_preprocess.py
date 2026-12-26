from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset" / "archive (1)"
IMAGES_DIR = DATA_DIR / "images"
LABELS_DIR = DATA_DIR / "labels"

# ViT-B/16 default preprocessing settings
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


class DeepWeedsDataset(Dataset):
    """Dataset loader for a DeepWeeds split CSV."""

    def __init__(self, csv_files, transform=None):
        self.samples = []
        for csv_file in csv_files:
            with open(csv_file, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    filename = row["Filename"].strip()
                    label = int(row["Label"])
                    image_path = IMAGES_DIR / filename
                    if image_path.exists():
                        self.samples.append((image_path, label))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def vit_transform(train: bool = False):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    IMAGE_SIZE,
                    scale=(0.8, 1.0),
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.03),
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=MEAN, std=STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )


def get_split_csvs(fold_index: int | None = None):
    train_csvs = sorted(LABELS_DIR.glob("train_subset*.csv"))
    val_csvs = sorted(LABELS_DIR.glob("val_subset*.csv"))
    test_csvs = sorted(LABELS_DIR.glob("test_subset*.csv"))

    if not train_csvs or not val_csvs or not test_csvs:
        raise FileNotFoundError(
            "Expected DeepWeeds split CSVs in the dataset labels folder. "
            "Check that train_subset*.csv, val_subset*.csv, and test_subset*.csv exist."
        )

    if fold_index is not None:
        if fold_index < 0 or fold_index >= len(train_csvs):
            raise ValueError(f"fold_index must be between 0 and {len(train_csvs)-1}")
        train_csvs = [train_csvs[fold_index]]
        val_csvs = [val_csvs[fold_index]]
        test_csvs = [test_csvs[fold_index]]

    return train_csvs, val_csvs, test_csvs


def get_split_filenames(csv_files):
    filenames = set()
    for csv_file in csv_files:
        with open(csv_file, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                filenames.add(row["Filename"].strip())
    return filenames


def verify_no_data_leakage(train_csvs, val_csvs, test_csvs):
    train_filenames = get_split_filenames(train_csvs)
    val_filenames = get_split_filenames(val_csvs)
    test_filenames = get_split_filenames(test_csvs)

    overlap_train_val = train_filenames & val_filenames
    overlap_train_test = train_filenames & test_filenames
    overlap_val_test = val_filenames & test_filenames

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise ValueError(
            "Data leakage detected across DeepWeeds splits: "
            f"train/val={len(overlap_train_val)}, train/test={len(overlap_train_test)}, val/test={len(overlap_val_test)}"
        )

    return {
        "train": len(train_filenames),
        "val": len(val_filenames),
        "test": len(test_filenames),
    }


def build_dataloaders(batch_size: int = 32, num_workers: int = 0, fold_index: int | None = 0):
    train_csvs, val_csvs, test_csvs = get_split_csvs(fold_index=fold_index)
    split_counts = verify_no_data_leakage(train_csvs, val_csvs, test_csvs)

    train_dataset = DeepWeedsDataset(train_csvs, transform=vit_transform(train=True))
    val_dataset = DeepWeedsDataset(val_csvs, transform=vit_transform(train=False))
    test_dataset = DeepWeedsDataset(test_csvs, transform=vit_transform(train=False))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader


def get_class_counts(csv_files):
    class_counts = Counter()
    for csv_file in csv_files:
        with open(csv_file, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    class_id = int(row["Label"])
                except (KeyError, TypeError, ValueError):
                    continue
                class_counts[class_id] += 1
    return class_counts


def compute_class_weights(csv_files, num_classes: int = 9):
    class_counts = get_class_counts(csv_files)
    total = sum(class_counts.values())
    weights = []

    for class_id in range(num_classes):
        count = class_counts.get(class_id, 0)
        if count == 0:
            weights.append(1.0)
        else:
            weights.append(total / (num_classes * count))

    weights = torch.tensor(weights, dtype=torch.float32)
    return weights, class_counts


def build_vitb16_deepweeds_model(pretrained: bool = True, num_classes: int = 9):
    model = timm.create_model("vit_base_patch16_224", pretrained=pretrained)

    if hasattr(model, "head") and isinstance(model.head, nn.Linear):
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
    elif hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        raise AttributeError("The selected timm ViT model does not expose a standard classifier head")

    return model


def build_weighted_loss(train_csvs, num_classes: int = 9):
    class_weights, class_counts = compute_class_weights(train_csvs, num_classes=num_classes)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    return loss_fn, class_weights, class_counts


if __name__ == "__main__":
    fold_index = 0
    train_csvs, val_csvs, test_csvs = get_split_csvs(fold_index=fold_index)
    split_counts = verify_no_data_leakage(train_csvs, val_csvs, test_csvs)

    train_loader, val_loader, test_loader = build_dataloaders(batch_size=8, fold_index=fold_index)

    images, labels = next(iter(train_loader))
    model = build_vitb16_deepweeds_model(pretrained=True, num_classes=9)
    logits = model(images)
    loss_fn, class_weights, class_counts = build_weighted_loss(train_csvs, num_classes=9)
    loss_value = loss_fn(logits, labels)

    print(f"fold_index: {fold_index}")
    print(f"train_batch_shape: {tuple(images.shape)}")
    print(f"train_batch_labels: {labels[:5].tolist()}")
    print(f"train_size: {len(train_loader.dataset)}")
    print(f"val_size: {len(val_loader.dataset)}")
    print(f"test_size: {len(test_loader.dataset)}")
    print(f"split_counts: {split_counts}")
    print(f"model_output_shape: {tuple(logits.shape)}")
    print(f"model_classes: {model.head.out_features if hasattr(model, 'head') else model.fc.out_features}")
    print(f"class_counts: {dict(sorted(class_counts.items()))}")
    print(f"class_weights: {class_weights.tolist()}")
    print(f"weighted_loss_example: {loss_value.item():.4f}")
