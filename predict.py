from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from deepweeds_vit_preprocess import build_vitb16_deepweeds_model, vit_transform


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "deepweeds_vitb16_best.pt"
LABELS_PATH = ROOT / "dataset" / "archive (1)" / "labels" / "labels.csv"
NUM_CLASSES = 9


def get_class_names(num_classes: int = NUM_CLASSES) -> list[str]:
    class_names = [str(class_id) for class_id in range(num_classes)]

    with LABELS_PATH.open("r", newline="", encoding="utf-8") as labels_file:
        for row in csv.DictReader(labels_file):
            class_id = int(row["Label"])
            if 0 <= class_id < num_classes:
                class_names[class_id] = row["Species"].strip()

    return class_names


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def select_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    return torch.device(device_name)


def load_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint must contain a 'model_state_dict' entry.")

    model = build_vitb16_deepweeds_model(pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def predict(image_path: Path, model: torch.nn.Module, device: torch.device) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    image_tensor = vit_transform(train=False)(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        return torch.softmax(model(image_tensor), dim=1)[0].cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a DeepWeeds species from one image.")
    parser.add_argument("image", type=str, help="Path to the input image.")
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Path to the trained ViT-B/16 checkpoint.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device. Defaults to CUDA when available.",
    )
    args = parser.parse_args()

    image_path = resolve_path(args.image)
    checkpoint_path = resolve_path(args.checkpoint)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not LABELS_PATH.is_file():
        raise FileNotFoundError(f"Class mapping not found: {LABELS_PATH}")

    device = select_device(args.device)
    class_names = get_class_names()
    model = load_model(checkpoint_path, device)
    probabilities = predict(image_path, model, device)
    predicted_class = int(probabilities.argmax().item())

    print(f"Device: {device}")
    print(f"Image: {image_path}")
    print(f"Predicted species: {class_names[predicted_class]}")
    print(f"Confidence: {probabilities[predicted_class].item() * 100:.2f}%")
    print("Probabilities:")
    for class_id, probability in enumerate(probabilities.tolist()):
        print(f"  {class_id}: {class_names[class_id]}: {probability * 100:.2f}%")


if __name__ == "__main__":
    main()
