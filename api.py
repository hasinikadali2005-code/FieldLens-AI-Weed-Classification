from __future__ import annotations

import os
import io
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from predict import (
    DEFAULT_CHECKPOINT,
    get_class_names,
    load_model,
    predict,
    select_device,
)


MAX_UPLOAD_SIZE = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"}
DEVICE_NAME = os.getenv("API_DEVICE", "auto")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_loaded = False
    try:
        device = select_device(DEVICE_NAME)
        app.state.device = device
        app.state.model = load_model(DEFAULT_CHECKPOINT, device)
        app.state.class_names = get_class_names()
        app.state.model_loaded = True
    except Exception as exc:
        raise RuntimeError(f"Unable to load the classification model: {exc}") from exc
    yield


app = FastAPI(
    title="DeepWeeds Classification API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok" if app.state.model_loaded else "degraded",
        "model_loaded": app.state.model_loaded,
        "device": str(getattr(app.state, "device", "unavailable")),
        "model": "vit_base_patch16_224",
    }


@app.post("/predict")
async def predict_image(
    image: Annotated[UploadFile, File(description="Image to classify")],
) -> dict[str, object]:
    if not image.filename:
        raise HTTPException(status_code=400, detail="An image filename is required.")
    if image.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image type. Use JPEG, PNG, WebP, BMP, or TIFF.",
        )

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=413, detail="The uploaded image exceeds the 10 MB limit.")

    temporary_path: Path | None = None
    try:
        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
            uploaded_image.verify()

        with tempfile.NamedTemporaryFile(suffix=Path(image.filename).suffix or ".img", delete=False) as temp_file:
            temp_file.write(image_bytes)
            temporary_path = Path(temp_file.name)

        probabilities = predict(temporary_path, app.state.model, app.state.device)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from None
    except Exception:
        raise HTTPException(status_code=500, detail="Image prediction failed.") from None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    predicted_class = int(probabilities.argmax().item())
    class_names = app.state.class_names
    probability_rows = [
        {
            "class_id": class_id,
            "species": class_names[class_id],
            "probability_percent": round(probability * 100, 2),
        }
        for class_id, probability in enumerate(probabilities.tolist())
    ]

    return {
        "filename": image.filename,
        "predicted_class_id": predicted_class,
        "predicted_species": class_names[predicted_class],
        "confidence_percent": round(probabilities[predicted_class].item() * 100, 2),
        "probabilities": probability_rows,
    }
