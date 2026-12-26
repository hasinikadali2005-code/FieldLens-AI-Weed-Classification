# FieldLens

FieldLens is a local weed-image classification project. Its React web interface sends an image to a FastAPI service, which runs a nine-class Vision Transformer (ViT-B/16) model and returns the predicted class and probabilities. The nine classes are eight target weeds and a `Negative` class.

## Current implementation

- **Web app:** React, Vite, and Lucide icons. The dashboard summarizes browser-saved predictions; the identify view supports image selection, drag-and-drop, and camera capture; the history and weed guide provide local records and general species notes.
- **API and inference:** FastAPI exposes `/health` and `/predict`. It validates image type and size, loads the checkpoint at service startup, and uses CUDA when available or CPU otherwise. The frontend currently calls `http://127.0.0.1:8000/predict`.
- **Model:** `timm`'s ViT-Base/16 (`vit_base_patch16_224`): 224 x 224 RGB inputs are split into 16 x 16 patches and passed through the base transformer encoder; its classifier is replaced by a nine-output linear layer. Inputs use ImageNet mean and standard deviation. Training applies random resized crops, horizontal flips, rotations, and color jitter. The classes are Chinee apple, Lantana, Parkinsonia, Parthenium, Prickly acacia, Rubber vine, Siam weed, Snake weed, and Negative.
- **Training and evaluation:** The DeepWeeds loader reads the supplied label and fold CSVs, checks for overlap between selected splits, and uses class-weighted cross-entropy. Training uses AdamW, cosine learning-rate decay, and validation-accuracy-based early stopping. It saves the best checkpoint, training history, and test metrics.
- **Additional tools:** Scripts analyze and visualize the DeepWeeds labels, evaluate labeled external image folders, and collect licensed candidate image metadata/images from iNaturalist.

## Implemented features and planned improvements

### Implemented

- Nine-class image prediction through the local API, including per-class probabilities.
- Browser-based image input, prediction dashboard, local-storage history, and species guide.
- ViT-B/16 training, checkpoint loading, fold-based evaluation, and CSV/JSON/PNG report generation.
- External-image evaluation and an iNaturalist collection script.

### Potential future improvements (not implemented)

- Make the frontend API address configurable and show live API/model availability.
- Add automated tests and a repeatable evaluation command for the full workflow.
- Calibrate confidence and assess rejection of unfamiliar images before field use.
- Document a supported deployment setup and restrict API CORS origins for deployment.
- Provide a documented, versioned way to obtain model weights and the image dataset without committing large files.

Predictions and confidence are not a confirmed species identification or treatment recommendation. Verify uncertain or high-consequence results with local agricultural or biosecurity advice.

## Repository contents and data policy

The repository is prepared to include:

- Root Python source: `api.py`, `collect_external_images.py`, `deepweeds_analysis.py`, `deepweeds_plot.py`, `deepweeds_sample_grid.py`, `deepweeds_vit_preprocess.py`, `deepweeds_vit_train.py`, `evaluate_external.py`, and `predict.py`.
- Frontend source and configuration: `frontend/src/`, `frontend/index.html`, `frontend/package.json`, `frontend/package-lock.json`, and `frontend/vite.config.js`.
- Dependency manifests: `requirements.txt` and the frontend npm manifests.
- DeepWeeds labels and split CSVs under `dataset/archive (1)/labels/`.
- Existing compact reports: training history, test metrics, per-class results, confusion matrices, the class-distribution chart, aggregate external evaluation reports, and the iNaturalist availability summary in `DeepWeeds_Training_Reports/` and `results/`.
- This README and `.gitignore`.

The ignore rules exclude dataset images, downloaded external image folders, dataset/archive bundles, model checkpoints and weights (including the files in `checkpoints/` and `DeepWeeds_Training_Reports/`), Python virtual environments/caches, frontend `node_modules` and build output, temporary files, common credential/private-key files, and optional row-level third-party metadata. No files are deleted by these rules. The DeepWeeds label/split CSVs and aggregate evaluation reports remain eligible for inclusion.

### Dataset attribution and external metadata

The included DeepWeeds label and fold CSVs come from the [upstream DeepWeeds project](https://github.com/AlexOlsen/DeepWeeds), which identifies its source code, images, and annotations as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the dataset to Olsen et al., “DeepWeeds: A Multiclass Weed Species Image Dataset for Deep Learning,” *Scientific Reports* 9, 2058 (2019), [doi:10.1038/s41598-018-38343-3](https://doi.org/10.1038/s41598-018-38343-3). This project does not include the DeepWeeds images. This attribution applies to the upstream dataset, not as a license for this project's code; no overall code license has been selected.

The optional iNaturalist metadata CSV contains observation/photo URLs, attribution strings, and a mixture of CC0, CC BY, and CC BY-SA records. It is intentionally excluded from staging; the aggregate availability summary is retained, and the current report says no iNaturalist images were downloaded. The individual licenses and attribution must be reviewed for any future use of records or photos.

The row-level external prediction CSV is also excluded: the corresponding external images are not included and their source/licensing provenance is not documented. Aggregate per-class results and the confusion matrix are retained instead.

## Setup

Use Python 3.10 or newer and Node.js with npm. Install PyTorch and torchvision using the appropriate command for your CPU/CUDA platform if the default package index does not provide the desired build.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cd frontend
npm ci
```

### Dataset and model files

The dataset images and trained model weights are intentionally not stored in this repository. Obtain the DeepWeeds images separately and place them under `dataset/archive (1)/images/`, matching the filenames in the included label CSVs. Training also downloads the selected pretrained `timm` weights when needed.

Run training from the repository root after placing the dataset. If the setup commands were run in the same terminal and it is still in `frontend`, first run `cd ..`.

```powershell
python deepweeds_vit_train.py --fold-index 0 --batch-size 16 --epochs 10 --save-dir results
```

The command writes `results/deepweeds_vitb16_best.pt` and evaluation artifacts. The API uses `checkpoints/deepweeds_vitb16_best.pt` by default; copy the trained checkpoint there. The prediction CLI can instead be given another checkpoint with `--checkpoint`. Checkpoints are ignored by Git and must be supplied locally.

```powershell
New-Item -ItemType Directory -Force checkpoints | Out-Null
Copy-Item results\deepweeds_vitb16_best.pt checkpoints\deepweeds_vitb16_best.pt
```

## Run the application

From the repository root in one terminal, start the API after putting a trained checkpoint at the default path:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the frontend from the `frontend` directory:

```powershell
cd frontend
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The API's `/health` endpoint reports whether its model loaded.

For a single-image command-line prediction:

```powershell
python predict.py path\to\image.jpg
```

## Existing evaluation reports

The saved DeepWeeds test report records **95.67% accuracy** and **94.29% macro F1** on its test split. A separate, small external evaluation report covers 56 images and records **28.57% accuracy**; it should not be interpreted as a robust estimate of field performance. The tracked iNaturalist availability summary documents candidate data availability and says that images had not been downloaded for that collection. Its row-level metadata CSV is not included.

To regenerate reports, see `deepweeds_vit_train.py`, `evaluate_external.py`, `deepweeds_analysis.py`, `deepweeds_plot.py`, and `deepweeds_sample_grid.py`. External evaluation expects an image directory with one subdirectory per class name.
