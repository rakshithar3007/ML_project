# E-Waste Vision – Backend

## 1. Project Overview

**E-Waste Vision** is an intelligent electronic waste classification and recycling guidance system. This backend service is built with FastAPI and provides a clean, modular foundation designed to support future EfficientNet-B0 image classification, recycling recommendations, and persistence layers.

## 2. Backend Architecture

```text
backend/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app factory, CORS middleware, root & router registration
│   ├── config.py            # Environment-backed Pydantic Settings configuration
│   ├── api/
│   │   └── routes/
│   │       └── health.py    # GET /api/health endpoint
│   ├── core/                # Core utilities and shared helpers (reserved)
│   ├── schemas/
│   │   └── health.py        # Pydantic response schemas
│   ├── services/            # Business logic layer (reserved)
│   ├── database/            # SQLAlchemy setup and models (reserved)
│   └── utils/               # General helper utilities (reserved)
├── ml/                      # Future EfficientNet-B0 preprocessing & inference code
├── models/                  # Future trained model weights directory
├── tests/
│   └── test_health.py       # Pytest suite using FastAPI TestClient
├── .env.example             # Sample environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

## 3. Prerequisites

- **Windows 10 / 11** with PowerShell
- **Python 3.11** (or compatible installed Python 3.11+ version)
- **pip** package manager

Verify your Python installation in PowerShell:

```powershell
python --version
```

## 4. Virtual Environment Creation

Navigate to the `backend` directory and create a virtual environment:

```powershell
cd backend
python -m venv .venv
```

Activate the virtual environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, then activate again.

## 5. Dependency Installation

With the virtual environment activated, install the backend dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Environment Configuration

Copy `.env.example` to `.env` and adjust values as needed for local development:

```powershell
Copy-Item .env.example .env
```

Supported environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `PROJECT_NAME` | `E-Waste Vision` | Project display name |
| `API_VERSION` | `1.0.0` | API semantic version |
| `DEBUG` | `False` | Enable debug mode (`True` / `False`) |
| `ALLOWED_ORIGINS` | `http://localhost:3000,...` | Comma-separated CORS allowed origins |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum image upload size in MB |
| `MODEL_PATH` | `models/efficientnet_b0_ewaste.pth` | Path for future EfficientNet-B0 weights |

## 7. How to Start the FastAPI Server

From the `backend` directory (with `.venv` activated):

```powershell
uvicorn app.main:app --reload
```

The server will listen on `http://127.0.0.1:8000` by default.

## 8. How to Access Swagger Documentation

Once the server is running, open your browser to:

- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc

## 9. How to Run Automated Tests

Run the pytest suite from the `backend` directory:

```powershell
pytest -v
```

Tests run completely offline without downloading ML weights or accessing external services.

## 10. Current Implementation Scope (Phase 1 & Phase 2)

- **Phase 1 (Backend Foundation):**
  - Modular FastAPI application structure (`app/main.py`)
  - Environment-based configuration management (`app/config.py`)
  - CORS middleware configured via `ALLOWED_ORIGINS`
  - Root (`GET /`) and health (`GET /api/health`) endpoints with Pydantic schemas
- **Phase 2 (Dataset Exploration & Preparation):**
  - Configurable dataset pipeline (`ml/config.py`)
  - Automatic dataset discovery for YOLO and class-folder layouts (`ml/discovery.py`)
  - Exploratory data analysis and charts (`ml/explore_dataset.py`)
  - Non-destructive cleaning analysis (`ml/clean_dataset.py`)
  - Stratified splitting with duplicate-leakage prevention (`ml/split_dataset.py`)
  - EfficientNet-B0 PyTorch preprocessing and lazy Dataset/DataLoader (`ml/preprocessing.py`, `ml/dataset.py`)
  - End-to-end dataset verification (`ml/verify_dataset.py`)

## 11. Dataset Preparation Pipeline (Phase 2)

### Dataset Configuration

Configure dataset parameters in `backend/.env` (or environment variables):

| Variable | Default | Description |
| --- | --- | --- |
| `DATASET_DIR` | `..` | Path to dataset root (supports YOLO `data.yaml` or class folders) |
| `OUTPUT_DIR` | `artifacts` | Output directory for EDA reports, charts, and split manifests |
| `IMAGE_SIZE` | `224` | Target EfficientNet-B0 input resolution (`224x224`) |
| `TRAIN_RATIO` | `0.70` | Training split ratio |
| `VALIDATION_RATIO` | `0.15` | Validation split ratio |
| `TEST_RATIO` | `0.15` | Testing split ratio |
| `RANDOM_SEED` | `42` | Reproducible split random seed |

### Running Phase 2 Commands (Windows PowerShell)

From the `backend` directory with `.venv` activated:

```powershell
# 1. Explore dataset and generate EDA charts & JSON/CSV reports
python -m ml.explore_dataset

# 2. Run non-destructive cleaning analysis (corrupt, unlabeled, duplicates)
python -m ml.clean_dataset

# 3. Generate stratified 70/15/15 split manifests and class_mapping.json
python -m ml.split_dataset

# 4. Verify manifests, leakage, tensor shapes, and normalization
python -m ml.verify_dataset
```

### Preprocessing Pipeline

`ml/preprocessing.py` provides torchvision transforms compatible with EfficientNet-B0 (`224x224` RGB, ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`):
- **Train:** `RandomResizedCrop(224)`, `RandomHorizontalFlip`, `RandomRotation(15)`, `ColorJitter`, `ToTensor`, `Normalize`
- **Val / Test:** Deterministic `Resize(256)`, `CenterCrop(224)`, `ToTensor`, `Normalize`

### Generated Output Files

- `backend/artifacts/dataset_analysis/`:
  - `dataset_report.json` – Dataset summary, dimensions, formats, and imbalance stats
  - `class_distribution.csv` – Per-class image counts and percentages
  - `class_distribution.png` – Class count and imbalance bar charts
  - `sample_images.png` – Representative image grid per class
  - `image_dimensions.png` – Width/height scatter, aspect ratio, and format charts
  - `duplicate_report.csv` – Exact (SHA-256) and near-duplicate (pHash) pairs
  - `cleaning_report.json` – Non-destructive cleaning findings and recommendations
- `backend/artifacts/splits/`:
  - `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`, `all_manifest.csv`
  - `class_mapping.json` – Contiguous `class_to_idx` and `idx_to_class` mapping
  - `split_report.json`, `verification_report.json`

## 12. Model Development & Training (Phase 3)

### Architecture & Transfer Learning

- **Backbone:** `torchvision.models.efficientnet_b0` with `EfficientNet_B0_Weights.IMAGENET1K_V1` pretrained weights.
- **Classifier Head:** `Dropout(p=0.2)` + `Linear(1280, num_classes)` matching `class_mapping.json`.
- **Two-Stage Transfer Learning:**
  - **Stage A (Feature Extraction):** Freezes `model.features`, trains only `model.classifier` (`lr=0.001`, default `5` epochs).
  - **Stage B (Fine-Tuning):** Unfreezes all layers with differential learning rates (`backbone_lr=0.0001`, `head_lr=0.0005`, default `20` epochs) and early stopping.
- **Class Imbalance:** Uses balanced inverse-frequency `CrossEntropyLoss` weights computed from `train_manifest.csv` only.
- **GPU & Memory Notes:** Automatically uses CUDA with Automatic Mixed Precision (AMP) when a CUDA-enabled PyTorch build is installed (designed for 4 GB VRAM GPUs like NVIDIA RTX 2050 with default `--batch-size 16` and OOM protection), and falls back cleanly to CPU otherwise.

### Training & Inference Commands (Windows PowerShell)

From the `backend` directory with `.venv` activated:

```powershell
# Start two-stage training (default batch_size=16, Stage A=5 epochs, Stage B=20 epochs)
python -m ml.train

# Resume training from last_checkpoint.pth
python -m ml.train --resume

# Run local single-image inference (top-3 predictions)
python -m ml.predict --image "path/to/image.jpg"
```

### Checkpoints & Training Reports

- **Checkpoints (`backend/models/efficientnet_b0/`):** `best_model.pth`, `last_checkpoint.pth`, `class_mapping.json`, `model_config.json`
- **Training Monitoring (`backend/artifacts/training/`):** `training_history.csv`, `loss_curve.png`, `accuracy_curve.png`, `training_report.json`

## 13. Model Evaluation, Comparison & Explainable AI (Phase 4)

### Evaluation Methodology & Metrics

- **Held-Out Test Evaluation (`ml/evaluate.py`):** Evaluates `models/efficientnet_b0/best_model.pth` on `artifacts/splits/test_manifest.csv` (`323` images). Computes overall accuracy, per-class/macro/weighted precision, recall, F1-score (`zero_division=0`), confusion matrix, parameter count, checkpoint size, average inference latency, and optional in-memory robustness perturbations.
- **Model Comparison (`ml/compare_models.py`):** Trains `mobilenet_v3_large` and `resnet50` on the identical Phase 2 splits (`train_manifest.csv` / `val_manifest.csv`) and compares them against `efficientnet_b0` on `test_manifest.csv`.
- **Grad-CAM Explainability (`ml/gradcam.py`, `ml/explain_prediction.py`):** Targets `model.features[-1]` (final convolutional block) to generate normalized JET heatmaps and overlays. *Limitation:* Grad-CAM highlights spatially correlated regions at coarse conv resolution and does not prove causal reasoning; softmax confidence is not calibrated uncertainty.

### Phase 4 Commands (Windows PowerShell)

From the `backend` directory with `.venv` activated:

```powershell
# 1. Evaluate EfficientNet-B0 on held-out test set
python -m ml.evaluate

# 2. Compare EfficientNet-B0 vs MobileNetV3-Large vs ResNet50
python -m ml.compare_models --stage-a-epochs 1 --stage-b-epochs 0

# 3. Generate Grad-CAM explanations (test examples or a single image)
python -m ml.explain_prediction
python -m ml.explain_prediction --image "path/to/image.jpg"
```

### Generated Evaluation Outputs (`backend/artifacts/evaluation/`)

- `efficientnet_b0/`: `metrics.json`, `classification_report.csv`, `confusion_matrix.png`, `classwise_metrics.png`, `evaluation_summary.md`
- `gradcam/`: `original/`, `heatmaps/`, `overlays/`, `gradcam_summary.json`
- `model_comparison.csv`, `model_comparison.png`, `final_report.md`

## 14. FastAPI Model Integration (Phase 5)

### Model Configuration

Configure the trained checkpoint and class mapping in `backend/.env` (or environment variables):

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_PATH` | `models/mobilenet_v3/best_model.pth` | Path to the trained PyTorch checkpoint |
| `CLASS_MAPPING_PATH` | `models/mobilenet_v3/class_mapping.json` | Path to the matching class mapping JSON |
| `IMAGE_SIZE` | `224` | Input resolution (`224x224`) |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum allowed upload size for `/api/predict` |

### Running & Testing the Prediction API (Windows PowerShell)

```powershell
cd backend
.\.venv\Scripts\Activate.ps1

# Start the FastAPI server (loads the model once at startup)
uvicorn app.main:app --reload
```

Open Swagger UI in your browser:
- `http://127.0.0.1:8000/docs`

Test `POST /api/predict` from PowerShell using `curl.exe`:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/predict" -F "file=@path\to\ewaste_image.jpg"
```

### API Endpoints

- `GET /` – API metadata and navigation links
- `GET /api/health` – Service health status
- `POST /api/predict` – Accepts one `JPEG`, `JPG`, or `PNG` image, validates bytes in memory, runs deterministic `224x224` ImageNet preprocessing, and returns top-3 predictions

## 15. Recycling Information & Recommendation Engine (Phase 6)

### Knowledge Base & Category Mapping

- **Knowledge Base:** `backend/app/data/recycling_knowledge.json` stores structured guidance for all `12` dataset classes defined in `CLASS_MAPPING_PATH`.
- **Service Layer:** `backend/app/services/recycling_service.py` loads and validates full coverage against `class_mapping.json` at FastAPI startup.
- **Adding a Category / Updating Sources:** Add the new class key to `recycling_knowledge.json` with all required fields (`class_name`, `display_name`, `category_description`, `common_examples`, `potentially_recoverable_materials`, `reusable_components`, `recommended_recycling_method`, `safe_handling_instructions`, `environmental_concerns`, `items_or_actions_to_avoid`, `disposal_guidance`, `source_references`) matching `class_mapping.json`.

### Recycling API Endpoints

- `GET /api/recycling-info` – List all supported categories and short descriptions.
- `GET /api/recycling-info/{class_name}` – Detailed recycling, recovery, safety, and source information for a category (returns `404` if unknown).
- `POST /api/recommendations` – Accepts `{"predicted_class": "PCB"}` and returns structured recycling and safety recommendations.

Example request (Windows PowerShell):

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/recommendations" -Method Post -ContentType "application/json" -Body '{"predicted_class": "Battery_Waste"}'
```

### Limitations

- Recommendations provide general educational guidance and safety precautions; they are not a substitute for professional recycling assessment or local municipal regulations.
- Material recovery depends on device model, age, and authorized facility capabilities.

## 16. Database Integration & Operational Analytics (Phase 7)

### Database Architecture & Configuration

- **Technology:** SQLite (`backend/data/ewaste.db`) via SQLAlchemy 2.x ORM (`app/database/connection.py`, `app/models/prediction.py`).
- **Initialization:** Tables (`prediction_history`) are created automatically on FastAPI startup via `init_db(engine)` without overwriting existing data.
- **Environment Variables (`backend/.env`):**
  - `DATABASE_URL=sqlite:///./data/ewaste.db`
  - `ADMIN_API_KEY=your-secret-admin-key` (required for History & Analytics endpoints; fails closed if unset)
- **Prediction Persistence Policy:** Every successful `POST /api/predict` call records metadata (`predicted_class`, `confidence`, `top_predictions`, `model_name`, `model_version`, `inference_time_ms`, `created_at`, `status`) without storing image binaries or file paths. If persistence fails, the endpoint rolls back and returns HTTP `500`.

### Admin-Protected History & Analytics Endpoints

Include the header `X-Admin-API-Key: <ADMIN_API_KEY>`:

- `GET /api/history` – Paginated prediction history (`page`, `page_size`, `predicted_class`, `start_date`, `end_date`)
- `GET /api/history/{prediction_id}` – Single record details (`404` if missing)
- `DELETE /api/history/{prediction_id}` – Delete a history record
- `GET /api/analytics/summary` – Total predictions, unique categories, average confidence, average latency, today's count
- `GET /api/analytics/category-distribution` – Counts and percentage shares across all 12 classes
- `GET /api/analytics/trends` – Daily and weekly prediction counts (`start_date`, `end_date`)
- `GET /api/analytics/model-performance` – Operational usage, latency, and average confidence by category

> **Important:** Operational analytics reflect production usage and model scores only—they do **not** measure supervised model accuracy, precision, recall, or F1-score (which require ground-truth labels as in Phase 4).

### SQLite Backup & PostgreSQL Migration

- **Backup (PowerShell):** `Copy-Item "backend\data\ewaste.db" "backend\data\ewaste_backup.db"`
- **PostgreSQL Migration:** Update `DATABASE_URL` to `postgresql+psycopg://user:password@host:5432/ewaste_vision` and install `psycopg[binary]`; SQLAlchemy ORM models and services are already PostgreSQL-compatible.

## 17. Planned Future Phases

- **Phase 8:** Frontend integration and end-to-end UI connection
