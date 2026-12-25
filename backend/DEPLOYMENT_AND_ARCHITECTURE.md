# E-Waste Vision – Final System Architecture & Deployment Documentation

## 1. System Architecture

E-Waste Vision consists of:
- **Frontend (`client/`):** React + Vite + TypeScript Manus UI connected via `VITE_API_BASE_URL` (`client/src/lib/api.ts`) to the FastAPI backend.
- **Backend (`backend/app/`):** FastAPI ASGI application with `lifespan`-managed model loading, SQLAlchemy ORM persistence, rule-based recycling recommendations, and admin-protected analytics.
- **ML Pipeline (`backend/ml/`):** Dataset EDA/cleaning/splitting (Phase 2), two-stage transfer learning (Phase 3), held-out evaluation, model comparison, Grad-CAM (Phase 4), and latency benchmarking (Phase 8).

## 2. Dataset & Evaluation Summary

- **Dataset (Phase 2):** `2,153` valid labeled images (`12` classes) in Roboflow YOLOv9 format (`1,507` train / `323` val / `323` test; `4` unlabeled images excluded; `0` cross-split duplicates).
- **Model Comparison (Phase 4, 1 Stage A Epoch, CPU):**
  - `mobilenet_v3_large` (**Selected**): Test Accuracy `79.88%`, Macro F1 `0.8416`, Size `16.28 MB`
  - `resnet50`: Test Accuracy `81.11%`, Macro F1 `0.8294`, Size `90.07 MB`
  - `efficientnet_b0`: Test Accuracy `75.85%`, Macro F1 `0.7772`, Size `15.75 MB`

## 3. Local Inference Benchmark (`backend/ml/benchmark.py`)

Measured locally on `100` validation images (`MobileNetV3-Large`, `cpu`, `8` threads, `torch 2.16.0+cpu`):
- **Average latency:** `24.53 ms`
- **Median (p50) latency:** `24.10 ms`
- **95th percentile (p95) latency:** `29.02 ms`
- **Checkpoint size:** `16.28 MB`

*Note: Deployed cloud latency depends on the hosting provider's vCPU allocation and differs from local benchmarks.*

## 4. Security Measures

- CORS restricted to `ALLOWED_ORIGINS` (no wildcard `*` in production).
- Admin History & Analytics endpoints require `X-Admin-API-Key` compared via `secrets.compare_digest` (fail-closed if `ADMIN_API_KEY` is unset).
- Uploaded images are validated in memory (`JPEG`/`JPG`/`PNG`, `MAX_UPLOAD_SIZE_MB`) and never stored on disk or in the database.
- `ADMIN_API_KEY` is never embedded in public frontend code.

## 5. Production Deployment Guide (Docker / Render / Railway)

1. Set environment variables using `backend/.env.production.example` (`DEBUG=False`, `ALLOWED_ORIGINS=https://<your-frontend-domain>`, `DATABASE_URL=postgresql+psycopg://...`, `ADMIN_API_KEY=<secret>`).
2. Build and run with `backend/Dockerfile` (`--workers 1` to keep a single model copy in RAM, health check on `/api/health`) or deploy via `backend/render.yaml`.
3. Set `VITE_API_BASE_URL=https://<your-backend-domain>` in the frontend host environment and run `pnpm build:static`.

## 6. Known Limitations

- **Unknown-Image Rejection:** No validated out-of-distribution (OOD) dataset was available to calibrate a rejection threshold; softmax scores are model scores across the 12 trained classes and cannot guarantee rejection of arbitrary non-e-waste images.
- **Training Regime:** Current checkpoints were trained for 1 Stage A epoch on CPU (`torch 2.16.0+cpu`); full GPU Stage A + Stage B fine-tuning can further improve accuracy.
- **Cloud Persistence:** Managed PostgreSQL (`DATABASE_URL`) is recommended for cloud hosts without persistent local disks.
