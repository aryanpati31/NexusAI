# NexusAI — Autonomous Intelligence Platform

NexusAI is a modular AI intelligence platform built with a strict separation between a **FastAPI** backend and a **Vanilla HTML5 / CSS3 / JavaScript** frontend.

## Current Status: Phase 1 Complete (Foundation & Data Intelligence)

### Milestone 1.1 — Platform Foundation
- FastAPI backend with versioned API routing (`/api/v1`), Pydantic Settings configuration, structured logging, global JSON exception handling, CORS middleware, and `/api/v1/health` diagnostics.
- Responsive dark-theme SaaS frontend shell built with HTML5, CSS3, and Vanilla ES Modules, featuring sidebar navigation, live backend connection status, Platform Overview dashboard, and upcoming AI module placeholders.

### Milestone 1.2 — Data Intelligence
- **CSV Dataset Upload & Validation:** Drag-and-drop or file-picker CSV upload with streaming size limits (`25` MB default), `.csv` extension enforcement, null-byte rejection, UUID-keyed local storage (`LocalDatasetStore`), SHA-256 hashing, and automatic rollback on malformed CSVs.
- **Dataset Management:** List uploaded datasets ordered newest first, inspect metadata, and delete datasets with inline confirmation.
- **10-Row Dataset Preview:** Horizontally scrollable preview table for wide CSVs with XSS-safe HTML escaping and clear `null` badges for missing cells.
- **Statistical & Visual Profiling (`DataIntelligenceService`):**
  - Row/column counts, duplicate row detection, and deep memory usage.
  - Logical type inference (`numeric`, `categorical`, `datetime`, `boolean`) alongside Pandas dtypes.
  - Missing-value analysis per column and dataset-wide.
  - Numeric summary statistics (`mean`, `median`, `std`, `min`, `q25`, `q75`, `max`) and top-10 categorical value frequencies.
  - Interactive dark-theme charts powered by locally vendored **Chart.js v4.4.7** (no CDN dependency): missing-value bar chart, logical type doughnut chart, numeric histograms, and categorical frequency bar charts.

## Project Structure

- `backend/`
  - `main.py` — FastAPI application factory, CORS, and exception handlers.
  - `core/` — Environment configuration (`config.py`), logging (`logging.py`), and domain exceptions (`exceptions.py`).
  - `api/v1/` — Versioned REST routers (`health.py`, `datasets.py`, `router.py`).
  - `schemas/` — Pydantic v2 contracts (`health.py`, `dataset.py`).
  - `services/` — Pandas/NumPy data profiling logic (`data_intelligence.py`).
  - `storage/` — Secure local file storage (`file_store.py`) saving runtime files to gitignored `backend/data/uploads/`.
- `frontend/`
  - `index.html`, `css/` — Dark SaaS shell and component styling.
  - `js/` — ES modules (`config.js`, `api.js`, `charts.js`, `router.js`, `ui.js`, `main.js`, `modules/`).
  - `js/vendor/` — Locally vendored Chart.js `v4.4.7` UMD bundle and MIT `LICENSE.md`.
- `tests/` — Automated `pytest` suite (`test_health.py`, `test_file_store.py`, `test_data_intelligence.py`, `test_datasets_api.py`).

## API Endpoints (`/api/v1`)

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | Service metadata and quick links to health & docs |
| `GET /api/v1/health` | Backend health, runtime info, and 10-module status registry |
| `POST /api/v1/datasets` | Upload & validate a CSV file (`multipart/form-data`, field `file`) |
| `GET /api/v1/datasets` | List uploaded datasets ordered newest first |
| `GET /api/v1/datasets/{dataset_id}` | Retrieve metadata for a single dataset |
| `GET /api/v1/datasets/{dataset_id}/preview` | Retrieve column names and the first 10 rows |
| `GET /api/v1/datasets/{dataset_id}/profile` | Run schema, missingness, statistical, and chart profiling |
| `DELETE /api/v1/datasets/{dataset_id}` | Delete a dataset CSV and its metadata sidecar |

## Quick Start

### 1. Environment Setup (Python 3.12 + `uv`)

```powershell
# Activate the existing virtual environment
.\.venv\Scripts\Activate.ps1

# Sync / install project and dev dependencies into .venv
uv sync
```

Copy `.env.example` to `.env` if you want to override default settings:

```powershell
Copy-Item .env.example .env
```

### 2. Run the Backend API

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at:
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

### 3. Run the Frontend

Serve `frontend/` on port `5500` in a separate terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

Open http://127.0.0.1:5500 in your browser.

### 4. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

