# NexusAI — Autonomous Intelligence Platform

NexusAI is a modular AI intelligence platform built with strict separation between a **FastAPI** REST backend and a **Vanilla HTML5 / CSS3 / JavaScript** dark SaaS frontend.

## Overview & Implemented Capabilities

### Phase 1 — Platform Foundation & Data Intelligence (`active`)
- **Platform Core:** Versioned FastAPI REST API (`/api/v1`), Pydantic Settings configuration, structured logging, global JSON exception handling, CORS middleware, and `/api/v1/health` service telemetry.
- **Data Intelligence Workspace:**
  - Drag-and-drop / file-picker CSV upload with streaming size guard (`25` MB default), `.csv` extension validation, null-byte rejection, UUID-keyed local storage (`LocalDatasetStore`), SHA-256 checksums, and automatic rollback on malformed CSVs.
  - Dataset listing, metadata inspection, and inline-confirmed deletion.
  - Horizontally scrollable 10-row dataset preview with XSS-safe escaping and explicit `null` badges.
  - Automated profiling (`DataIntelligenceService`): shape, duplicate rows, memory usage, logical type inference (`numeric`, `categorical`, `datetime`, `boolean`), missing-value analysis, numeric quartiles/mean/std, top-10 categorical frequencies, and locally vendored **Chart.js v4.4.7** visualizations.

### Phase 2 — Machine Learning Engine (`active`)
- **Zero-Copy Dataset Reuse:** References Phase 1 uploaded datasets by `dataset_id` through `LocalDatasetStore` and `DataIntelligenceService.load_dataframe()` without duplicating CSVs.
- **Target Inspection & Override:** Suggests classification vs. regression automatically, flags ambiguous discrete numeric targets with explanations, supports manual task overrides, and detects unsupported `datetime` feature columns with warnings.
- **Leakage-Free Preprocessing (`ColumnTransformer` + `Pipeline`):** Fitted strictly on training splits (`SimpleImputer` for numeric/categorical, `StandardScaler` / `MinMaxScaler` / `None`, sparse `OneHotEncoder(handle_unknown="ignore", max_categories=50)` or `OrdinalEncoder`), plus configurable `test_size`, `random_state`, and safe stratification fallback for rare classes.
- **Evaluation & Diagnostics:**
  - **Classification:** Accuracy, weighted Precision/Recall/F1, accessible Confusion Matrix table, and normalized feature importance.
  - **Regression:** MAE, MSE, RMSE, R², Actual vs. Predicted scatter chart, and Residual scatter chart.
- **Model Persistence & Comparison:** Atomic `.tmp` -> `os.replace` writes (`LocalModelStore`) storing `<uuid>.joblib` first and `<uuid>.meta.json` last with SHA-256 verification on load; side-by-side comparison validated against dataset SHA-256, target column, task type, and split parameters.
- **Single & Batch Inference:** Strict feature schema, scalar type, and finite-number validation (`1–100` records) handling unseen categories safely even if the source CSV is later deleted.

### Upcoming Roadmap (`planned`)
Phases 3–7 placeholders are registered in the platform shell: Deep Learning, Computer Vision, NLP, Generative AI, RAG, Multi-Agent Systems, Reinforcement Learning, and MLOps.

---

## Technology Stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic v2 / `pydantic-settings`, `python-multipart`
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Frontend:** HTML5, CSS3, Vanilla ES Modules, locally vendored Chart.js `v4.4.7` (MIT license in `frontend/js/vendor/LICENSE.md`, zero CDN dependencies)
- **Tooling & Testing:** `uv`, `pytest`, `httpx`, Git

---

## Project Structure

```text
NexusAI/
├── .env.example                    # Safe environment configuration template
├── .gitignore                      # Excludes .venv, .env, caches, uploads/*, and models/*
├── pyproject.toml                  # Dependencies and pytest configuration
├── README.md
├── backend/
│   ├── main.py                     # FastAPI app factory, CORS, and exception handlers
│   ├── core/                       # Settings (config.py), logging.py, exceptions.py
│   ├── api/v1/                     # health.py, datasets.py, ml.py, router.py
│   ├── schemas/                    # health.py, dataset.py, ml.py
│   ├── services/                   # data_intelligence.py, ml_engine.py
│   ├── storage/                    # file_store.py (CSV), model_store.py (.joblib + meta)
│   └── data/
│       ├── uploads/                # Gitignored runtime CSV storage (.gitkeep tracked)
│       └── models/                 # Gitignored runtime model artifacts (.gitkeep tracked)
├── frontend/
│   ├── index.html
│   ├── css/                        # variables.css, layout.css, components.css
│   └── js/
│       ├── api.js, charts.js, config.js, main.js, router.js, ui.js
│       ├── modules/                # overview.js, data_intelligence.js, ml_engine.js, placeholders.js
│       └── vendor/                 # chart.umd.min.js (v4.4.7), LICENSE.md
└── tests/
    ├── conftest.py
    ├── test_health.py
    ├── test_file_store.py
    ├── test_data_intelligence.py
    ├── test_datasets_api.py
    ├── test_model_store.py
    ├── test_ml_engine.py
    └── test_ml_api.py
```

---

## Available ML Algorithms

| Task Type | Algorithm ID | Name | Feature Importance |
| :--- | :--- | :--- | :--- |
| Classification | `logistic_regression` | Logistic Regression | Coefficient magnitude |
| Classification | `decision_tree_classifier` | Decision Tree Classifier | Tree impurity importance |
| Classification | `random_forest_classifier` | Random Forest Classifier | Tree impurity importance |
| Classification | `knn_classifier` | K-Nearest Neighbors | Not available (distance-based) |
| Regression | `linear_regression` | Linear Regression | Coefficient magnitude |
| Regression | `decision_tree_regressor` | Decision Tree Regressor | Tree impurity importance |
| Regression | `random_forest_regressor` | Random Forest Regressor | Tree impurity importance |

Hyperparameters are strictly validated against per-algorithm allowlists and bounds; unbounded parallelism (`n_jobs=-1`) is disabled (`n_jobs=1`).

---

## Installation & Startup (Windows + Python 3.12 + `uv`)

### 1. Environment Setup

```powershell
# Activate the existing Python 3.12 virtual environment
.\.venv\Scripts\Activate.ps1

# Sync runtime and dev dependencies into .venv
uv sync
```

Optionally copy `.env.example` to `.env` to override defaults:

```powershell
Copy-Item .env.example .env
```

### 2. Start the FastAPI Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs:
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

### 3. Start the Frontend Static Server

In a second PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

Open http://127.0.0.1:5500 in your browser.

---

## Dataset Upload & ML Workflow

1. Open **Data Intelligence** (`#data-intelligence`), upload a `.csv` file, and inspect the 10-row preview, missingness chart, column schema, and histograms.
2. Open **Machine Learning** (`#machine-learning`), select the uploaded dataset and target column, and review the auto-detected task type (using manual override if an integer target is ambiguous).
3. Adjust feature selection, preprocessing options, algorithm, hyperparameters, `test_size`, and `random_state`, then click **Train & Save Model**.
4. Inspect evaluation metrics, confusion matrix or actual-vs-predicted/residual scatter plots, and feature importance.
5. Check two or more compatible models in **Saved Models** to compare metrics side by side, or use the **Interactive Prediction** form on any saved model.

---

## API Endpoint Reference (`/api/v1`)

### System & Datasets
| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | Service metadata and documentation links |
| `GET /api/v1/health` | Backend health, Python runtime, and 10-module status registry |
| `POST /api/v1/datasets` | Upload & validate a CSV (`multipart/form-data`, `file`) |
| `GET /api/v1/datasets` | List uploaded datasets newest first |
| `GET /api/v1/datasets/{dataset_id}` | Retrieve dataset metadata |
| `GET /api/v1/datasets/{dataset_id}/preview` | Return column names and first 10 rows |
| `GET /api/v1/datasets/{dataset_id}/profile` | Return schema, missingness, statistics, and Chart.js data |
| `DELETE /api/v1/datasets/{dataset_id}` | Delete dataset CSV and metadata sidecar |

### Machine Learning Engine
| Method & Endpoint | Description |
| :--- | :--- |
| `GET /api/v1/ml/algorithms` | List all 7 supported algorithms and hyperparameter bounds |
| `POST /api/v1/ml/inspect-target` | Inspect target column, suggest task type, and extract feature schemas |
| `POST /api/v1/ml/train` | Train, evaluate, and persist a Scikit-learn pipeline (`201 Created`) |
| `GET /api/v1/ml/models` | List saved trained models newest first |
| `GET /api/v1/ml/models/{model_id}` | Retrieve full saved model details, metrics, and feature schema |
| `POST /api/v1/ml/models/{model_id}/predict` | Run single or batch inference (`1–100` records) |
| `POST /api/v1/ml/compare` | Validate compatibility and compare 2+ saved models |
| `DELETE /api/v1/ml/models/{model_id}` | Delete `.joblib` artifact and `.meta.json` sidecar |

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

All tests use isolated `pytest` temporary directories (`tmp_path`) and never modify `backend/data/uploads/` or `backend/data/models/`.

---

## Important Limitations

- **Synchronous Training & Profiling:** CSV profiling and ML model training run synchronously in FastAPI's threadpool (guarded by `max_upload_size_mb=25`, `max_profile_rows=100_000`, `max_profile_columns=200`, `max_train_rows=50_000` default / `100_000` max, and `max_ohe_categories=50`).
- **Tabular CSV Scope:** Only `.csv` files are supported; `date`/`datetime` feature columns are detected and excluded with warnings in Phase 2 rather than auto-engineered.
- **Local Filesystem Persistence:** Datasets and `.joblib` models are stored locally on disk until database/object-storage integration in a later phase. Never load untrusted `.joblib` files from external sources.
- **Single-Record Prediction Form in UI:** The UI prediction form submits one record at a time, while `POST /api/v1/ml/models/{model_id}/predict` supports batches up to `100` records.
