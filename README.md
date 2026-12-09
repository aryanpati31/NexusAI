<div align="center">

# ⚡ NexusAI — Autonomous Intelligence Platform

**A modular AI intelligence platform engineered with strict separation between a versioned FastAPI REST backend and a zero-CDN Vanilla HTML5 / CSS3 / JavaScript dark SaaS frontend.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_App-Launch_NexusAI-6366F1?style=for-the-badge)](https://your-nexusai-frontend-url.com)
[![API Docs](https://img.shields.io/badge/📡_Live_API-Swagger_UI-009688?style=for-the-badge)](https://your-nexusai-api-url.com/docs)
[![ReDoc](https://img.shields.io/badge/📘_API_Ref-ReDoc-0EA5E9?style=for-the-badge)](https://your-nexusai-api-url.com/redoc)

<br />

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Engine-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Profiling-150458?style=flat-square&logo=pandas&logoColor=white)
![Vanilla JS](https://img.shields.io/badge/Vanilla_JS-ES_Modules-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![Chart.js](https://img.shields.io/badge/Chart.js-v4.4.7_Vendored-FF6384?style=flat-square&logo=chartdotjs&logoColor=white)
![Status](https://img.shields.io/badge/Active_Phases-1_%26_2-22C55E?style=flat-square)

<p align="center">
  <a href="#-live-links">Live Links</a> •
  <a href="#-overview--implemented-capabilities">Capabilities</a> •
  <a href="#-roadmap">Roadmap</a> •
  <a href="#%EF%B8%8F-technology-stack">Tech Stack</a> •
  <a href="#-installation--startup">Quick Start</a> •
  <a href="#-api-endpoint-reference-apiv1">API Reference</a> •
  <a href="#%EF%B8%8F-important-limitations">Limitations</a>
</p>

</div>

---

## 🌐 Live Links

> **Note:** Replace the placeholder URLs below with your deployed frontend and backend domains.

| Service | Environment | Live Link |
| :--- | :--- | :--- |
| **NexusAI Web App** | Production / Demo | [https://your-nexusai-frontend-url.com](https://your-nexusai-frontend-url.com) |
| **FastAPI Backend** | REST API Root | [https://your-nexusai-api-url.com](https://your-nexusai-api-url.com) |
| **Swagger UI** | Interactive API Docs | [https://your-nexusai-api-url.com/docs](https://your-nexusai-api-url.com/docs) |
| **ReDoc** | API Specification | [https://your-nexusai-api-url.com/redoc](https://your-nexusai-api-url.com/redoc) |
| **Health Telemetry** | Service Status | [https://your-nexusai-api-url.com/api/v1/health](https://your-nexusai-api-url.com/api/v1/health) |

---

## 🚀 Overview & Implemented Capabilities

### 🟢 Phase 1 — Platform Foundation & Data Intelligence `ACTIVE`

* **Platform Core:** Versioned FastAPI REST API (`/api/v1`), Pydantic Settings configuration, structured logging, global JSON exception handling, CORS middleware, and `/api/v1/health` service telemetry.
* **Data Intelligence Workspace:**
  * **Hardened CSV Ingestion:** Drag-and-drop or file-picker upload with streaming size guard (`25 MB` default), `.csv` extension validation, null-byte rejection, UUID-keyed local storage (`LocalDatasetStore`), SHA-256 checksums, and automatic rollback on malformed CSVs.
  * **Dataset Management:** Listing, metadata inspection, and inline-confirmed deletion.
  * **Safe Data Preview:** Horizontally scrollable 10-row dataset preview with XSS-safe escaping and explicit null badges.
  * **Automated Profiling (`DataIntelligenceService`):** Shape, duplicate rows, memory usage, logical type inference (`numeric`, `categorical`, `datetime`, `boolean`), missing-value analysis, numeric quartiles/mean/std, top-10 categorical frequencies, and locally vendored **Chart.js v4.4.7** visualizations.

### 🟢 Phase 2 — Machine Learning Engine `ACTIVE`

* **Zero-Copy Dataset Reuse:** References Phase 1 uploaded datasets by `dataset_id` through `LocalDatasetStore` and `DataIntelligenceService.load_dataframe()` without duplicating CSVs.
* **Target Inspection & Override:** Suggests classification vs. regression automatically, flags ambiguous discrete numeric targets with explanations, supports manual task overrides, and detects unsupported datetime feature columns with warnings.
* **Leakage-Free Preprocessing (`ColumnTransformer` + `Pipeline`):** Fitted strictly on training splits (`SimpleImputer` for numeric/categorical, `StandardScaler` / `MinMaxScaler` / `None`, sparse `OneHotEncoder(handle_unknown="ignore", max_categories=50)` or `OrdinalEncoder`), plus configurable `test_size`, `random_state`, and safe stratification fallback for rare classes.
* **Evaluation & Diagnostics:**
  * **Classification:** Accuracy, weighted Precision/Recall/F1, accessible Confusion Matrix table, and normalized feature importance.
  * **Regression:** MAE, MSE, RMSE, R², Actual vs. Predicted scatter chart, and Residual scatter chart.
* **Model Persistence & Comparison:** Atomic `.tmp -> os.replace` writes (`LocalModelStore`) storing `<uuid>.joblib` first and `<uuid>.meta.json` last with SHA-256 verification on load; side-by-side comparison validated against dataset SHA-256, target column, task type, and split parameters.
* **Single & Batch Inference:** Strict feature schema, scalar type, and finite-number validation (`1–100` records) handling unseen categories safely even if the source CSV is later deleted.

---

## 🗺️ Roadmap

| Phase | Module | Status |
| :--- | :--- | :--- |
| **Phase 1** | Platform Foundation & Data Intelligence | 🟢 Active |
| **Phase 2** | Machine Learning Engine | 🟢 Active |
| **Phases 3–7** | Deep Learning, Computer Vision, NLP, Generative AI, RAG, Multi-Agent Systems, Reinforcement Learning, MLOps | ⚪ Registered Placeholders |

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic v2 / `pydantic-settings`, `python-multipart` |
| **Data & ML** | Pandas, NumPy, Scikit-learn, Joblib |
| **Frontend** | HTML5, CSS3, Vanilla ES Modules, locally vendored Chart.js v4.4.7 (MIT license in `frontend/js/vendor/LICENSE.md`, zero CDN dependencies) |
| **Tooling & Testing** | `uv`, `pytest`, `httpx`, Git |

---

## 📂 Project Structure

<details>
<summary><b>Click to expand full repository tree</b></summary>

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
