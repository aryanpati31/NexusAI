 <div align="center">

# ⚡ NexusAI — Autonomous Intelligence Platform

**A modular AI intelligence platform engineered with strict separation between a versioned FastAPI REST backend and a zero-CDN Vanilla HTML5 / CSS3 / JavaScript dark SaaS frontend.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_App-Launch_NexusAI-6366F1?style=for-the-badge)](https://nexusai-frontend-isd7.onrender.com/)

[![API Docs](https://img.shields.io/badge/📡_Live_API-Swagger_UI-009688?style=for-the-badge)](https://nexusai-yqgk.onrender.com/docs)
[![ReDoc](https://img.shields.io/badge/📘_API_Ref-ReDoc-0EA5E9?style=for-the-badge)](https://nexusai-yqgk.onrender.com/redoc)
[![GitHub](https://img.shields.io/badge/GitHub-Source_Code-181717?style=for-the-badge&logo=github)](https://github.com/aryanpati31/NexusAI)

<br />

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Engine-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Profiling-150458?style=flat-square&logo=pandas&logoColor=white)
![Vanilla JS](https://img.shields.io/badge/Vanilla_JS-ES_Modules-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![Chart.js](https://img.shields.io/badge/Chart.js-v4.4.7_Vendored-FF6384?style=flat-square&logo=chartdotjs&logoColor=white)
![Status](https://img.shields.io/badge/Completed_Phases-1_%26_2-22C55E?style=flat-square)

<p align="center">
  <a href="#-live-links">Live Links</a> •
  <a href="#-overview--implemented-capabilities">Capabilities</a> •
  <a href="#-roadmap">Roadmap</a> •
  <a href="#️-technology-stack">Tech Stack</a> •
  <a href="#-installation--startup">Quick Start</a> •
  <a href="#-api-endpoint-reference">API Reference</a> •
  <a href="#️-important-limitations">Limitations</a>
</p>

</div>

---

## 🌐 Live Links

| Service | Environment | Live Link |
| :--- | :--- | :--- |
| **NexusAI Web App** | Production / Demo | [Launch Application](https://nexusai-frontend-isd7.onrender.com/) |
| **FastAPI Backend** | REST API Root | [Open Backend](https://nexusai-yqgk.onrender.com/) |
| **Swagger UI** | Interactive API Docs | [Explore API](https://nexusai-yqgk.onrender.com/docs) |
| **ReDoc** | API Specification | [View API Reference](https://nexusai-yqgk.onrender.com/redoc) |
| **Health Telemetry** | Service Status | [Check API Health](https://nexusai-yqgk.onrender.com/api/v1/health) |
| **GitHub Repository** | Source Code | [View Repository](https://github.com/aryanpati31/NexusAI) |

---

## 🚀 Overview & Implemented Capabilities

### 🟢 Phase 1 — Platform Foundation & Data Intelligence `COMPLETED`

- **Platform Core:** Versioned FastAPI REST API (`/api/v1`), Pydantic Settings configuration, structured logging, global JSON exception handling, CORS middleware, and `/api/v1/health` service telemetry.

- **Data Intelligence Workspace:**
  - **Hardened CSV Ingestion:** Drag-and-drop or file-picker upload with a configurable 25 MB default size limit, `.csv` extension validation, null-byte rejection, UUID-keyed local storage (`LocalDatasetStore`), SHA-256 checksums, and automatic rollback on malformed CSVs.
  - **Dataset Management:** Listing, metadata inspection, and inline-confirmed deletion.
  - **Safe Data Preview:** Horizontally scrollable 10-row dataset preview with XSS-safe escaping and explicit null badges.
  - **Automated Profiling (`DataIntelligenceService`):** Shape, duplicate rows, memory usage, logical type inference (`numeric`, `categorical`, `datetime`, `boolean`), missing-value analysis, numeric quartiles/mean/std, top-10 categorical frequencies, and locally vendored Chart.js v4.4.7 visualizations.

### 🟢 Phase 2 — Machine Learning Engine `COMPLETED`

- **Zero-Copy Dataset Reuse:** References Phase 1 uploaded datasets by `dataset_id` through `LocalDatasetStore` and `DataIntelligenceService.load_dataframe()` without duplicating CSVs.

- **Target Inspection & Override:** Suggests classification vs. regression automatically, flags ambiguous discrete numeric targets with explanations, supports manual task overrides, and detects unsupported datetime feature columns with warnings.

- **Leakage-Free Preprocessing (`ColumnTransformer` + `Pipeline`):** Fitted strictly on training splits using `SimpleImputer` for numeric/categorical features, `StandardScaler` / `MinMaxScaler` / `None`, sparse `OneHotEncoder(handle_unknown="ignore", max_categories=50)` or `OrdinalEncoder`, plus configurable `test_size`, `random_state`, and safe stratification fallback for rare classes.

- **Classification Algorithms:**
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier
  - K-Nearest Neighbors (KNN)

- **Regression Algorithms:**
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor

- **Evaluation & Diagnostics:**
  - **Classification:** Accuracy, weighted Precision/Recall/F1, accessible Confusion Matrix table, and normalized feature importance.
  - **Regression:** MAE, MSE, RMSE, R², Actual vs. Predicted scatter chart, and Residual scatter chart.

- **Model Persistence & Comparison:** Atomic `.tmp → os.replace` writes (`LocalModelStore`) storing UUID-keyed `.joblib` and `.meta.json` artifacts with SHA-256 verification on load. Side-by-side comparison is validated against dataset SHA-256, target column, task type, and split parameters.

- **Single & Batch Inference:** Strict feature schema, scalar type, and finite-number validation (1–100 records), handling unseen categories safely even if the source CSV is later deleted.

---

## 🗺️ Roadmap

| Phase | Module | Status |
| :--- | :--- | :--- |
| **Phase 1** | Platform Foundation & Data Intelligence | 🟢 Completed |
| **Phase 2** | Machine Learning Engine | 🟢 Completed |
| **Phase 3** | Deep Learning & Computer Vision | ⚪ Planned |
| **Phase 4** | NLP, Generative AI & RAG | ⚪ Planned |
| **Phase 5** | Multi-Agent Systems | ⚪ Planned |
| **Phase 6** | Reinforcement Learning | ⚪ Planned |
| **Phase 7** | Evaluation & MLOps | ⚪ Planned |

*The current public application implements Phase 1 and Phase 2. Future modules are not part of the deployed application.*

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, `python-multipart` |
| **Data & ML** | Pandas, NumPy, Scikit-learn, Joblib |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript ES Modules |
| **Visualizations** | Locally vendored Chart.js v4.4.7 |
| **Tooling & Testing** | `uv`, `pytest`, `httpx`, Git |
| **Deployment** | Render Static Site and Render Web Service |

---

## 🏗️ System Architecture

```text
                   USER
                    |
                    v
          NEXUSAI WEB DASHBOARD
          HTML / CSS / JavaScript
                    |
                    v
               REST API
                    |
                    v
             FASTAPI BACKEND
                    |
             +------+------+
             |             |
             v             v
       DATA INTELLIGENCE  ML ENGINE
             |             |
             v             v
        DATA PROFILING  MODEL TRAINING
          AND EDA       AND EVALUATION
             |             |
             +------+------+
                    |
                    v
             RESULTS & INSIGHTS
                    |
                    v
              WEB DASHBOARD
```

---

## 📂 Project Structure

<details>
<summary><b>Click to expand repository structure</b></summary>

```text
NexusAI/
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
│
├── backend/
│   ├── main.py
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── exceptions.py
│   │
│   ├── api/
│   │   └── v1/
│   │       ├── health.py
│   │       ├── datasets.py
│   │       ├── ml.py
│   │       └── router.py
│   │
│   ├── schemas/
│   │   ├── health.py
│   │   ├── dataset.py
│   │   └── ml.py
│   │
│   ├── services/
│   │   ├── data_intelligence.py
│   │   └── ml_engine.py
│   │
│   ├── storage/
│   │   ├── file_store.py
│   │   └── model_store.py
│   │
│   └── data/
│       ├── uploads/
│       └── models/
│
├── frontend/
│   ├── index.html
│   ├── css/
│   │   ├── variables.css
│   │   ├── layout.css
│   │   └── components.css
│   │
│   └── js/
│       ├── api.js
│       ├── charts.js
│       ├── config.js
│       ├── main.js
│       ├── router.js
│       ├── ui.js
│       │
│       ├── modules/
│       │   ├── overview.js
│       │   ├── data_intelligence.js
│       │   ├── ml_engine.js
│       │   └── placeholders.js
│       │
│       └── vendor/
│           ├── chart.umd.min.js
│           └── LICENSE.md
│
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

</details>

---

## ⚙️ Installation & Startup

### Prerequisites

- Python 3.12
- Git
- uv package manager

### 1. Clone the repository

```bash
git clone https://github.com/aryanpati31/NexusAI.git
cd NexusAI
```

### 2. Install dependencies

```bash
uv sync --frozen
```

### 3. Start the backend

```bash
uv run --python 3.12 uvicorn backend.main:app --reload --port 8000
```

Backend:

`http://127.0.0.1:8000`

Swagger Documentation:

`http://127.0.0.1:8000/docs`

### 4. Start the frontend

Serve the `frontend` directory using a local static development server, such as VS Code Live Server.

Open the generated local frontend URL in your browser.

---

## 📡 API Endpoint Reference

The backend exposes versioned REST endpoints under `/api/v1`.

| Category | Endpoint | Method | Purpose |
| :--- | :--- | :--- | :--- |
| System | `/api/v1/health` | GET | Health status |
| Datasets | `/api/v1/datasets` | GET | List datasets |
| Datasets | `/api/v1/datasets` | POST | Upload CSV |
| Datasets | `/api/v1/datasets/{id}` | GET | Dataset details |
| Datasets | `/api/v1/datasets/{id}` | DELETE | Delete dataset |
| Datasets | `/api/v1/datasets/{id}/preview` | GET | Preview dataset |
| Datasets | `/api/v1/datasets/{id}/profile` | GET | Profile dataset |
| ML | `/api/v1/ml/algorithms` | GET | List algorithms |
| ML | `/api/v1/ml/inspect` | POST | Inspect target |
| ML | `/api/v1/ml/train` | POST | Train model |
| ML | `/api/v1/ml/models` | GET | List trained models |
| ML | `/api/v1/ml/models/{id}` | GET | Model details |
| ML | `/api/v1/ml/models/{id}` | DELETE | Delete model |
| ML | `/api/v1/ml/predict` | POST | Generate predictions |
| ML | `/api/v1/ml/compare` | POST | Compare models |

For complete request schemas, parameters, and responses:

**[Open Interactive Swagger Documentation](https://nexusai-yqgk.onrender.com/docs)**

**[Open ReDoc API Reference](https://nexusai-yqgk.onrender.com/redoc)**

---

## 🧪 Testing & Verification

NexusAI includes an automated backend test suite covering its core functionality.

**Latest verified test result: 71 passed.**

Run the test suite locally:

```bash
uv run pytest
```

Additional checks:

```bash
git diff --check
```

---

## ☁️ Deployment

NexusAI is deployed using Render.

| Component | Deployment |
| :--- | :--- |
| Frontend | Render Static Site |
| Backend | Render Web Service |
| Runtime | Python 3.12 |
| Backend Server | Uvicorn |
| API Communication | HTTPS |
| CORS | Configured for production frontend |

Production endpoints:

- [NexusAI Frontend](https://nexusai-frontend-isd7.onrender.com/)
- [NexusAI Backend](https://nexusai-yqgk.onrender.com/)
- [API Health](https://nexusai-yqgk.onrender.com/api/v1/health)

---

## ⚠️ Important Limitations

- **Free Hosting:** Render free services may spin down after inactivity, causing slower initial requests.
- **Local Storage:** Uploaded datasets and trained models use local filesystem storage. Files may not persist across service restarts, redeployments, or instance replacement.
- **Current Scope:** The deployed application currently supports Data Intelligence and Machine Learning workflows. Future roadmap modules are not implemented in the live application.

---

## 📊 Project Status

| Component | Status |
| :--- | :--- |
| Platform Foundation | 🟢 Completed |
| Data Intelligence | 🟢 Completed |
| Machine Learning Engine | 🟢 Completed |
| Frontend Integration | 🟢 Completed |
| Backend API Integration | 🟢 Completed |
| Production Deployment | 🟢 Completed |
| Automated Tests | 🟢 71 Passed |

---

## 👨‍💻 Author

**Aryan Pati**

B.Tech Student | AI, Machine Learning & Data Science

- GitHub: [aryanpati31](https://github.com/aryanpati31)
- Project: [NexusAI Repository](https://github.com/aryanpati31/NexusAI)
- Live Application: [Launch NexusAI](https://nexusai-frontend-isd7.onrender.com/)

---

<div align="center">

**NexusAI — Turning Data into Intelligence.**

Built with Python, FastAPI, Scikit-learn and Vanilla JavaScript.

</div>
