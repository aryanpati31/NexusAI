
<div align="center">

# ⚡ NexusAI — Autonomous Intelligence Platform

**A modular AI intelligence platform engineered with strict separation between a versioned FastAPI REST backend and a zero-CDN Vanilla HTML5 / CSS3 / JavaScript dark SaaS frontend.**

[![GitHub Repository](https://img.shields.io/badge/GitHub-View_Repository-181717?style=for-the-badge&logo=github)](https://github.com/aryanpati31/NexusAI)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Engine-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

<br/>

![Pandas](https://img.shields.io/badge/Pandas-Data_Profiling-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?style=flat-square&logo=numpy&logoColor=white)
![Vanilla JS](https://img.shields.io/badge/Vanilla_JS-ES_Modules-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![Chart.js](https://img.shields.io/badge/Chart.js-v4.4.7-FF6384?style=flat-square&logo=chartdotjs&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-71_Tests_Passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/Phases-1_%26_2_Completed-22C55E?style=flat-square)

<br/>

[Repository](https://github.com/aryanpati31/NexusAI) •
[Source Code](https://github.com/aryanpati31/NexusAI/tree/main) •
[Issues](https://github.com/aryanpati31/NexusAI/issues) •
[Commit History](https://github.com/aryanpati31/NexusAI/commits/main)

<br/>

<a href="#overview">Overview</a> •
<a href="#capabilities">Capabilities</a> •
<a href="#roadmap">Roadmap</a> •
<a href="#technology-stack">Tech Stack</a> •
<a href="#architecture">Architecture</a> •
<a href="#installation">Installation</a> •
<a href="#api-reference">API Reference</a>

</div>

---

<a id="overview"></a>

## 🚀 Overview

NexusAI is a modular AI intelligence platform designed to simplify structured dataset exploration and machine learning development through an interactive web application.

The platform combines a versioned **FastAPI REST backend** with a **Vanilla JavaScript frontend**, providing an integrated environment for dataset ingestion, automated profiling, machine learning model training, evaluation, comparison, persistence, and prediction.

<a id="capabilities"></a>

## ⚡ Implemented Capabilities

### 🟢 Phase 1 — Platform Foundation & Data Intelligence

- **Platform Core:** Versioned FastAPI REST API (`/api/v1`), Pydantic Settings, structured logging, global JSON exception handling, CORS middleware, and health telemetry.
- **Hardened CSV Ingestion:** Drag-and-drop and file-picker upload, 25 MB default limit, `.csv` validation, null-byte rejection, UUID-based storage, SHA-256 checksums, and malformed CSV rollback.
- **Dataset Management:** Dataset listing, metadata inspection, preview, and deletion.
- **Safe Data Preview:** 10-row preview with XSS-safe escaping and null-value badges.
- **Automated Profiling:** Dataset shape, duplicate rows, memory usage, logical type inference, missing-value analysis, numeric statistics, and categorical frequencies.
- **Interactive Visualizations:** Locally vendored Chart.js v4.4.7.

### 🟢 Phase 2 — Machine Learning Engine

- **Zero-Copy Dataset Reuse:** Uses Phase 1 datasets through `dataset_id` without duplicating CSV files.
- **Target Inspection:** Automatic classification/regression suggestions, ambiguous target detection, manual task overrides, and datetime feature warnings.
- **Leakage-Free Preprocessing:** Scikit-learn `ColumnTransformer` and `Pipeline`, `SimpleImputer`, `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`, and `OrdinalEncoder`.
- **Training Configuration:** Configurable test split, random state, and safe stratification fallback.
- **Classification Metrics:** Accuracy, weighted precision, recall, F1-score, confusion matrix, and feature importance.
- **Regression Metrics:** MAE, MSE, RMSE, R², actual-versus-predicted and residual plots.
- **Model Persistence:** Joblib artifacts, JSON metadata, atomic writes, and SHA-256 integrity verification.
- **Model Comparison:** Compatibility validation using dataset checksum, target, task, and split parameters.
- **Inference:** Single and batch prediction, strict input validation, and unseen-category handling.
- **Interactive ML Workspace:** Model training, metrics, charts, model comparison, and prediction interface.

---

<a id="roadmap"></a>

## 🗺️ Roadmap

| Phase | Module | Status |
|---|---|---|
| Phase 1 | Platform Foundation & Data Intelligence | 🟢 Completed |
| Phase 2 | Machine Learning Engine | 🟢 Completed |
| Phase 3 | Deep Learning | ⚪ Planned |
| Phase 4 | Computer Vision & NLP | ⚪ Planned |
| Phase 5 | Generative AI & RAG | ⚪ Planned |
| Phase 6 | Multi-Agent Systems | ⚪ Planned |
| Phase 7 | Reinforcement Learning & MLOps | ⚪ Planned |

*Only Phases 1 and 2 are implemented. Future phases are planned extensions.*

---

<a id="technology-stack"></a>

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| Backend | [Python 3.12](https://www.python.org/), [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/) |
| Data Processing | [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/) |
| Machine Learning | [Scikit-learn](https://scikit-learn.org/), [Joblib](https://joblib.readthedocs.io/) |
| Frontend | HTML5, CSS3, [JavaScript ES Modules](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Modules) |
| Visualization | [Chart.js 4.4.7](https://www.chartjs.org/) |
| Validation | [Pydantic](https://docs.pydantic.dev/) |
| Testing | [Pytest](https://docs.pytest.org/), [HTTPX](https://www.python-httpx.org/) |
| Package Management | [uv](https://docs.astral.sh/uv/) |
| Version Control | [Git](https://git-scm.com/), [GitHub](https://github.com/) |

---

<a id="architecture"></a>

## 🏗️ Architecture

```text
                       USER
                         |
                         v
              +----------------------+
              |   NEXUSAI FRONTEND   |
              | HTML / CSS / JS      |
              +----------------------+
                         |
                         v
              +----------------------+
              |    FASTAPI REST      |
              |      /api/v1         |
              +----------------------+
                         |
                +--------+--------+
                |                 |
                v                 v
       +----------------+ +----------------+
       | DATA           | | MACHINE        |
       | INTELLIGENCE   | | LEARNING       |
       +----------------+ +----------------+
                |                 |
                v                 v
       +----------------+ +----------------+
       | DATA PROFILING | | MODEL TRAINING |
       | & EDA          | | & EVALUATION   |
       +----------------+ +----------------+
                |                 |
                v                 v
       +----------------+ +----------------+
       | DATASET        | | MODEL          |
       | STORAGE        | | STORAGE        |
       +----------------+ +----------------+
                |                 |
                +--------+--------+
                         |
                         v
                 LOCAL FILESYSTEM
```

### Architecture Principles

- Modular backend services.
- Versioned REST API.
- Separation of routes, schemas, services, and storage.
- Reusable dataset infrastructure.
- Independent frontend workspaces.
- Persistent local dataset and model storage.
- Centralized configuration and exception handling.

---

<a id="project-structure"></a>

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
│   ├── api/
│   │   └── v1/
│   ├── schemas/
│   ├── services/
│   ├── storage/
│   └── data/
│       ├── uploads/
│       └── models/
│
├── frontend/
│   ├── index.html
│   ├── css/
│   └── js/
│       ├── api.js
│       ├── charts.js
│       ├── config.js
│       ├── main.js
│       ├── router.js
│       ├── ui.js
│       ├── modules/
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

<a id="algorithms"></a>

## 🤖 Supported Machine Learning Algorithms

| Task | Algorithm ID | Algorithm |
|---|---|---|
| Classification | `logistic_regression` | Logistic Regression |
| Classification | `decision_tree_classifier` | Decision Tree Classifier |
| Classification | `random_forest_classifier` | Random Forest Classifier |
| Classification | `knn_classifier` | K-Nearest Neighbors |
| Regression | `linear_regression` | Linear Regression |
| Regression | `decision_tree_regressor` | Decision Tree Regressor |
| Regression | `random_forest_regressor` | Random Forest Regressor |

---

<a id="installation"></a>

## ⚙️ Installation & Startup

### Prerequisites

- Python 3.12
- Git
- uv package manager

### 1. Clone Repository

```bash
git clone https://github.com/aryanpati31/NexusAI.git
cd NexusAI
```

### 2. Create Virtual Environment

```powershell
uv venv --python 3.12
```

### 3. Activate Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
uv sync
```

### 5. Configure Environment

```powershell
Copy-Item .env.example .env
```

### 6. Start Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

**Local Backend:** http://127.0.0.1:8000

**Local Swagger UI:** http://127.0.0.1:8000/docs

**Local ReDoc:** http://127.0.0.1:8000/redoc

### 7. Start Frontend

Open another terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

**Local Application:** http://127.0.0.1:5500

> These localhost links work only on a computer where NexusAI is running. They are not public deployment links.

---

<a id="workflow"></a>

## 📊 Application Workflow

### Data Intelligence

1. Open the Data Intelligence workspace.
2. Upload a CSV dataset.
3. Inspect the dataset preview.
4. Review missing values and statistical summaries.
5. Explore generated charts and profiles.

### Machine Learning

1. Open the Machine Learning workspace.
2. Select an uploaded dataset.
3. Inspect and select the target column.
4. Choose classification or regression.
5. Configure preprocessing and feature selection.
6. Select an algorithm.
7. Configure the training/testing split.
8. Train and save the model.
9. Review evaluation metrics and visualizations.
10. Compare saved models.
11. Generate predictions.

---

<a id="api-reference"></a>

## 📡 API Endpoint Reference

All application endpoints are organized under `/api/v1`.

### System & Dataset APIs

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service metadata |
| GET | `/api/v1/health` | Backend health |
| POST | `/api/v1/datasets` | Upload CSV |
| GET | `/api/v1/datasets` | List datasets |
| GET | `/api/v1/datasets/{dataset_id}` | Dataset metadata |
| GET | `/api/v1/datasets/{dataset_id}/preview` | Dataset preview |
| GET | `/api/v1/datasets/{dataset_id}/profile` | Dataset profile |
| DELETE | `/api/v1/datasets/{dataset_id}` | Delete dataset |

### Machine Learning APIs

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/ml/algorithms` | List algorithms |
| POST | `/api/v1/ml/inspect-target` | Inspect target |
| POST | `/api/v1/ml/train` | Train model |
| GET | `/api/v1/ml/models` | List saved models |
| GET | `/api/v1/ml/models/{model_id}` | Model details |
| POST | `/api/v1/ml/models/{model_id}/predict` | Generate predictions |
| POST | `/api/v1/ml/compare` | Compare models |
| DELETE | `/api/v1/ml/models/{model_id}` | Delete model |

**Interactive API Documentation:** Available locally at `/docs` after starting the backend.

---

<a id="testing"></a>

## 🧪 Testing

NexusAI uses Pytest and HTTPX for automated testing.

Run the complete test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

**Latest verified result: 71 tests passed.**

Test coverage includes:

- Backend health and configuration.
- Dataset storage and validation.
- Data profiling.
- Dataset API endpoints.
- Machine learning preprocessing.
- Classification and regression.
- Model evaluation.
- Model persistence.
- Prediction and inference APIs.

---

<a id="limitations"></a>

## ⚠️ Important Limitations

- Only CSV datasets are currently supported.
- The platform focuses on structured tabular data.
- Dataset and model persistence use the local filesystem.
- Profiling and training are synchronous operations.
- Datetime feature columns are detected and excluded with warnings.
- Default CSV upload limit is 25 MB.
- The API supports batches of up to 100 prediction records.
- Future roadmap modules are not implemented.
- Public production deployment is not currently configured.

---

<a id="future-scope"></a>

## 🔮 Future Scope

Potential future extensions:

- Deep Learning.
- Computer Vision.
- Natural Language Processing.
- Generative AI.
- Retrieval-Augmented Generation (RAG).
- Multi-Agent Systems.
- Reinforcement Learning.
- MLOps and Model Monitoring.

---

<a id="author"></a>

## 👨‍💻 Author

<div align="center">

### Aryan Pati

**B.Tech — National Institute of Technology, Rourkela**

[![GitHub](https://img.shields.io/badge/GitHub-aryanpati31-181717?style=for-the-badge&logo=github)](https://github.com/aryanpati31)

[View GitHub Profile](https://github.com/aryanpati31) •
[View NexusAI Repository](https://github.com/aryanpati31/NexusAI)

<br/>

*Built with Python, Machine Learning, and a focus on modular AI engineering.*

</div>
