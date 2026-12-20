<p align="center">
  <img src="docs/images/banner.svg" alt="Customer Churn MLOps — end-to-end MLOps project" width="100%">
</p>

<p align="center">
  <a href="https://github.com/vallomar/customer-churn-mlops/actions/workflows/ci.yml"><img src="https://github.com/vallomar/customer-churn-mlops/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/MLflow-3.x-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/DVC-data%20versioning-13ADC7?logo=dvc&logoColor=white" alt="DVC">
  <img src="https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
</p>

<p align="center">
  <b>A hands-on MLOps project that takes a customer-churn model from raw data to a versioned, registered, and served prediction API, with automated tests in CI.</b>
</p>

---

## 📌 Table of contents

- [Overview](#-overview)
- [Tech stack](#-tech-stack)
- [Architecture](#-architecture)
- [Screenshots](#-screenshots)
- [Project structure](#-project-structure)
- [Getting started](#-getting-started)
- [API reference](#-api-reference)
- [Experiment tracking & model registry](#-experiment-tracking--model-registry)
- [CI/CD](#-cicd)
- [MLOps concepts practiced](#-mlops-concepts-practiced)
- [Roadmap](#-roadmap)

---

## 🎯 Overview

Customer churn, meaning customers who cancel a subscription, is one of the most common business problems solved with machine learning. This repository is less about the model and more about **everything around it**: the engineering practices that turn a notebook experiment into a reproducible, deployable service.

The pipeline:

1. **Generates and versions the data** with a DVC stage.
2. **Trains and compares** two scikit-learn pipelines, logging every parameter, metric, and model artifact to **MLflow**.
3. **Selects the best run automatically** (highest F1-score) and **registers** it in the MLflow Model Registry under the `@champion` alias.
4. **Serves** the champion model through a **FastAPI** REST endpoint.
5. **Tests** the registered model on every push and pull request with **GitHub Actions**.

---

## 🧰 Tech stack

<p align="center">
  <a href="https://skillicons.dev"><img src="https://skillicons.dev/icons?i=python,fastapi,sklearn,sqlite,git,githubactions&theme=light" alt="Python, FastAPI, scikit-learn, SQLite, Git, GitHub Actions"></a>
</p>

| Layer | Tools | Role in the project |
|---|---|---|
| Data versioning | **DVC** | `dvc.yaml` pipeline stage that produces `data/raw/churn.csv`, tracked by hash in `dvc.lock` |
| Data & features | **pandas**, **NumPy** | Synthetic customer dataset (age, tenure, charges, support calls, contract length) |
| Modeling | **scikit-learn** | `Pipeline(StandardScaler → LogisticRegression / RandomForestClassifier)` |
| Experiment tracking | **MLflow Tracking** (SQLite backend) | Params, metrics, and model artifacts for every run |
| Model registry | **MLflow Model Registry** | `CustomerChurnModel` versions, with the `@champion` alias for production |
| Model serialization | **skops** | Secure model format used by MLflow for the logged sklearn models |
| Serving | **FastAPI**, **Pydantic**, **Uvicorn** | Typed REST API with automatic OpenAPI/Swagger docs |
| Testing | **pytest** | Smoke test that loads the champion model and checks predictions |
| CI | **GitHub Actions** | Installs dependencies and runs the test suite on push/PR to `main` |
| Version control | **Git & GitHub** | Source of truth for code, pipeline definitions, and CI |

---

## 🏗 Architecture

```mermaid
flowchart LR
    A["prepare_data.py<br/>(DVC stage)"] -->|"data/raw/churn.csv"| B["train.py"]
    B -->|"params · metrics · models"| C[("MLflow Tracking<br/>sqlite:///mlflow.db")]
    C -->|"best run by F1"| D["register_model.py"]
    D -->|"CustomerChurnModel @champion"| E[("MLflow<br/>Model Registry")]
    E -->|"models:/CustomerChurnModel@champion"| F["FastAPI<br/>POST /predict"]
    E --> G["pytest<br/>(GitHub Actions CI)"]
    U(["Client"]) -->|"JSON customer"| F
    F -->|"Will leave / Will stay"| U
```

---

## 📸 Screenshots

### MLflow: experiment runs compared
Both candidate models are logged under the `Customer-Churn-Prediction` experiment, so accuracy, precision, recall, and F1 can be compared side by side.

<p align="center"><img src="docs/images/mlflow-experiment-runs.png" alt="MLflow experiment with LogisticRegression and RandomForest runs compared on accuracy, F1, precision and recall" width="90%"></p>

### MLflow: Model Registry with the `@champion` alias
The best run is registered as `CustomerChurnModel`, and the alias `champion` points to the version that production should serve.

<p align="center"><img src="docs/images/mlflow-model-registry.png" alt="MLflow Model Registry showing CustomerChurnModel version 1 with the champion alias" width="90%"></p>

### FastAPI: interactive docs
<p align="center"><img src="docs/images/fastapi-swagger.png" alt="FastAPI Swagger UI for the Customer Churn API" width="80%"></p>

### FastAPI: a live prediction
<p align="center"><img src="docs/images/fastapi-predict.png" alt="POST /predict request and response in Swagger UI returning churn_prediction 1, Will leave" width="70%"></p>

> Screenshots come from a local run of this pipeline. Metric values can differ slightly between environments.

---

## 📂 Project structure

```text
customer-churn-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions: install deps + run pytest
├── .dvc/                       # DVC configuration
├── api/
│   └── main.py                 # FastAPI app serving the @champion model
├── data/
│   └── raw/                    # churn.csv is produced by DVC (git-ignored)
├── mlruns/                     # MLflow model artifacts
├── src/
│   ├── prepare_data.py         # Generates the churn dataset (DVC stage)
│   ├── train.py                # Trains & logs LogisticRegression and RandomForest
│   ├── register_model.py       # Registers best run and sets @champion alias
│   └── load_model.py           # Loads the champion model for a quick prediction
├── tests/
│   └── test_model.py           # Model smoke test
├── dvc.yaml                    # DVC pipeline definition
├── dvc.lock                    # DVC pipeline state (data hashes)
├── mlflow.db                   # MLflow tracking + registry backend (SQLite)
└── requirements.txt
```

---

## 🚀 Getting started

### 1. Clone and install

```bash
git clone https://github.com/vallomar/customer-churn-mlops.git
cd customer-churn-mlops

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Reproduce the data with DVC

```bash
dvc repro                        # runs the "prepare" stage → data/raw/churn.csv
```

### 3. Train and track experiments

```bash
python src/train.py
```

This trains both pipelines on an 80/20 stratified split and logs each run to MLflow.

### 4. Register the best model

```bash
python src/register_model.py
```

This picks the finished run with the highest `f1_score`, registers it as `CustomerChurnModel`, and points the `champion` alias at the new version.

### 5. Explore runs in the MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://127.0.0.1:5000
```

### 6. Serve the model

```bash
uvicorn api.main:app --reload
# API:      http://127.0.0.1:8000
# Swagger:  http://127.0.0.1:8000/docs
```

> Run commands from the repository root. The tracking URI `sqlite:///mlflow.db` is a relative path.

### 7. Run the tests

```bash
pytest -v
```

---

## 📡 API reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check: `{"message": "Customer Churn API is running"}` |
| `POST` | `/predict` | Predicts whether a customer will churn |

**Request body**

| Field | Type | Description |
|---|---|---|
| `age` | int | Customer age |
| `tenure` | int | Months as a customer |
| `monthly_charges` | float | Monthly bill amount |
| `support_calls` | int | Number of support calls |
| `contract_months` | int | Contract length (1, 12 or 24) |

**Example**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 35, "tenure": 12, "monthly_charges": 100.0, "support_calls": 5, "contract_months": 1}'
```

```json
{
  "churn_prediction": 1,
  "result": "Will leave"
}
```

---

## 🧪 Experiment tracking & model registry

| Item | Value |
|---|---|
| Tracking backend | `sqlite:///mlflow.db` |
| Experiment | `Customer-Churn-Prediction` |
| Candidate models | `LogisticRegression(max_iter=1000)`, `RandomForestClassifier(n_estimators=100)`, each behind a `StandardScaler` |
| Logged params | `algorithm`, `test_size`, `random_state`, `max_iter` / `n_estimators` |
| Logged metrics | `accuracy`, `precision`, `recall`, `f1_score` |
| Logged artifact | `churn_model` (sklearn pipeline) |
| Selection rule | Highest `f1_score` among finished runs |
| Registered model | `CustomerChurnModel` |
| Production pointer | Alias `@champion` (MLflow's modern replacement for stages) |

Because the API and tests load `models:/CustomerChurnModel@champion` rather than a run ID, **promoting a new model needs no code change**. Train, register, and the alias moves to the new version.

---

## ⚙️ CI/CD

The workflow in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every **push** and **pull request** to `main`:

1. Check out the repository.
2. Set up Python 3.11.
3. Install `requirements.txt` and `pytest`.
4. Run `pytest -v`, which loads the `@champion` model from the registry and verifies it returns a valid 0/1 prediction.

---

## 🎓 MLOps concepts practiced

- **Reproducible data**: pipeline stages and data hashes with DVC.
- **Experiment tracking**: every run's parameters, metrics, and artifacts are logged and comparable.
- **Automated model selection**: the best model is chosen by metric, not by hand.
- **Model registry and aliases**: versioned models with a `@champion` pointer decouple training from serving.
- **Model serving**: a typed REST API with request validation (Pydantic) and auto-generated docs.
- **Continuous integration**: tests run automatically to guard the model contract on every change.
- **Git workflow**: code, pipeline definitions, and CI config live together in version control.

---

## 🗺 Roadmap

- [ ] Add `train` and `register` as DVC stages so `dvc repro` runs the full pipeline
- [ ] Containerize the API with Docker
- [ ] Add API tests with FastAPI's `TestClient`
- [ ] Continuous deployment of the API after CI passes
- [ ] Model monitoring and data-drift checks
- [ ] Swap the synthetic dataset for a real churn dataset (e.g. Telco Customer Churn)

---

## 👤 Author

**Omar** · [@vallomar](https://github.com/vallomar)

If this project helped you learn something, consider giving it a ⭐
