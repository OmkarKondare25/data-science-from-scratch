# Week 14 mini project — Experiments and CI for churn

Last week you shipped one churn model as an API. Real teams try many models, keep a record of every attempt, version the data, and let a robot run the tests on every push. This week you add those habits to the same project: **MLflow** for experiments and the model registry, **DVC** for the dataset, **pytest** for tests, and **GitHub Actions** for continuous integration (CI).

Plan week 14, course Part 7 (MLOps). It shows you work like a team engineer, not a notebook user.

**What you'll build**

```text
> python -m src.experiments
run                roc_auc  precision  recall    f1
logreg_C0.1         0.8421     0.4598  0.9011  0.6089
logreg_C1           0.8418     0.4612  0.8984  0.6095
random_forest       0.8395     0.4402  0.9171  0.5949
hist_gb             0.8312     0.4790  0.8556  0.6142
svm_rbf             0.8170     0.4655  0.8636  0.6049
Best: logreg_C0.1 (roc_auc=0.8421) -> registered churn-classifier version 1 as @champion
```

Plus: an MLflow UI listing the 5 runs, the API loading `models:/churn-classifier@champion`, a `.dvc` file tracking the CSV, 5 passing tests, and a green tick on GitHub after every push.

**Skills practised:** MLflow tracking and registry, DVC, pytest fixtures, FastAPI TestClient, ruff, GitHub Actions YAML.

**Time:** 8–10 hours.

**Key words used below**

| Term | Meaning |
| --- | --- |
| Experiment tracking | Saving the settings (params), scores (metrics) and model file of every training run so you can compare them later. |
| Run | One training attempt inside an MLflow experiment. |
| Model registry | A catalogue of named models with numbered versions and labels (aliases) like `champion`. |
| Alias | A movable label that points to one model version. Your API asks for `@champion`; you move the label to promote a new model. |
| DVC | Data Version Control: Git for big files. Git stores a tiny pointer file; the real data goes to a storage folder or cloud bucket. |
| Test | A function that checks your code does what you expect; `pytest` finds and runs them. |
| CI | Continuous integration: a server runs lint and tests automatically on every push. |
| Lint | Automatic check for code problems (unused imports, undefined names). `ruff` is a fast linter. |

---

## Setup

### 1. Install the new tools

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install "mlflow>=2.16,<3" dvc pytest httpx ruff
```

MLflow 2.x matches the code below. (MLflow 3 renamed a few arguments; if you are on it, see the errors table.)

### 2. Start from your week 13 project

Copy the week 13 code into this folder without overwriting this tutorial:

```bat
cd /d "D:\Data Science\07-mlops\practice"
robocopy w13-churn-api w14-mlflow-dvc-ci /E /XD __pycache__ docs /XF README.md TUTORIAL.md
cd w14-mlflow-dvc-ci
mkdir tests
type nul > tests\__init__.py
```

`robocopy` prints a summary table. It is fine that it says "Copied". (It returns exit code 1 on success, which cmd does not mind.)

Check that the data and model came across: `dir data models`. If `data\` is empty, follow the Kaggle download step in the week 13 tutorial (https://www.kaggle.com/datasets/blastchar/telco-customer-churn → **Download** → unzip → put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data\`).

### 3. A local .gitignore for MLflow's database

MLflow will keep its records in a file `mlflow.db`. Create **`.gitignore`** in this folder:

```text
mlflow.db
mlruns/
```

Target tree for this week (new items marked `*`):

```text
w14-mlflow-dvc-ci/
├── README.md                 <- this tutorial
├── .gitignore              *
├── pyproject.toml          *
├── requirements-api.txt
├── requirements-ci.txt     *
├── Dockerfile, .dockerignore
├── configs/config.yaml       (updated)
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv      (ignored)
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc  *
│   └── .gitignore                                *
├── .dvc/                   *
├── models/
├── src/  config.py ingest.py transform.py train.py
│         predict.py (updated)  experiments.py *
├── api/  schemas.py  main.py (updated)
├── ui/app.py
└── tests/ __init__.py conftest.py test_data.py test_model.py test_api.py  *

D:\Data Science\.github\workflows\w14-churn-ci.yml   *  (at the REPO root)
```

---

## Step 1 — Log 5 churn experiments to MLflow (params, metrics, model)

**What and why.** Without tracking, you end up with "model_final_v3_really_final.joblib" and no idea which settings made it. MLflow records each run's parameters, metrics and the model itself in one place, with a UI to compare them. You will use a local SQLite database (`sqlite:///mlflow.db`) because the model registry needs a database backend.

**File: `configs/config.yaml`** — add this `mlflow:` block at the end (keep everything from week 13):

```yaml
mlflow:
  tracking_uri: sqlite:///mlflow.db
  experiment: churn-w14
  model_name: churn-classifier
  alias: champion
  select_metric: roc_auc
```

**File: `src/experiments.py`**

```python
"""Train 5 candidate models, log each to MLflow, register the best one."""
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.config import load_config
from src.train import build_pipeline, evaluate, load_train_test, save_model

CANDIDATES = {
    "logreg_C0.1": LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced"),
    "logreg_C1": LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"),
    "random_forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "hist_gb": HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=42
    ),
    "svm_rbf": SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced",
                   random_state=42),
}


def run_experiments() -> pd.DataFrame:
    cfg = load_config()
    mcfg = cfg["mlflow"]
    threshold = cfg["model"]["threshold"]
    mlflow.set_tracking_uri(mcfg["tracking_uri"])
    mlflow.set_experiment(mcfg["experiment"])

    X_train, X_test, y_train, y_test = load_train_test(cfg)
    rows, fitted = [], {}
    for name, estimator in CANDIDATES.items():
        with mlflow.start_run(run_name=name) as run:
            pipe = build_pipeline(cfg, estimator)
            pipe.fit(X_train, y_train)
            metrics = evaluate(pipe, X_test, y_test, threshold)

            mlflow.log_param("model_name", name)
            mlflow.log_param("threshold", threshold)
            mlflow.log_params({f"est_{k}": v for k, v in estimator.get_params().items()})
            mlflow.log_metrics(metrics)
            signature = infer_signature(X_test, pipe.predict_proba(X_test)[:, 1])
            mlflow.sklearn.log_model(pipe, artifact_path="model", signature=signature)

            rows.append({"run": name, "run_id": run.info.run_id, **metrics})
            fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values(mcfg["select_metric"], ascending=False)
    best = results.iloc[0]

    # Register the best run's model and point the "champion" alias at it
    version = mlflow.register_model(f"runs:/{best['run_id']}/model", mcfg["model_name"])
    MlflowClient().set_registered_model_alias(mcfg["model_name"], mcfg["alias"], version.version)

    # Also keep a plain joblib copy for the Docker image (file mode)
    best_metrics = {k: float(best[k]) for k in ["roc_auc", "precision", "recall", "f1"]}
    save_model(fitted[best["run"]], cfg, best_metrics)

    print(results.drop(columns="run_id").to_string(index=False))
    print(
        f"Best: {best['run']} ({mcfg['select_metric']}={best[mcfg['select_metric']]}) -> "
        f"registered {mcfg['model_name']} version {version.version} as @{mcfg['alias']}"
    )
    return results


if __name__ == "__main__":
    run_experiments()
```

**How to run.**

```bat
python -m src.experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000, click the **churn-w14** experiment, tick all 5 runs and click **Compare**.

**You should see something like** the table at the top of this tutorial. The SVM run is the slowest (about a minute). MLflow may print warnings about integer columns in the signature: they are harmless.

**Quick check.** In the MLflow UI, each run has parameters, 4 metrics and a `model` folder under Artifacts. The **Models** tab lists `churn-classifier` with version 1 and the alias `@champion`. Stop the UI with Ctrl+C.

---

## Step 2 — Register the best model and load it by name in the API

**What and why.** The best model is already registered by Step 1. Now the API should ask the registry for "the current champion" instead of a hard-coded file. When a better model arrives, you move the alias and restart the API: no code change, no copying files. You will keep the file option too, because the Docker image (and next week's cloud deploy) has no access to your local `mlflow.db`. An environment variable `MODEL_SOURCE` picks the mode.

**File: `src/predict.py`** (replace `load_model`; keep `predict_one` and the `__main__` block as they were)

```python
"""Step 4: load the saved pipeline and score one customer."""
import os
from pathlib import Path

import joblib
import pandas as pd

from src.config import load_config, resolve
from src.transform import clean


def load_model(path: Path | None = None):
    """MODEL_SOURCE=registry loads models:/<name>@<alias>; anything else loads the joblib file."""
    cfg = load_config()
    if os.getenv("MODEL_SOURCE", "file") == "registry":
        import mlflow.sklearn  # imported here so the API runs without MLflow in file mode

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
        uri = f"models:/{cfg['mlflow']['model_name']}@{cfg['mlflow']['alias']}"
        return mlflow.sklearn.load_model(uri)
    return joblib.load(path or resolve(cfg["model"]["path"]))


def predict_one(model, record: dict, threshold: float) -> dict:
    X = clean(pd.DataFrame([record]))
    proba = float(model.predict_proba(X)[0, 1])
    return {
        "churn_probability": round(proba, 4),
        "will_churn": proba >= threshold,
        "threshold": threshold,
    }
```

**File: `api/main.py`** — update `lifespan` so any loading error leaves the API alive (with `/health` reporting it) instead of crashing:

```python
"""FastAPI app: GET /health and POST /predict."""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from api.schemas import CustomerFeatures, PredictionOut
from src.config import load_config
from src.predict import load_model, predict_one


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.threshold = float(os.getenv("CHURN_THRESHOLD", cfg["model"]["threshold"]))
    app.state.model_source = os.getenv("MODEL_SOURCE", "file")
    try:
        app.state.model = load_model()
    except Exception as err:  # missing file, empty registry, etc.
        print(f"Model not loaded: {err}")
        app.state.model = None
    yield


app = FastAPI(title="Churn prediction API", version="1.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": app.state.model is not None,
        "model_source": app.state.model_source,
    }


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerFeatures) -> dict:
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run python -m src.train.")
    return predict_one(app.state.model, customer.model_dump(), app.state.threshold)
```

**How to run.**

```bat
set MODEL_SOURCE=registry
uvicorn api.main:app
```

**You should see something like:** `INFO: Application startup complete.` Then http://127.0.0.1:8000/health shows:

```text
{"status":"ok","model_loaded":true,"model_source":"registry"}
```

**Quick check.** POST the example in http://127.0.0.1:8000/docs: you get a probability. Now prove the alias really controls the model: in the MLflow UI → Models → churn-classifier, the alias can be moved to another version later. Clear the variable when done: `set MODEL_SOURCE=`.

---

## Step 3 — Track the dataset with DVC

**What and why.** Git is bad at big files, and your repo deliberately ignores CSVs. But "which data trained this model?" must still be answerable. DVC stores a small `.dvc` text file in Git (with a hash of the data) and copies the real file to a *remote* storage. Anyone can then `dvc pull` the exact version. Here the remote is a folder on your D: drive; in a team it would be S3, Azure Blob or Google Drive.

**3a. Let Git see `.dvc` files inside data folders.** Your repo-root `.gitignore` ignores whole `data/` folders, which would also hide DVC's pointer file. Open `D:\Data Science\.gitignore` in VS Code and replace the single line `data/` with these three lines:

```text
**/data/*
!**/data/*.dvc
!**/data/.gitignore
```

This still ignores everything inside any `data` folder, except `.dvc` pointer files and the small `.gitignore` DVC creates. CSVs stay ignored because of the `*.csv` rule.

**3b. Initialise DVC in this project.** This project lives inside a bigger Git repo, so use `--subdir`:

```bat
cd /d "D:\Data Science\07-mlops\practice\w14-mlflow-dvc-ci"
dvc init --subdir
dvc add data/WA_Fn-UseC_-Telco-Customer-Churn.csv
mkdir D:\dvc-store
dvc remote add -d localstore D:\dvc-store
dvc push
```

**You should see something like:**

```text
Initialized DVC repository.
100% Adding...|████████████████████████████|1/1 [00:00, 10.2file/s]
To track the changes with git, run:
        git add 'data\WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc' 'data\.gitignore'
1 file pushed
```

Open `data\WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc`: it is a few lines with an `md5` hash, the size and the path. That is what goes into Git.

**Quick check.** Prove you can get the data back:

```bat
del data\WA_Fn-UseC_-Telco-Customer-Churn.csv
dvc pull
dir data
```

The CSV is back. `dvc status` should print "Data and pipelines are up to date."

---

## Step 4 — Write 5 pytest tests (schema, no nulls, prediction shape)

**What and why.** Tests catch the bugs you will introduce next month. Data tests check the input (right columns, no nulls after cleaning). Model tests check the output (shape, valid probabilities). An API test checks the whole request path. CI will not have your CSV or model (they are git-ignored), so the tests build a small **synthetic** sample in a *fixture* (a reusable test input) and train a tiny pipeline on it. The one test that needs the real file *skips* itself when the file is missing.

**File: `pyproject.toml`** (configures pytest and ruff)

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
extend-exclude = ["mlruns", ".dvc"]

[tool.ruff.lint]
select = ["E", "F"]
```

**File: `tests/conftest.py`** (fixtures shared by all test files)

```python
"""Shared fixtures: config, a synthetic Telco-like sample, and a fitted pipeline."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.train import build_pipeline
from src.transform import clean, split_xy

ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    yes_no = ["Yes", "No"]
    df = pd.DataFrame({
        "customerID": [f"C{i:04d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": rng.choice(yes_no, n),
        "Dependents": rng.choice(yes_no, n),
        "tenure": rng.integers(0, 73, n),
        "PhoneService": rng.choice(yes_no, n),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": rng.choice(yes_no, n),
        "PaymentMethod": rng.choice(
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "MonthlyCharges": rng.uniform(18, 120, n).round(2),
        "Churn": rng.choice(yes_no, n, p=[0.27, 0.73]),
    })
    for col in ADDON_COLS:
        df[col] = rng.choice(["Yes", "No", "No internet service"], n)
    # Mimic the raw CSV: TotalCharges is text and blank for new customers
    df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2).astype(str)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "
    return df


@pytest.fixture(scope="session")
def fitted_pipeline(cfg, sample_df):
    X, y = split_xy(clean(sample_df), cfg)
    return build_pipeline(cfg).fit(X, y)
```

**File: `tests/test_data.py`**

```python
import pandas as pd
import pytest

from src.config import resolve
from src.transform import clean, split_xy


def test_raw_data_schema(cfg):
    path = resolve(cfg["data"]["raw_path"])
    if not path.exists():
        pytest.skip("Raw CSV not available (expected in CI). Run dvc pull locally.")
    df = pd.read_csv(path, nrows=50)
    expected = set(cfg["features"]["numeric"] + cfg["features"]["categorical"])
    expected |= {cfg["data"]["target"], cfg["data"]["id_column"]}
    assert expected.issubset(df.columns), f"Missing: {expected - set(df.columns)}"


def test_clean_removes_nulls(cfg, sample_df):
    X, _ = split_xy(clean(sample_df), cfg)
    assert X.isna().sum().sum() == 0
    assert X["TotalCharges"].dtype.kind == "f"


def test_target_is_binary(cfg, sample_df):
    _, y = split_xy(clean(sample_df), cfg)
    assert set(y.unique()) <= {0, 1}
```

**File: `tests/test_model.py`**

```python
from src.transform import clean, split_xy


def test_prediction_shape_and_range(cfg, sample_df, fitted_pipeline):
    X, _ = split_xy(clean(sample_df), cfg)
    proba = fitted_pipeline.predict_proba(X.head(10))
    assert proba.shape == (10, 2)
    assert ((proba >= 0) & (proba <= 1)).all()
```

**File: `tests/test_api.py`**

```python
import json

from fastapi.testclient import TestClient

from api.main import app
from src.transform import clean


def test_api_predict_returns_probability(cfg, sample_df, fitted_pipeline):
    row = clean(sample_df).drop(columns=["customerID", "Churn"]).iloc[0]
    record = json.loads(row.to_json())  # converts numpy types to plain JSON types
    with TestClient(app) as client:
        app.state.model = fitted_pipeline  # use the tiny test model, not the real one
        response = client.post("/predict", json=record)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["will_churn"], bool)
```

**How to run.**

```bat
pytest -v
ruff check .
```

**You should see something like:**

```text
tests/test_api.py::test_api_predict_returns_probability PASSED      [ 20%]
tests/test_data.py::test_raw_data_schema PASSED                     [ 40%]
tests/test_data.py::test_clean_removes_nulls PASSED                 [ 60%]
tests/test_data.py::test_target_is_binary PASSED                    [ 80%]
tests/test_model.py::test_prediction_shape_and_range PASSED         [100%]
============================== 5 passed in 3.12s ==============================
All checks passed!
```

**Quick check.** Break something on purpose: in `src/transform.py` remove `.fillna(0.0)`. Run `pytest`: `test_clean_removes_nulls` should fail. Put it back. If `ruff check .` reports an issue such as `F401 imported but unused`, run `ruff check . --fix` and read what it changed.

---

## Step 5 — Add a GitHub Actions workflow running ruff + pytest on every push

**What and why.** Tests only help if they run. GitHub Actions starts a fresh Linux machine on every push, installs your requirements and runs `ruff` and `pytest`. A red cross on a commit tells you (and any reviewer) something broke. Workflow files must live in `.github/workflows/` at the **root** of the Git repo, which is `D:\Data Science`, so the workflow changes into this project folder before running.

**File: `requirements-ci.txt`** (in this project folder; only what the tests need, no MLflow)

```text
pandas
numpy
scikit-learn
joblib
pyyaml
fastapi
httpx
pytest
ruff
```

**File: `D:\Data Science\.github\workflows\w14-churn-ci.yml`**

```bat
cd /d "D:\Data Science"
mkdir .github\workflows
```

```yaml
name: w14 churn CI

on:
  push:
    paths:
      - "07-mlops/practice/w14-mlflow-dvc-ci/**"
      - ".github/workflows/w14-churn-ci.yml"
  pull_request:
    paths:
      - "07-mlops/practice/w14-mlflow-dvc-ci/**"

jobs:
  lint-and-test:
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: 07-mlops/practice/w14-mlflow-dvc-ci
    steps:
      - name: Check out code
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: 07-mlops/practice/w14-mlflow-dvc-ci/requirements-ci.txt

      - name: Install dependencies
        run: pip install -r requirements-ci.txt

      - name: Lint with ruff
        run: ruff check .

      - name: Run tests
        run: pytest -v
```

`paths:` means the workflow only runs when this project (or the workflow itself) changes, so editing your notes does not trigger it.

**How to run.** Commit and push (next section), then open your repo on GitHub → **Actions** tab → **w14 churn CI** → the latest run.

**You should see something like:**

```text
Run ruff check .          All checks passed!
Run pytest -v             tests/test_data.py::test_raw_data_schema SKIPPED (Raw CSV not available...)
                          ======== 4 passed, 1 skipped in 4.87s ========
```

The skip is expected: CI has no data. A green tick appears next to your commit.

**Quick check.** Push a commit with a deliberate unused import in `src/train.py`. The run turns red at "Lint with ruff". Fix it and push again: green.

---

## Run the whole thing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
cd 07-mlops\practice\w14-mlflow-dvc-ci
dvc pull
python -m src.experiments
pytest -v
ruff check .
set MODEL_SOURCE=registry
uvicorn api.main:app
```

Final tree: as in Setup, plus `mlflow.db` and `mlruns\` (both ignored).

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add .gitignore .github 07-mlops/practice/w14-mlflow-dvc-ci
git commit -m "w14: MLflow experiments and registry, DVC data, pytest, GitHub Actions CI"
git push
```

In `git status`, you should see `data/WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc` and `.dvc/config`, but **not** the CSV, `mlflow.db` or `mlruns/`.

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `MlflowException: ... model registry ... not supported` | Tracking URI is a plain folder | Use `sqlite:///mlflow.db` as in the config |
| MLflow UI shows no runs | UI opened without the database | `mlflow ui --backend-store-uri sqlite:///mlflow.db` from this folder |
| `TypeError: log_model() got an unexpected keyword argument 'artifact_path'` or a deprecation warning | You have MLflow 3 | Install `"mlflow>=2.16,<3"`, or use `name="model"` instead of `artifact_path` |
| `RESOURCE_DOES_NOT_EXIST: Registered model alias champion not found` | Ran the API in registry mode before `src.experiments` | Run `python -m src.experiments` first |
| `ERROR: bad DVC file name ... is git-ignored` | Root `.gitignore` still has `data/` | Do step 3a exactly |
| `dvc init` errors about the Git root, or `.dvc` appears in the wrong folder | Missed `--subdir` | Delete any stray `.dvc` folder and rerun `dvc init --subdir` from this project folder |
| `ModuleNotFoundError: No module named 'src'` in pytest | `pythonpath` not set | Check `pyproject.toml` is in this folder and run `pytest` from here |
| Workflow never runs | File not at repo root, or paths filter mismatch | It must be `D:\Data Science\.github\workflows\w14-churn-ci.yml`; check the folder names in `paths:` |
| CI fails with `FileNotFoundError: configs/config.yaml` | Config not committed | `git add 07-mlops/practice/w14-mlflow-dvc-ci/configs` |
| SVM run is very slow | SVC with `probability=True` does 5-fold internal CV | Normal for ~5,600 rows; be patient, or comment it out of `CANDIDATES` while you debug |

## Stretch goals

1. Add a `pre-commit` config with ruff and black hooks so lint runs before every commit (config lives at the repo root, `D:\Data Science\.pre-commit-config.yaml`).
2. Use `mlflow.autolog()` and compare what it records with your manual logging.
3. Add a DVC pipeline (`dvc.yaml`) with a `train` stage so `dvc repro` reruns training only when data or code changes.
4. Add a CI job that fails if the model ROC-AUC on the synthetic fixture drops below a set floor.
5. Tune XGBoost or LightGBM with Optuna and log every trial as a nested MLflow run.

## What to write in the project README / resume

- "Tracked 5 model experiments (logistic regression, random forest, gradient boosting, SVM) in MLflow and promoted the best by ROC-AUC through the model registry; the API loads the model by alias, so promotion needs no code change."
- "Versioned training data with DVC and added pytest data, model and API tests with synthetic fixtures, run by a GitHub Actions CI workflow (ruff + pytest) on every push."
