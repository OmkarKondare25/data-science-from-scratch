# Part 7 — MLOps: study guide

MLOps (machine learning operations) is everything that turns a trained model into a reliable product: clean code, an API, containers, experiment tracking, data versioning, tests, automatic deployment, and monitoring after launch. Most data science job adverts now ask for at least some of it. A model that only runs in your notebook has zero business value; a model behind a tested, monitored API does.

## Where it fits

| Plan week | Title | Mini project | Folder |
| --- | --- | --- | --- |
| 13 | Serve a model | Churn model as a service | `practice/w13-churn-api` |
| 14 | Track, version, automate | Experiments and CI for churn | `practice/w14-mlflow-dvc-ci` |
| 15 | Deploy and monitor | Ship Big project 1 | `practice/w15-deploy-monitor` |

- Course: Krish Naik's bootcamp, the MLOps / end-to-end project sections (Part 7 in this repo).
- Phase 4 of the plan (MLOps): "Ship a model: API, Docker, experiment tracking, CI and cloud deployment with monitoring."
- Everything builds on the week 9 churn model (`05-supervised-ml/practice/w09-churn-classifier/models/churn_pipeline.joblib`, Telco dataset).
- Portfolio projects that use this part: `projects/p1-churn-system` (whole part) and `projects/p2-recon-matcher` (FastAPI, Docker, CI).

## The MLOps lifecycle

```mermaid
flowchart LR
    A["Data<br/>(DVC versioned)"] --> B["Train<br/>src/ pipeline"]
    B --> C["Track<br/>MLflow runs"]
    C --> D["Register<br/>model @champion"]
    D --> E["Package<br/>Docker image"]
    E --> F["Test<br/>pytest + ruff in CI"]
    F -->|"pass"| G["Deploy<br/>Render / AWS"]
    G --> H["Serve<br/>FastAPI /predict"]
    H --> I["Monitor<br/>drift, latency"]
    I -->|"drift found"| J["Retrain<br/>Prefect schedule"]
    J --> B
```

Read it as a loop, not a line: monitoring feeds retraining, which feeds a new version, which is tested and deployed again.

---

## Concepts

### Week 13 — Serve a model

#### 1. Project structure: src/, tests/, configs

**Plain English.** A notebook is a scratchpad. A project is a set of folders where each kind of thing has one home: code in `src/`, settings in `configs/`, tests in `tests/`, the web layer in `api/`. A new teammate (or a recruiter) can find anything in seconds.

**Analogy.** A kitchen where knives, pans and spices each have a drawer versus one big pile on the counter.

```text
my-project/
├── configs/config.yaml     settings (paths, threshold, hyperparameters)
├── data/                   raw data (git-ignored)
├── models/                 trained artefacts (git-ignored)
├── notebooks/              exploration only
├── src/                    importable Python code
│   ├── __init__.py
│   ├── config.py  ingest.py  transform.py  train.py  predict.py
├── api/main.py             FastAPI app
├── tests/                  pytest tests
├── Dockerfile
└── requirements.txt
```

```python
# src/config.py - one place that knows where everything is
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
print(PROJECT_ROOT.name)
# output (when the file is in my-project/src/): my-project
```

Run modules from the project root with `python -m src.train`, so `from src.config import ...` works.

**Common mistakes**
- Running `python src\train.py`: Python then cannot find the `src` package (`ModuleNotFoundError`).
- Hard-coding `C:\Users\...` paths. Use `pathlib` relative to `PROJECT_ROOT`.
- Leaving real logic in notebooks that production code silently differs from.

#### 2. Modular pipeline code (ingest → transform → train → predict)

**Plain English.** Split the work into small functions with one job each. Each step takes an input and returns an output, so you can test and reuse it. The prediction step must apply *exactly* the same transformations as training; saving the whole scikit-learn `Pipeline` guarantees that.

**Analogy.** An assembly line: each station does one thing, and you can inspect the product between stations.

```python
import pandas as pd

def ingest() -> pd.DataFrame:
    return pd.DataFrame({"TotalCharges": ["29.85", " ", "108.15"], "tenure": [1, 0, 2]})

def transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df

print(transform(ingest()))
# output:
#    TotalCharges  tenure
# 0         29.85       1
# 1          0.00       0
# 2        108.15       2
```

**Common mistakes**
- Fitting the scaler/encoder separately and forgetting to apply it at prediction time. Put them inside the saved `Pipeline`.
- Functions that read globals or files secretly. Pass inputs as arguments.
- Mutating the caller's DataFrame (forgetting `df.copy()`).

#### 3. FastAPI: endpoints and pydantic schemas

**Plain English.** FastAPI turns a Python function into a URL. An *endpoint* is a method plus a path, like `POST /predict`. *Pydantic* models describe the expected input; FastAPI validates every request against them and returns HTTP 422 with a clear message if something is wrong. You get interactive docs at `/docs` for free.

**Analogy.** A restaurant counter with an order form: the cashier rejects an order with missing fields before it reaches the kitchen.

```python
from typing import Literal
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

class Customer(BaseModel):
    tenure: int = Field(ge=0)
    Contract: Literal["Month-to-month", "One year", "Two year"]

app = FastAPI()

@app.post("/predict")
def predict(c: Customer) -> dict:
    risk = 0.8 if c.Contract == "Month-to-month" and c.tenure < 12 else 0.1
    return {"churn_probability": risk}

client = TestClient(app)
print(client.post("/predict", json={"tenure": 3, "Contract": "Month-to-month"}).json())
print(client.post("/predict", json={"tenure": 3, "Contract": "monthly"}).status_code)
# output:
# {'churn_probability': 0.8}
# 422
```

Run a real server with `uvicorn api.main:app --reload` and open http://127.0.0.1:8000/docs.

| Status code | Meaning |
| --- | --- |
| 200 | OK |
| 422 | Input failed validation |
| 500 | Bug in your code |
| 503 | Service unavailable (for example model not loaded) |

**Common mistakes**
- Loading the model inside the endpoint (slow on every request). Load it once at start-up (`lifespan`).
- Using pydantic v1 methods: in v2 use `model_dump()` not `.dict()`, and `ConfigDict` not `class Config`.
- Returning numpy types (`np.float64`, `np.bool_`): convert with `float()` / `bool()`.
- `--host 127.0.0.1` inside Docker: use `0.0.0.0`.

#### 4. Streamlit UI

**Plain English.** Streamlit builds a web page from a Python script: every widget is one line. The script reruns top to bottom on every interaction. Keep the model behind the API and let Streamlit call it with `requests`, so UI and model can change independently.

```python
# ui/app.py  -  run with: streamlit run ui/app.py
import streamlit as st

st.title("Churn risk")
tenure = st.slider("Tenure (months)", 0, 72, 6)
if st.button("Score"):
    st.metric("Churn probability", "80%" if tenure < 12 else "10%")
# output: a page at http://localhost:8501 with a slider, a button and a big metric
```

**Common mistakes**
- `python ui/app.py` instead of `streamlit run ui/app.py`.
- Expensive work at the top level (it reruns every click): cache it with `@st.cache_resource` / `@st.cache_data`.
- Hard-coding the API URL: read `os.getenv("API_URL", "http://127.0.0.1:8000")`.

#### 5. Docker: Dockerfile, image, container

**Plain English.** A *Dockerfile* is a recipe. `docker build` follows it to make an *image* (a frozen snapshot with Linux, Python, your libraries and code). `docker run` starts a *container*, a running copy of the image. The same image runs identically on your laptop, Render or AWS.

**Analogy.** Dockerfile = recipe, image = a frozen ready-meal, container = the meal heated and served. You can heat many copies of the same meal.

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
COPY api/ api/
COPY configs/ configs/
COPY models/ models/
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

```bat
docker build -t churn-api:1.0 .
docker run --rm -p 8000:8000 churn-api:1.0
:: output (last lines): INFO:     Uvicorn running on http://0.0.0.0:8000
```

Copy `requirements` before the code: Docker caches each layer, so changing code does not reinstall libraries.

**Docker Desktop on Windows (WSL 2).** Docker containers are Linux, so Windows needs a Linux layer. Docker Desktop uses WSL 2 (Windows Subsystem for Linux, a real Linux kernel managed by Windows).

1. Check virtualisation: Task Manager → Performance → CPU → "Virtualization: Enabled". If disabled, it is a BIOS setting (ask IT on a work laptop).
2. Install WSL: open cmd **as administrator**, run `wsl --install`, restart. If already installed, `wsl --update`. Check with `wsl --status` (default version should be 2).
3. Install Docker Desktop for Windows (download link on https://docs.docker.com/get-started/). Leave "Use WSL 2 instead of Hyper-V" ticked.
4. Start Docker Desktop; wait for "Engine running" at the bottom left.
5. Test in cmd: `docker version`, then `docker run hello-world` → "Hello from Docker!".
6. Optional: limit memory WSL may use by creating `C:\Users\<you>\.wslconfig` with:
   ```text
   [wsl2]
   memory=4GB
   ```
   then `wsl --shutdown` and restart Docker Desktop.

Docker Desktop is free for personal and learning use; large companies need a paid licence, so check before using it on a work machine.

**Common mistakes**
- Docker Desktop not running → `error during connect ... dockerDesktopLinuxEngine`.
- Forgetting `-p 8000:8000`, so the browser cannot reach the container.
- Copying `data/` or `.venv/` into the image: add a `.dockerignore`.
- Different scikit-learn version in the image than at training: pin exact versions.

#### 6. Environment variables and secrets

**Plain English.** An environment variable is a named setting given to a program from outside (`PORT`, `API_URL`, `ANTHROPIC_API_KEY`). Config that changes per environment (laptop, staging, production) and all secrets belong there, never in code or Git. Locally, keep them in a `.env` file (git-ignored) and load with `python-dotenv`; in the cloud, set them in the host's dashboard or in GitHub Secrets.

```python
import os
os.environ["CHURN_THRESHOLD"] = "0.4"          # normally set outside Python
threshold = float(os.getenv("CHURN_THRESHOLD", "0.3"))
print(threshold, os.getenv("MISSING_VAR", "default"))
# output: 0.4 default
```

```bat
:: cmd: set for this window only
set CHURN_THRESHOLD=0.6
:: PowerShell equivalent:  $env:CHURN_THRESHOLD="0.6"
:: Docker:  docker run -e CHURN_THRESHOLD=0.6 ...
```

**Common mistakes**
- Committing `.env` or a key in code. If it happens, **revoke the key** immediately; deleting the commit is not enough.
- Printing secrets in logs.
- Forgetting env values are strings: convert with `float()` / `int()`.

### Week 14 — Track, version, automate

#### 7. MLflow experiment tracking

**Plain English.** Every training *run* records its parameters (settings), metrics (scores) and artefacts (model file, plots). The MLflow UI lets you sort and compare runs. You stop guessing which notebook cell produced your best score.

**Analogy.** A lab notebook that writes itself.

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("demo")
for C in [0.1, 1.0]:
    with mlflow.start_run(run_name=f"logreg_C{C}"):
        mlflow.log_param("C", C)
        mlflow.log_metric("roc_auc", 0.84 if C == 0.1 else 0.83)
print(mlflow.search_runs()[["params.C", "metrics.roc_auc"]])
# output:
#   params.C  metrics.roc_auc
# 0      1.0             0.83
# 1      0.1             0.84
```

View: `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://127.0.0.1:5000. `mlflow.sklearn.log_model(pipe, artifact_path="model")` saves the model with the run (MLflow 2.x; MLflow 3 uses `name=`).

**Common mistakes**
- Opening `mlflow ui` without the same backend URI, then "no runs".
- Logging metrics on training data only.
- Committing `mlruns/` or `mlflow.db` to Git (they are ignored in this repo).

#### 8. MLflow model registry

**Plain English.** The registry is a catalogue of named models with version numbers. An *alias* such as `@champion` is a movable label. Your API loads `models:/churn-classifier@champion`; to release a new model you move the alias, and to roll back you move it back. No code change.

```python
from mlflow.tracking import MlflowClient
import mlflow
# after a run that logged a model:
# version = mlflow.register_model(f"runs:/{run_id}/model", "churn-classifier")
# MlflowClient().set_registered_model_alias("churn-classifier", "champion", version.version)
# model = mlflow.sklearn.load_model("models:/churn-classifier@champion")
# output of register_model: Successfully registered model 'churn-classifier'. Created version '1'
```

**Common mistakes**
- Using a plain folder as tracking URI: the registry needs a database (`sqlite:///mlflow.db`) or server.
- Using the old *stages* (`Staging`, `Production`): deprecated in favour of aliases.
- A Docker image trying to reach your laptop's `mlflow.db`: in deployment, bake in a file or use a shared tracking server.

#### 9. DVC for data versioning

**Plain English.** Git cannot handle big data files. DVC stores a tiny `.dvc` pointer (with a hash) in Git and the real file in a *remote* (a folder, S3, Google Drive). `git checkout` + `dvc pull` gives you the exact data used for any commit.

**Analogy.** A cloakroom ticket: Git keeps the ticket, DVC keeps the coat.

```bat
dvc init --subdir                  :: --subdir because the project is inside a bigger Git repo
dvc add data/WA_Fn-UseC_-Telco-Customer-Churn.csv
dvc remote add -d localstore D:\dvc-store
dvc push
:: output: 1 file pushed
git add data/WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc data/.gitignore .dvc
```

This repo's `.gitignore` ignores whole `data/` folders; to commit `.dvc` files you change `data/` to `**/data/*` plus `!**/data/*.dvc` and `!**/data/.gitignore` (week 14 step 3 explains it).

**Common mistakes**
- Committing the CSV itself as well as the `.dvc` file.
- Forgetting `dvc push`, so teammates' `dvc pull` fails.
- Editing data without `dvc add` again (the hash no longer matches; `dvc status` shows it).

#### 10. pytest for data and model tests

**Plain English.** A test is a function starting with `test_` containing `assert` statements. `pytest` finds and runs them. *Fixtures* are reusable inputs (a sample DataFrame, a fitted model). For ML, test three layers: data (schema, no nulls), model (output shape, probabilities in 0–1), API (status codes).

```python
# tests/test_demo.py  - run: pytest -v
import pandas as pd
import pytest

@pytest.fixture
def df():
    return pd.DataFrame({"tenure": [1, 5], "Churn": ["Yes", "No"]})

def test_no_nulls(df):
    assert df.isna().sum().sum() == 0

def test_target_values(df):
    assert set(df["Churn"]) <= {"Yes", "No"}
# output:
# tests/test_demo.py::test_no_nulls PASSED
# tests/test_demo.py::test_target_values PASSED
# 2 passed in 0.31s
```

**Common mistakes**
- Tests that need the real CSV or model, so CI fails. Use synthetic fixtures and `pytest.skip` for real-data tests.
- `ModuleNotFoundError: src` — add `pythonpath = ["."]` under `[tool.pytest.ini_options]` in `pyproject.toml`.
- Asserting an exact metric value (flaky). Assert ranges or "better than baseline".

#### 11. GitHub Actions CI (lint + tests)

**Plain English.** A *workflow* is a YAML file in `.github/workflows/` at the **repo root**. On every push GitHub starts a clean Linux machine, checks out your code, installs requirements and runs your commands. Green tick = passed. *CI* (continuous integration) means every change is checked automatically.

```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -r requirements-ci.txt
      - run: ruff check .
      - run: pytest -v
# output in the Actions tab: "test" job, each step green, "4 passed, 1 skipped"
```

For a project in a subfolder of `D:\Data Science`, add `defaults: run: working-directory: 07-mlops/practice/...` and a `paths:` filter (see week 14).

**Common mistakes**
- Putting the workflow inside the project subfolder: GitHub only reads the repo-root `.github/workflows/`.
- YAML indentation errors (use spaces, never tabs).
- Different Python version in CI than locally.

#### 12. Pre-commit, ruff and black

**Plain English.** *ruff* is a very fast linter: it finds unused imports, undefined names and style issues, and can fix many (`ruff check . --fix`). *black* (or `ruff format`) reformats code to one consistent style, ending style debates. *pre-commit* runs these automatically before each `git commit` and blocks the commit if they fail.

```bat
pip install ruff black pre-commit
ruff check .
:: output: src\train.py:3:8: F401 [*] `os` imported but unused
::         Found 1 error.  [*] 1 fixable with the `--fix` option.
black .
:: output: reformatted src\train.py  /  All done! 1 file reformatted.
```

`.pre-commit-config.yaml` at the repo root:

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.8.4          # use the latest tag from the repo
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
```

Then `pre-commit install` once; every commit now runs the hooks.

**Common mistakes**
- Running black and `ruff format` with different line lengths: pick one formatter.
- Ignoring lint errors in CI instead of fixing them.
- Installing pre-commit but forgetting `pre-commit install`.

### Week 15 — Deploy and monitor

#### 13. Cloud basics: AWS EC2, S3, ECR (and equivalents)

**Plain English.** The cloud is renting someone else's computers by the hour.

| Need | AWS | Azure | GCP |
| --- | --- | --- | --- |
| Virtual machine | EC2 | Virtual Machines | Compute Engine |
| File / object storage | S3 | Blob Storage | Cloud Storage |
| Docker image registry | ECR | Container Registry | Artifact Registry |
| Run containers without managing servers | App Runner / ECS Fargate | Container Apps | Cloud Run |
| Permissions | IAM | Entra ID / RBAC | IAM |

Typical path: build image → push to ECR → run it on EC2 (or ECS) → store data and models in S3. Access is controlled by IAM roles (permissions attached to a machine or service) rather than keys copied onto servers.

```bat
aws s3 cp models\churn_pipeline.joblib s3://my-bucket/models/
:: output: upload: models\churn_pipeline.joblib to s3://my-bucket/models/churn_pipeline.joblib
```

**Common mistakes**
- Using the root account's keys. Create an IAM user/role with only the permissions needed.
- Opening security group ports to `0.0.0.0/0` for SSH.
- Forgetting a running instance: set a billing alert on day one.

#### 14. Free hosting: Render, Hugging Face Spaces

**Plain English.** Platform-as-a-service hosts build and run your app from a GitHub repo with almost no setup.

| | Render (Web Service) | Hugging Face Spaces |
| --- | --- | --- |
| Best for | APIs (FastAPI in Docker) | Demos (Streamlit, Gradio, Docker) |
| How | Connect repo, pick Docker, set root directory | Create a Space, push files to its Git repo |
| Port | Reads `$PORT` | Docker Spaces: set `app_port` in the README front matter |
| Free tier catch | Sleeps after ~15 idle minutes | Sleeps after inactivity; limited CPU |

```bat
python scripts\smoke_test.py https://churn-api-ab12.onrender.com
:: output: GET  /health  -> 200 {'status': 'ok', 'model_loaded': True, ...}
```

**Common mistakes**
- App listening on a fixed port instead of `$PORT`.
- Model file git-ignored, so the cloud build has no model (force-add the small model file or download it at start-up).
- Not mentioning the cold start in your README, so a recruiter thinks it is broken.

#### 15. CD: build and deploy from GitHub Actions

**Plain English.** *CD* (continuous deployment) means a change that passes CI is released automatically. Common patterns: the host watches your branch (simple, but deploys broken code too), or a CI job deploys only after tests pass, for example by calling Render's secret *deploy hook* URL stored in GitHub Secrets.

```yaml
  deploy:
    needs: test                       # waits for the test job; skipped if it failed
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - env:
          HOOK: ${{ secrets.RENDER_DEPLOY_HOOK_URL }}
        run: curl -fsS -X POST "$HOOK"
# output in the Actions tab: test ✓  →  deploy ✓ ; Render shows "Deploy started ... via Deploy Hook"
```

**Common mistakes**
- Pasting the hook or keys into the YAML instead of Secrets.
- Leaving the host's own auto-deploy on as well (double deploys, and untested code going live).
- No smoke test after deploying.

#### 16. Model monitoring and data drift

**Plain English.** After launch, the world changes. *Data drift*: input distributions shift (prices rise). *Concept drift*: the relationship between inputs and target changes (a competitor launches a cheap plan). Labels often arrive late (you only know who churned months later), so you watch inputs and prediction distributions first, then real metrics when labels arrive. Also monitor operations: latency, errors, request volume.

*PSI* (Population Stability Index) summarises how much a numeric column moved: < 0.1 stable, 0.1–0.2 watch, > 0.2 significant drift. Evidently produces a full HTML drift report with a statistical test per column.

```python
import numpy as np

def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-6, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))

rng = np.random.default_rng(0)
ref = rng.normal(65, 30, 5000)
print(round(psi(ref, rng.normal(65, 30, 5000)), 3), round(psi(ref, ref * 1.25), 3))
# output (approximately): 0.002 0.3
```

```python
# Evidently 0.7+ API
from evidently import Report
from evidently.presets import DataDriftPreset
snapshot = Report([DataDriftPreset()]).run(reference_data=train_df, current_data=new_df)
snapshot.save_html("drift_report.html")
# output: an HTML file with "Drifted columns: k of n" and a chart per column
```

Older Evidently (0.4.x) used `from evidently.report import Report` and `from evidently.metric_preset import DataDriftPreset`; the week 15 code supports both.

**Common mistakes**
- Treating every flagged column as a crisis: drift in an unimportant feature may not hurt the model.
- Comparing against test data rather than the actual training reference.
- Monitoring nothing until a stakeholder complains.

#### 17. Orchestration basics: Airflow or Prefect

**Plain English.** An orchestrator runs multi-step pipelines (load → train → evaluate → promote) on a schedule, with retries, logs and a UI. Apache Airflow is the long-standing industry standard (DAGs of operators, heavier to run; on Windows it needs WSL or Docker). Prefect is pure Python, light, and runs natively on Windows, so this plan uses it. A *cron* string like `0 6 * * 1` means 06:00 every Monday.

```python
from prefect import flow, task

@task(retries=2)
def train() -> float:
    return 0.84

@flow(log_prints=True)
def weekly_retrain():
    auc = train()
    print(f"New model ROC-AUC: {auc}")

if __name__ == "__main__":
    weekly_retrain()                                        # run once now
    # weekly_retrain.serve(name="weekly", cron="0 6 * * 1") # run on a schedule
# output (abridged):
# Created flow run 'amber-otter' for flow 'weekly-retrain'
# New model ROC-AUC: 0.84
# Finished in state Completed()
```

**Common mistakes**
- Expecting `.serve()` schedules to fire after you close the window: the process must stay running (or use a server / Prefect Cloud).
- Automatically promoting a retrained model without comparing it to the champion.
- Passing huge objects between tasks with caching on (set `cache_policy=NO_CACHE` in Prefect 3).

#### 18. Cost and security basics

**Plain English.** Cloud bills grow quietly; security mistakes are public. Basic hygiene covers most risk.

| Area | Do |
| --- | --- |
| Cost | Set a billing alert; use free tiers; stop or terminate what you do not use; prefer serverless / sleeping free tiers for demos |
| Secrets | `.env` locally (git-ignored), GitHub Secrets in CI, host env vars in production; rotate leaked keys immediately |
| Access | Least privilege IAM roles; no root keys; MFA on cloud and GitHub accounts |
| Network | Open only needed ports; HTTPS (Render provides it) |
| API | Validate input (pydantic); limit batch size; add an API key or rate limit for anything public that costs money |
| Data | Never put real customer or employer data in a public repo or demo; use public or synthetic data |
| Images | Slim base images, pinned versions, no secrets baked into the image |

```python
import secrets
print(len(secrets.token_urlsafe(32)))   # generate a random API key for your own service
# output: 43
```

**Common mistakes**
- A forgotten GPU instance running for a month.
- Secrets visible in Docker image layers (`ENV API_KEY=...` in a Dockerfile).
- A public demo that calls a paid LLM API with no limit.

---

## Which deployment option when?

```mermaid
flowchart TD
    A["What are you deploying?"] --> B{"Is it a demo UI<br/>(Streamlit / Gradio)?"}
    B -->|"yes"| C["Hugging Face Spaces"]
    B -->|"no, an API"| D{"Need AWS on your CV<br/>or full control?"}
    D -->|"no"| E["Render free web service<br/>(Docker)"]
    D -->|"yes"| F{"Comfortable managing<br/>a server?"}
    F -->|"yes"| G["ECR + EC2"]
    F -->|"no"| H["ECR + App Runner / ECS Fargate"]
```

---

## Cheat sheet

| Task | Command / code |
| --- | --- |
| Run a module from the project root | `python -m src.train` |
| Start API (dev) | `uvicorn api.main:app --reload` |
| API docs | http://127.0.0.1:8000/docs |
| Start Streamlit | `streamlit run ui/app.py` |
| Pydantic field with limits | `tenure: int = Field(ge=0, le=100)` |
| Allowed values | `Contract: Literal["Month-to-month", "One year", "Two year"]` |
| Pydantic v2 to dict | `model.model_dump()` |
| Build image | `docker build -t name:tag .` |
| Run container | `docker run --rm -p 8000:8000 -e KEY=value name:tag` |
| List images / containers | `docker images` / `docker ps -a` |
| Shell into a container | `docker exec -it <container> sh` |
| Compose up / down | `docker compose up --build` / `docker compose down` |
| Set env var (cmd / PowerShell) | `set X=1` / `$env:X="1"` |
| MLflow URI + experiment | `mlflow.set_tracking_uri("sqlite:///mlflow.db")`; `mlflow.set_experiment("x")` |
| Log | `mlflow.log_param`, `mlflow.log_metric`, `mlflow.sklearn.log_model` |
| MLflow UI | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| Load by alias | `mlflow.sklearn.load_model("models:/name@champion")` |
| DVC | `dvc init --subdir`, `dvc add`, `dvc remote add -d`, `dvc push`, `dvc pull`, `dvc status` |
| Tests | `pytest -v`, `pytest -k name`, `pytest -x` (stop at first failure) |
| Lint / format | `ruff check . --fix`, `ruff format .` or `black .` |
| Pre-commit | `pre-commit install`, `pre-commit run --all-files` |
| Prefect | `prefect server start`; `prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api`; `flow.serve(cron=...)` |
| PSI rule of thumb | < 0.1 ok, 0.1–0.2 watch, > 0.2 drift |
| WSL | `wsl --install`, `wsl --update`, `wsl --status`, `wsl --shutdown` |

---

## Practice exercises

1. **(Easy)** Add `GET /version` to the week 13 API that returns `{"version": "1.0.0"}`. Test it in `/docs`.
   *Hint:* copy the `/health` function.
   <details><summary>Answer</summary>

   ```python
   @app.get("/version")
   def version() -> dict:
       return {"version": app.version}
   ```
   </details>

2. **(Easy)** Make the API's threshold come from an environment variable with a default of 0.3, and prove it changes with `set`.
   *Hint:* `os.getenv` returns a string.
   <details><summary>Answer</summary>

   `threshold = float(os.getenv("CHURN_THRESHOLD", "0.3"))`, then in cmd `set CHURN_THRESHOLD=0.6` before `uvicorn ...`. The response's `threshold` shows 0.6.
   </details>

3. **(Easy)** Write a pytest test that checks `clean()` turns a blank `TotalCharges` into 0.0.
   *Hint:* build a one-row DataFrame.
   <details><summary>Answer</summary>

   ```python
   import pandas as pd
   from src.transform import clean

   def test_blank_total_charges():
       out = clean(pd.DataFrame({"TotalCharges": [" "]}))
       assert out.loc[0, "TotalCharges"] == 0.0
   ```
   </details>

4. **(Medium)** Your Docker image is 900 MB. Name three ways to shrink it.
   *Hint:* base image, what you copy, what you install.
   <details><summary>Answer</summary>

   Use `python:3.12-slim`; add a `.dockerignore` (data, venv, notebooks, .git); install only API requirements with `--no-cache-dir`; optionally a multi-stage build.
   </details>

5. **(Medium)** Log 3 runs of a `RandomForestClassifier` with different `max_depth` to MLflow and find the best run in code.
   *Hint:* `mlflow.search_runs(order_by=[...])`.
   <details><summary>Answer</summary>

   ```python
   for d in [4, 8, 12]:
       with mlflow.start_run(run_name=f"rf_d{d}"):
           pipe = build_pipeline(cfg, RandomForestClassifier(max_depth=d, random_state=42))
           pipe.fit(X_train, y_train)
           mlflow.log_param("max_depth", d)
           mlflow.log_metric("roc_auc", roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))
   best = mlflow.search_runs(order_by=["metrics.roc_auc DESC"]).iloc[0]
   print(best["params.max_depth"], best["metrics.roc_auc"])
   ```
   </details>

6. **(Medium)** A teammate cloned your repo and `dvc pull` says the file is missing from the remote. What happened?
   *Hint:* two commands are needed after changing data.
   <details><summary>Answer</summary>

   You ran `dvc add` and committed the `.dvc` file but never ran `dvc push`, so the data is only in your local cache. Run `dvc push`. (Also, a local-folder remote like `D:\dvc-store` is not reachable from another PC: teams use S3, Azure Blob, Google Drive or a shared drive.)
   </details>

7. **(Medium)** Add a `paths:` filter to a workflow so it runs only when `07-mlops/practice/w14-mlflow-dvc-ci/` changes.
   *Hint:* `**` matches any depth.
   <details><summary>Answer</summary>

   ```yaml
   on:
     push:
       paths:
         - "07-mlops/practice/w14-mlflow-dvc-ci/**"
   ```
   </details>

8. **(Hard)** Compute PSI for `tenure` between the training set and a sample where tenure is halved. Is it drift?
   *Hint:* use the `psi` function above.
   <details><summary>Answer</summary>

   `psi(X_train["tenure"], (X_test["tenure"] * 0.5).round())` gives roughly 0.25–0.35, above 0.2, so yes: significant drift. Many customers move into the low-tenure bins.
   </details>

9. **(Hard)** Write a Prefect flow that retrains and promotes the new model only if its ROC-AUC beats the saved one by at least 0.005.
   *Hint:* read `models/metrics.json`.
   <details><summary>Answer</summary>

   See `practice/w15-deploy-monitor` Step 4: call `retrain_flow(min_improvement=0.005)`; the condition is `metrics["roc_auc"] > champion["roc_auc"] + min_improvement`.
   </details>

10. **(Hard)** Design a rollback plan if a new model deployed today gives bad predictions.
    *Hint:* registry aliases and image tags.
    <details><summary>Answer</summary>

    Keep every model version in the registry and every image tagged with a version (not just `latest`). Roll back by moving `@champion` to the previous version (registry mode) or redeploying the previous image tag / Git commit (file mode), then run the smoke test. Afterwards, add a test or a shadow-evaluation gate that would have caught the issue.
    </details>

---

## Interview questions

1. **What is the difference between a Docker image and a container?**
   <details><summary>Answer</summary>An image is a read-only template built from a Dockerfile (OS layer, Python, libraries, code). A container is a running instance of an image, with its own process and writable layer. One image can run as many containers.</details>

2. **Why save a full scikit-learn Pipeline instead of just the model?**
   <details><summary>Answer</summary>The pipeline includes preprocessing (imputation, scaling, one-hot encoding) fitted on training data. Saving it guarantees prediction applies exactly the same transformations, avoiding training/serving skew.</details>

3. **How do you validate input to a model API?**
   <details><summary>Answer</summary>With a pydantic schema: types, allowed values (`Literal`), ranges (`Field(ge=..., le=...)`), required fields. FastAPI returns 422 for invalid requests before the model runs. Also limit batch sizes.</details>

4. **What do you log in experiment tracking, and why?**
   <details><summary>Answer</summary>Parameters, metrics (on validation/test), the model artefact, the data version (DVC hash or path), code version (Git commit) and environment. This makes results reproducible and comparable, and lets you trace a production model back to how it was made.</details>

5. **What is the model registry and how do you promote or roll back a model?**
   <details><summary>Answer</summary>A catalogue of named, versioned models. Serving code loads by alias (`@champion`). Promotion moves the alias to a new version after it passes evaluation; rollback moves it back. No code change or redeploy of code is needed if the service reloads the model.</details>

6. **What tests would you write for an ML system?**
   <details><summary>Answer</summary>Data tests (schema, nulls, ranges), unit tests for transformation functions, model tests (output shape, probabilities in [0,1], performance above a baseline on a fixed dataset, invariance checks), and API tests (valid request 200, invalid 422). Run them in CI.</details>

7. **What is data drift, how do you detect it, and what do you do?**
   <details><summary>Answer</summary>A change in the distribution of inputs compared with training data. Detect it with statistics such as PSI, KS test or chi-square per feature (Evidently automates this) and by watching the prediction distribution. Investigate the cause, check whether performance is affected once labels arrive, then retrain on recent data or fix the upstream data issue.</details>

8. **Explain CI vs CD.**
   <details><summary>Answer</summary>CI (continuous integration): every push is automatically linted, tested and built. CD (continuous deployment/delivery): changes that pass CI are automatically released (deployment) or made ready to release (delivery). Together they make releases small, frequent and safe.</details>

9. **How do you handle secrets in an ML project?**
   <details><summary>Answer</summary>Never in code or Git. Use environment variables: `.env` (git-ignored) locally, GitHub Secrets in CI, the platform's secret store in production. Least-privilege keys, rotation, and immediate revocation if leaked.</details>

10. **When would you use batch prediction instead of a real-time API?**
    <details><summary>Answer</summary>When decisions are not needed instantly (a monthly churn campaign list), when volume is large, or to save cost. Batch jobs run on a schedule (Prefect/Airflow) and write scores to a table. Use a real-time API when a decision is needed during a user interaction (fraud check at payment).</details>

---

## Resources

### Watch
- Krish Naik — end-to-end machine learning project: YouTube search `Krish Naik end to end machine learning project` (https://www.youtube.com/results?search_query=Krish+Naik+end+to+end+machine+learning+project). Use in week 13 to see the `src/` structure built live.
- Deploy FastAPI Docker app to AWS: YouTube search `deploy fastapi docker aws ec2 github actions` (https://www.youtube.com/results?search_query=deploy+fastapi+docker+aws+ec2+github+actions). Use in week 15 if you choose the AWS option.
- Krish Naik's channel — https://www.youtube.com/@krishnaik06. Extra end-to-end projects and interview prep.

### Read
- FastAPI tutorial — https://fastapi.tiangolo.com/tutorial/. Week 13; read "First Steps", "Request Body" and "Body - Fields".
- Docker — Get started — https://docs.docker.com/get-started/. Week 13; images, containers, Dockerfile, and the Docker Desktop download.
- Streamlit docs — https://docs.streamlit.io/. Week 13; widgets, forms and caching.
- MLflow docs — https://mlflow.org/docs/latest/index.html. Week 14; tracking quickstart and model registry.
- DVC — Get started — https://dvc.org/doc/start. Week 14; data versioning walkthrough.
- GitHub Actions docs — https://docs.github.com/en/actions. Week 14–15; workflow syntax and secrets.
- Evidently — drift and monitoring — https://docs.evidentlyai.com/. Week 15; check the current API before copying older blog code.
- Prefect docs — https://docs.prefect.io/. Week 15; flows, tasks and `serve`.
- Hugging Face Spaces docs — https://huggingface.co/docs/hub/spaces. Week 15; hosting a Streamlit or Docker demo.
- Pydantic docs — https://docs.pydantic.dev/. When validation behaves unexpectedly.
- pytest docs — https://docs.pytest.org/. Fixtures and `pytest.skip`.
- Ruff docs — https://docs.astral.sh/ruff/. Rule codes such as F401.
- WSL install guide — https://learn.microsoft.com/en-us/windows/wsl/install. If `wsl --install` fails.
- Designing Machine Learning Systems (Chip Huyen) — https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/. Deeper reading on deployment, drift and monitoring.
- ML Interviews Book (Chip Huyen) — https://huyenchip.com/ml-interviews-book/. MLOps interview prep.

### Do
- DataTalksClub MLOps Zoomcamp (free) — https://github.com/DataTalksClub/mlops-zoomcamp. A full free MLOps course with homework; do its experiment tracking and deployment modules alongside weeks 14–15.
- DataTalksClub (all Zoomcamps) — https://github.com/DataTalksClub. Join a live cohort for deadlines and community.
- Your mini projects: `practice/w13-churn-api`, `practice/w14-mlflow-dvc-ci`, `practice/w15-deploy-monitor`, then `D:\Data Science\projects\p1-churn-system`.

---

## Self-check

- [ ] I can explain what goes in `src/`, `configs/`, `tests/` and why.
- [ ] I can refactor notebook code into ingest, transform, train and predict functions.
- [ ] I can write a FastAPI endpoint with a pydantic v2 schema and explain a 422 error.
- [ ] I can build a Streamlit form that calls an API.
- [ ] I have Docker Desktop with WSL 2 working and can explain image vs container.
- [ ] I can write a Dockerfile, build an image and run a container with a port mapping and env vars.
- [ ] I keep secrets in `.env` / GitHub Secrets and never commit them.
- [ ] I can log runs to MLflow and compare them in the UI.
- [ ] I can register a model and load it by alias.
- [ ] I can version a dataset with DVC and restore it with `dvc pull`.
- [ ] I can write pytest tests with fixtures for data, model and API.
- [ ] I can write a GitHub Actions workflow that runs ruff and pytest.
- [ ] I can set up pre-commit with ruff.
- [ ] I can name the AWS services for VMs, storage and image registry.
- [ ] I have deployed an API to Render (or AWS) and have a live URL.
- [ ] I can make deployment depend on passing tests.
- [ ] I can compute PSI and produce an Evidently drift report.
- [ ] I can schedule a retraining flow with Prefect.
- [ ] I can list five cost and security habits for cloud ML.
