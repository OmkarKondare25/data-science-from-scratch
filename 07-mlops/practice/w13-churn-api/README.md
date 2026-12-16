# Week 13 mini project — Churn model as a service

In week 9 you trained a churn classifier in a notebook and saved it to `models/churn_pipeline.joblib`. A notebook is great for exploring, but nobody else can *use* it. This week you turn it into software: clean Python modules, a web API that any app can call, a small web form for humans, and a Docker container that runs the same way on any machine.

This is the leap from "data scientist with a notebook" to "ML engineer who ships". Plan week 13, course Part 7 (MLOps).

**What you'll build**

```text
POST http://127.0.0.1:8000/predict
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", ...
  "Contract": "Month-to-month", "MonthlyCharges": 89.1, "TotalCharges": 178.2
}

200 OK
{"churn_probability": 0.8132, "will_churn": true, "threshold": 0.3}
```

Plus a Streamlit page with a form and a "Predict" button that shows "High risk: 81% chance this customer leaves".

**Skills practised:** project structure (`src/`, `configs/`), modular pipeline code, YAML config, FastAPI, pydantic schemas, Streamlit, Docker, environment variables.

**Time:** 8–10 hours spread over the week.

**Key words used below**

| Term | Meaning |
| --- | --- |
| Module | A `.py` file you can `import` from another file. |
| Package | A folder of modules with an `__init__.py` file. |
| API | Application Programming Interface: a URL other programs send data to and get answers from. |
| Endpoint | One URL + method of an API, for example `POST /predict`. |
| Schema | A description of what fields the input must have and their types. |
| Container | A sealed box holding your code, Python and libraries, so it runs the same everywhere. |
| Image | The recipe-built template a container is started from. |

---

## Setup

### 1. Activate your environment

Open **cmd** (not PowerShell) and run:

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install pandas scikit-learn joblib pyyaml fastapi "uvicorn[standard]" streamlit requests httpx
```

If you want a record of versions: `pip freeze > requirements.txt` from `D:\Data Science` (the repo-level file).

### 2. Create the folder structure

```bat
cd /d "D:\Data Science\07-mlops\practice\w13-churn-api"
mkdir data models configs src api ui
type nul > src\__init__.py
type nul > api\__init__.py
```

You are aiming for this tree (you fill in the files step by step):

```text
w13-churn-api/
├── README.md                 <- this tutorial
├── configs/
│   └── config.yaml
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   (git-ignored)
├── models/
│   └── churn_pipeline.joblib                  (git-ignored)
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── transform.py
│   ├── train.py
│   └── predict.py
├── api/
│   ├── __init__.py
│   ├── schemas.py
│   └── main.py
├── ui/
│   └── app.py
├── requirements-api.txt
├── Dockerfile
└── .dockerignore
```

### 3. Get the data

The dataset is the same one you used in week 9.

1. If you still have it, copy it:
   ```bat
   copy "D:\Data Science\05-supervised-ml\practice\w09-churn-classifier\data\WA_Fn-UseC_-Telco-Customer-Churn.csv" data\
   ```
2. If not, download it again: go to https://www.kaggle.com/datasets/blastchar/telco-customer-churn, sign in, click **Download**, unzip `archive.zip`, and put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in this project's `data\` folder.

Your repo's `.gitignore` already ignores `data/`, `*.csv` and `*.joblib`, so the data and model stay on your laptop and never reach GitHub. Anyone who clones your repo follows the same download step.

---

## Step 1 — Refactor the churn notebook into src/ modules

**What and why.** A notebook mixes exploration, plots and the real logic. Production code needs each job in its own small, testable function: *ingest* (load data) → *transform* (clean, preprocess) → *train* (fit and save) → *predict* (load and score). Settings such as file paths and the threshold go into a config file, so you change behaviour without editing code.

You will rebuild the week 9 pipeline here (not just copy the `.joblib`) so the code that made the model lives next to the code that serves it. The reference model is logistic regression. If your week 9 winner was different, swap the estimator in `build_pipeline` (for an SVM use `SVC(probability=True, class_weight="balanced")`).

**File: `configs/config.yaml`**

```yaml
data:
  raw_path: data/WA_Fn-UseC_-Telco-Customer-Churn.csv
  target: Churn
  id_column: customerID
  test_size: 0.2
  random_state: 42

features:
  numeric: [tenure, MonthlyCharges, TotalCharges]
  categorical:
    - gender
    - SeniorCitizen
    - Partner
    - Dependents
    - PhoneService
    - MultipleLines
    - InternetService
    - OnlineSecurity
    - OnlineBackup
    - DeviceProtection
    - TechSupport
    - StreamingTV
    - StreamingMovies
    - Contract
    - PaperlessBilling
    - PaymentMethod

model:
  path: models/churn_pipeline.joblib
  metrics_path: models/metrics.json
  # Use the cost-based threshold you picked in week 9 (lost customer = 5x offer cost).
  threshold: 0.30
```

**File: `src/config.py`**

```python
"""Load the YAML config and turn relative paths into absolute ones."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path: str) -> Path:
    """Paths in the config are relative to the project root."""
    return PROJECT_ROOT / relative_path
```

`Path(__file__).resolve().parents[1]` means "the folder above the folder this file is in", so paths work no matter which folder you run Python from.

**File: `src/ingest.py`**

```python
"""Step 1 of the pipeline: get raw data into a DataFrame."""
from pathlib import Path

import pandas as pd

from src.config import load_config, resolve


def load_raw(path: Path | None = None) -> pd.DataFrame:
    cfg = load_config()
    path = Path(path) if path else resolve(cfg["data"]["raw_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Telco CSV from Kaggle into the data/ folder."
        )
    return pd.read_csv(path)
```

**File: `src/transform.py`**

```python
"""Step 2: clean the raw table and build the preprocessing transformer."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known data problems. Works on the full table or a single API record."""
    df = df.copy()
    # TotalCharges is text in the CSV; 11 brand-new customers have a blank " ".
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def split_xy(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    feats = cfg["features"]["numeric"] + cfg["features"]["categorical"]
    X = df[feats]
    y = (df[cfg["data"]["target"]] == "Yes").astype(int)
    return X, y


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        [
            ("num", numeric, cfg["features"]["numeric"]),
            ("cat", categorical, cfg["features"]["categorical"]),
        ]
    )
```

**File: `src/train.py`**

```python
"""Step 3: split, fit, evaluate and save the full sklearn Pipeline."""
import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import load_config, resolve
from src.ingest import load_raw
from src.transform import build_preprocessor, clean, split_xy


def load_train_test(cfg: dict):
    df = clean(load_raw())
    X, y = split_xy(df, cfg)
    return train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        stratify=y,
        random_state=cfg["data"]["random_state"],
    )


def build_pipeline(cfg: dict, estimator=None) -> Pipeline:
    if estimator is None:
        estimator = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline([("preprocess", build_preprocessor(cfg)), ("model", estimator)])


def evaluate(pipe: Pipeline, X_test, y_test, threshold: float) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
    }


def save_model(pipe: Pipeline, cfg: dict, metrics: dict | None = None) -> None:
    model_path = resolve(cfg["model"]["path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    if metrics is not None:
        resolve(cfg["model"]["metrics_path"]).write_text(json.dumps(metrics, indent=2))


def train(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    X_train, X_test, y_train, y_test = load_train_test(cfg)
    pipe = build_pipeline(cfg)
    pipe.fit(X_train, y_train)
    metrics = evaluate(pipe, X_test, y_test, cfg["model"]["threshold"])
    save_model(pipe, cfg, metrics)
    return metrics


if __name__ == "__main__":
    result = train()
    print("Saved model. Test metrics:", result)
```

**File: `src/predict.py`**

```python
"""Step 4: load the saved pipeline and score one customer."""
from pathlib import Path

import joblib
import pandas as pd

from src.config import load_config, resolve
from src.transform import clean


def load_model(path: Path | None = None):
    cfg = load_config()
    return joblib.load(path or resolve(cfg["model"]["path"]))


def predict_one(model, record: dict, threshold: float) -> dict:
    X = clean(pd.DataFrame([record]))
    proba = float(model.predict_proba(X)[0, 1])
    return {
        "churn_probability": round(proba, 4),
        "will_churn": proba >= threshold,
        "threshold": threshold,
    }


if __name__ == "__main__":
    example = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.1, "TotalCharges": 178.2,
    }
    cfg = load_config()
    print(predict_one(load_model(), example, cfg["model"]["threshold"]))
```

**How to run.** Always run from the project folder, using `python -m` so that `src` is found as a package:

```bat
cd /d "D:\Data Science\07-mlops\practice\w13-churn-api"
python -m src.train
python -m src.predict
```

**You should see something like:**

```text
Saved model. Test metrics: {'roc_auc': 0.8418, 'precision': 0.4612, 'recall': 0.8984, 'f1': 0.6095}
{'churn_probability': 0.8132, 'will_churn': True, 'threshold': 0.3}
```

**Quick check.** `models\churn_pipeline.joblib` and `models\metrics.json` exist. ROC-AUC should be close to your week 9 number (about 0.83–0.85). Recall is high and precision low because the threshold is low on purpose: missing a churner costs 5 times more than an unneeded offer.

---

## Step 2 — Add a FastAPI POST /predict with a pydantic input schema

**What and why.** FastAPI turns Python functions into web endpoints. Pydantic checks every request *before* your model sees it: a missing field or a typo like `"Contract": "monthly"` returns a clear 422 error instead of a crash or a silent wrong prediction. `Literal[...]` lists the only allowed values.

**File: `api/schemas.py`**

```python
"""Request and response shapes for the churn API."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]

EXAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 89.1, "TotalCharges": 178.2,
}


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE]})

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class PredictionOut(BaseModel):
    churn_probability: float
    will_churn: bool
    threshold: float
```

**File: `api/main.py`**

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
    # Runs once at start-up: load the model into memory, not on every request.
    cfg = load_config()
    app.state.threshold = float(os.getenv("CHURN_THRESHOLD", cfg["model"]["threshold"]))
    try:
        app.state.model = load_model()
    except FileNotFoundError:
        app.state.model = None
    yield


app = FastAPI(title="Churn prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerFeatures) -> dict:
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run python -m src.train.")
    return predict_one(app.state.model, customer.model_dump(), app.state.threshold)
```

Note the environment variable `CHURN_THRESHOLD`: you can change the threshold when you start the server, without touching code. That is the "configuration through the environment" idea used by every cloud platform.

**How to run.**

```bat
uvicorn api.main:app --reload
```

`--reload` restarts the server when you save a file (use it only while developing). Open http://127.0.0.1:8000/docs in your browser. This is the automatic Swagger page. Click **POST /predict** → **Try it out** → the example is already filled in → **Execute**.

**You should see something like:**

```text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
INFO:     127.0.0.1:52311 - "POST /predict HTTP/1.1" 200 OK
```

and in the browser, response body `{"churn_probability": 0.8132, "will_churn": true, "threshold": 0.3}`.

**Quick check.** In the Swagger page change `"Contract"` to `"monthly"` and execute. You should get **422 Unprocessable Entity** with a message listing the allowed values. Then try the threshold variable (stop the server with Ctrl+C first):

```bat
set CHURN_THRESHOLD=0.6
uvicorn api.main:app
```

The response now shows `"threshold": 0.6`. Run `set CHURN_THRESHOLD=` to clear it.

---

## Step 3 — Add a Streamlit form that calls the API

**What and why.** Business users will not send JSON. Streamlit builds a web page from a plain Python script. Your page sends the form values to the API over HTTP, exactly like any other app would. Keeping the UI and the model separate means you can redesign the UI without touching the model, and other apps (a CRM, a batch job) can reuse the same API.

**File: `ui/app.py`**

```python
"""Streamlit front end. Start the API first, then: streamlit run ui/app.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
ADDON = ["No", "Yes", "No internet service"]

st.set_page_config(page_title="Churn predictor", layout="centered")
st.title("Customer churn predictor")
st.caption(f"Calling the model API at {API_URL}")

with st.form("customer"):
    left, right = st.columns(2)
    with left:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 2)
        phone = st.selectbox("Phone service", ["Yes", "No"])
        lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        security = st.selectbox("Online security", ADDON)
        backup = st.selectbox("Online backup", ADDON)
    with right:
        protection = st.selectbox("Device protection", ADDON)
        support = st.selectbox("Tech support", ADDON)
        tv = st.selectbox("Streaming TV", ADDON)
        movies = st.selectbox("Streaming movies", ADDON)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input("Monthly charges", 0.0, 200.0, 89.1)
        total = st.number_input("Total charges", 0.0, 10000.0, 178.2)
    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": lines, "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
    except requests.RequestException as err:
        st.error(f"Could not reach the API: {err}")
        st.stop()

    result = response.json()
    st.metric("Churn probability", f"{result['churn_probability']:.0%}")
    if result["will_churn"]:
        st.error("High risk: offer a retention deal.")
    else:
        st.success("Low risk: no action needed.")
```

**How to run.** You need two cmd windows, both with the venv active and in the project folder.

```bat
:: window 1
uvicorn api.main:app

:: window 2
streamlit run ui/app.py
```

Streamlit opens http://localhost:8501. The first time, it may ask for an email in the terminal: just press Enter.

**You should see something like:** a two-column form; after **Predict**, a big "81%" metric and a red "High risk" box.

**Quick check.** Set Contract to "Two year" and tenure to 60. The probability should drop sharply (to around 5–10%). Stop the API in window 1 and click Predict again: you should see the friendly "Could not reach the API" message, not a Python traceback.

---

## Step 4 — Write a Dockerfile and run the API in a container

**What and why.** "It works on my machine" is the classic deployment bug. Docker packs Python, your libraries and your code into an *image*. A *container* is a running copy of that image. The same image runs on your laptop, on Render and on AWS.

**Before you start: Docker Desktop on Windows.** Docker needs Linux. On Windows 11, Docker Desktop runs a small Linux system through WSL 2 (Windows Subsystem for Linux).

1. Check virtualisation is on: Task Manager → Performance → CPU → "Virtualization: Enabled". If it says Disabled, it must be switched on in the BIOS (ask IT on a work laptop).
2. Open cmd **as administrator** and run `wsl --install`, then restart the PC. If WSL is already installed, run `wsl --update`.
3. Download Docker Desktop for Windows from https://docs.docker.com/get-started/ (follow the "Get Docker" link) and install it. Keep "Use WSL 2 instead of Hyper-V" ticked.
4. Start Docker Desktop and wait until it shows "Engine running".
5. In a normal cmd window: `docker version` then `docker run hello-world`. You should see "Hello from Docker!".

Docker Desktop is free for personal and learning use. On a company laptop, check the licence policy with IT.

**Pin your library versions.** The model was pickled by *your* scikit-learn version. Loading it with a different version can fail or warn. Find your versions:

```bat
pip freeze | findstr /i "fastapi uvicorn pandas scikit-learn joblib pyyaml numpy"
```

**File: `requirements-api.txt`** (replace the version numbers with what you saw; keep `scikit-learn` and `numpy` exactly equal to yours)

```text
fastapi==0.115.6
uvicorn[standard]==0.34.0
pandas==2.2.3
numpy==2.2.1
scikit-learn==1.6.1
joblib==1.4.2
pyyaml==6.0.2
```

**File: `.dockerignore`** (keeps the image small and keeps data out of it)

```text
data/
.venv/
venv/
__pycache__/
*.ipynb
.ipynb_checkpoints/
mlruns/
.git/
ui/
```

**File: `Dockerfile`**

```dockerfile
# Small official Python image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install libraries first: this layer is cached until requirements change
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Then copy the code, config and trained model
COPY src/ src/
COPY api/ api/
COPY configs/ configs/
COPY models/ models/

EXPOSE 8000

# Cloud hosts pass the port in $PORT; default to 8000 locally
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

`--host 0.0.0.0` matters: inside a container, `127.0.0.1` means "only this container", so your browser could not reach it.

**How to run.**

```bat
docker build -t churn-api:1.0 .
docker run --rm -p 8000:8000 churn-api:1.0
```

`-p 8000:8000` maps port 8000 on your PC to port 8000 in the container. `--rm` deletes the container when you stop it. Pass an environment variable with `-e`:

```bat
docker run --rm -p 8000:8000 -e CHURN_THRESHOLD=0.5 churn-api:1.0
```

**You should see something like:**

```text
[+] Building 48.3s (11/11) FINISHED
 => naming to docker.io/library/churn-api:1.0
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```

**Quick check.** Open http://127.0.0.1:8000/health: `{"status":"ok","model_loaded":true}`. If `model_loaded` is false, the image was built before you trained the model: run `python -m src.train` and build again. Also run `streamlit run ui/app.py` on your PC: it calls the container on port 8000 and works unchanged. Run `docker images` to see the image size (around 500–700 MB is normal for pandas + scikit-learn).

---

## Step 5 — README with run commands and a screenshot

**What and why.** A reviewer spends about 60 seconds on your repo. A short README with "what it does", "how to run" and one screenshot answers their questions.

This tutorial is currently `README.md`. When you finish, rename it so your project README takes its place:

```bat
ren README.md TUTORIAL.md
mkdir docs
```

Take a screenshot of the Streamlit page with a prediction (Win + Shift + S, then paste into Paint and save) as `docs\streamlit.png`.

**File: `README.md`** (new, short)

````markdown
# Churn model as a service

Telco customer churn classifier (scikit-learn Pipeline, ROC-AUC 0.84) served with
FastAPI, a Streamlit front end, and Docker.

![Streamlit UI](docs/streamlit.png)

## Run locally
```bat
pip install pandas scikit-learn joblib pyyaml fastapi "uvicorn[standard]" streamlit requests
python -m src.train                 :: needs data/WA_Fn-UseC_-Telco-Customer-Churn.csv from Kaggle
uvicorn api.main:app                :: API docs at http://127.0.0.1:8000/docs
streamlit run ui/app.py             :: UI at http://localhost:8501
```

## Run with Docker
```bat
docker build -t churn-api:1.0 .
docker run --rm -p 8000:8000 churn-api:1.0
```

## Design
- `src/` ingest -> transform -> train -> predict, settings in `configs/config.yaml`
- Pydantic schema rejects invalid input with HTTP 422
- Threshold 0.30 chosen so a missed churner costs 5x a retention offer; override with `CHURN_THRESHOLD`
````

**Quick check.** Open the README preview in VS Code (Ctrl + Shift + V). The image shows and the commands are correct.

---

## Run the whole thing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
cd 07-mlops\practice\w13-churn-api
python -m src.train
docker build -t churn-api:1.0 .
docker run --rm -p 8000:8000 churn-api:1.0
:: in a second window (venv active, same folder):
streamlit run ui/app.py
```

Final tree:

```text
w13-churn-api/
├── README.md            (your project README)
├── TUTORIAL.md          (this file)
├── Dockerfile
├── .dockerignore
├── requirements-api.txt
├── configs/config.yaml
├── docs/streamlit.png
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv   (ignored by git)
├── models/churn_pipeline.joblib, metrics.json  (joblib ignored by git)
├── src/__init__.py, config.py, ingest.py, transform.py, train.py, predict.py
├── api/__init__.py, schemas.py, main.py
└── ui/app.py
```

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 07-mlops/practice/w13-churn-api
git commit -m "w13: churn model served with FastAPI, Streamlit and Docker"
git push
```

Check `git status` first: the CSV and `.joblib` must **not** appear in the list.

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'src'` | You ran `python src\train.py` or from the wrong folder | `cd` to the project folder and use `python -m src.train` |
| `FileNotFoundError: ...Telco-Customer-Churn.csv` | Data not downloaded or wrong name | Put the exact file name in `data\` |
| `/health` shows `"model_loaded": false` | No model file when the API (or image) started | `python -m src.train`, then restart / rebuild |
| 422 Unprocessable Entity | Input does not match the schema | Read the `detail` message; values are case-sensitive (`"Yes"` not `"yes"`) |
| `[Errno 10048] ... only one usage of each socket address` | Port 8000 already used (old server still running) | Close the other window, or `uvicorn api.main:app --port 8001` |
| `docker: error during connect ... pipe/dockerDesktopLinuxEngine` | Docker Desktop not running | Start Docker Desktop and wait for "Engine running" |
| `WSL 2 installation is incomplete` | WSL missing or outdated | Admin cmd: `wsl --install` or `wsl --update`, then restart |
| `InconsistentVersionWarning` or unpickling error in the container | scikit-learn version in image differs from training | Pin the exact version from `pip freeze` in `requirements-api.txt` |
| Browser cannot reach the container | Missing `-p 8000:8000` or `--host 0.0.0.0` | Use both, as in the Dockerfile above |
| `'set' is not recognized` in PowerShell | PowerShell uses a different syntax | Use cmd, or in PowerShell `$env:CHURN_THRESHOLD="0.6"` |

## Stretch goals

1. Add `POST /predict_batch` that accepts a list of customers and returns a list of predictions.
2. Return the top 3 reasons (largest logistic regression coefficient × value) with each prediction.
3. Write a `docker-compose.yml` that starts the API and the Streamlit UI together (UI uses `API_URL=http://api:8000`).
4. Add request logging (time, input, probability) to a CSV file: this becomes your monitoring data in week 15.
5. Use a multi-stage Docker build to make the image smaller.

## What to write in the project README / resume

- "Refactored a churn classifier notebook into a modular Python package (ingest, transform, train, predict) driven by a YAML config."
- "Served the model through a FastAPI REST endpoint with pydantic validation and a Streamlit front end; containerised with Docker for reproducible deployment."
- "Exposed the cost-based decision threshold (missed churner = 5x retention cost) as an environment variable so the business can tune it without a code change."
