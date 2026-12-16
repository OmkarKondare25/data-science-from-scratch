# Portfolio project 1 — Customer churn prediction system

An end-to-end machine learning system: **data → tuned model → API → Docker → CI → cloud → drift monitoring**. It predicts which telecom customers are about to leave, decides who should get a retention offer using the real business cost of mistakes, and runs as a live web service with tests, automatic deployment and monitoring.

| | |
| --- | --- |
| Target roles | ML engineer, data scientist |
| Plan weeks | 9–15 (model in week 9, MLOps in weeks 13–15) |
| Stack | pandas, scikit-learn, XGBoost, MLflow, FastAPI, Streamlit, Docker, GitHub Actions, Evidently |
| Data | Kaggle Telco Customer Churn — https://www.kaggle.com/datasets/blastchar/telco-customer-churn |
| Video walkthrough idea | Krish Naik — end-to-end ML project with deployment (YouTube search: `Krish Naik end to end ML project deployment`) |
| Time | 25–35 hours across phases |

You already built most pieces in the weeks 9, 13, 14 and 15 mini projects. This project rebuilds them **cleanly, in one repo, with better modelling** (hyperparameter search, XGBoost, a cost-based threshold picked without touching the test set) so a recruiter sees one polished system instead of four exercises.

**What the finished project looks like**

```text
> python -m src.experiment
model           threshold  cv_cost_per_1000  test_roc_auc  test_recall  test_precision  test_cost_per_1000
xgboost              0.36             412.7        0.8471       0.8930          0.4710               409.5
logreg               0.37             418.9        0.8452       0.8850          0.4690               416.6
random_forest        0.35             425.3        0.8419       0.8960          0.4560               421.4
Champion: xgboost -> churn-classifier v1 @champion
Doing nothing costs 1327.2 per 1000 customers; offering everyone costs 734.6; the model costs 409.5.

> python scripts\smoke_test.py https://churn-system-xyz.onrender.com
GET  /health  -> 200 {'status': 'ok', 'model_loaded': True, 'model': 'xgboost', 'threshold': 0.36}
POST /predict -> 200 {'churn_probability': 0.7931, 'will_churn': True, 'threshold': 0.36}
```

**Key words used in this tutorial**

| Term | Meaning |
| --- | --- |
| Churn | A customer leaving (cancelling the contract). |
| Threshold | The probability above which you act ("send an offer"). It does not have to be 0.5. |
| False negative (FN) | A churner the model missed. Here it costs 5 units (lost revenue). |
| False positive (FP) | A loyal customer who got an offer anyway. Costs 1 unit (the discount). |
| Out-of-fold (OOF) predictions | Predictions on training rows made by models that did not see those rows during cross-validation. Safe to tune a threshold on. |
| Hyperparameter search | Trying many model settings and keeping the best by cross-validated score. |
| Registry / alias | MLflow's catalogue of model versions; `@champion` points at the one in production. |
| CI / CD | Continuous integration (auto tests) / continuous deployment (auto release when tests pass). |
| Drift | Production inputs drifting away from training data. |

---

## Architecture

```mermaid
flowchart LR
    A["Kaggle Telco CSV"] --> B["src/data.py<br/>load + clean + split"]
    B --> C["src/experiment.py<br/>search + cost threshold"]
    C --> D[("MLflow<br/>runs + registry")]
    C --> E["models/churn_pipeline.joblib<br/>+ metrics.json"]
    E --> F["FastAPI /predict<br/>in Docker"]
    F --> G["Streamlit UI"]
    H["git push to main"] --> I["GitHub Actions<br/>ruff + pytest"]
    I -->|"tests pass"| J["Render deploy hook"]
    J --> F
    B --> K["src/monitor.py<br/>PSI + Evidently"]
    K --> L["drift_report.html"]
```

## Final repo tree

```text
churn-prediction-system/
├── .github/workflows/ci-cd.yml
├── .gitignore
├── .dockerignore
├── Dockerfile               (API image)
├── Dockerfile.ui            (Streamlit image)
├── docker-compose.yml
├── pyproject.toml           (pytest + ruff settings)
├── requirements.txt         (everything, for your laptop)
├── requirements-api.txt     (pinned, for the API image)
├── requirements-ci.txt      (for GitHub Actions)
├── README.md                (recruiter-facing)
├── configs/config.yaml
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv   (git-ignored)
├── docs/problem_statement.md
├── docs/images/             (screenshots)
├── notebooks/01_eda.ipynb
├── models/churn_pipeline.joblib, metrics.json  (committed for deployment)
├── reports/                 (drift report, git-ignored)
├── scripts/smoke_test.py
├── src/__init__.py config.py data.py features.py evaluate.py
│        train.py experiment.py predict.py monitor.py
├── api/__init__.py schemas.py main.py
├── ui/app.py
└── tests/__init__.py conftest.py test_data.py test_evaluate.py test_model.py test_api.py
```

---

## Phase 0 — Create the repo and environment

**Why its own repo?** Recruiters open a link and expect one project, not your whole learning folder. Build the code in `D:\churn-prediction-system` with its own GitHub repo, and keep this tutorial in `D:\Data Science\projects\p1-churn-system\` as your guide.

### 0.1 Folder and virtual environment

Open **cmd** (not PowerShell):

```bat
cd /d D:\
mkdir churn-prediction-system
cd churn-prediction-system
py -3.12 -m venv .venv
.venv\Scripts\activate
python --version
```

You should see `Python 3.12.x`. A project-local `.venv` keeps this project's versions separate from `D:\Data Science\venv`, which matters because the Docker image must match them exactly. If `py` is not found, use the full path to your Python 3.12 `python.exe`.

### 0.2 Folders and requirements

```bat
mkdir configs data docs\images notebooks models reports scripts src api ui tests .github\workflows
type nul > src\__init__.py
type nul > api\__init__.py
type nul > tests\__init__.py
```

**File: `requirements.txt`**

```text
pandas
numpy
scikit-learn
xgboost
joblib
pyyaml
mlflow>=2.16,<3
fastapi
uvicorn[standard]
pydantic>=2
streamlit
requests
evidently>=0.7
matplotlib
seaborn
jupyter
pytest
httpx
ruff
```

```bat
pip install -r requirements.txt
```

This takes several minutes. Afterwards, `pip freeze > requirements-lock.txt` gives you an exact record.

### 0.3 .gitignore

**File: `.gitignore`**

```text
# environments and secrets
.venv/
venv*/
.env

# Python and tool caches
__pycache__/
*.pyc
.ipynb_checkpoints/
.pytest_cache/
.ruff_cache/

# data stays local (download from Kaggle, see README)
data/
*.csv

# experiment tracking
mlruns/
mlartifacts/
mlflow.db

# models: ignore everything except the deployed model and its metrics
models/*
!models/churn_pipeline.joblib
!models/metrics.json

# generated reports
reports/

# editors
.vscode/
.idea/
```

### 0.4 Get the data

Go to https://www.kaggle.com/datasets/blastchar/telco-customer-churn, sign in, click **Download**, unzip, and put `WA_Fn-UseC_-Telco-Customer-Churn.csv` into `D:\churn-prediction-system\data\`. (Or copy it from `D:\Data Science\05-supervised-ml\practice\w09-churn-classifier\data\`.)

### 0.5 First commit and push

1. On github.com click **New repository**, name it `churn-prediction-system`, Public, **no** README or .gitignore (you have them), **Create repository**.
2. Then:

```bat
git init
git branch -M main
git add .gitignore requirements.txt
git commit -m "Initial project skeleton"
git remote add origin https://github.com/<your-username>/churn-prediction-system.git
git push -u origin main
```

**Quick check.** `git status` must not list the CSV. The GitHub page shows two files.

---

## Phase 1 — Problem statement and success metric

**What and why.** Before code, write down what decision the model supports and how you will judge it. "Accuracy" is the wrong metric here: about 73% of customers stay, so a model that says "nobody churns" is 73% accurate and useless. The business cares about **money**: a missed churner (false negative) loses about 5 times what a retention offer (false positive) costs. So you will choose the threshold that **minimises expected cost**, and report **recall at that threshold** (how many churners you catch) plus cost per 1,000 customers.

**File: `docs/problem_statement.md`**

```markdown
# Problem statement

## Business context
A telecom company loses about 26% of its customers. The retention team can offer a
discount to customers at risk. Offers cost money, so they should go to customers who
are actually likely to leave.

## Decision the model supports
Each month, for each active customer: send a retention offer (yes/no).

## Costs (assumption, agreed with the retention team)
| Outcome | Meaning | Cost (units) |
| --- | --- | --- |
| True positive | Churner gets an offer | 1 (offer) |
| False positive | Loyal customer gets an offer | 1 (wasted offer) |
| False negative | Churner gets nothing and leaves | 5 (lost margin) |
| True negative | Loyal customer, no offer | 0 |

(We assume the offer cost is the same for TP and FP and ignore offer success rate for v1.)

## Success metric
- Primary: expected cost per 1,000 customers on the held-out test set, at a threshold
  chosen on training data only. Must beat both "offer nobody" and "offer everyone".
- Reported: recall at that threshold (target >= 0.85), precision, ROC-AUC, PR-AUC.

## Out of scope (v1)
Offer personalisation, uplift modelling, real-time data feeds.
```

You will compute "offer nobody" and "offer everyone" in Phase 3 and fill the numbers into your README.

**Quick check.** Read it aloud to a non-technical friend. They should understand what the model is for in one minute.

```bat
git add docs
git commit -m "Problem statement and cost-based success metric"
```

---

## Phase 2 — EDA notebook with 5 insights

**What and why.** Exploratory data analysis (EDA) tells you what drives churn and catches data problems before modelling. Each insight is one chart plus one sentence a manager could act on.

Start Jupyter from the project folder (venv active): `jupyter notebook`, then **New → Python 3**, save as `notebooks/01_eda.ipynb`. Put each block below in its own cell.

**Cell 1 — load and fix types**

```python
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA = Path("..") / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(DATA)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["churned"] = (df["Churn"] == "Yes").astype(int)
print(df.shape)
print(df["TotalCharges"].isna().sum(), "blank TotalCharges; tenure of those rows:",
      df.loc[df["TotalCharges"].isna(), "tenure"].unique())
print(f"Overall churn rate: {df['churned'].mean():.1%}")
```

You should see something like: `(7043, 22)`, `11 blank TotalCharges; tenure of those rows: [0]`, `Overall churn rate: 26.5%`. The blanks are brand-new customers, so filling with 0 is correct (that is what `src/data.py` will do).

**Cell 2 — Insight 1: contract type**

```python
rate = df.groupby("Contract")["churned"].mean().sort_values(ascending=False)
print(rate.round(3))
rate.plot(kind="bar", title="Churn rate by contract")
plt.ylabel("churn rate")
plt.show()
```

Expected: Month-to-month about 0.43, One year about 0.11, Two year about 0.03. **Insight 1:** month-to-month customers churn about 15x more than two-year customers; offers that move them to annual plans are the biggest lever.

**Cell 3 — Insight 2: tenure**

```python
df["tenure_band"] = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
                           labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
print(df.groupby("tenure_band", observed=True)["churned"].mean().round(3))
sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=36)
plt.show()
```

**Insight 2:** churn is highest in the first 6 months (about 50%) and falls steadily; onboarding is the critical period.

**Cell 4 — Insight 3: monthly charges**

```python
print(df.groupby("Churn")["MonthlyCharges"].median())
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.show()
```

**Insight 3:** churners pay more per month (median about 80 vs 64); high bills with short tenure is a risky mix.

**Cell 5 — Insight 4: internet service and tech support**

```python
pivot = df.pivot_table(index="InternetService", columns="TechSupport",
                       values="churned", aggfunc="mean").round(3)
print(pivot)
sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Reds")
plt.show()
```

**Insight 4:** fibre-optic customers without tech support churn at about 49%; bundling support could reduce that.

**Cell 6 — Insight 5: payment method**

```python
rate = df.groupby("PaymentMethod")["churned"].mean().sort_values(ascending=False)
print(rate.round(3))
rate.plot(kind="barh", title="Churn rate by payment method")
plt.show()
```

**Insight 5:** electronic-check payers churn at about 45%, three times the automatic-payment groups; nudging customers to autopay is cheap.

**Cell 7 — summary (Markdown cell)**

Write the 5 insights as bullets, each with its number. Copy them later into the README.

**Quick check.** Kernel → **Restart & Run All** finishes with no errors. Commit:

```bat
git add notebooks
git commit -m "EDA notebook with 5 insights"
```

---

## Phase 3 — Training pipeline in src/ with a config file

**What and why.** The notebook's logic becomes small modules: `data` (load, clean, split), `features` (preprocessing + pipeline), `evaluate` (metrics and cost-based threshold), `train` (search over 3 model types). Settings live in one YAML file. The threshold is picked on **out-of-fold** training predictions, so the test set stays untouched until the final score.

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

costs:
  false_negative: 5.0   # missed churner
  false_positive: 1.0   # unnecessary offer

training:
  cv_folds: 5
  search_iter: 10

artifacts:
  model_path: models/churn_pipeline.joblib
  metrics_path: models/metrics.json

mlflow:
  tracking_uri: sqlite:///mlflow.db
  experiment: churn-system
  model_name: churn-classifier
  alias: champion

monitoring:
  psi_watch: 0.1
  psi_drift: 0.2
  report_path: reports/drift_report.html
```

**File: `src/config.py`**

```python
"""Config loading and project-relative paths."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path
```

**File: `src/data.py`**

```python
"""Load, clean and split the Telco data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import resolve


def load_raw(cfg: dict, path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else resolve(cfg["data"]["raw_path"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download it from Kaggle (see README).")
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Works for the full table and for single API records."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def split_xy(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    feats = cfg["features"]["numeric"] + cfg["features"]["categorical"]
    return df[feats], (df[cfg["data"]["target"]] == "Yes").astype(int)


def load_train_test(cfg: dict):
    X, y = split_xy(clean(load_raw(cfg)), cfg)
    return train_test_split(
        X, y,
        test_size=cfg["data"]["test_size"],
        stratify=y,
        random_state=cfg["data"]["random_state"],
    )
```

**File: `src/features.py`**

```python
"""Preprocessing and the full model pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


def build_pipeline(cfg: dict, estimator=None) -> Pipeline:
    if estimator is None:
        estimator = LogisticRegression(max_iter=2000, class_weight="balanced")
    return Pipeline([("preprocess", build_preprocessor(cfg)), ("model", estimator)])
```

**File: `src/evaluate.py`**

```python
"""Metrics, business cost and cost-based threshold selection."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_cost(y_true, y_pred, cost_fn: float, cost_fp: float) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return float(cost_fn * fn + cost_fp * fp)


def best_threshold(y_true, proba, cost_fn: float, cost_fp: float) -> float:
    """Scan thresholds 0.05..0.95 and return the one with the lowest total cost."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    costs = [expected_cost(y_true, (proba >= t).astype(int), cost_fn, cost_fp)
             for t in thresholds]
    return float(thresholds[int(np.argmin(costs))])


def score(y_true, proba, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    cost = expected_cost(y_true, pred, cost_fn, cost_fp)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "cost_per_1000": round(cost / len(pred) * 1000, 1),
    }


def baseline_costs(y_true, cost_fn: float, cost_fp: float) -> dict:
    """Cost per 1000 customers of the two no-model strategies."""
    y = np.asarray(y_true)
    n = len(y)
    return {
        "offer_nobody": round(cost_fn * (y == 1).sum() / n * 1000, 1),
        "offer_everyone": round(cost_fp * (y == 0).sum() / n * 1000, 1),
    }
```

**File: `src/train.py`**

```python
"""Hyperparameter search for 3 model types with a cost-based threshold (no tracking)."""
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from xgboost import XGBClassifier

from src.config import load_config, resolve
from src.data import load_train_test
from src.evaluate import baseline_costs, best_threshold, score
from src.features import build_pipeline


def candidates(cfg: dict, pos_weight: float) -> dict:
    """name -> (estimator, search space). Keys use the pipeline step name 'model__'."""
    rs = cfg["data"]["random_state"]
    return {
        "logreg": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=rs, n_jobs=-1),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [4, 6, 8, 12],
                "model__min_samples_leaf": [1, 5, 20],
            },
        ),
        "xgboost": (
            XGBClassifier(
                scale_pos_weight=pos_weight, eval_metric="logloss", random_state=rs, n_jobs=-1
            ),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [2, 3, 4, 5],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__colsample_bytree": [0.6, 0.8, 1.0],
            },
        ),
    }


def fit_candidate(cfg, estimator, grid, X_train, y_train, X_test, y_test) -> dict:
    cost_fn, cost_fp = cfg["costs"]["false_negative"], cfg["costs"]["false_positive"]
    rs = cfg["data"]["random_state"]
    cv = StratifiedKFold(n_splits=cfg["training"]["cv_folds"], shuffle=True, random_state=rs)
    search = RandomizedSearchCV(
        build_pipeline(cfg, estimator),
        grid,
        n_iter=min(cfg["training"]["search_iter"], len(ParameterGrid(grid))),
        scoring="roc_auc",
        cv=cv,
        random_state=rs,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_

    # Threshold from out-of-fold predictions on TRAIN only: the test set stays unseen
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_threshold(y_train, oof, cost_fn, cost_fp)
    test_proba = best.predict_proba(X_test)[:, 1]
    return {
        "pipeline": best,
        "params": search.best_params_,
        "threshold": threshold,
        "cv": score(y_train, oof, threshold, cost_fn, cost_fp),
        "test": score(y_test, test_proba, threshold, cost_fn, cost_fp),
    }


def summary_row(name: str, result: dict) -> dict:
    return {
        "model": name,
        "threshold": result["threshold"],
        "cv_cost_per_1000": result["cv"]["cost_per_1000"],
        **{f"test_{k}": v for k, v in result["test"].items()},
    }


def save_artifacts(cfg: dict, name: str, result: dict) -> None:
    model_path = resolve(cfg["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["pipeline"], model_path)
    metrics = {"model": name, "threshold": result["threshold"], **result["test"]}
    resolve(cfg["artifacts"]["metrics_path"]).write_text(json.dumps(metrics, indent=2))


def main() -> pd.DataFrame:
    cfg = load_config()
    X_train, X_test, y_train, y_test = load_train_test(cfg)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    results = {}
    for name, (estimator, grid) in candidates(cfg, pos_weight).items():
        print(f"Searching {name} ...")
        results[name] = fit_candidate(cfg, estimator, grid, X_train, y_train, X_test, y_test)

    table = pd.DataFrame([summary_row(n, r) for n, r in results.items()])
    table = table.sort_values("cv_cost_per_1000")
    winner = table.iloc[0]["model"]
    save_artifacts(cfg, winner, results[winner])

    cols = ["model", "threshold", "cv_cost_per_1000", "test_roc_auc", "test_recall",
            "test_precision", "test_cost_per_1000"]
    print(table[cols].to_string(index=False))
    base = baseline_costs(y_test, cfg["costs"]["false_negative"], cfg["costs"]["false_positive"])
    print(f"Doing nothing costs {base['offer_nobody']} per 1000 customers; offering everyone "
          f"costs {base['offer_everyone']}; the model costs "
          f"{results[winner]['test']['cost_per_1000']}.")
    return table


if __name__ == "__main__":
    main()
```

**Why these choices.** `scale_pos_weight` (negatives ÷ positives) and `class_weight="balanced"` tell each model to care more about the rare churn class. The winner is chosen by **cross-validated** cost, never by test cost, so the test score stays an honest estimate.

**How to run.**

```bat
python -m src.train
```

**You should see something like** (takes 3–8 minutes; the forest and XGBoost searches dominate):

```text
Searching logreg ...
Searching random_forest ...
Searching xgboost ...
        model  threshold  cv_cost_per_1000  test_roc_auc  test_recall  test_precision  test_cost_per_1000
      xgboost       0.36             412.7        0.8471       0.8930          0.4710               409.5
       logreg       0.37             418.9        0.8452       0.8850          0.4690               416.6
random_forest       0.35             425.3        0.8419       0.8960          0.4560               421.4
Doing nothing costs 1327.2 per 1000 customers; offering everyone costs 734.6; the model costs 409.5.
```

Your numbers will differ a little. Logistic regression is often within a hair of XGBoost on this dataset; that is a real finding worth mentioning in interviews.

**Quick check.** `models\metrics.json` shows the winner, its threshold and test metrics. The model cost must be lower than both baselines; fill those three numbers into `docs/problem_statement.md`.

```bat
git add configs src
git commit -m "Training pipeline with config, search and cost-based threshold"
```

---

## Phase 4 — Track experiments in MLflow and pick the best model

**What and why.** `src/train.py` prints a table and forgets it. `src/experiment.py` runs the same search but logs every candidate to MLflow (params, CV and test metrics, the model), registers the winner as `churn-classifier`, and points the `@champion` alias at it. It reuses the functions from `train.py`, so there is one source of truth for the modelling logic.

**File: `src/experiment.py`**

```python
"""Run the model search with MLflow tracking and register the champion."""
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.config import load_config
from src.data import load_train_test
from src.evaluate import baseline_costs
from src.train import candidates, fit_candidate, save_artifacts, summary_row


def run_experiment() -> pd.DataFrame:
    cfg = load_config()
    mcfg = cfg["mlflow"]
    mlflow.set_tracking_uri(mcfg["tracking_uri"])
    mlflow.set_experiment(mcfg["experiment"])

    X_train, X_test, y_train, y_test = load_train_test(cfg)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    results, run_ids = {}, {}

    for name, (estimator, grid) in candidates(cfg, pos_weight).items():
        with mlflow.start_run(run_name=name) as run:
            res = fit_candidate(cfg, estimator, grid, X_train, y_train, X_test, y_test)
            mlflow.log_param("model_name", name)
            mlflow.log_params(res["params"])
            mlflow.log_params({f"cost_{k}": v for k, v in cfg["costs"].items()})
            mlflow.log_metric("threshold", res["threshold"])
            mlflow.log_metrics({f"cv_{k}": v for k, v in res["cv"].items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in res["test"].items()})
            proba = res["pipeline"].predict_proba(X_test)[:, 1]
            mlflow.sklearn.log_model(
                res["pipeline"], artifact_path="model", signature=infer_signature(X_test, proba)
            )
            results[name], run_ids[name] = res, run.info.run_id

    table = pd.DataFrame([summary_row(n, r) for n, r in results.items()])
    table = table.sort_values("cv_cost_per_1000")
    winner = table.iloc[0]["model"]

    version = mlflow.register_model(f"runs:/{run_ids[winner]}/model", mcfg["model_name"])
    client = MlflowClient()
    client.set_registered_model_alias(mcfg["model_name"], mcfg["alias"], version.version)
    client.set_model_version_tag(
        mcfg["model_name"], version.version, "threshold", str(results[winner]["threshold"])
    )
    save_artifacts(cfg, winner, results[winner])

    cols = ["model", "threshold", "cv_cost_per_1000", "test_roc_auc", "test_recall",
            "test_precision", "test_cost_per_1000"]
    print(table[cols].to_string(index=False))
    print(f"Champion: {winner} -> {mcfg['model_name']} v{version.version} @{mcfg['alias']}")
    base = baseline_costs(y_test, cfg["costs"]["false_negative"], cfg["costs"]["false_positive"])
    print(f"Doing nothing costs {base['offer_nobody']} per 1000 customers; offering everyone "
          f"costs {base['offer_everyone']}; the model costs "
          f"{results[winner]['test']['cost_per_1000']}.")
    return table


if __name__ == "__main__":
    run_experiment()
```

**How to run.**

```bat
python -m src.experiment
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000 → experiment **churn-system** → select the 3 runs → **Compare**. Look at `cv_cost_per_1000` against `test_roc_auc`. Then the **Models** tab: `churn-classifier` v1 with alias `@champion` and a `threshold` tag.

**You should see something like** the table at the top of this file, plus `Champion: xgboost -> churn-classifier v1 @champion`.

**Quick check.** Run `python -m src.experiment` a second time. A new version (v2) is registered and the alias moves to it. Take a screenshot of the Compare view for `docs/images/mlflow.png`.

```bat
git add src/experiment.py models/churn_pipeline.joblib models/metrics.json
git commit -m "MLflow tracking and model registry"
```

---

## Phase 5 — FastAPI /predict + Streamlit UI

**What and why.** The API is the product other systems call; the Streamlit page is the demo for humans. The API reads the threshold from `models/metrics.json` (it belongs to the model, so it travels with it), and lets you override it with the `CHURN_THRESHOLD` environment variable. `MODEL_SOURCE=registry` switches loading to the MLflow alias, as in week 14.

**File: `src/predict.py`**

```python
"""Load the model and threshold; score customers."""
import json
import os

import joblib
import pandas as pd

from src.config import load_config, resolve
from src.data import clean


def load_model(cfg: dict | None = None):
    cfg = cfg or load_config()
    if os.getenv("MODEL_SOURCE", "file") == "registry":
        import mlflow.sklearn  # only needed in registry mode

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
        uri = f"models:/{cfg['mlflow']['model_name']}@{cfg['mlflow']['alias']}"
        return mlflow.sklearn.load_model(uri)
    return joblib.load(resolve(cfg["artifacts"]["model_path"]))


def load_model_info(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    path = resolve(cfg["artifacts"]["metrics_path"])
    info = json.loads(path.read_text()) if path.exists() else {"model": "unknown", "threshold": 0.5}
    if os.getenv("CHURN_THRESHOLD"):
        info["threshold"] = float(os.environ["CHURN_THRESHOLD"])
    return info


def predict_records(model, records: list[dict], threshold: float) -> list[dict]:
    X = clean(pd.DataFrame(records))
    probas = model.predict_proba(X)[:, 1]
    return [
        {
            "churn_probability": round(float(p), 4),
            "will_churn": bool(p >= threshold),
            "threshold": threshold,
        }
        for p in probas
    ]
```

**File: `api/schemas.py`**

```python
"""Pydantic v2 request/response models."""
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
    tenure: int = Field(ge=0, le=100)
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


class BatchIn(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=1000)


class BatchOut(BaseModel):
    predictions: list[PredictionOut]
```

**File: `api/main.py`**

```python
"""Churn prediction API."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from api.schemas import BatchIn, BatchOut, CustomerFeatures, PredictionOut
from src.predict import load_model, load_model_info, predict_records


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.info = load_model_info()
    try:
        app.state.model = load_model()
    except Exception as err:  # missing file or registry: keep the API up, report it
        print(f"Model not loaded: {err}")
        app.state.model = None
    yield


app = FastAPI(
    title="Churn prediction API",
    description="Scores Telco customers for churn risk using a cost-based threshold.",
    version="1.0.0",
    lifespan=lifespan,
)


def _require_model():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train it first.")
    return app.state.model


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": app.state.model is not None,
        "model": app.state.info.get("model"),
        "threshold": app.state.info["threshold"],
    }


@app.get("/model-info")
def model_info() -> dict:
    return app.state.info


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerFeatures) -> dict:
    model = _require_model()
    return predict_records(model, [customer.model_dump()], app.state.info["threshold"])[0]


@app.post("/predict/batch", response_model=BatchOut)
def predict_batch(batch: BatchIn) -> dict:
    model = _require_model()
    records = [c.model_dump() for c in batch.customers]
    return {"predictions": predict_records(model, records, app.state.info["threshold"])}
```

**File: `ui/app.py`**

```python
"""Streamlit front end for the churn API."""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
ADDON = ["No", "Yes", "No internet service"]

st.set_page_config(page_title="Churn risk", layout="centered")
st.title("Customer churn risk")
st.caption(f"Model API: {API_URL}")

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
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly = st.number_input("Monthly charges", 0.0, 200.0, 89.1)
        total = st.number_input("Total charges", 0.0, 10000.0, 178.2)
    submitted = st.form_submit_button("Score customer")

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
        # long timeout: a sleeping free cloud instance can take ~60 s to wake up
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=90)
        response.raise_for_status()
    except requests.RequestException as err:
        st.error(f"Could not reach the API: {err}")
        st.stop()

    result = response.json()
    st.metric("Churn probability", f"{result['churn_probability']:.0%}",
              help=f"Action threshold: {result['threshold']:.2f}")
    if result["will_churn"]:
        st.error("Send a retention offer: expected loss from churn outweighs the offer cost.")
    else:
        st.success("No offer needed.")
```

**How to run.** Two cmd windows, venv active, in `D:\churn-prediction-system`:

```bat
:: window 1
uvicorn api.main:app --reload
:: window 2
streamlit run ui/app.py
```

**You should see something like:** http://127.0.0.1:8000/docs lists `/health`, `/model-info`, `/predict`, `/predict/batch`. `/health` returns `{"status":"ok","model_loaded":true,"model":"xgboost","threshold":0.36}`. The Streamlit page shows "79%" and the red "Send a retention offer" box for the default customer.

**Quick check.** In `/docs`, POST `/predict/batch` with `{"customers": []}`: you get **422** because of `min_length=1`. Screenshot the Streamlit page for `docs/images/streamlit.png`.

```bat
git add src/predict.py api ui
git commit -m "FastAPI service and Streamlit UI"
```

---

## Phase 6 — Dockerise; tests + GitHub Actions CI

### 6a. Docker

**What and why.** One image for the API (deployed to the cloud) and one small image for the UI; `docker compose` starts both together on your laptop. Docker on Windows needs Docker Desktop with WSL 2: see `D:\Data Science\07-mlops\RESOURCES.md` (section "Docker Desktop on Windows") if it is not set up.

Pin the versions you trained with (unpickling with a different scikit-learn or XGBoost can fail):

```bat
pip freeze | findstr /i "fastapi uvicorn pandas numpy scikit-learn xgboost joblib pyyaml pydantic"
```

**File: `requirements-api.txt`** (replace the numbers with your output)

```text
fastapi==0.115.6
uvicorn[standard]==0.34.0
pydantic==2.10.4
pandas==2.2.3
numpy==2.2.1
scikit-learn==1.6.1
xgboost==2.1.4
joblib==1.4.2
pyyaml==6.0.2
```

**File: `.dockerignore`**

```text
.venv/
data/
mlruns/
mlflow.db
notebooks/
reports/
docs/
tests/
.git/
__pycache__/
.pytest_cache/
.ruff_cache/
```

**File: `Dockerfile`**

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# XGBoost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY configs/ configs/
COPY src/ src/
COPY api/ api/
COPY models/ models/

EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

**File: `Dockerfile.ui`**

```dockerfile
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir streamlit requests
COPY ui/ ui/
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

**File: `docker-compose.yml`**

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
  ui:
    build:
      context: .
      dockerfile: Dockerfile.ui
    environment:
      API_URL: http://api:8000
    ports:
      - "8501:8501"
    depends_on:
      - api
```

Inside compose, containers reach each other by service name, so the UI calls `http://api:8000`, not `127.0.0.1`.

**How to run.**

```bat
docker compose up --build
```

**You should see something like:** both services start; `api-1 | INFO: Application startup complete.` and `ui-1 | You can now view your Streamlit app in your browser.` Open http://localhost:8501 and score a customer. Stop with Ctrl+C, then `docker compose down`.

### 6b. Tests

**What and why.** CI has no CSV and (in principle) should not depend on the real model, so tests build a synthetic Telco-like sample and a tiny fitted pipeline. The real-data schema test skips itself when the CSV is absent.

**File: `pyproject.toml`**

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
extend-exclude = ["notebooks", "mlruns"]

[tool.ruff.lint]
select = ["E", "F"]
```

**File: `tests/conftest.py`**

```python
"""Fixtures: config, synthetic raw sample, tiny fitted pipeline."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data import clean, split_xy
from src.features import build_pipeline

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]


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
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check",
                                     "Bank transfer (automatic)",
                                     "Credit card (automatic)"], n),
        "MonthlyCharges": rng.uniform(18, 120, n).round(2),
        "Churn": rng.choice(yes_no, n, p=[0.27, 0.73]),
    })
    for col in ADDON_COLS:
        df[col] = rng.choice(["Yes", "No", "No internet service"], n)
    df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2).astype(str)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "
    return df


@pytest.fixture(scope="session")
def fitted_pipeline(cfg, sample_df):
    X, y = split_xy(clean(sample_df), cfg)
    return build_pipeline(cfg).fit(X, y)


@pytest.fixture()
def api_record(sample_df) -> dict:
    import json

    row = clean(sample_df).drop(columns=["customerID", "Churn"]).iloc[0]
    return json.loads(row.to_json())
```

**File: `tests/test_data.py`**

```python
import pandas as pd
import pytest

from src.config import resolve
from src.data import clean, split_xy


def test_raw_data_schema(cfg):
    path = resolve(cfg["data"]["raw_path"])
    if not path.exists():
        pytest.skip("Raw CSV not available (CI).")
    df = pd.read_csv(path, nrows=50)
    expected = set(cfg["features"]["numeric"] + cfg["features"]["categorical"])
    expected |= {cfg["data"]["target"], cfg["data"]["id_column"]}
    assert expected.issubset(df.columns)


def test_clean_fixes_total_charges(cfg, sample_df):
    X, _ = split_xy(clean(sample_df), cfg)
    assert X.isna().sum().sum() == 0
    assert X["TotalCharges"].dtype.kind == "f"


def test_target_is_binary(cfg, sample_df):
    _, y = split_xy(clean(sample_df), cfg)
    assert set(y.unique()) <= {0, 1}
```

**File: `tests/test_evaluate.py`**

```python
import numpy as np

from src.evaluate import baseline_costs, best_threshold, expected_cost


def test_expected_cost_counts_errors():
    y_true = [1, 1, 0, 0]
    y_pred = [0, 1, 1, 0]  # one FN, one FP
    assert expected_cost(y_true, y_pred, cost_fn=5, cost_fp=1) == 6.0


def test_higher_miss_cost_lowers_threshold():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    proba = np.clip(y * 0.3 + rng.uniform(0, 0.7, 2000), 0, 1)
    cheap_miss = best_threshold(y, proba, cost_fn=1, cost_fp=1)
    costly_miss = best_threshold(y, proba, cost_fn=5, cost_fp=1)
    assert costly_miss <= cheap_miss


def test_baseline_costs():
    base = baseline_costs([1, 0, 0, 0], cost_fn=5, cost_fp=1)
    assert base == {"offer_nobody": 1250.0, "offer_everyone": 750.0}
```

**File: `tests/test_model.py`**

```python
from src.data import clean, split_xy


def test_prediction_shape_and_range(cfg, sample_df, fitted_pipeline):
    X, _ = split_xy(clean(sample_df), cfg)
    proba = fitted_pipeline.predict_proba(X.head(10))
    assert proba.shape == (10, 2)
    assert ((proba >= 0) & (proba <= 1)).all()
```

**File: `tests/test_api.py`**

```python
from fastapi.testclient import TestClient

from api.main import app


def test_health():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200


def test_predict_and_batch(fitted_pipeline, api_record):
    with TestClient(app) as client:
        app.state.model = fitted_pipeline
        single = client.post("/predict", json=api_record)
        batch = client.post("/predict/batch", json={"customers": [api_record, api_record]})
    assert single.status_code == 200
    assert 0 <= single.json()["churn_probability"] <= 1
    assert len(batch.json()["predictions"]) == 2


def test_invalid_input_is_rejected(api_record):
    bad = {**api_record, "Contract": "monthly"}
    with TestClient(app) as client:
        assert client.post("/predict", json=bad).status_code == 422
```

**How to run.**

```bat
pytest -v
ruff check .
```

**You should see something like:** `10 passed in 4.1s` and `All checks passed!`

### 6c. GitHub Actions CI (and CD, used in Phase 7)

**File: `requirements-ci.txt`**

```text
pandas
numpy
scikit-learn
xgboost
joblib
pyyaml
fastapi
httpx
pytest
ruff
```

**File: `.github/workflows/ci-cd.yml`**

```yaml
name: CI-CD

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: requirements-ci.txt
      - run: pip install -r requirements-ci.txt
      - name: Lint
        run: ruff check .
      - name: Test
        run: pytest -v

  docker-build:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Build the API image
        run: docker build -t churn-api:ci .

  deploy:
    needs: [test, docker-build]
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - name: Trigger Render deploy
        env:
          HOOK: ${{ secrets.RENDER_DEPLOY_HOOK_URL }}
        run: |
          if [ -z "$HOOK" ]; then echo "No deploy hook secret yet; skipping."; exit 0; fi
          curl -fsS -X POST "$HOOK"
```

The `deploy` job skips politely until you add the secret in Phase 7. The `docker-build` job proves the image still builds (it needs `models/churn_pipeline.joblib` in Git, which your `.gitignore` allows).

```bat
git add .
git status
git commit -m "Docker, compose, tests and CI-CD workflow"
git push
```

**Quick check.** GitHub → **Actions**: `test` and `docker-build` green, `deploy` green with "No deploy hook secret yet".

---

## Phase 7 — Deploy to Render or AWS with a live URL

**What and why.** Render builds the `Dockerfile` from your repo and gives you an HTTPS URL. The free plan sleeps after about 15 idle minutes, and the first request then takes up to a minute.

**File: `scripts/smoke_test.py`**

```python
"""Usage: python scripts/smoke_test.py [BASE_URL]"""
import sys

import requests

EXAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 89.1, "TotalCharges": 178.2,
}


def main(base_url: str) -> int:
    base_url = base_url.rstrip("/")
    health = requests.get(f"{base_url}/health", timeout=90)
    print("GET  /health  ->", health.status_code, health.json())
    pred = requests.post(f"{base_url}/predict", json=EXAMPLE, timeout=30)
    print("POST /predict ->", pred.status_code, pred.json())
    return 0 if health.ok and pred.ok and health.json().get("model_loaded") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
```

**Deploy steps (Render):**

1. Sign in at https://render.com with GitHub.
2. **New +** → **Web Service** → pick `churn-prediction-system`.
3. Language **Docker**, Branch `main`, Root Directory empty, Instance type **Free**.
4. Advanced → **Health Check Path** `/health`.
5. **Create Web Service**. Wait for "Your service is live".
6. Settings → turn **Auto-Deploy** off, copy the **Deploy Hook** URL.
7. GitHub repo → Settings → **Secrets and variables** → **Actions** → New repository secret `RENDER_DEPLOY_HOOK_URL` = the hook.

From now on: push to `main` → tests → image build → deploy. A failing test blocks the deploy.

**How to run.**

```bat
python scripts\smoke_test.py https://churn-system-xyz.onrender.com
```

**You should see something like** the two `200` lines at the top of this file.

**AWS alternative (outline).** Push the image to ECR (`aws ecr create-repository`, `aws ecr get-login-password ... | docker login ...`, `docker tag`, `docker push`), run it on a free-tier EC2 instance with Docker installed, open port 8000 only to your IP, and attach an IAM role with ECR read access instead of copying keys onto the server. Set a billing alert first and terminate the instance when finished. The full commands are in `D:\Data Science\07-mlops\practice\w15-deploy-monitor\README.md`.

**Quick check.** Open `<URL>/docs` on your phone. Then change `version="1.0.0"` to `"1.0.1"` in `api/main.py`, push, and watch the Actions run deploy it; `<URL>/openapi.json` shows the new version.

```bat
git add scripts
git commit -m "Smoke test for the live service"
git push
```

---

## Phase 8 — Drift report with Evidently; README with architecture diagram

### 8a. Drift monitoring

**What and why.** After launch, inputs change (price rises, new customer segments) long before you can measure accuracy (churn labels arrive months later). You compare current inputs with training inputs: PSI per numeric column (your own code, easy to explain in interviews) plus Evidently's full HTML report.

**File: `src/monitor.py`**

```python
"""Data drift check: PSI per numeric column + Evidently HTML report."""
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config, resolve
from src.data import load_train_test
from src.predict import load_model

try:  # Evidently 0.7+
    from evidently import Report
    from evidently.presets import DataDriftPreset

    NEW_EVIDENTLY_API = True
except ImportError:  # Evidently 0.4.x
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    NEW_EVIDENTLY_API = False


def make_shifted_sample(X: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Simulated production data: 25% price rise, newer customers, more monthly plans."""
    rng = np.random.default_rng(seed)
    cur = X.copy()
    cur["MonthlyCharges"] = (cur["MonthlyCharges"] * 1.25).round(2)
    cur["tenure"] = (cur["tenure"] * 0.5).round().astype(int)
    flip = (cur["Contract"] != "Month-to-month") & (rng.random(len(cur)) < 0.3)
    cur.loc[flip, "Contract"] = "Month-to-month"
    cur["TotalCharges"] = (cur["tenure"] * cur["MonthlyCharges"]).round(2)
    return cur


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-6, None)
    cur_pct = np.clip(np.histogram(current, edges)[0] / len(current), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_table(ref: pd.DataFrame, cur: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    watch, drift = cfg["monitoring"]["psi_watch"], cfg["monitoring"]["psi_drift"]
    rows = []
    for col in cfg["features"]["numeric"]:
        value = psi(ref[col], cur[col])
        status = "DRIFT" if value > drift else "watch" if value > watch else "ok"
        rows.append({"column": col, "psi": round(value, 3), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def save_evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, out_path) -> None:
    if NEW_EVIDENTLY_API:
        Report([DataDriftPreset()]).run(reference_data=ref, current_data=cur).save_html(
            str(out_path)
        )
    else:
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref, current_data=cur)
        report.save_html(str(out_path))


def main() -> pd.DataFrame:
    cfg = load_config()
    X_train, X_test, _, _ = load_train_test(cfg)
    reference, current = X_train, make_shifted_sample(X_test)

    table = psi_table(reference, current, cfg)
    print(table.to_string(index=False))

    model = load_model(cfg)
    ref_p = model.predict_proba(reference)[:, 1].mean()
    cur_p = model.predict_proba(current)[:, 1].mean()
    print(f"Mean predicted churn probability: reference {ref_p:.2f} -> current {cur_p:.2f}")

    out = resolve(cfg["monitoring"]["report_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    save_evidently_report(reference, current, out)
    print(f"Evidently report saved to {out.relative_to(PROJECT_ROOT)}")
    return table


if __name__ == "__main__":
    main()
```

**How to run.**

```bat
python -m src.monitor
start reports\drift_report.html
```

**You should see something like:**

```text
        column   psi status
MonthlyCharges 0.412  DRIFT
        tenure 0.287  DRIFT
  TotalCharges 0.198  watch
Mean predicted churn probability: reference 0.40 -> current 0.57
Evidently report saved to reports\drift_report.html
```

Screenshot the Evidently summary for `docs/images/drift.png` (the HTML itself is git-ignored because it is large).

**Quick check.** Replace the body of `make_shifted_sample` with `return X.copy()` and rerun: all PSI values near 0, "ok". Restore it.

### 8b. Project README for recruiters

Replace your repo's `README.md` with this template and fill in your numbers.

**File: `README.md`** (in `D:\churn-prediction-system`)

````markdown
# Customer churn prediction system

Predicts which telecom customers will leave and decides who gets a retention offer by
minimising business cost (a missed churner costs 5x an offer). Live API, CI/CD, drift
monitoring.

**Live demo:** https://churn-system-xyz.onrender.com/docs (free tier: first call may take ~1 min)
**Video:** [2-minute walkthrough](https://youtu.be/YOUR_VIDEO_ID)

## Results (held-out test set, 1,409 customers)
| Strategy | Cost per 1,000 customers |
| --- | --- |
| Offer nobody | 1,327 |
| Offer everyone | 735 |
| **This model (XGBoost, threshold 0.36)** | **410** (-44% vs offer everyone) |

Recall 0.89 at the cost-based threshold, ROC-AUC 0.847. Threshold chosen on out-of-fold
training predictions; the test set was used once.

## Architecture
(paste the Mermaid diagram from the tutorial)

## Key EDA insights
1. Month-to-month contracts churn ~15x more than two-year contracts.
2. ... (your 5 insights)

## Tech stack
pandas, scikit-learn, XGBoost, MLflow (tracking + registry), FastAPI, pydantic,
Streamlit, Docker / Compose, pytest, ruff, GitHub Actions, Render, Evidently.

## Run locally
```bat
py -3.12 -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
:: download WA_Fn-UseC_-Telco-Customer-Churn.csv from Kaggle into data\
python -m src.experiment       :: train + log to MLflow + register champion
docker compose up --build      :: API on :8000, UI on :8501
pytest -v
python -m src.monitor          :: drift report
```

## Project structure
(paste the tree)

## What I would do next
Uplift modelling (who is *persuadable*), prediction logging for real drift monitoring,
scheduled retraining with Prefect.
````

Commit:

```bat
git add README.md docs src/monitor.py
git commit -m "Drift monitoring and recruiter README"
git push
```

---

## Run the whole thing (from a fresh clone)

```bat
cd /d D:\
git clone https://github.com/<your-username>/churn-prediction-system.git
cd churn-prediction-system
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
:: put the Kaggle CSV into data\
python -m src.experiment
pytest -v
docker compose up --build
python -m src.monitor
python scripts\smoke_test.py https://churn-system-xyz.onrender.com
```

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `'py' is not recognized` | Python launcher not installed | Use the full path to Python 3.12's `python.exe` |
| `ModuleNotFoundError: No module named 'src'` | Running a file directly, or from another folder | Run from the repo root with `python -m src.train` |
| `AttributeError: 'super' object has no attribute '__sklearn_tags__'` | Old XGBoost with scikit-learn 1.6+ | `pip install -U xgboost` |
| `XGBoostError: ... libgomp.so.1` in Docker | OpenMP runtime missing | Keep the `apt-get install libgomp1` line |
| Search takes very long | Many fits (10 settings x 5 folds x 3 models + OOF) | Lower `search_iter` or `cv_folds` in the config while developing |
| MLflow registry error with a folder tracking URI | Registry needs a database | Keep `sqlite:///mlflow.db` |
| `log_model() got an unexpected keyword argument` | MLflow 3 installed | `pip install "mlflow>=2.16,<3"` or use `name="model"` |
| `docker compose` UI shows "Could not reach the API" | UI pointed at 127.0.0.1 inside its container | Keep `API_URL: http://api:8000` in compose |
| Docker build `COPY models/ ... not found` on Render/CI | Model not committed | Check the `.gitignore` exceptions; `git add models/churn_pipeline.joblib models/metrics.json` |
| Unpickling error / version warning in the container | Library versions differ from training | Pin exact versions from `pip freeze` in `requirements-api.txt` |
| `curl: (22) ... 404` in the deploy job | Wrong hook URL in the secret | Re-copy it from Render settings |
| Evidently import error | Old or very new Evidently API | `pip install -U "evidently>=0.7"`; the fallback covers 0.4.x |

## Stretch goals

1. Add SHAP explanations: return the top 3 reasons with each prediction.
2. Log every prediction (inputs + probability) and run `src.monitor` on real traffic weekly.
3. Add a Prefect flow that retrains monthly and promotes only if cost improves (see week 15).
4. Calibrate probabilities (`CalibratedClassifierCV`) and show a reliability plot.
5. Deploy the Streamlit UI to Hugging Face Spaces and link it from the README.

---

## Polish for recruiters

**README checklist.** One-line pitch at the top; live link and video in the first screen; results table in money terms; architecture diagram; "run locally" in under 10 commands; no broken images; no notebooks with error outputs.

**Demo video (2 minutes).** Record with Windows Snipping Tool's Record mode, upload as Unlisted on YouTube.

1. 15 s — the problem and the 5:1 cost assumption.
2. 30 s — live `/docs`: score a high-risk and a low-risk customer.
3. 20 s — Streamlit UI.
4. 20 s — MLflow comparison and the registry alias.
5. 20 s — a push that runs tests and deploys (GitHub Actions page).
6. 15 s — the drift report; what you would do next.

**Resume bullets** (use your own numbers):

- "Built an end-to-end churn prediction system (XGBoost, scikit-learn) with a cost-based decision threshold that cut expected retention cost by 44% versus offering everyone and 69% versus no action on a held-out test set."
- "Productionised the model as a Dockerised FastAPI service with a Streamlit front end, MLflow experiment tracking and registry, pytest suite and GitHub Actions CI/CD deploying to Render on every passing push."
- "Implemented data drift monitoring (PSI and Evidently) that flagged a simulated 25% price rise across 3 features before any labels were available."

**Interview talking points.** Why accuracy is wrong here; why the threshold is tuned on out-of-fold predictions; why logistic regression nearly matches XGBoost; what you would monitor when labels arrive late; how you would roll back a bad model (move the `@champion` alias).
