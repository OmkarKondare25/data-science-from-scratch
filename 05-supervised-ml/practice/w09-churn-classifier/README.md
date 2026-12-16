# Week 9 mini project — Customer churn classifier

**Churn** means a customer leaving (cancelling their contract). Telecom, banking and SaaS companies pay a lot to predict churn early, because keeping a customer is much cheaper than finding a new one. In this project you predict which customers of a telecom company will churn, choose a decision threshold from business costs, and save the model so later weeks can serve it.

This project matters beyond this week: weeks 13–15 and **Big project 1** load the model you save here from `models/churn_pipeline.joblib`. Keep the file names exactly as written.

**What you'll build**

- EDA charts of churn rate by contract type, tenure and charges.
- One preprocessing pipeline shared by four models: logistic regression, KNN, Naive Bayes and SVM.
- One comparison table with precision, recall, F1 and ROC-AUC.
- A threshold chosen to minimise cost when a lost customer costs 5 times a retention offer.
- A saved, reloadable sklearn Pipeline plus a metadata file with the threshold.

Sample of the final output (`python 03_compare_models.py`):

```text
model         cv_roc_auc  precision  recall    f1   roc_auc
logistic           0.845      0.653   0.556  0.601    0.842
naive_bayes        0.826      0.497   0.778  0.607    0.823
svm                0.820      0.658   0.497  0.566    0.811
knn                0.807      0.567   0.535  0.551    0.801
```

and from step 4:

```text
Best threshold: 0.23  -> test cost 897 units (vs 1149 at threshold 0.50)
```

**Skills practised:** classification EDA, `Pipeline` + `ColumnTransformer`, four classic classifiers, stratified CV, precision / recall / F1 / ROC-AUC, out-of-fold predictions, cost-based thresholds, `joblib`.

**Time estimate:** 6–8 hours.

---

## Setup

### 1. Activate your environment

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib seaborn joblib
```

(`joblib` comes with scikit-learn, so it is probably already there.) Optionally record versions: `pip freeze > requirements.txt`.

### 2. Create the folders

```bat
cd /d "D:\Data Science\05-supervised-ml\practice"
mkdir w09-churn-classifier
cd w09-churn-classifier
mkdir data outputs models
```

Target structure:

```text
w09-churn-classifier/
├── README.md
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   <- ignored by git
├── models/
│   ├── churn_pipeline.joblib                  <- ignored by git (*.joblib)
│   └── churn_metadata.json
├── outputs/                                   <- charts and tables
├── churn_prep.py                              <- shared code
├── 01_eda.py
├── 02_train_models.py
├── 03_compare_models.py
├── 04_choose_threshold.py
└── 05_save_model.py
```

### 3. Download the data

1. Go to <https://www.kaggle.com/datasets/blastchar/telco-customer-churn> and sign in.
2. Click **Download** (top right). You get `archive.zip`.
3. Unzip it. Inside is `WA_Fn-UseC_-Telco-Customer-Churn.csv` (about 950 KB, 7,043 rows).
4. Move that file into `D:\Data Science\05-supervised-ml\practice\w09-churn-classifier\data\`. Do not rename it.

The data is a fictional telecom dataset made public by IBM. Each row is one customer; `Churn` (Yes/No) says whether they left in the last month.

`*.csv` and `*.joblib` are in the repo `.gitignore`, so neither the data nor the model file goes to GitHub. If you need them on another machine, re-download the CSV and re-run `05_save_model.py`.

---

## Shared code first

Every step uses the same loading and preprocessing, so put it in one module. Create `churn_prep.py`:

```python
"""Shared loading, preprocessing and model definitions for the churn project."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = HERE / "outputs"
MODELS = HERE / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "Churn"
ID_COL = "customerID"

NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUM_COLS + CAT_COLS

# Business costs (in "units", e.g. 1 unit = cost of one retention offer)
COST_OFFER = 1   # we pay this for every customer we contact (TP and FP)
COST_LOST = 5    # we lose this for every churner we miss (FN)


def load_data() -> pd.DataFrame:
    """Load the raw CSV and fix types. Returns features + Churn as 0/1."""
    df = pd.read_csv(DATA_FILE)
    # TotalCharges has 11 blank strings (" ") for brand-new customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURES].copy(), df[TARGET].copy()


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # dense output so GaussianNB works too
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])


def make_models() -> dict[str, Pipeline]:
    """Four full pipelines: same preprocessing, different classifier."""
    classifiers = {
        "logistic": LogisticRegression(max_iter=1000),
        "knn": KNeighborsClassifier(n_neighbors=25),
        "naive_bayes": GaussianNB(),
        "svm": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    }
    return {
        name: Pipeline([("prep", build_preprocessor()), ("model", clf)])
        for name, clf in classifiers.items()
    }


def total_cost(y_true, y_pred) -> int:
    """Cost of a set of decisions: offers sent + churners missed."""
    y_true = pd.Series(y_true).to_numpy()
    y_pred = pd.Series(y_pred).to_numpy()
    offers = int((y_pred == 1).sum())
    missed = int(((y_pred == 0) & (y_true == 1)).sum())
    return offers * COST_OFFER + missed * COST_LOST
```

Why `customerID` is left out: it is unique per row, so it carries no pattern, and a model could memorise it.

---

## Step 1 — EDA: churn rate by contract, tenure and charges

**What and why.** Before modelling, find out what churn looks like. How common is it (class balance)? Which groups churn most? These findings become the story in your README and tell you which features should matter.

Create `01_eda.py`:

```python
"""Step 1: churn rate by contract, tenure and charges."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from churn_prep import OUT, load_data

df = load_data()
print("Shape:", df.shape)
print(f"Overall churn rate: {df['Churn'].mean():.1%}")
print("Missing TotalCharges:", df["TotalCharges"].isna().sum())

# 1. Churn by contract
by_contract = df.groupby("Contract")["Churn"].agg(["mean", "size"]).sort_values("mean", ascending=False)
print("\nChurn rate by contract:")
print(by_contract.assign(mean=lambda d: (d["mean"] * 100).round(1)).rename(columns={"mean": "churn_%"}))

# 2. Churn by tenure band
df["tenure_band"] = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
                           labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
by_tenure = df.groupby("tenure_band", observed=True)["Churn"].mean().mul(100).round(1)
print("\nChurn rate (%) by tenure band (months):")
print(by_tenure)

# 3. Charges: churners vs stayers
print("\nMedian monthly charges:")
print(df.groupby("Churn")["MonthlyCharges"].median())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
by_contract["mean"].mul(100).plot.bar(ax=axes[0], color="tab:red")
axes[0].set_title("Churn rate by contract")
axes[0].set_ylabel("Churn rate (%)")
axes[0].set_xlabel("Contract")
axes[0].tick_params(axis="x", rotation=0)

by_tenure.plot.bar(ax=axes[1], color="tab:orange")
axes[1].set_title("Churn rate by tenure band")
axes[1].set_ylabel("Churn rate (%)")
axes[1].set_xlabel("Tenure (months)")
axes[1].tick_params(axis="x", rotation=0)

sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", common_norm=False, fill=True, ax=axes[2])
axes[2].set_title("Monthly charges: churned (1) vs stayed (0)")
axes[2].set_xlabel("Monthly charges ($)")

plt.tight_layout()
plt.savefig(OUT / "eda_churn.png", dpi=120)
print(f"\nSaved {OUT / 'eda_churn.png'}")
```

Run it:

```bat
cd /d "D:\Data Science\05-supervised-ml\practice\w09-churn-classifier"
python 01_eda.py
```

You should see something like:

```text
Shape: (7043, 21)
Overall churn rate: 26.5%
Missing TotalCharges: 11

Churn rate by contract:
                churn_%  size
Contract
Month-to-month     42.7  3875
One year           11.3  1473
Two year            2.8  1695

Churn rate (%) by tenure band (months):
tenure_band
0-6      52.9
7-12     35.9
13-24    28.7
25-48    20.4
49-72     9.5
Name: Churn, dtype: float64

Median monthly charges:
Churn
0    64.43
1    79.65
Name: MonthlyCharges, dtype: float64
```

**Quick check.**
- Churn is about 26.5%: imbalanced but not extreme. Accuracy alone would be misleading (predicting "no churn" for everyone scores 73.5%).
- Write three findings in your notes, for example: month-to-month customers churn 15 times more than two-year customers; half of brand-new customers leave in the first 6 months; churners pay more per month.

---

## Step 2 — Pipeline + 4 models: logistic, KNN, Naive Bayes, SVM

**What and why.** You hold back 20% of customers as a test set, **stratified** so both sets keep the 26.5% churn rate. Each model is wrapped in the same pipeline from `make_models()`, so scaling and encoding are learned from training data only. KNN and SVM need scaled numbers (they use distances), and Naive Bayes needs dense input: the shared preprocessor handles both.

Create `02_train_models.py`:

```python
"""Step 2: train four pipelines and sanity-check them on the test set."""
import time

from sklearn.model_selection import train_test_split

from churn_prep import RANDOM_STATE, load_data, make_models, split_xy

X, y = split_xy(load_data())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape}, churn {y_train.mean():.1%}")
print(f"Test:  {X_test.shape}, churn {y_test.mean():.1%}\n")

for name, pipe in make_models().items():
    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    secs = time.perf_counter() - start
    acc = pipe.score(X_test, y_test)
    print(f"{name:<12} trained in {secs:5.2f}s  test accuracy {acc:.3f}")

# Peek inside one pipeline
pipe = make_models()["logistic"].fit(X_train, y_train)
n_features = len(pipe.named_steps["prep"].get_feature_names_out())
print(f"\nColumns after preprocessing: {n_features}")
```

Run it:

```bat
python 02_train_models.py
```

You should see something like:

```text
Train: (5634, 19), churn 26.5%
Test:  (1409, 19), churn 26.5%

logistic     trained in  0.10s  test accuracy 0.806
knn          trained in  0.03s  test accuracy 0.773
naive_bayes  trained in  0.03s  test accuracy 0.738
svm          trained in  6.80s  test accuracy 0.799

Columns after preprocessing: 45
```

**Quick check.**
- Both sets show the same churn rate (stratification worked).
- Every accuracy is above 0.735 (the "always say no" baseline), but only modestly. That is why the next step uses better metrics.
- SVM is much slower: `probability=True` runs an internal 5-fold CV to calibrate probabilities.

---

## Step 3 — Compare with precision, recall, F1 and ROC-AUC in one table

**What and why.** Accuracy hides what matters: how many churners we catch (**recall**) and how many of our alerts are real (**precision**). **ROC-AUC** measures ranking quality across all thresholds, which matters because step 4 will move the threshold. You compute a 5-fold CV ROC-AUC on the training set (stable, used to choose the model) and test-set metrics (final, honest check).

Create `03_compare_models.py`:

```python
"""Step 3: one comparison table for all four models."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (RocCurveDisplay, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from churn_prep import OUT, RANDOM_STATE, load_data, make_models, split_xy

X, y = split_xy(load_data())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

rows = []
fig, ax = plt.subplots(figsize=(6, 5))
for name, pipe in make_models().items():
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    rows.append({
        "model": name,
        "cv_roc_auc": cv_auc,
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    })
    RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax)

ax.plot([0, 1], [0, 1], "k--", label="random")
ax.set_title("ROC curves (test set)")
plt.tight_layout()
plt.savefig(OUT / "roc_curves.png", dpi=120)

table = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
print(table.to_string(index=False, float_format="%.3f"))
table.to_csv(OUT / "model_comparison.csv", index=False)

best = table.iloc[0]["model"]
(OUT / "best_model.txt").write_text(best)
print(f"\nBest by CV ROC-AUC: {best} (saved to outputs/best_model.txt)")
```

Run it (about 1 minute, mostly SVM):

```bat
python 03_compare_models.py
```

You should see something like:

```text
      model  cv_roc_auc  precision  recall    f1  roc_auc
   logistic       0.845      0.653   0.556 0.601    0.842
naive_bayes       0.826      0.497   0.778 0.607    0.823
        svm       0.820      0.658   0.497 0.566    0.811
        knn       0.807      0.567   0.535 0.551    0.801

Best by CV ROC-AUC: logistic (saved to outputs/best_model.txt)
```

**Quick check.**
- Logistic regression usually wins. That is common on small, mostly-linear business data, and it is the easiest model to explain.
- Naive Bayes has the highest recall but the lowest precision: it flags many people. The threshold, not just the model, decides that trade-off.
- `cv_roc_auc` and test `roc_auc` should be within about 0.02 of each other. A large gap suggests overfitting or an unlucky split.

---

## Step 4 — Pick a threshold assuming a lost customer costs 5× a retention offer

**What and why.** At threshold 0.5 the model only flags customers it is fairly sure about. But costs are lopsided: a retention offer costs 1 unit, a lost customer costs 5 units. So it is worth sending a few unnecessary offers to catch more churners.

The cost model (stated in `churn_prep.py`):

- Every flagged customer gets an offer: cost 1 (true positives and false positives).
- Every churner we miss: cost 5 (false negatives).
- Simplification: we assume the offer keeps the customer. Write this assumption in your README.

Theory says: flag a customer when `p × 5 > 1`, that is `p > 0.2`, if probabilities are well calibrated. You will check that with data.

To avoid tuning on the test set, you choose the threshold using **out-of-fold** probabilities on the training set (`cross_val_predict`: each training row is predicted by a model that did not see it), then confirm on the test set once.

Create `04_choose_threshold.py`:

```python
"""Step 4: choose the decision threshold from business costs."""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from churn_prep import (COST_LOST, COST_OFFER, OUT, RANDOM_STATE, load_data,
                        make_models, split_xy, total_cost)

best_name = (OUT / "best_model.txt").read_text().strip()
pipe = make_models()[best_name]
print(f"Model: {best_name}")

X, y = split_xy(load_data())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Out-of-fold probabilities on the training set
oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
costs = [total_cost(y_train, (oof >= t).astype(int)) for t in thresholds]
best_t = float(thresholds[int(np.argmin(costs))])
print(f"Theory says ~{COST_OFFER / COST_LOST:.2f}; data says {best_t:.2f}")

plt.figure(figsize=(7, 4))
plt.plot(thresholds, costs)
plt.axvline(best_t, color="red", linestyle="--", label=f"best = {best_t:.2f}")
plt.axvline(0.5, color="grey", linestyle=":", label="default 0.5")
plt.xlabel("Threshold")
plt.ylabel("Total cost on training set (units)")
plt.title(f"Cost vs threshold (offer = {COST_OFFER}, lost customer = {COST_LOST})")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "cost_curve.png", dpi=120)

# Confirm once on the test set
pipe.fit(X_train, y_train)
proba_test = pipe.predict_proba(X_test)[:, 1]
for t in (0.5, best_t):
    pred = (proba_test >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"threshold {t:.2f}: TP {tp:3d}  FP {fp:3d}  FN {fn:3d}  TN {tn:4d}  "
          f"cost {total_cost(y_test, pred)}")

cost_default = total_cost(y_test, (proba_test >= 0.5).astype(int))
cost_best = total_cost(y_test, (proba_test >= best_t).astype(int))
print(f"\nBest threshold: {best_t:.2f}  -> test cost {cost_best} units "
      f"(vs {cost_default} at threshold 0.50)")

(OUT / "threshold.json").write_text(json.dumps({
    "model": best_name, "threshold": best_t,
    "test_cost_at_threshold": cost_best, "test_cost_at_0_5": cost_default,
}, indent=2))
```

Run it:

```bat
python 04_choose_threshold.py
```

You should see something like:

```text
Model: logistic
Theory says ~0.20; data says 0.23
threshold 0.50: TP 208  FP 111  FN 166  TN  924  cost 1149
threshold 0.23: TP 322  FP 315  FN  52  TN  720  cost 897

Best threshold: 0.23  -> test cost 897 units (vs 1149 at threshold 0.50)
```

**Quick check.**
- The cost curve (`outputs/cost_curve.png`) should be U-shaped with its minimum well below 0.5.
- The best threshold should be near 0.2. If it is far away, the model's probabilities are poorly calibrated (common for SVM and Naive Bayes).
- Recall jumps (catching about 86% of churners instead of 56%) at the price of more offers. Total cost drops by roughly 20%. That is the business case.

---

## Step 5 — Save the best model with joblib and push

**What and why.** You now retrain the best pipeline on **all** 7,043 customers (more data = a slightly better model; you already have an honest test score from steps 3–4) and save it. The saved object is the **whole Pipeline** (preprocessing + model), so anyone who loads it can pass raw customer columns.

**Contract for later weeks (do not change):**
- File: `models/churn_pipeline.joblib` in this project folder.
- Input: a pandas DataFrame with the 19 columns in `FEATURES` (customerID and Churn removed), `TotalCharges` already numeric.
- Output: `predict_proba(X)[:, 1]` = probability of churn. Compare with the threshold in `models/churn_metadata.json`.

Create `05_save_model.py`:

```python
"""Step 5: retrain the best pipeline on all data, save it, and test the reload."""
import json
from datetime import date

import joblib
import sklearn

from churn_prep import (CAT_COLS, COST_LOST, COST_OFFER, FEATURES, MODELS, NUM_COLS,
                        OUT, load_data, make_models, split_xy)

info = json.loads((OUT / "threshold.json").read_text())
best_name, threshold = info["model"], info["threshold"]

X, y = split_xy(load_data())
pipe = make_models()[best_name]
pipe.fit(X, y)

model_path = MODELS / "churn_pipeline.joblib"
joblib.dump(pipe, model_path)

metadata = {
    "model_name": best_name,
    "threshold": threshold,
    "features": FEATURES,
    "numeric_features": NUM_COLS,
    "categorical_features": CAT_COLS,
    "target": "Churn (1 = churned)",
    "costs": {"offer": COST_OFFER, "lost_customer": COST_LOST},
    "trained_rows": int(len(X)),
    "sklearn_version": sklearn.__version__,
    "trained_on": date.today().isoformat(),
}
(MODELS / "churn_metadata.json").write_text(json.dumps(metadata, indent=2))
print(f"Saved {model_path} ({model_path.stat().st_size / 1024:.0f} KB)")

# Reload and predict, exactly as a later project would
loaded = joblib.load(model_path)
sample = X.head(5)
proba = loaded.predict_proba(sample)[:, 1]
for cid, p in zip(load_data()["customerID"].head(5), proba):
    action = "SEND OFFER" if p >= threshold else "no action"
    print(f"{cid}: churn probability {p:.2f} -> {action}")
```

Run it:

```bat
python 05_save_model.py
```

You should see something like:

```text
Saved ...\models\churn_pipeline.joblib (8 KB)
7590-VHVEG: churn probability 0.62 -> SEND OFFER
5575-GNVDE: churn probability 0.04 -> no action
3668-QPYBK: churn probability 0.30 -> SEND OFFER
7795-CFOCW: churn probability 0.03 -> no action
9237-HQITU: churn probability 0.70 -> SEND OFFER
```

(If SVM won, the file is much bigger, a few MB, because SVM stores support vectors.)

**Quick check.**
- `models\churn_pipeline.joblib` and `models\churn_metadata.json` both exist.
- Open a new Python shell in this folder and run `import joblib; m = joblib.load("models/churn_pipeline.joblib"); print(m)`. You should see the pipeline printed. Loading needs the same scikit-learn version, which is why it is in the metadata.

**Push** (see the next sections for the commands). Then add a "My results" section at the bottom of this README with your table, threshold and three EDA findings.

---

## Run the whole thing

```bat
cd /d "D:\Data Science\05-supervised-ml\practice\w09-churn-classifier"
python 01_eda.py
python 02_train_models.py
python 03_compare_models.py
python 04_choose_threshold.py
python 05_save_model.py
```

Final folder tree:

```text
w09-churn-classifier/
├── README.md
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── churn_pipeline.joblib
│   └── churn_metadata.json
├── outputs/
│   ├── eda_churn.png
│   ├── roc_curves.png
│   ├── model_comparison.csv
│   ├── best_model.txt
│   ├── cost_curve.png
│   └── threshold.json
├── churn_prep.py
├── 01_eda.py
├── 02_train_models.py
├── 03_compare_models.py
├── 04_choose_threshold.py
└── 05_save_model.py
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git add 05-supervised-ml/practice/w09-churn-classifier
git status
git commit -m "Week 9: churn classifier with 4 models, cost-based threshold, saved pipeline"
git push
```

`git status` should show code, PNGs, JSON and README, but **no** `.csv` or `.joblib` files (the repo `.gitignore` blocks them). That is intended: models are rebuilt from code. In week 13 you will learn proper ways to store models (model registries, releases).

---

## Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `FileNotFoundError: ...WA_Fn-UseC_-Telco-Customer-Churn.csv` | File not in `data/` or renamed by the browser (for example `(1)` added) | Move/rename it exactly into `w09-churn-classifier\data\` |
| `ValueError: could not convert string to float: ' '` | `TotalCharges` blanks not converted | Make sure you load through `load_data()` which uses `pd.to_numeric(..., errors="coerce")` |
| `TypeError: Sparse data was passed for X, but dense data is required` (GaussianNB) | `OneHotEncoder` producing sparse output | Use `OneHotEncoder(..., sparse_output=False)` |
| `AttributeError: predict_proba is not available when probability=False` | SVC created without probabilities | `SVC(probability=True)` |
| `FileNotFoundError: outputs\best_model.txt` | Ran step 4 before step 3 | Run the scripts in order |
| `ConvergenceWarning` for LogisticRegression | Unscaled data or too few iterations | Keep the scaler in the pipeline; `max_iter=1000` |
| `InconsistentVersionWarning` when loading the joblib | Model saved with another scikit-learn version | Re-run `05_save_model.py` with the current version, or install the version in `churn_metadata.json` |
| `PermissionError` on a PNG or CSV | File open in an image viewer or Excel | Close it and re-run |
| SVM step takes many minutes | Slow laptop | Normal-ish; reduce with `SVC(probability=True, cache_size=500)` or skip SVM while experimenting |

---

## Stretch goals

1. Add `class_weight="balanced"` to logistic regression and SVM. How do recall and the best threshold change?
2. Calibrate probabilities with `CalibratedClassifierCV` and check whether the best threshold moves closer to the theoretical 0.20.
3. Plot a **precision–recall curve** and mark your chosen threshold on it.
4. Explain the logistic model: put coefficients next to `get_feature_names_out()` and list the top 5 churn drivers and top 5 protective factors.
5. Make the cost model more realistic: the offer saves only 50% of churners. Update `total_cost` and see how the threshold changes.

---

## What to write in the project README / resume

- Built a customer churn classifier on 7,043 telecom customers, comparing logistic regression, KNN, Naive Bayes and SVM in a shared scikit-learn pipeline; logistic regression reached 0.84 ROC-AUC.
- Chose the decision threshold from business costs (lost customer = 5× retention offer) using out-of-fold predictions, cutting expected cost by about 20% versus the default threshold while raising recall from 56% to 86%.
- Packaged the full preprocessing + model pipeline with joblib and metadata (threshold, features, versions) for reuse in a FastAPI service.
