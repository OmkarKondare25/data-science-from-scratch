# Week 12 mini project — Kaggle: Spaceship Titanic

A full competition loop with tuning. The year is 2912 and the Spaceship Titanic collided with a spacetime anomaly: about half of its passengers were transported to another dimension. From passenger records (home planet, cabin, age, spending on board…) you predict who was `Transported`.

The task is easy to understand, the data is small (8,693 training rows) and the leaderboard is lively, so it is perfect for practising the loop real data scientists use: baseline pipeline → stronger model → tuning → leakage check → submission. At the end you start Big project 1 by loading your week 9 churn model.

**What you'll build**

- Engineered features (cabin deck and side, travel group size, total spending).
- A baseline logistic regression pipeline in the week 7 pattern.
- A LightGBM pipeline tuned with Optuna over 50 trials.
- A leakage checklist run as code.
- A Kaggle submission and a score log.
- A first smoke test of Big project 1 using `models/churn_pipeline.joblib` from week 9.

Sample of the final output (`python 04_submit.py`):

```text
Model           CV accuracy
logistic        0.7905
lgbm_default    0.8040
lgbm_optuna     0.8121
Saved outputs/submission.csv (4277 rows). Upload it to Kaggle.
```

and a Kaggle public score of about **0.80**.

**Skills practised:** feature engineering, `Pipeline` + `ColumnTransformer`, LightGBM, Optuna, `StratifiedGroupKFold`, leakage detection, Kaggle submissions, loading a saved model.

**Time estimate:** 6–8 hours (Optuna runs about 5–10 minutes).

---

## Setup

### 1. Activate your environment and install

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib lightgbm optuna joblib
```

`lightgbm` and `optuna` are new. Both install from ready-made Windows wheels. To record versions: `pip freeze > requirements.txt`.

### 2. Create the folders

```bat
cd /d "D:\Data Science\05-supervised-ml\practice"
mkdir w12-spaceship-titanic
cd w12-spaceship-titanic
mkdir data outputs models
```

Target structure:

```text
w12-spaceship-titanic/
├── README.md
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── models/                         <- ignored by git
├── outputs/
├── space_prep.py                   <- loading, features, preprocessing
├── 01_baseline_pipeline.py
├── 02_lgbm_optuna.py
├── 03_leakage_check.py
├── 04_submit.py
└── 05_start_big_project1.py
```

### 3. Download the data

1. Go to <https://www.kaggle.com/competitions/spaceship-titanic> and sign in.
2. Click **Join Competition** and accept the rules (needed to download and submit).
3. Open the **Data** tab and click **Download All** (`spaceship-titanic.zip`).
4. Unzip and move `train.csv`, `test.csv` and `sample_submission.csv` into `D:\Data Science\05-supervised-ml\practice\w12-spaceship-titanic\data\`.

Key columns (from the Data tab):

| Column | Meaning |
|---|---|
| `PassengerId` | `gggg_pp`: `gggg` is the travel group, `pp` the person within the group |
| `HomePlanet`, `Destination` | Where they came from / were going |
| `CryoSleep` | Put into suspended animation (confined to cabin, so no spending) |
| `Cabin` | `deck/num/side`, side is `P` (port) or `S` (starboard) |
| `Age`, `VIP` | Self-explanatory |
| `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck` | Amount spent on each amenity |
| `Name` | First and last name |
| `Transported` | Target: True / False |

The CSVs are ignored by git. Re-download from the Data tab if needed.

---

## Shared code first

Create `space_prep.py`:

```python
"""Loading, feature engineering and preprocessing for Spaceship Titanic."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "outputs"
MODELS = HERE / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "Transported"
SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

NUM_COLS = ["Age", "CabinNum", "GroupSize", "TotalSpend", "LogTotalSpend"] + [
    f"Log{c}" for c in SPEND_COLS
]
CAT_COLS = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side", "NoSpend", "Solo"]
FEATURES = NUM_COLS + CAT_COLS


def add_features(df: pd.DataFrame, group_sizes: pd.Series) -> pd.DataFrame:
    """Create model features. Uses only columns available before the trip ends."""
    df = df.copy()
    df["Group"] = df["PassengerId"].str.split("_").str[0]
    df["GroupSize"] = df["Group"].map(group_sizes).astype(float)
    df["Solo"] = np.where(df["GroupSize"] == 1, "yes", "no")

    cabin = df["Cabin"].str.split("/", expand=True)
    df["Deck"] = cabin[0]
    df["CabinNum"] = pd.to_numeric(cabin[1], errors="coerce")
    df["Side"] = cabin[2]

    for c in ["CryoSleep", "VIP"]:
        df[c] = df[c].map({True: "yes", False: "no"})   # keep NaN as missing

    df["TotalSpend"] = df[SPEND_COLS].sum(axis=1, min_count=1)
    df["NoSpend"] = np.where(df["TotalSpend"].fillna(0) == 0, "yes", "no")
    df["LogTotalSpend"] = np.log1p(df["TotalSpend"])
    for c in SPEND_COLS:
        df[f"Log{c}"] = np.log1p(df[c])
    return df


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    """Return X_train, y_train, groups_train, X_test, test PassengerIds."""
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    # Group sizes counted over train + test passenger lists (no labels used)
    all_groups = pd.concat([train["PassengerId"], test["PassengerId"]]).str.split("_").str[0]
    group_sizes = all_groups.value_counts()

    train = add_features(train, group_sizes)
    test = add_features(test, group_sizes)
    y = train[TARGET].astype(int)
    return train[FEATURES], y, train["Group"], test[FEATURES], test["PassengerId"]


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Week 7 pattern: impute + scale numbers, impute + one-hot categories."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])
```

Notes on the features:
- `Name` is dropped: names do not cause transport, and one-hot encoding 8,000 names would only memorise.
- `PassengerId` is replaced by `Group` information. The raw ID would be a near-unique number the model could memorise.
- Spending is very skewed (most spend 0, a few spend thousands), so log versions are added.

---

## Step 1 — Reuse your week 7 pipeline pattern

**What and why.** In week 7 (Titanic) you built a `ColumnTransformer` that imputes + scales numbers and imputes + one-hot encodes categories, wrapped with a `LogisticRegression` in a `Pipeline` and scored with 5-fold CV. That exact pattern is `build_preprocessor()` above. Reusing it gives you a trustworthy **baseline** in minutes; every fancier model must beat it.

The competition metric is **accuracy**, which is fine here because the classes are balanced (about 50/50).

Create `01_baseline_pipeline.py`:

```python
"""Step 1: week 7 pattern - preprocessing + logistic regression, 5-fold CV."""
import json

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from space_prep import OUT, RANDOM_STATE, build_preprocessor, load_data

X, y, groups, X_test, ids = load_data()
print(f"Train {X.shape}, test {X_test.shape}, transported rate {y.mean():.1%}")
print("Missing values per column (top 5):")
print(X.isna().sum().sort_values(ascending=False).head(5))

pipe = Pipeline([
    ("prep", build_preprocessor(scale=True)),
    ("model", LogisticRegression(max_iter=2000)),
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
print(f"\nLogistic regression CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")

(OUT / "cv_scores.json").write_text(json.dumps({"logistic": round(scores.mean(), 4)}, indent=2))
```

Run it:

```bat
cd /d "D:\Data Science\05-supervised-ml\practice\w12-spaceship-titanic"
python 01_baseline_pipeline.py
```

You should see something like:

```text
Train (8693, 18), test (4277, 18), transported rate 50.4%
Missing values per column (top 5):
CryoSleep       217
ShoppingMall    208
VIP             203
HomePlanet      201
CabinNum        199
dtype: int64

Logistic regression CV accuracy: 0.7905 +/- 0.0072
```

**Quick check.** Accuracy around 0.78–0.80, well above the 0.504 you would get by always predicting True. If you see 0.5, the target probably leaked out of `y` or the features are empty.

---

## Step 2 — Add LightGBM and tune it with Optuna (50 trials)

**What and why.** LightGBM is a fast gradient-boosted tree library that usually beats linear models on tabular data because it captures interactions (for example "CryoSleep and no spending"). Trees do not need scaling, so you use `build_preprocessor(scale=False)`.

Default settings are rarely optimal. **Optuna** tries hyperparameter combinations, learns which regions score well, and focuses there. Each trial runs a 5-fold CV, so the reported best score is a CV score, not a lucky single split.

Create `02_lgbm_optuna.py`:

```python
"""Step 2: LightGBM baseline, then Optuna tuning (50 trials)."""
import json

import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from space_prep import OUT, RANDOM_STATE, build_preprocessor, load_data

X, y, groups, X_test, ids = load_data()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_pipe(**params) -> Pipeline:
    model = LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, **params)
    return Pipeline([("prep", build_preprocessor(scale=False)), ("model", model)])


default_score = cross_val_score(make_pipe(), X, y, cv=cv, scoring="accuracy").mean()
print(f"LightGBM default CV accuracy: {default_score:.4f}")


def objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }
    return cross_val_score(make_pipe(**params), X, y, cv=cv, scoring="accuracy").mean()


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study.optimize(objective, n_trials=50, show_progress_bar=True)

print(f"\nBest CV accuracy: {study.best_value:.4f}")
print("Best params:")
for k, v in study.best_params.items():
    print(f"  {k}: {v}")

best_params = {**study.best_params, "subsample_freq": 1}
(OUT / "best_lgbm_params.json").write_text(json.dumps(best_params, indent=2))
study.trials_dataframe().to_csv(OUT / "optuna_trials.csv", index=False)

scores = json.loads((OUT / "cv_scores.json").read_text())
scores.update({"lgbm_default": round(default_score, 4), "lgbm_optuna": round(study.best_value, 4)})
(OUT / "cv_scores.json").write_text(json.dumps(scores, indent=2))

# How did the search progress?
fig = optuna.visualization.matplotlib.plot_optimization_history(study)
fig.figure.savefig(OUT / "optuna_history.png", dpi=120, bbox_inches="tight")
print("Saved best_lgbm_params.json, optuna_trials.csv, optuna_history.png")
```

Run it (5–10 minutes; a progress bar shows the trials):

```bat
python 02_lgbm_optuna.py
```

You should see something like:

```text
LightGBM default CV accuracy: 0.8040
Best trial: 37. Best value: 0.8121: 100%|██████████| 50/50 [06:12<00:00,  7.45s/it]

Best CV accuracy: 0.8121
Best params:
  n_estimators: 612
  learning_rate: 0.0213
  num_leaves: 22
  max_depth: 7
  min_child_samples: 41
  subsample: 0.83
  colsample_bytree: 0.61
  reg_lambda: 2.74
Saved best_lgbm_params.json, optuna_trials.csv, optuna_history.png
```

**Quick check.**
- Tuned LightGBM should beat both the logistic baseline and default LightGBM, typically by 0.5–2 points.
- `optuna_history.png` shows the best value climbing quickly, then flattening. If it is still climbing at trial 50, more trials might help.
- The plotting helper needs matplotlib only. If it errors on your Optuna version, delete those two lines; the tuning results are already saved.

---

## Step 3 — Check for leakage in your features

**What and why.** **Leakage** means the model uses information it will not have at prediction time, so CV looks better than reality. Experienced practitioners check for it before trusting any score. This script runs five checks and prints a verdict for each.

1. **Target not in features**: `Transported` must not be in `FEATURES`.
2. **Suspicious single features**: any one feature that predicts the target almost perfectly on its own (ROC-AUC > 0.95) deserves a look.
3. **Preprocessing inside CV**: imputers and encoders are inside the `Pipeline`, so they are refit per fold. Verified by inspecting the pipeline.
4. **Group leakage**: people in the same travel group often share an outcome. With a random split, a family can be split across train and validation, making CV optimistic. Compare with `StratifiedGroupKFold` which keeps groups together.
5. **Features using test data**: `GroupSize` counts passengers in train **and** test. That uses test *features* (passenger lists), never test *labels*. It is allowed in this competition and available in real life (the passenger list is known before departure), but you should state it.

Create `03_leakage_check.py`:

```python
"""Step 3: leakage checks."""
import json

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from space_prep import (CAT_COLS, FEATURES, NUM_COLS, OUT, RANDOM_STATE, TARGET,
                        build_preprocessor, load_data)

X, y, groups, X_test, ids = load_data()
params = json.loads((OUT / "best_lgbm_params.json").read_text())
pipe = Pipeline([
    ("prep", build_preprocessor(scale=False)),
    ("model", LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, **params)),
])

print("1. Target in features?", "FAIL" if TARGET in FEATURES else "OK - not present")

print("\n2. Single-feature ROC-AUC (flag if > 0.95):")
aucs = {}
for col in NUM_COLS:
    s = X[col].fillna(X[col].median())
    auc = roc_auc_score(y, s)
    aucs[col] = max(auc, 1 - auc)           # direction does not matter
for col in CAT_COLS:
    rate = y.groupby(X[col].fillna("missing")).mean()
    aucs[col] = roc_auc_score(y, X[col].fillna("missing").map(rate))
aucs = pd.Series(aucs).sort_values(ascending=False)
print(aucs.head(6).round(3).to_string())
print("   ->", "CHECK these" if (aucs > 0.95).any() else "OK - no single feature is suspiciously perfect")

print("\n3. Preprocessing inside the pipeline:", list(pipe.named_steps))
print("   -> OK - imputers/encoders are refit inside each CV fold")

print("\n4. Random folds vs group-aware folds:")
random_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
group_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
s_random = cross_val_score(pipe, X, y, cv=random_cv, scoring="accuracy").mean()
s_group = cross_val_score(pipe, X, y, cv=group_cv, groups=groups, scoring="accuracy").mean()
print(f"   StratifiedKFold      {s_random:.4f}")
print(f"   StratifiedGroupKFold {s_group:.4f}")
print(f"   difference           {s_random - s_group:+.4f}")
print("   ->", "CHECK: groups inflate CV" if s_random - s_group > 0.01
      else "OK - small gap; groups do not inflate CV much")

print("\n5. Features built with test data: GroupSize (passenger lists only, no labels)")
print("   -> OK for this competition; documented in README")

pipe.fit(X, y)
train_acc = pipe.score(X, y)
print(f"\nTrain accuracy {train_acc:.4f} vs group-CV {s_group:.4f} "
      f"(gap {train_acc - s_group:.3f}; large gaps mean overfitting, not leakage)")
```

Run it (about 1 minute):

```bat
python 03_leakage_check.py
```

You should see something like:

```text
1. Target in features? OK - not present

2. Single-feature ROC-AUC (flag if > 0.95):
NoSpend          0.719
CryoSleep        0.718
LogTotalSpend    0.710
TotalSpend       0.710
LogRoomService   0.661
LogSpa           0.659
   -> OK - no single feature is suspiciously perfect

3. Preprocessing inside the pipeline: ['prep', 'model']
   -> OK - imputers/encoders are refit inside each CV fold

4. Random folds vs group-aware folds:
   StratifiedKFold      0.8121
   StratifiedGroupKFold 0.8088
   difference           +0.0033
   -> OK - small gap; groups do not inflate CV much

5. Features built with test data: GroupSize (passenger lists only, no labels)
   -> OK for this competition; documented in README

Train accuracy 0.8710 vs group-CV 0.8088 (gap 0.062; large gaps mean overfitting, not leakage)
```

**Quick check.**
- If check 2 ever shows a feature near 1.0, find out how it was built before celebrating.
- The group-aware score is your more honest estimate. Expect the Kaggle score to be close to it.
- Try a deliberate leak to see what it looks like: temporarily add `df["Leak"] = df[TARGET]` in `add_features` for train only and add it to `NUM_COLS`. Accuracy jumps to about 1.0. Remove it again.

---

## Step 4 — Submit and record the score

**What and why.** Fit the tuned pipeline on **all** training rows, predict the test set, and write the file in Kaggle's format: `PassengerId,Transported` with `True`/`False`. Then record CV and Kaggle scores together so you can see how well CV predicts the leaderboard.

Create `04_submit.py`:

```python
"""Step 4: fit on all training data, write submission, print the score table."""
import json

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from space_prep import MODELS, OUT, RANDOM_STATE, build_preprocessor, load_data

X, y, groups, X_test, ids = load_data()
params = json.loads((OUT / "best_lgbm_params.json").read_text())

pipe = Pipeline([
    ("prep", build_preprocessor(scale=False)),
    ("model", LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, **params)),
])
pipe.fit(X, y)
joblib.dump(pipe, MODELS / "spaceship_lgbm.joblib")

pred = pipe.predict(X_test).astype(bool)
submission = pd.DataFrame({"PassengerId": ids, "Transported": pred})
submission.to_csv(OUT / "submission.csv", index=False)

scores = json.loads((OUT / "cv_scores.json").read_text())
print(f"{'Model':<15} CV accuracy")
for name, s in scores.items():
    print(f"{name:<15} {s:.4f}")
print(f"\nPredicted transported share: {pred.mean():.1%}")
print(f"Saved outputs/submission.csv ({len(submission)} rows). Upload it to Kaggle.")
```

Run it:

```bat
python 04_submit.py
```

You should see something like:

```text
Model           CV accuracy
logistic        0.7905
lgbm_default    0.8040
lgbm_optuna     0.8121

Predicted transported share: 51.2%
Saved outputs/submission.csv (4277 rows). Upload it to Kaggle.
```

**Submit:**
1. On the competition page click **Submit Prediction**.
2. Upload `outputs\submission.csv` with a description such as "LightGBM + Optuna 50 trials, group features".
3. Note your public score (expect about 0.795–0.81).

**Record the score.** Add to the bottom of this README:

```markdown
## Score log
| Date | Model | CV (random) | CV (group) | Kaggle public |
|---|---|---|---|---|
| 2027-01-xx | Logistic baseline | 0.7905 | - | - |
| 2027-01-xx | LightGBM + Optuna | 0.8121 | 0.8088 | 0.8050 |
```

**Quick check.** Kaggle score within about 0.01 of your group-CV score means your validation is trustworthy. Open `submission.csv` in a text editor (not Excel, which may reformat it): values should be `True`/`False`, not `1`/`0`.

---

## Step 5 — Start Big project 1 using your week 9 churn model

**What and why.** Big project 1 turns the churn model from week 9 into a full system (weeks 13–15: `src/` modules, FastAPI, Docker, monitoring). Before starting, confirm the saved model loads and predicts from a **different** folder, exactly as the new project will use it. This catches the most common problem early: a model that only works inside the notebook that made it.

Prerequisite: you ran `05_save_model.py` in week 9, so this file exists:
`D:\Data Science\05-supervised-ml\practice\w09-churn-classifier\models\churn_pipeline.joblib`

Create `05_start_big_project1.py`:

```python
"""Step 5: smoke-test the week 9 churn pipeline before Big project 1."""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
W09 = HERE.parent / "w09-churn-classifier"
MODEL = W09 / "models" / "churn_pipeline.joblib"
META = W09 / "models" / "churn_metadata.json"
DATA = W09 / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

for p in (MODEL, META, DATA):
    print(f"{'OK     ' if p.exists() else 'MISSING'} {p}")
if not MODEL.exists():
    raise SystemExit("Run week 9's 05_save_model.py first.")

meta = json.loads(META.read_text())
print(f"\nModel: {meta['model_name']}, threshold {meta['threshold']}, "
      f"trained with scikit-learn {meta['sklearn_version']} (you have {sklearn.__version__})")

pipe = joblib.load(MODEL)

# One hand-written customer, the way an API request would arrive
customer = {
    "SeniorCitizen": 0, "tenure": 3, "MonthlyCharges": 89.5, "TotalCharges": 268.5,
    "gender": "Female", "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
}
X_one = pd.DataFrame([customer])[meta["features"]]
p = pipe.predict_proba(X_one)[0, 1]
print(f"\nNew customer churn probability: {p:.2f} -> "
      f"{'SEND OFFER' if p >= meta['threshold'] else 'no action'}")

# Batch check on the real file
df = pd.read_csv(DATA)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
proba = pipe.predict_proba(df[meta["features"]])[:, 1]
print(f"Scored {len(df):,} customers; {(proba >= meta['threshold']).mean():.1%} would get an offer")
print("\nModel loads and predicts outside its project. Ready for Big project 1.")
```

Run it:

```bat
python 05_start_big_project1.py
```

You should see something like:

```text
OK      D:\Data Science\05-supervised-ml\practice\w09-churn-classifier\models\churn_pipeline.joblib
OK      D:\Data Science\05-supervised-ml\practice\w09-churn-classifier\models\churn_metadata.json
OK      D:\Data Science\05-supervised-ml\practice\w09-churn-classifier\data\WA_Fn-UseC_-Telco-Customer-Churn.csv

Model: logistic, threshold 0.23, trained with scikit-learn 1.5.2 (you have 1.5.2)

New customer churn probability: 0.78 -> SEND OFFER
Scored 7,043 customers; 45.6% would get an offer

Model loads and predicts outside its project. Ready for Big project 1.
```

**Next:** open the Big project 1 tutorial, `D:\Data Science\projects\p1-churn-system\README.md` ([link](../../../projects/p1-churn-system/README.md)), create its repo, and copy `churn_pipeline.joblib` and `churn_metadata.json` into that project's `models/` folder as its first step. The hand-written `customer` dictionary above is exactly the JSON body your FastAPI `/predict` endpoint will receive in week 13.

**Quick check.** A high-risk profile (new, month-to-month, fibre, electronic check) should score high; change `tenure` to 60 and `Contract` to `"Two year"` and the probability should drop sharply.

---

## Run the whole thing

```bat
cd /d "D:\Data Science\05-supervised-ml\practice\w12-spaceship-titanic"
python 01_baseline_pipeline.py
python 02_lgbm_optuna.py
python 03_leakage_check.py
python 04_submit.py
python 05_start_big_project1.py
```

Final folder tree:

```text
w12-spaceship-titanic/
├── README.md
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── models/
│   └── spaceship_lgbm.joblib
├── outputs/
│   ├── cv_scores.json
│   ├── best_lgbm_params.json
│   ├── optuna_trials.csv
│   ├── optuna_history.png
│   └── submission.csv
├── space_prep.py
├── 01_baseline_pipeline.py
├── 02_lgbm_optuna.py
├── 03_leakage_check.py
├── 04_submit.py
└── 05_start_big_project1.py
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git add 05-supervised-ml/practice/w12-spaceship-titanic
git status
git commit -m "Week 12: Spaceship Titanic with LightGBM, Optuna tuning and leakage checks"
git push
```

CSVs and the joblib model stay local. The JSON files with your scores and best parameters are pushed, which is useful: anyone can rebuild your exact model from code + params.

---

## Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'lightgbm'` / `'optuna'` | Not installed in the active venv | Activate the venv, then `pip install lightgbm optuna` |
| Hundreds of `[LightGBM] [Warning] No further splits with positive gain` | LightGBM's default logging | `verbose=-1` in `LGBMClassifier` (already in the code) |
| `ValueError: Input contains NaN` | A feature not listed in `NUM_COLS`/`CAT_COLS`, so no imputer | Add the column to one of the lists |
| `TypeError: '<' not supported between instances of 'bool' and 'str'` | Mixed bool and NaN in `CryoSleep`/`VIP` | Keep the `.map({True: "yes", False: "no"})` in `add_features` |
| Optuna very slow | Many trees with tiny learning rate on a slow laptop | Use `n_trials=20` while experimenting; run 50 once before submitting |
| `ImportError` from `optuna.visualization.matplotlib` | Version differences | Delete the two plotting lines; results are already saved |
| Kaggle: "Submission file has incorrect format" | `Transported` written as 0/1 or extra index column | Use `.astype(bool)` and `index=False` |
| Step 5: `MISSING ...churn_pipeline.joblib` | Week 9 step 5 not run on this machine (joblib files are not in git) | Re-run week 9's `05_save_model.py` |
| Step 5: `InconsistentVersionWarning` | scikit-learn upgraded since week 9 | Re-run week 9's `05_save_model.py` to re-save with your current version |

---

## Stretch goals

1. Tune with `StratifiedGroupKFold` inside the Optuna objective instead of random folds, and compare the Kaggle score.
2. Use Optuna pruning (`optuna.pruners.MedianPruner`) with manual fold loops to stop bad trials early.
3. Add features: surname-based family size from `Name`, spending ratios, age bands. Check each with the leakage script.
4. Try `CatBoostClassifier` with native categorical handling and average its probabilities with LightGBM.
5. Plot SHAP values for the tuned model (week 10 technique) to see which engineered features matter.

---

## What to write in the project README / resume

- Competed in Kaggle's Spaceship Titanic: engineered group, cabin and spending features, built a scikit-learn + LightGBM pipeline, and tuned it with Optuna (50 trials) from 0.79 (logistic baseline) to 0.81 CV accuracy, scoring about 0.80 on the public leaderboard.
- Ran an explicit leakage audit (single-feature AUC scan, group-aware CV with `StratifiedGroupKFold`, preprocessing inside CV) so the validation score matched the leaderboard within 0.01.
