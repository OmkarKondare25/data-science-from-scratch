# Week 7 mini project — Titanic EDA and feature pipeline

The Titanic dataset is the classic starter: predict which passengers survived from their ticket class, sex, age, family and fare. The model is not the point. The point is a **reusable preprocessing pipeline** — the same pattern you will use for churn in week 9 and deploy in weeks 13–15.

**What you'll build**

- `eda.py` — survival charts by sex, class, age band and family size (saved to `figures/`).
- `features.py` — new features: `Title`, `FamilySize`, `IsAlone`, `FareBin`.
- `pipeline.py` — a `ColumnTransformer` + `LogisticRegression` inside one `Pipeline`.
- `train.py` — 5-fold cross-validation and a saved model.
- `predict.py` — creates `submission.csv` for Kaggle.

A sample of the final output of `python train.py`:

```
Training rows: 891, features: 9
5-fold CV accuracy: 0.829 +/- 0.016
Fold scores: [0.838 0.809 0.820 0.854 0.826]
Saved pipeline to models\titanic_pipeline.joblib
```

and a Kaggle public leaderboard score of roughly **0.76–0.78**.

**Skills practised:** EDA with pandas and seaborn, feature engineering with regex and binning, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline`, `StratifiedKFold`, `joblib`, making a Kaggle submission.

**Time estimate:** 5–6 hours.

Theory for every step is in `04-feature-engineering/RESOURCES.md`.

---

## Setup

### 1. Activate your venv and install packages

Open **cmd**:

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Optional: `pip freeze > 04-feature-engineering\practice\w07-titanic-pipeline\requirements.txt`.

### 2. Create the folder structure

```bat
cd /d "D:\Data Science\04-feature-engineering\practice\w07-titanic-pipeline"
mkdir data figures models submissions
code .
```

```
w07-titanic-pipeline/
├── README.md
├── data/           <- Kaggle CSVs go here (ignored by git)
├── figures/        <- EDA charts (committed)
├── models/         <- saved pipeline (*.joblib ignored by git)
└── submissions/    <- submission.csv (ignored by git)
```

### 3. Download the dataset from Kaggle

1. Sign in (or create a free account yourself) at https://www.kaggle.com.
2. Open the competition page: https://www.kaggle.com/competitions/titanic
3. Click **Join Competition** (or **Late Submission**) and read and accept the competition rules yourself. You cannot download the data or submit until you do.
4. Open the **Data** tab and click **Download All**. You get `titanic.zip`.
5. Unzip it and move these three files into this project's `data\` folder:
   - `train.csv` — 891 passengers **with** the `Survived` column (you learn from this).
   - `test.csv` — 418 passengers **without** `Survived` (you predict these).
   - `gender_submission.csv` — an example of the submission format.

Because `data/` and `*.csv` are in the repo's `.gitignore`, the data stays on your machine. To set it up on another computer, repeat steps 2–5.

Check in cmd:

```bat
dir data
```

You should see the three CSV files.

**Column guide** (from the Kaggle data page): `PassengerId`, `Survived` (0 = no, 1 = yes), `Pclass` (ticket class 1/2/3), `Name`, `Sex`, `Age`, `SibSp` (siblings/spouses aboard), `Parch` (parents/children aboard), `Ticket`, `Fare`, `Cabin`, `Embarked` (port: C = Cherbourg, Q = Queenstown, S = Southampton).

---

## Step 1 — EDA: survival by sex, class, age bands, family size — with charts

**What and why.** Before engineering anything, you need to know what matters. You check missing values and then the survival rate for the groups the plan names. Survival *rate* by group (`groupby(...).mean()` on a 0/1 column) is the single most useful EDA view for a binary target.

**Code** — create `eda.py`:

```python
"""EDA for Titanic: missing values and survival rates by group, with charts."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "train.csv"
FIG_DIR = ROOT / "figures"

AGE_BINS = [0, 12, 18, 35, 60, 80]
AGE_LABELS = ["child 0-12", "teen 13-18", "adult 19-35", "middle 36-60", "senior 61-80"]


def load_train() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. Download it from Kaggle (see README Setup).")
    return pd.read_csv(DATA_PATH)


def survival_bar(df: pd.DataFrame, col: str, title: str, filename: str) -> pd.Series:
    """Bar chart of survival rate by a column; returns the rates."""
    rates = df.groupby(col, observed=True)["Survived"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=df, x=col, y="Survived", errorbar=None, ax=ax, color="steelblue")
    ax.axhline(df["Survived"].mean(), color="red", linestyle="--", label="overall rate")
    ax.set_ylabel("survival rate")
    ax.set_title(title)
    ax.legend()
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=120)
    plt.close(fig)
    return rates


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    df = load_train()

    print(f"Shape: {df.shape}")
    print("\nMissing values:")
    missing = df.isna().sum()
    print(missing[missing > 0].sort_values(ascending=False).to_string())
    print(f"\nOverall survival rate: {df['Survived'].mean():.3f}")

    df["AgeBand"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    for col, title, fname in [
        ("Sex", "Survival rate by sex", "01_survival_by_sex.png"),
        ("Pclass", "Survival rate by ticket class", "02_survival_by_class.png"),
        ("AgeBand", "Survival rate by age band", "03_survival_by_ageband.png"),
        ("FamilySize", "Survival rate by family size", "04_survival_by_familysize.png"),
    ]:
        rates = survival_bar(df, col, title, fname)
        print(f"\nSurvival by {col}:")
        print(rates.round(3).to_string())

    # Two-way view: sex x class
    pivot = df.pivot_table(index="Sex", columns="Pclass", values="Survived", aggfunc="mean")
    print("\nSurvival by sex and class:")
    print(pivot.round(3).to_string())
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_title("Survival rate: sex x class")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_sex_by_class_heatmap.png", dpi=120)
    plt.close(fig)

    # Age distribution by outcome
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="Age", hue="Survived", bins=30, multiple="stack", ax=ax)
    ax.set_title("Age distribution by survival")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_age_hist_by_survival.png", dpi=120)
    plt.close(fig)

    print(f"\nSaved charts to {FIG_DIR}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python eda.py
```

**You should see something like:**

```
Shape: (891, 12)

Missing values:
Cabin       687
Age         177
Embarked      2

Overall survival rate: 0.384

Survival by Sex:
Sex
female    0.742
male      0.189

Survival by Pclass:
Pclass
1    0.630
2    0.473
3    0.242

Survival by AgeBand:
AgeBand
child 0-12      0.580
teen 13-18      0.42x
adult 19-35     0.38x
middle 36-60    0.40x
senior 61-80    0.2xx

Survival by FamilySize:
FamilySize
1     0.304
2     0.553
3     0.578
4     0.724
5     0.200
6     0.136
7     0.333
8     0.000
11    0.000

Survival by sex and class:
Pclass      1      2      3
Sex
female  0.968  0.921  0.500
male    0.369  0.157  0.135

Saved charts to ...\figures
```

**What it tells you.** "Women and children first" is visible in the data; class matters a lot; travelling alone or in a very large family was bad, small families did best. `Cabin` is mostly empty, so you will not use it directly; `Age` needs imputation; `Embarked` has 2 gaps.

**Quick check.** Six PNG files in `figures\`. Overall survival 0.384 (342 of 891).

---

## Step 2 — Engineer features: Title from Name, FamilySize, IsAlone, fare bins

**What and why.** Good features encode domain knowledge the raw columns hide:

- **Title** — `"Braund, Mr. Owen Harris"` contains `Mr`. Titles combine sex, age and status (`Master` = young boy), and they help the model where `Age` is missing.
- **FamilySize** = `SibSp + Parch + 1`. **IsAlone** = 1 if FamilySize is 1. Step 1 showed these matter in a non-linear way.
- **FareBin** — fare is very skewed; bins into four bands make it easier for a linear model.

These features are computed **row by row from that row only**, so it is safe to apply them before the split (nothing is learned from other rows). The fare thresholds are fixed numbers (the train-set quartiles 7.91, 14.45 and 31.0), not recomputed on the test set.

**Code** — create `features.py`:

```python
"""Row-wise feature engineering for Titanic. Safe to apply to train and test separately."""
import numpy as np
import pandas as pd

TITLE_MAP = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
}
FARE_BINS = [-np.inf, 7.91, 14.454, 31.0, np.inf]
FARE_LABELS = ["low", "mid", "high", "very_high"]

NUM_COLS = ["Age", "Fare", "FamilySize", "IsAlone"]
CAT_COLS = ["Sex", "Pclass", "Embarked", "Title", "FareBin"]
FEATURES = NUM_COLS + CAT_COLS
TARGET = "Survived"


def extract_title(name: pd.Series) -> pd.Series:
    """'Braund, Mr. Owen Harris' -> 'Mr'. Uncommon titles become 'Rare'."""
    raw = name.str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    return raw.map(TITLE_MAP).fillna("Rare")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with Title, FamilySize, IsAlone and FareBin added."""
    out = df.copy()
    out["Title"] = extract_title(out["Name"])
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    out["FareBin"] = pd.cut(out["Fare"], bins=FARE_BINS, labels=FARE_LABELS).astype(object)
    return out


if __name__ == "__main__":
    from pathlib import Path

    train = pd.read_csv(Path(__file__).parent / "data" / "train.csv")
    feat = add_features(train)
    print(feat[["Name", "Title", "FamilySize", "IsAlone", "Fare", "FareBin"]].head())
    print("\nTitle counts:")
    print(feat["Title"].value_counts().to_string())
    print("\nSurvival by Title:")
    print(feat.groupby("Title")["Survived"].mean().round(3).to_string())
    print("\nSurvival by IsAlone:")
    print(feat.groupby("IsAlone")["Survived"].mean().round(3).to_string())
    print("\nSurvival by FareBin:")
    print(feat.groupby("FareBin")["Survived"].mean().round(3).to_string())
```

`.astype(object)` turns the pandas categorical from `pd.cut` into plain text with `NaN` for missing values, which `SimpleImputer` handles cleanly in step 3. (The test set has one passenger with no fare.)

**Run it:**

```bat
python features.py
```

**You should see something like:**

```
                                                Name Title  FamilySize  IsAlone     Fare    FareBin
0                            Braund, Mr. Owen Harris    Mr           2        0   7.2500        low
1  Cumings, Mrs. John Bradley (Florence Briggs Th...   Mrs           2        0  71.2833  very_high
2                             Heikkinen, Miss. Laina  Miss           1        1   7.9250        mid
3       Futrelle, Mrs. Jacques Heath (Lily May Peel)   Mrs           2        0  53.1000  very_high
4                           Allen, Mr. William Henry    Mr           1        1   8.0500        mid

Title counts:
Title
Mr        517
Miss      185
Mrs       126
Master     40
Rare       23

Survival by Title:
Title
Master    0.575
Miss      0.703
Mr        0.157
Mrs       0.794
Rare      0.348

Survival by IsAlone:
IsAlone
0    0.506
1    0.304
...
```

**Quick check.** Title counts add up to 891 and there are no `NaN` titles. `Master` (boys) survived far more than `Mr` — the title captured age information.

Optional: add a Title chart to `eda.py` by calling `survival_bar(add_features(df), "Title", ...)`.

---

## Step 3 — Build a ColumnTransformer: impute + scale numbers, impute + one-hot categories

**What and why.** Numbers and categories need different treatment:

- **Numeric** (`Age`, `Fare`, `FamilySize`, `IsAlone`): fill gaps with the **median** (Age and Fare are skewed), then **standardise** — logistic regression with regularisation needs comparable scales.
- **Categorical** (`Sex`, `Pclass`, `Embarked`, `Title`, `FareBin`): fill gaps with the **most frequent** value, then **one-hot encode**. `handle_unknown="ignore"` protects you if the test set contains a category the training set never had.

`Pclass` is a number but behaves like a category (1st, 2nd, 3rd class), so it is one-hot encoded.

**Code** — create `pipeline.py`:

```python
"""Preprocessing (ColumnTransformer) and full model Pipeline for Titanic."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CAT_COLS, NUM_COLS


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_COLS),
        ("cat", categorical, CAT_COLS),
    ])


if __name__ == "__main__":
    from pathlib import Path

    import pandas as pd

    from features import FEATURES, add_features

    train = add_features(pd.read_csv(Path(__file__).parent / "data" / "train.csv"))
    pre = build_preprocessor()
    X_t = pre.fit_transform(train[FEATURES])
    print(f"Input shape:  {train[FEATURES].shape}")
    print(f"Output shape: {X_t.shape}")
    print("Feature names:")
    print(list(pre.get_feature_names_out()))
    print(f"Any NaN left? {pd.isna(X_t).any()}")
```

**Run it:**

```bat
python pipeline.py
```

**You should see something like:**

```
Input shape:  (891, 9)
Output shape: (891, 21)
Feature names:
['num__Age', 'num__Fare', 'num__FamilySize', 'num__IsAlone', 'cat__Sex_female', 'cat__Sex_male',
 'cat__Pclass_1', 'cat__Pclass_2', 'cat__Pclass_3', 'cat__Embarked_C', 'cat__Embarked_Q', 'cat__Embarked_S',
 'cat__Title_Master', 'cat__Title_Miss', 'cat__Title_Mr', 'cat__Title_Mrs', 'cat__Title_Rare',
 'cat__FareBin_high', 'cat__FareBin_low', 'cat__FareBin_mid', 'cat__FareBin_very_high']
Any NaN left? False
```

21 columns = 4 numeric + Sex (2) + Pclass (3) + Embarked (3) + Title (5) + FareBin (4).

**Quick check.** No `NaN` left, and every feature name is prefixed by the transformer that produced it (`num__` or `cat__`).

---

## Step 4 — Wrap it with a LogisticRegression in a Pipeline; 5-fold CV score

**What and why.** Putting the preprocessor and model in one `Pipeline` means `cross_val_score` re-fits the imputer, scaler and encoder **inside each fold**, using only that fold's training rows. That is what makes the CV score honest (no leakage). **Stratified** 5-fold keeps the 38% survival rate in every fold.

**Code** — add this function to `pipeline.py` (below `build_preprocessor`, above the `if __name__` block):

```python
def build_pipeline(C: float = 1.0) -> Pipeline:
    """Preprocessing + logistic regression as one estimator."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(C=C, max_iter=1000)),
    ])
```

Then create `train.py`:

```python
"""Cross-validate the Titanic pipeline, fit on all training data, and save it."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from features import FEATURES, TARGET, add_features
from pipeline import build_pipeline

ROOT = Path(__file__).parent
TRAIN_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "titanic_pipeline.joblib"


def main() -> None:
    train = add_features(pd.read_csv(TRAIN_PATH))
    X, y = train[FEATURES], train[TARGET]
    print(f"Training rows: {len(X)}, features: {X.shape[1]}")

    pipe = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    print(f"5-fold CV accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")
    print(f"Fold scores: {np.round(scores, 3)}")

    baseline = (y == 0).mean()
    print(f"Baseline (predict everyone died): {baseline:.3f}")

    pipe.fit(X, y)                                  # final model on all 891 rows
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved pipeline to {MODEL_PATH.relative_to(ROOT)}")

    # Which features push survival up or down?
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefs = pd.Series(pipe.named_steps["model"].coef_[0], index=names).sort_values()
    print("\nMost negative coefficients:")
    print(coefs.head(4).round(2).to_string())
    print("Most positive coefficients:")
    print(coefs.tail(4).round(2).to_string())


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python train.py
```

**You should see something like:**

```
Training rows: 891, features: 9
5-fold CV accuracy: 0.829 +/- 0.016
Fold scores: [0.838 0.809 0.820 0.854 0.826]
Baseline (predict everyone died): 0.616
Saved pipeline to models\titanic_pipeline.joblib

Most negative coefficients:
cat__Title_Mr       -1.2x
cat__Pclass_3       -0.9x
cat__Sex_male       -0.6x
num__FamilySize     -0.5x
Most positive coefficients:
...
cat__Title_Master    1.xx
```

Your scores should land roughly between 0.80 and 0.84. Exact values depend on library versions.

**Quick check.** CV accuracy is well above the 0.616 baseline. `models\titanic_pipeline.joblib` exists. Coefficients make sense: `Mr` and 3rd class push towards "died", `Master`/`Mrs`/`Miss` and 1st class towards "survived".

**Try it.** Change one thing at a time and re-run: drop `Title` from `CAT_COLS`, or try `build_pipeline(C=0.1)`. Note how CV accuracy moves. This is feature engineering in practice: measure every change with the same CV.

---

## Step 5 — Submit to Kaggle and note your score in the README

**What and why.** Kaggle keeps the true answers for `test.csv` secret and scores your predictions. This is the honest "unseen data" check. You load the saved pipeline (no retraining), apply the *same* `add_features`, and predict.

**Code** — create `predict.py`:

```python
"""Create a Kaggle submission file from the saved pipeline."""
from pathlib import Path

import joblib
import pandas as pd

from features import FEATURES, add_features

ROOT = Path(__file__).parent
TEST_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "models" / "titanic_pipeline.joblib"
SUBMISSION_PATH = ROOT / "submissions" / "submission.csv"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python train.py")
    pipe = joblib.load(MODEL_PATH)

    test = add_features(pd.read_csv(TEST_PATH))
    print(f"Test rows: {len(test)}; missing Fare: {test['Fare'].isna().sum()}, missing Age: {test['Age'].isna().sum()}")

    preds = pipe.predict(test[FEATURES])
    submission = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": preds.astype(int)})

    SUBMISSION_PATH.parent.mkdir(exist_ok=True)
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Saved {SUBMISSION_PATH.relative_to(ROOT)} with shape {submission.shape}")
    print(submission.head())
    print(f"Predicted survival rate: {submission['Survived'].mean():.3f}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python predict.py
```

**You should see something like:**

```
Test rows: 418; missing Fare: 1, missing Age: 86
Saved submissions\submission.csv with shape (418, 2)
   PassengerId  Survived
0          892         0
1          893         1
2          894         0
3          895         0
4          896         1
Predicted survival rate: 0.37x
```

**Quick check before uploading.** Open `submissions\submission.csv` in Notepad (not Excel, which can reformat it). It must have:

- exactly the header `PassengerId,Survived`,
- 418 data rows (419 lines including the header),
- only 0 or 1 in `Survived`, no decimals and no index column.

Compare with `data\gender_submission.csv` — same shape and columns.

### Upload the submission (in your browser)

1. Go to https://www.kaggle.com/competitions/titanic and make sure you are signed in and have joined the competition.
2. Click **Submit Prediction** (top right of the competition page).
3. Drag `submissions\submission.csv` into the upload box (or click to browse to `D:\Data Science\04-feature-engineering\practice\w07-titanic-pipeline\submissions\`).
4. Add a description such as `LogReg + Title/FamilySize/FareBin pipeline, CV 0.829`.
5. Click **Submit**. After a few seconds you see your **Public Score** (accuracy on part of the hidden test set). Expect something around 0.76–0.78 — lower than CV is normal.
6. Your submissions are listed under the **Submissions** tab of the competition page; your rank is on **Leaderboard**.

Optional, command line instead of the browser: Kaggle's official CLI (`pip install kaggle`) needs an API token from your Kaggle **Settings → API → Create New Token**, which downloads `kaggle.json`; put it in `C:\Users\<your-user>\.kaggle\kaggle.json` and never commit it. Then:

```bat
kaggle competitions submit -c titanic -f submissions\submission.csv -m "LogReg pipeline"
```

### Note your score

Add a **Results** section at the bottom of this README (or a short `RESULTS.md`), for example:

```markdown
## Results
| Version | Change | 5-fold CV accuracy | Kaggle public score |
|---|---|---|---|
| v1 | LogReg, base features + Title/FamilySize/IsAlone/FareBin | 0.829 | 0.775 |
```

Fill in **your** numbers. Each time you change features and resubmit, add a row.

---

## Run the whole thing

```bat
cd /d "D:\Data Science\04-feature-engineering\practice\w07-titanic-pipeline"
python eda.py
python features.py
python pipeline.py
python train.py
python predict.py
```

Final folder tree:

```
w07-titanic-pipeline/
├── README.md
├── eda.py
├── features.py
├── pipeline.py
├── train.py
├── predict.py
├── data/                         (ignored by git)
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── figures/
│   ├── 01_survival_by_sex.png
│   ├── 02_survival_by_class.png
│   ├── 03_survival_by_ageband.png
│   ├── 04_survival_by_familysize.png
│   ├── 05_sex_by_class_heatmap.png
│   └── 06_age_hist_by_survival.png
├── models/
│   └── titanic_pipeline.joblib   (ignored by git)
└── submissions/
    └── submission.csv            (ignored by git)
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 04-feature-engineering/practice/w07-titanic-pipeline
git commit -m "Week 7: Titanic EDA, engineered features and sklearn pipeline (CV 0.83)"
git push
```

`git status` should not show the CSVs or the `.joblib` file — they are ignored. Kaggle's rules don't allow redistributing the data anyway, so point readers to the competition's Data tab instead.

---

## Common errors and fixes

| Error / symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError: ...data\train.csv` | CSVs not in `data\` (maybe in `data\titanic\`) | Move the three files directly into `data\` |
| `403 Forbidden` / download button greyed out | Rules not accepted | Click **Join Competition** and accept the rules |
| `ModuleNotFoundError: No module named 'features'` | Running from another folder | `cd` into the project folder first, then `python train.py` |
| `TypeError: OneHotEncoder.__init__() got an unexpected keyword argument 'sparse'` | Old tutorial code | Use `sparse_output=False` |
| `ValueError: Input X contains NaN` | A column not covered by an imputer | Check every column in `FEATURES` is in `NUM_COLS` or `CAT_COLS` |
| `ValueError: Found unknown categories` at predict time | `handle_unknown` left at default | `OneHotEncoder(handle_unknown="ignore", ...)` |
| `ConvergenceWarning: lbfgs failed to converge` | Too few iterations or unscaled data | `max_iter=1000` and keep the `StandardScaler` |
| Kaggle says "Submission file should have 418 rows" or wrong columns | Index saved, or trained rows predicted | `to_csv(..., index=False)` and predict on `test.csv` |
| Kaggle score is 0.0 or ~0.38 | `Survived` saved as floats/booleans or all one class | `preds.astype(int)`; check predicted survival rate |
| Excel changed the file | Saved from Excel | Regenerate with `python predict.py`; inspect in Notepad |
| `UserWarning` about `observed` in groupby | pandas categorical groupby | Pass `observed=True` (already in `eda.py`) |

---

## Stretch goals

1. Replace `LogisticRegression` with `RandomForestClassifier` or `HistGradientBoostingClassifier` in `build_pipeline` (scaling no longer needed) and compare CV scores.
2. Add a `Deck` feature from the first letter of `Cabin` (`"Missing"` when empty) and test whether it helps.
3. Impute `Age` by median **per Title** with a custom transformer, instead of one global median.
4. Tune `C` and the imputer strategy together with `GridSearchCV` (parameter names like `preprocess__num__imputer__strategy` and `model__C`).
5. Plot a learning curve (`sklearn.model_selection.learning_curve`) to see whether more data or a more complex model would help.

---

## What to write in the project README / resume

- Built a leak-free scikit-learn `Pipeline` (ColumnTransformer with imputation, scaling and one-hot encoding + logistic regression) for the Kaggle Titanic competition; 0.83 five-fold CV accuracy and 0.7x Kaggle public score (use your number).
- Engineered `Title`, `FamilySize`, `IsAlone` and fare-band features guided by EDA; `Title` alone separated survival rates from 16% (Mr) to 79% (Mrs).
- Saved the fitted pipeline with joblib and generated predictions on raw test data with one call, the same pattern used later for model deployment.
