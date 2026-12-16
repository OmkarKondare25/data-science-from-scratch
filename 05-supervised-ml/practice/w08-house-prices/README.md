# Week 8 mini project — House price prediction

Your first Kaggle leaderboard entry. You will predict the sale price of houses in Ames, Iowa from 79 columns describing each house, and submit your predictions to a real Kaggle competition.

**What you'll build**

- A from-scratch gradient descent in NumPy, with a chart of the loss going down.
- A reusable scikit-learn preprocessing pipeline.
- A comparison of LinearRegression, Ridge and Lasso using 5-fold cross-validation.
- A tuned model, a list of the features Lasso kept, and a `submission.csv` on the Kaggle leaderboard.

Sample of the final output (`python 03_compare_models.py`):

```text
Model              CV RMSE (log)   std
Lasso              0.1131          0.0087
Ridge              0.1170          0.0093
LinearRegression   0.1585          0.0410
```

and a Kaggle public score of around **0.12–0.13** (the competition metric is RMSE on log prices, lower is better).

**Skills practised:** NumPy maths, gradient descent, `Pipeline` + `ColumnTransformer`, log-transforming a target, k-fold CV, regularisation, hyperparameter tuning with `GridSearchCV`, reading model coefficients, Kaggle submissions.

**Time estimate:** 6–8 hours across the week.

---

## Setup

### 1. Activate your environment

Open **cmd** (not PowerShell) and run:

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib
```

Most of these are already installed from earlier weeks; pip will just say "Requirement already satisfied". If you want to record versions: `pip freeze > requirements.txt` (from `D:\Data Science`).

### 2. Create the folder structure

```bat
cd /d "D:\Data Science\05-supervised-ml\practice"
mkdir w08-house-prices
cd w08-house-prices
mkdir data outputs
```

By the end it will look like this:

```text
w08-house-prices/
├── README.md               <- this tutorial (add your results at the bottom)
├── data/                   <- Kaggle files (ignored by git)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── outputs/                <- charts and CSVs your scripts create
├── house_prep.py           <- shared loading + preprocessing code
├── 01_gradient_descent.py
├── 02_preprocess.py
├── 03_compare_models.py
├── 04_tune_lasso.py
└── 05_submit.py
```

### 3. Download the data

1. Go to <https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques> and sign in (create a free account if needed).
2. Click **Join Competition** (or "Late Submission" – it is a permanent learning competition) and accept the rules. You must do this before you can download or submit.
3. Open the **Data** tab, scroll down and click **Download All**. You get `house-prices-advanced-regression-techniques.zip`.
4. Unzip it and move `train.csv`, `test.csv` and `sample_submission.csv` into `D:\Data Science\05-supervised-ml\practice\w08-house-prices\data\`.
5. Keep `data_description.txt` open somewhere: it explains every column (for example, `NA` in `PoolQC` means "no pool", not "missing").

The repo's `.gitignore` ignores `*.csv` and `data/`, so these files stay on your laptop. If you ever lose them, repeat the steps above.

Quick check:

```bat
dir data
```

You should see `train.csv` (about 450 KB) and `test.csv` (about 440 KB).

---

## Step 1 — Implement gradient descent for 1 feature in NumPy and plot the loss going down

**What and why.** Before using scikit-learn's black boxes, you will train a one-feature linear regression yourself. You predict log sale price from living area (`GrLivArea`). Seeing the loss fall step by step makes "training" concrete, and you will check your answer against scikit-learn.

We scale the feature (subtract mean, divide by standard deviation) so gradient descent converges quickly, and use the log of the price because prices are right-skewed.

Create `01_gradient_descent.py`:

```python
"""Step 1: linear regression with hand-written gradient descent."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(HERE / "data" / "train.csv")
x_raw = df["GrLivArea"].to_numpy(dtype=float)
y = np.log1p(df["SalePrice"].to_numpy(dtype=float))

# Scale x so that gradient descent behaves well
x = (x_raw - x_raw.mean()) / x_raw.std()

w, b = 0.0, 0.0          # start from zero
learning_rate = 0.1
n_iters = 200
losses = []

for i in range(n_iters):
    pred = w * x + b
    error = pred - y
    loss = (error ** 2).mean()           # MSE
    losses.append(loss)
    dw = 2 * (error * x).mean()          # gradient of MSE w.r.t. w
    db = 2 * error.mean()                # gradient of MSE w.r.t. b
    w -= learning_rate * dw
    b -= learning_rate * db
    if i % 40 == 0:
        print(f"iter {i:3d}  loss {loss:.4f}  w {w:.4f}  b {b:.4f}")

print(f"\nGradient descent: w = {w:.4f}, b = {b:.4f}, final MSE = {losses[-1]:.4f}")

# Check against scikit-learn's exact solution
sk = LinearRegression().fit(x.reshape(-1, 1), y)
print(f"scikit-learn:     w = {sk.coef_[0]:.4f}, b = {sk.intercept_:.4f}")

# Plot the loss curve
plt.figure(figsize=(7, 4))
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("MSE (log scale)")
plt.title("Gradient descent: loss going down")
plt.tight_layout()
plt.savefig(OUT / "gd_loss.png", dpi=120)
print(f"Saved {OUT / 'gd_loss.png'}")
```

Run it:

```bat
cd /d "D:\Data Science\05-supervised-ml\practice\w08-house-prices"
python 01_gradient_descent.py
```

You should see something like:

```text
iter   0  loss 144.6000  w 0.0567  b 2.4048
iter  40  loss 0.0819  w 0.2833  b 12.0179
iter  80  loss 0.0816  w 0.2834  b 12.0240
...
Gradient descent: w = 0.2834, b = 12.0241, final MSE = 0.0816
scikit-learn:     w = 0.2834, b = 12.0241
Saved ...\outputs\gd_loss.png
```

(The exact early numbers depend on the data; what matters is the loss dropping fast and the final `w`, `b` matching scikit-learn.)

**Quick check.**
- Open `outputs/gd_loss.png`: the line should fall steeply then flatten.
- Try `learning_rate = 1.5`. The loss should blow up. Put it back to 0.1. This is the "learning rate too big" mistake from the study guide.

---

## Step 2 — Log-transform SalePrice; build a preprocessing pipeline

**What and why.** Prices are skewed: a few mansions stretch the distribution. Taking `log1p(SalePrice)` makes the target roughly bell-shaped, which suits linear models, and it matches the Kaggle metric (RMSE on log prices). Then you build one pipeline that imputes, scales and one-hot encodes, so every later step reuses exactly the same preprocessing and nothing leaks between CV folds.

Two data details from `data_description.txt`:
- For many categorical columns `NA` means "none" (no pool, no alley). So we fill missing categories with the text `"None"` instead of the most common value.
- `MSSubClass` is stored as a number but is really a category code (20 = 1-story 1946+, and so on). We convert it to text.
- Two very large houses (`GrLivArea > 4000`) sold cheaply. They are well-known outliers in this dataset and the data's author recommends removing them.

Create `house_prep.py` (a module, imported by the other scripts):

```python
"""Shared loading and preprocessing for the house price project."""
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
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42


def _fix_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["MSSubClass"] = df["MSSubClass"].astype(str)
    return df


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    """Return features X and log-transformed target y."""
    df = pd.read_csv(DATA / "train.csv")
    outliers = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300_000)
    df = df.loc[~outliers].reset_index(drop=True)
    y = np.log1p(df["SalePrice"]).rename("LogSalePrice")
    X = _fix_types(df.drop(columns=["Id", "SalePrice"]))
    return X, y


def load_test() -> tuple[pd.DataFrame, pd.Series]:
    """Return test features and the Id column (needed for submission)."""
    df = pd.read_csv(DATA / "test.csv")
    ids = df["Id"]
    X = _fix_types(df.drop(columns=["Id"]))
    return X, ids


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="None")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
```

Now create `02_preprocess.py` to look at the target and test the preprocessor:

```python
"""Step 2: look at the target, then check the preprocessing pipeline."""
import matplotlib.pyplot as plt
import numpy as np

from house_prep import OUT, build_preprocessor, load_train

X, y = load_train()
print("X shape:", X.shape)
print("Missing values in the 5 worst columns:")
print(X.isna().sum().sort_values(ascending=False).head(5))

# Target before and after log
price = np.expm1(y)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(price, bins=50)
axes[0].set_title(f"SalePrice (skew {price.skew():.2f})")
axes[0].set_xlabel("Price ($)")
axes[1].hist(y, bins=50, color="tab:orange")
axes[1].set_title(f"log1p(SalePrice) (skew {y.skew():.2f})")
axes[1].set_xlabel("log price")
for ax in axes:
    ax.set_ylabel("Number of houses")
plt.tight_layout()
plt.savefig(OUT / "target_log.png", dpi=120)

prep = build_preprocessor(X)
Xt = prep.fit_transform(X)
print("\nAfter preprocessing:", Xt.shape)
print("Any NaN left?", np.isnan(Xt).any())
print("First 5 output feature names:", prep.get_feature_names_out()[:5].tolist())
```

Run it:

```bat
python 02_preprocess.py
```

You should see something like:

```text
X shape: (1458, 79)
Missing values in the 5 worst columns:
PoolQC         1452
MiscFeature    1404
Alley          1367
Fence          1177
MasVnrType      872
dtype: int64

After preprocessing: (1458, 303)
Any NaN left? False
First 5 output feature names: ['num__LotFrontage', 'num__LotArea', 'num__OverallQual', 'num__OverallCond', 'num__YearBuilt']
```

**Quick check.**
- `outputs/target_log.png` shows a skew around 1.9 on the left and close to 0 on the right.
- 79 columns became about 300 after one-hot encoding. That is normal.
- "Any NaN left? False" — if True, a column slipped past the imputers.

---

## Step 3 — Compare LinearRegression, Ridge, Lasso with 5-fold CV RMSE

**What and why.** Now you train three models with the same pipeline and score each one with 5-fold cross-validation. Because `y` is already the log price, CV RMSE is the same metric Kaggle uses. Plain linear regression has no penalty, so with 300 columns (many of them rare categories) it should overfit; Ridge and Lasso should do better.

Create `03_compare_models.py`:

```python
"""Step 3: compare LinearRegression, Ridge and Lasso with 5-fold CV."""
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from house_prep import OUT, RANDOM_STATE, build_preprocessor, load_train

X, y = load_train()
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=10.0),
    "Lasso": Lasso(alpha=0.0005, max_iter=50_000),
}

rows = []
for name, model in models.items():
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
    scores = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    rows.append({"Model": name, "CV RMSE (log)": scores.mean(), "std": scores.std()})
    print(f"{name:<17} fold RMSEs: {scores.round(4)}")

results = pd.DataFrame(rows).sort_values("CV RMSE (log)")
print()
print(results.to_string(index=False, float_format="%.4f"))
results.to_csv(OUT / "model_comparison.csv", index=False)
```

Run it:

```bat
python 03_compare_models.py
```

You should see something like:

```text
LinearRegression  fold RMSEs: [0.1302 0.1288 0.2410 0.1335 0.1590]
Ridge             fold RMSEs: [0.1105 0.1198 0.1301 0.1102 0.1144]
Lasso             fold RMSEs: [0.1062 0.1156 0.1262 0.1067 0.1108]

           Model  CV RMSE (log)    std
           Lasso         0.1131 0.0087
           Ridge         0.1170 0.0093
LinearRegression         0.1585 0.0410
```

Your exact numbers will differ. LinearRegression may even show one very large fold score (for example 10 or more). That is the model fitting huge weights to rare categories: a perfect live demo of why regularisation exists.

**Quick check.**
- Ridge and Lasso should both be clearly below LinearRegression, and with a smaller `std` (more stable).
- An RMSE of 0.11 on log price means typical errors of roughly 11% of the price.

---

## Step 4 — Tune alpha; look at which features Lasso keeps

**What and why.** The `alpha` values in step 3 were guesses. Now you search for the best ones with `GridSearchCV`, which runs the 5-fold CV for each candidate. Then you inspect the tuned Lasso: since L1 regularisation sets useless weights to exactly zero, the non-zero coefficients tell you which features the model actually uses.

Create `04_tune_lasso.py`:

```python
"""Step 4: tune alpha for Ridge and Lasso, then inspect Lasso's chosen features."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from house_prep import OUT, RANDOM_STATE, build_preprocessor, load_train

X, y = load_train()
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

searches = {
    "Ridge": (Ridge(), {"model__alpha": np.logspace(-1, 3, 20)}),
    "Lasso": (Lasso(max_iter=50_000), {"model__alpha": np.logspace(-4.5, -2, 20)}),
}

best = {}
for name, (model, grid) in searches.items():
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y)
    alpha = gs.best_params_["model__alpha"]
    rmse = -gs.best_score_
    best[name] = {"alpha": float(alpha), "cv_rmse": float(rmse)}
    print(f"{name}: best alpha = {alpha:.5f}, CV RMSE = {rmse:.4f}")

    # Plot CV RMSE against alpha
    res = pd.DataFrame(gs.cv_results_)
    plt.figure(figsize=(6, 3.5))
    plt.semilogx(res["param_model__alpha"].astype(float), -res["mean_test_score"], marker="o")
    plt.xlabel("alpha (log scale)")
    plt.ylabel("CV RMSE")
    plt.title(f"{name}: tuning alpha")
    plt.tight_layout()
    plt.savefig(OUT / f"tune_{name.lower()}.png", dpi=120)
    plt.close()

    if name == "Lasso":
        lasso_pipe = gs.best_estimator_

# Which features did Lasso keep?
names = lasso_pipe.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lasso_pipe.named_steps["model"].coef_, index=names)
kept = coefs[coefs != 0].sort_values(key=abs, ascending=False)
print(f"\nLasso kept {len(kept)} of {len(coefs)} features.")
print("Top 10 by absolute weight:")
print(kept.head(10).round(4).to_string())
kept.to_csv(OUT / "lasso_kept_features.csv", header=["coef"])

# Save the winner for step 5
winner = min(best, key=lambda k: best[k]["cv_rmse"])
best["winner"] = winner
(OUT / "best_params.json").write_text(json.dumps(best, indent=2))
print(f"\nWinner: {winner}. Saved outputs/best_params.json")
```

Run it (takes about a minute; `n_jobs=-1` uses all CPU cores):

```bat
python 04_tune_lasso.py
```

You should see something like:

```text
Ridge: best alpha = 14.38450, CV RMSE = 0.1165
Lasso: best alpha = 0.00049, CV RMSE = 0.1129

Lasso kept 112 of 303 features.
Top 10 by absolute weight:
num__GrLivArea               0.1105
cat__MSZoning_C (all)       -0.1050
num__OverallQual             0.0818
cat__Neighborhood_StoneBr    0.0790
cat__Neighborhood_Crawfor    0.0753
num__YearBuilt               0.0612
cat__Functional_Typ          0.0510
num__TotalBsmtSF             0.0450
num__OverallCond             0.0418
cat__Neighborhood_NridgHt    0.0405

Winner: Lasso. Saved outputs/best_params.json
```

**Quick check.**
- The tuning charts (`outputs/tune_ridge.png`, `tune_lasso.png`) should show a U shape: too little alpha overfits, too much underfits. If the best alpha sits at the edge of the grid, widen the grid.
- The top features should make sense: size, quality, neighbourhood, age. Because features are scaled, a coefficient of 0.11 means "one standard deviation more living area adds about 11% to the price".

---

## Step 5 — Submit to Kaggle and write what worked

**What and why.** Train the winning model on all training rows, predict the test set, undo the log with `expm1`, and write a CSV in Kaggle's format (`Id,SalePrice`). Then you record what worked: this habit turns a script into a portfolio piece.

Create `05_submit.py`:

```python
"""Step 5: fit the best model on all data and write a Kaggle submission."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline

from house_prep import OUT, build_preprocessor, load_test, load_train

best = json.loads((OUT / "best_params.json").read_text())
winner = best["winner"]
alpha = best[winner]["alpha"]
model = Lasso(alpha=alpha, max_iter=50_000) if winner == "Lasso" else Ridge(alpha=alpha)
print(f"Using {winner} with alpha={alpha:.5f}")

X, y = load_train()
X_test, ids = load_test()

pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
pipe.fit(X, y)

pred_log = pipe.predict(X_test)
pred = np.expm1(pred_log)

submission = pd.DataFrame({"Id": ids, "SalePrice": pred})
path = OUT / "submission.csv"
submission.to_csv(path, index=False)
print(submission.head())
print(f"\nRows: {len(submission)} (should be 1459). Saved {path}")
print(f"Predicted price range: {pred.min():,.0f} to {pred.max():,.0f}")
```

Run it:

```bat
python 05_submit.py
```

You should see something like:

```text
Using Lasso with alpha=0.00049
     Id      SalePrice
0  1461  118742.11
1  1462  155021.37
2  1463  181640.95
3  1464  198003.62
4  1465  197355.28

Rows: 1459 (should be 1459). Saved ...\outputs\submission.csv
Predicted price range: 46,233 to 914,580
```

**Submit:**
1. Go back to the competition page and click **Submit Prediction** (top right).
2. Upload `outputs\submission.csv`, add a description such as "Lasso alpha 0.0005, log target, outlier removal".
3. Click **Submit**. After a few seconds you get a **public score**. Expect around 0.12–0.13.

**Write what worked.** Add a section to the bottom of this README:

```markdown
## My results
| Model | CV RMSE | Kaggle public score |
|---|---|---|
| LinearRegression | 0.1585 | - |
| Ridge (alpha 14.4) | 0.1165 | - |
| Lasso (alpha 0.0005) | 0.1129 | 0.1236 |

What worked: log target (+), removing 2 outliers (+), Lasso over Ridge (small +).
What did not: ...
Next time: log-transform skewed numeric features, try gradient boosting (week 10).
```

**Quick check.** Your CV RMSE and Kaggle score should be close (within about 0.01–0.015). A much worse Kaggle score suggests leakage or a mistake in the test preprocessing.

---

## Run the whole thing

```bat
cd /d "D:\Data Science\05-supervised-ml\practice\w08-house-prices"
python 01_gradient_descent.py
python 02_preprocess.py
python 03_compare_models.py
python 04_tune_lasso.py
python 05_submit.py
```

Final folder tree:

```text
w08-house-prices/
├── README.md
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── outputs/
│   ├── gd_loss.png
│   ├── target_log.png
│   ├── model_comparison.csv
│   ├── tune_ridge.png
│   ├── tune_lasso.png
│   ├── lasso_kept_features.csv
│   ├── best_params.json
│   └── submission.csv
├── house_prep.py
├── 01_gradient_descent.py
├── 02_preprocess.py
├── 03_compare_models.py
├── 04_tune_lasso.py
└── 05_submit.py
```

---

## Push to GitHub

The `.gitignore` keeps `data/` and all `*.csv` files out of git, so only code, charts, JSON and README are pushed.

```bat
cd /d "D:\Data Science"
git add 05-supervised-ml/practice/w08-house-prices
git status
git commit -m "Week 8: house price regression with GD, Ridge, Lasso and Kaggle submission"
git push
```

Check `git status` before committing: you should not see any `.csv` files listed. (Or use GitHub Desktop: tick the files, write the message, Commit, Push.)

---

## Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `FileNotFoundError: ...data\train.csv` | CSVs not in `data/`, or still inside the zip | Unzip and move them into `w08-house-prices\data\` |
| `ModuleNotFoundError: No module named 'house_prep'` | Running the script from another folder with a different name, or file misnamed | Check the file is `house_prep.py` in the same folder as the scripts |
| `'python' is not recognized` | venv not active or Python not on PATH | `cd /d "D:\Data Science"` then `venv\Scripts\activate` |
| `ValueError: Input X contains NaN` | A column skipped imputation | Make sure every column is in `num_cols` or `cat_cols` in `build_preprocessor` |
| `ConvergenceWarning: Objective did not converge` (Lasso) | Too few iterations or very small alpha | Keep `max_iter=50_000`; the warning on the tiniest alphas in the grid is harmless |
| `TypeError: OneHotEncoder.__init__() got an unexpected keyword argument 'sparse'` | Old tutorial code | Use `sparse_output=False` (scikit-learn 1.2+) |
| Huge RMSE (like 10 or 1e9) for LinearRegression | Overfitting rare one-hot columns | Expected. This is why you use Ridge/Lasso |
| Kaggle: "Submission must have 1459 rows" | Dropped rows from test, or index written | Never drop test rows; use `index=False` in `to_csv` |
| Kaggle score much worse than CV | Forgot `expm1`, so you submitted log prices | Check predictions are in dollars (tens of thousands) |
| `PermissionError` writing `submission.csv` | File is open in Excel | Close Excel and run again |

---

## Stretch goals

1. Log-transform skewed numeric features (for example where `skew() > 0.75`) inside the pipeline with `FunctionTransformer(np.log1p)` and see if CV RMSE improves.
2. Add engineered features: `TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF`, `HouseAge = YrSold - YearBuilt`, `TotalBath`.
3. Try `ElasticNet` with a grid over both `alpha` and `l1_ratio`.
4. After week 10, try `LightGBM` and a simple average of Lasso and LightGBM predictions (blending often scores 0.115 or better).
5. Plot residuals (actual minus predicted, out-of-fold with `cross_val_predict`) against predicted price to see where the model struggles.

---

## What to write in the project README / resume

- Built a house price model on the Kaggle Ames dataset (1,460 homes, 79 features) using a scikit-learn pipeline with imputation, scaling and one-hot encoding; tuned Lasso regularisation to a 5-fold CV RMSE of 0.113 (log scale) and a Kaggle public score of 0.12x.
- Implemented linear regression with gradient descent from scratch in NumPy and verified it against scikit-learn's closed-form solution.
- Used L1 regularisation to cut 300+ encoded features to about 110, and explained the top price drivers (living area, overall quality, neighbourhood).
