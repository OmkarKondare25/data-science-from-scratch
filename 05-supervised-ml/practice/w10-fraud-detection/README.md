# Week 10 mini project — Credit card fraud detection

Fraud detection is one of the most common ML jobs in fintech. It is also the textbook **imbalanced data** problem: out of 284,807 card transactions in this dataset, only 492 are fraud (0.17%). In this project you learn why accuracy is useless here, train a random forest and XGBoost with class weighting, compare them with PR-AUC, explain individual alerts with SHAP, and translate the model into money: missed fraud versus false alarms.

**What you'll build**

- A short imbalance analysis showing a "never fraud" model scores 99.8% accuracy and is worthless.
- A random forest baseline with `class_weight`.
- An XGBoost model with `scale_pos_weight`, compared on PR-AUC with a precision–recall chart.
- SHAP waterfall charts explaining 3 flagged transactions.
- A cost curve that picks the threshold minimising (missed fraud amount + review cost of false alarms).

Sample of the final output (`python 05_cost_tradeoff.py`):

```text
threshold  caught  missed  false_alarms  missed_amount  review_cost  total_cost
     0.10      85      13            41         1210.4        630.0      1840.4
     0.50      83      15            12         1498.7        475.0      1973.7
     0.90      78      20             4         2306.1        410.0      2716.1
Best threshold by total cost: 0.07 (total cost 1801.2)
```

**Skills practised:** imbalanced classification, stratified splitting, `class_weight` and `scale_pos_weight`, random forest, XGBoost, PR-AUC vs ROC-AUC, SHAP explanations, cost-based decisions.

**Time estimate:** 6–8 hours (training is a few minutes per model on a laptop).

---

## Setup

### 1. Activate your environment and install

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib xgboost shap joblib
```

`xgboost` and `shap` are new this week. Both have ready-made Windows wheels for Python 3.12, so no compiler is needed. To record versions: `pip freeze > requirements.txt`.

### 2. Create the folders

```bat
cd /d "D:\Data Science\05-supervised-ml\practice"
mkdir w10-fraud-detection
cd w10-fraud-detection
mkdir data outputs models
```

Target structure:

```text
w10-fraud-detection/
├── README.md
├── data/
│   └── creditcard.csv          <- 144 MB, ignored by git
├── models/                     <- *.joblib, ignored by git
├── outputs/                    <- charts and tables
├── fraud_prep.py               <- shared loading/splitting/cost code
├── 01_imbalance.py
├── 02_random_forest.py
├── 03_xgboost.py
├── 04_shap_explain.py
└── 05_cost_tradeoff.py
```

### 3. Download the data

1. Go to <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> and sign in.
2. Click **Download**. You get `archive.zip` (about 66 MB).
3. Unzip it; inside is `creditcard.csv` (about 144 MB).
4. Move `creditcard.csv` into `D:\Data Science\05-supervised-ml\practice\w10-fraud-detection\data\`.

About the columns:
- `Time`: seconds since the first transaction (the data covers two days in September 2013, European cardholders).
- `V1` … `V28`: anonymised features. The bank applied **PCA** (you meet it in week 11) to hide the original details for privacy. You cannot interpret them by name, but the model can use them.
- `Amount`: transaction amount (euros).
- `Class`: 1 = fraud, 0 = genuine.

The file is far too big for GitHub and is ignored by `.gitignore` (`*.csv`, `data/`). Re-download it if you move machines.

---

## Shared code first

Create `fraud_prep.py`:

```python
"""Shared loading, splitting and cost settings for the fraud project."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "creditcard.csv"
OUT = HERE / "outputs"
MODELS = HERE / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "Class"

# Cost assumptions (euros) used in step 5
REVIEW_COST = 5.0   # an analyst checks a flagged transaction and calls the customer
# A missed fraud costs its own Amount (the bank refunds the cardholder).


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE)


def split(df: pd.DataFrame):
    """Stratified 80/20 split so both sets keep the 0.17% fraud rate."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
```

Why stratify: with only 492 frauds, a random split could put, say, 70 or 120 frauds in the test set by chance. Stratifying guarantees the same 0.17% in both.

---

## Step 1 — Note the imbalance (0.17% fraud) and why accuracy is useless here

**What and why.** Count the classes, then train a "model" that always says "not fraud". If it scores 99.8% accuracy, accuracy cannot tell good models from useless ones. You will then use **recall** (share of frauds caught), **precision** (share of alerts that are real fraud) and **PR-AUC** (area under the precision–recall curve), whose baseline is just the fraud rate, 0.0017.

Create `01_imbalance.py`:

```python
"""Step 1: how imbalanced is the data, and why accuracy fails."""
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, average_precision_score, recall_score

from fraud_prep import OUT, load_data, split

df = load_data()
counts = df["Class"].value_counts()
print("Rows:", len(df))
print(counts.rename({0: "genuine", 1: "fraud"}))
print(f"Fraud rate: {df['Class'].mean():.4%}")

print("\nAmount, genuine vs fraud:")
print(df.groupby("Class")["Amount"].describe()[["mean", "50%", "max"]].round(2))

X_train, X_test, y_train, y_test = split(df)
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
pred = dummy.predict(X_test)
print("\n'Always genuine' model on the test set:")
print(f"  accuracy : {accuracy_score(y_test, pred):.4f}   <- looks amazing")
print(f"  recall   : {recall_score(y_test, pred):.4f}   <- catches zero fraud")
print(f"  PR-AUC   : {average_precision_score(y_test, dummy.predict_proba(X_test)[:, 1]):.4f}"
      "   <- equals the fraud rate: the baseline to beat")

fig, ax = plt.subplots(figsize=(5, 4))
counts.plot.bar(ax=ax, color=["tab:blue", "tab:red"])
ax.set_yscale("log")
ax.set_xticks([0, 1], ["genuine (0)", "fraud (1)"], rotation=0)
ax.set_ylabel("Transactions (log scale)")
ax.set_title("Class imbalance: 0.17% fraud")
plt.tight_layout()
plt.savefig(OUT / "imbalance.png", dpi=120)
```

Run it (loading the 144 MB CSV takes a few seconds):

```bat
cd /d "D:\Data Science\05-supervised-ml\practice\w10-fraud-detection"
python 01_imbalance.py
```

You should see something like:

```text
Rows: 284807
Class
genuine    284315
fraud         492
Name: count, dtype: int64
Fraud rate: 0.1727%

Amount, genuine vs fraud:
         mean    50%       max
Class
0       88.29  22.00  25691.16
1      122.21   9.25   2125.87

'Always genuine' model on the test set:
  accuracy : 0.9983   <- looks amazing
  recall   : 0.0000   <- catches zero fraud
  PR-AUC   : 0.0017   <- equals the fraud rate: the baseline to beat
```

**Quick check.** Write one sentence in your notes: "Accuracy is 99.83% for a model that catches no fraud, so I judge models by PR-AUC, recall and precision." (scikit-learn may print an `UndefinedMetricWarning` for the dummy; that is expected.)

---

## Step 2 — Baseline random forest with class_weight

**What and why.** A random forest is a strong, low-tuning baseline. With so few frauds, trees mostly learn "genuine". `class_weight="balanced_subsample"` makes each fraud row count about 290 times more in every tree's bootstrap sample, so the forest pays attention to fraud. Trees do not need scaling, so no preprocessing pipeline is needed: all columns are already numeric.

Create `02_random_forest.py`:

```python
"""Step 2: random forest baseline with class weights."""
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score

from fraud_prep import MODELS, OUT, RANDOM_STATE, load_data, split

X_train, X_test, y_train, y_test = split(load_data())

rf = RandomForestClassifier(
    n_estimators=200,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
start = time.perf_counter()
rf.fit(X_train, y_train)
print(f"Trained in {time.perf_counter() - start:.0f}s")

proba = rf.predict_proba(X_test)[:, 1]
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
print(f"PR-AUC : {average_precision_score(y_test, proba):.4f}")
print(classification_report(y_test, (proba >= 0.5).astype(int), digits=3,
                            target_names=["genuine", "fraud"]))

joblib.dump(rf, MODELS / "rf.joblib")
pd.DataFrame({"y_true": y_test.to_numpy(), "rf": proba}, index=X_test.index) \
  .to_csv(OUT / "test_scores.csv")
print("Saved models/rf.joblib and outputs/test_scores.csv")
```

Run it (1–4 minutes depending on your CPU):

```bat
python 02_random_forest.py
```

You should see something like:

```text
Trained in 95s
ROC-AUC: 0.9528
PR-AUC : 0.8510
              precision    recall  f1-score   support

     genuine      1.000     1.000     1.000     56864
       fraud      0.961     0.755     0.846        98

    accuracy                          0.999     56962
```

**Quick check.**
- PR-AUC around 0.80–0.87: about 500 times better than the 0.0017 baseline.
- At threshold 0.5 the forest is cautious: high precision, lower recall. Step 5 shows how moving the threshold changes that.

---

## Step 3 — XGBoost with scale_pos_weight; compare PR-AUC

**What and why.** Gradient boosting builds trees one after another, each fixing the previous errors, and usually beats random forests on tabular data. For imbalance XGBoost uses `scale_pos_weight` = (number of genuine) / (number of fraud) ≈ 577, which multiplies the weight of each fraud. You set `eval_metric="aucpr"` so training is monitored with the same metric you care about, and hold back part of the training data for **early stopping** (stop adding trees when the validation PR-AUC stops improving).

Create `03_xgboost.py`:

```python
"""Step 3: XGBoost with scale_pos_weight; compare PR-AUC with the random forest."""
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from fraud_prep import MODELS, OUT, RANDOM_STATE, load_data, split

X_train, X_test, y_train, y_test = split(load_data())

# Hold out 15% of the training data for early stopping (never the test set)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, stratify=y_train, random_state=RANDOM_STATE
)
spw = (y_tr == 0).sum() / (y_tr == 1).sum()
print(f"scale_pos_weight = {spw:.0f}")

xgb = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=spw,
    eval_metric="aucpr",
    early_stopping_rounds=50,
    tree_method="hist",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
start = time.perf_counter()
xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
print(f"Trained in {time.perf_counter() - start:.0f}s, best iteration {xgb.best_iteration}")

proba_xgb = xgb.predict_proba(X_test)[:, 1]
scores = pd.read_csv(OUT / "test_scores.csv", index_col=0)
scores["xgb"] = proba_xgb
scores.to_csv(OUT / "test_scores.csv")

summary = pd.DataFrame({
    "model": ["random_forest", "xgboost"],
    "roc_auc": [roc_auc_score(scores["y_true"], scores[c]) for c in ("rf", "xgb")],
    "pr_auc": [average_precision_score(scores["y_true"], scores[c]) for c in ("rf", "xgb")],
})
print(summary.to_string(index=False, float_format="%.4f"))
summary.to_csv(OUT / "model_comparison.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 5))
PrecisionRecallDisplay.from_predictions(scores["y_true"], scores["rf"], name="Random forest", ax=ax)
PrecisionRecallDisplay.from_predictions(scores["y_true"], scores["xgb"], name="XGBoost", ax=ax)
ax.axhline(scores["y_true"].mean(), color="grey", linestyle=":", label="baseline (fraud rate)")
ax.set_title("Precision-recall curves (test set)")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "pr_curves.png", dpi=120)

joblib.dump(xgb, MODELS / "xgb.joblib")
print("Saved models/xgb.joblib")
```

Run it:

```bat
python 03_xgboost.py
```

You should see something like:

```text
scale_pos_weight = 577
Trained in 20s, best iteration 412
        model  roc_auc  pr_auc
random_forest   0.9528  0.8510
      xgboost   0.9790  0.8740
```

**Quick check.**
- Open `outputs/pr_curves.png`. The higher curve is better; notice how far both are above the grey baseline.
- ROC-AUC is near 0.95–0.98 for both models and hides the difference; PR-AUC shows it more clearly. With only 98 test frauds, differences of 0.01–0.02 are within noise, so do not over-claim. Say "XGBoost matched or slightly beat the forest and trained faster".

---

## Step 4 — Explain 3 flagged transactions with SHAP

**What and why.** An analyst who reviews an alert wants to know *why* it was flagged. **SHAP values** split one prediction into contributions from each feature: starting at the model's average output, each feature pushes the score up (towards fraud) or down. For XGBoost the values are in **log-odds** (the score before the sigmoid), so read them as "more positive = more fraud-like".

You will explain three different alerts: the most confident fraud, a **false alarm** (flagged but genuine), and a borderline case near the threshold.

Create `04_shap_explain.py`:

```python
"""Step 4: explain three flagged transactions with SHAP waterfall plots."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

from fraud_prep import MODELS, OUT, load_data, split

THRESHOLD = 0.5

X_train, X_test, y_train, y_test = split(load_data())
xgb = joblib.load(MODELS / "xgb.joblib")
scores = pd.read_csv(OUT / "test_scores.csv", index_col=0)

flagged = scores[scores["xgb"] >= THRESHOLD]
print(f"Flagged at {THRESHOLD}: {len(flagged)} transactions "
      f"({int(flagged['y_true'].sum())} real fraud)")

picks = {}
picks["top_fraud"] = flagged[flagged["y_true"] == 1]["xgb"].idxmax()
false_alarms = flagged[flagged["y_true"] == 0]
if len(false_alarms):
    picks["false_alarm"] = false_alarms["xgb"].idxmax()
borderline = flagged.drop(index=list(picks.values()), errors="ignore")
picks["borderline"] = (borderline["xgb"] - THRESHOLD).abs().idxmin()

explainer = shap.TreeExplainer(xgb)
X_pick = X_test.loc[list(picks.values())]
sv = explainer(X_pick)

for i, (label, idx) in enumerate(picks.items()):
    row = scores.loc[idx]
    contrib = pd.Series(sv.values[i], index=X_pick.columns).sort_values(key=abs, ascending=False)
    print(f"\n{label}: row {idx}, score {row['xgb']:.3f}, actual "
          f"{'FRAUD' if row['y_true'] == 1 else 'genuine'}, Amount {X_test.loc[idx, 'Amount']:.2f}")
    print("  top drivers (log-odds):", ", ".join(f"{k} {v:+.2f}" for k, v in contrib.head(4).items()))

    shap.plots.waterfall(sv[i], max_display=10, show=False)
    plt.title(f"{label} (score {row['xgb']:.2f})")
    plt.tight_layout()
    plt.savefig(OUT / f"shap_{label}.png", dpi=120, bbox_inches="tight")
    plt.close()

# Global view: which features matter most overall (on a sample for speed)
sample = X_test.sample(2000, random_state=0)
shap.plots.beeswarm(explainer(sample), max_display=12, show=False)
plt.tight_layout()
plt.savefig(OUT / "shap_beeswarm.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nSaved shap_*.png in outputs/")
```

Run it:

```bat
python 04_shap_explain.py
```

You should see something like:

```text
Flagged at 0.5: 95 transactions (83 real fraud)

top_fraud: row 43428, score 1.000, actual FRAUD, Amount 1.00
  top drivers (log-odds): V14 +4.12, V4 +2.30, V12 +1.75, V10 +1.21

false_alarm: row 120505, score 0.991, actual genuine, Amount 0.76
  top drivers (log-odds): V14 +3.05, V4 +1.88, V17 +0.94, V3 +0.70

borderline: row 9035, score 0.512, actual FRAUD, Amount 99.99
  top drivers (log-odds): V4 +1.10, V14 +0.85, Amount +0.40, V11 +0.35

Saved shap_*.png in outputs/
```

(Your row numbers and counts will differ.)

**Quick check.**
- Open the three waterfall charts. Each starts at `E[f(X)]` (the average log-odds, strongly negative because fraud is rare) and ends at `f(x)` for that row.
- V14, V4, V12, V10 and V17 usually dominate; the beeswarm chart shows low V14 values push towards fraud.
- Write two sentences per alert in your notes, for example: "The false alarm looks like fraud mainly because of a very low V14, the same pattern as real fraud; an analyst would need extra context (merchant, location) the model does not have."

---

## Step 5 — Write the cost trade-off: missed fraud vs false alarms

**What and why.** The business does not care about PR-AUC; it cares about money. Two kinds of mistakes cost different amounts:

- **Missed fraud** (false negative): the bank refunds the customer, so it costs the transaction `Amount`.
- **False alarm** (false positive): an analyst reviews it and calls the customer: about 5 euros (`REVIEW_COST`), plus some annoyed customers.
- Caught fraud also gets reviewed, so it costs the review fee too.

You compute the total cost for every threshold, find the cheapest, and write the trade-off in plain English.

Create `05_cost_tradeoff.py`:

```python
"""Step 5: cost of missed fraud vs false alarms at different thresholds."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_prep import OUT, REVIEW_COST, load_data, split

X_train, X_test, y_train, y_test = split(load_data())
scores = pd.read_csv(OUT / "test_scores.csv", index_col=0)
amount = X_test.loc[scores.index, "Amount"]
y = scores["y_true"]
p = scores["xgb"]


def costs_at(t: float) -> dict:
    flagged = p >= t
    caught = flagged & (y == 1)
    missed = ~flagged & (y == 1)
    false_alarms = flagged & (y == 0)
    missed_amount = amount[missed].sum()
    review_cost = flagged.sum() * REVIEW_COST
    return {
        "threshold": round(t, 2),
        "caught": int(caught.sum()),
        "missed": int(missed.sum()),
        "false_alarms": int(false_alarms.sum()),
        "missed_amount": round(missed_amount, 1),
        "review_cost": round(review_cost, 1),
        "total_cost": round(missed_amount + review_cost, 1),
    }


table = pd.DataFrame([costs_at(t) for t in np.arange(0.01, 1.0, 0.01)])
table.to_csv(OUT / "cost_table.csv", index=False)

print(table[table["threshold"].isin([0.1, 0.5, 0.9])].to_string(index=False))
best = table.loc[table["total_cost"].idxmin()]
print(f"Best threshold by total cost: {best['threshold']:.2f} (total cost {best['total_cost']:.1f})")
print(f"Total fraud amount in test set: {amount[y == 1].sum():.1f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(table["threshold"], table["missed_amount"], label="missed fraud (EUR)")
ax.plot(table["threshold"], table["review_cost"], label="review cost (EUR)")
ax.plot(table["threshold"], table["total_cost"], label="total", linewidth=2.5)
ax.axvline(best["threshold"], color="red", linestyle="--", label=f"best = {best['threshold']:.2f}")
ax.set_xlabel("Threshold")
ax.set_ylabel("Cost on test set (EUR)")
ax.set_title(f"Missed fraud vs false alarms (review = {REVIEW_COST:.0f} EUR each)")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "cost_tradeoff.png", dpi=120)
```

Run it:

```bat
python 05_cost_tradeoff.py
```

You should see something like:

```text
 threshold  caught  missed  false_alarms  missed_amount  review_cost  total_cost
      0.10      85      13            41         1210.4        630.0      1840.4
      0.50      83      15            12         1498.7        475.0      1973.7
      0.90      78      20             4         2306.1        410.0      2716.1
Best threshold by total cost: 0.07 (total cost 1801.2)
Total fraud amount in test set: 11532.7
```

(Review cost here = every flagged transaction × 5, so at 0.10 it is (85 + 41) × 5 = 630.)

**Write the trade-off.** Add a "Cost trade-off" section to the bottom of this README, in your own words, for example:

```markdown
## Cost trade-off
- Without a model the bank would lose all 11,533 EUR of fraud in the test period.
- At threshold 0.5 the model catches 83 of 98 frauds; missed fraud costs about 1,500 EUR
  and 95 reviews cost 475 EUR.
- Lowering the threshold to about 0.07 catches 2 more frauds for ~30 more reviews; total cost
  is lowest there. Below that, false alarms grow faster than the fraud we save.
- The best threshold depends on REVIEW_COST: if reviews cost 20 EUR the optimum moves higher.
- Missed frauds are mostly small amounts, so a rule "always review if Amount > X and score > 0.02"
  could be a cheap extra safeguard.
```

**Quick check.** Change `REVIEW_COST` in `fraud_prep.py` to 20 and re-run step 5. The best threshold should move up (false alarms became more expensive). Change it back to 5.

---

## Run the whole thing

```bat
cd /d "D:\Data Science\05-supervised-ml\practice\w10-fraud-detection"
python 01_imbalance.py
python 02_random_forest.py
python 03_xgboost.py
python 04_shap_explain.py
python 05_cost_tradeoff.py
```

Final folder tree:

```text
w10-fraud-detection/
├── README.md
├── data/
│   └── creditcard.csv
├── models/
│   ├── rf.joblib
│   └── xgb.joblib
├── outputs/
│   ├── imbalance.png
│   ├── test_scores.csv
│   ├── model_comparison.csv
│   ├── pr_curves.png
│   ├── shap_top_fraud.png
│   ├── shap_false_alarm.png
│   ├── shap_borderline.png
│   ├── shap_beeswarm.png
│   ├── cost_table.csv
│   └── cost_tradeoff.png
├── fraud_prep.py
├── 01_imbalance.py
├── 02_random_forest.py
├── 03_xgboost.py
├── 04_shap_explain.py
└── 05_cost_tradeoff.py
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git add 05-supervised-ml/practice/w10-fraud-detection
git status
git commit -m "Week 10: fraud detection with RF vs XGBoost, PR-AUC, SHAP and cost trade-off"
git push
```

Check that `creditcard.csv` and the `.joblib` files are **not** in `git status`. A 144 MB file would be rejected by GitHub (limit 100 MB) and is painful to remove from history.

---

## Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `MemoryError` or laptop freezes while training the forest | 200 trees × 227k rows on all cores | Use `n_estimators=100` or `n_jobs=4` |
| `ModuleNotFoundError: No module named 'xgboost'` | Installed into a different Python | Activate the venv first, then `pip install xgboost` |
| `XGBoostError: ... early_stopping_rounds` / `TypeError` about `early_stopping_rounds` in `fit()` | Old tutorials pass it to `fit()`; in XGBoost 2.x it goes in the constructor | Put `early_stopping_rounds=50` in `XGBClassifier(...)` as above |
| `ValueError: could not convert string to float: '[5E-1]'` in SHAP | Old SHAP with new XGBoost | `pip install --upgrade shap` |
| SHAP plot window is blank / script hangs | `show=True` opened an interactive window | Keep `show=False` and save with `plt.savefig` |
| `KeyError: 'xgb'` in step 4 or 5 | Step 3 was not run, so `test_scores.csv` has only the `rf` column | Run the scripts in order |
| `UndefinedMetricWarning` in step 1 | Dummy model predicts no positives | Expected; it proves the point |
| `git push` rejected: file larger than 100 MB | `creditcard.csv` got committed | `git rm --cached` the file, recommit; check `.gitignore` |

---

## Stretch goals

1. Use a **time-based** split instead: train on the first 80% of `Time`, test on the last 20%. Does PR-AUC drop? (Real fraud systems must work on future data.)
2. Try `imblearn`'s SMOTE inside an `imblearn.pipeline.Pipeline` and compare with class weights. Make sure SMOTE is applied only to training folds.
3. Tune XGBoost with Optuna (week 12 technique) on validation PR-AUC.
4. Add `LightGBM` with `is_unbalance=True` as a third model.
5. Make the review cost depend on the amount (for example, block small transactions automatically, review only large ones) and redo the cost curve.

---

## What to write in the project README / resume

- Built a credit card fraud detector on 284,807 transactions with 0.17% fraud; showed accuracy is misleading (99.8% for a no-skill model) and evaluated with PR-AUC instead.
- Compared a class-weighted random forest with XGBoost (`scale_pos_weight`, early stopping); XGBoost reached 0.87 PR-AUC, over 500× the no-skill baseline.
- Explained individual alerts with SHAP waterfall plots and chose the alert threshold by minimising missed-fraud losses plus analyst review costs.
