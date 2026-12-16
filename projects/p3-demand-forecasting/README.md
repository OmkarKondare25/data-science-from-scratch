# Big project 3 — Sales demand forecasting

**Role it targets:** Data scientist (forecasting / retail / supply chain)
**Plan weeks:** 12–15
**Stack:** pandas, statsmodels, Prophet, LightGBM, Streamlit, pytest, Docker, GitHub Actions

Forecast daily product demand for a grocery chain with **proper backtesting** and an interactive **dashboard** that shows the forecast with uncertainty intervals.

Why employers care: every retailer, FMCG brand, bank (cash demand at ATMs) and logistics company forecasts something. Interviewers for these roles look for exactly three things, and this project shows all three:

1. You beat **simple baselines** and can say by how much.
2. You validate on the **future**, not on shuffled rows (rolling-origin backtesting, no leakage).
3. You communicate **uncertainty**, not just a single line.

This file is the tutorial. You build the project in its **own GitHub repo** (so it shows up as a clean, pinned project on your profile) and keep this tutorial here in `D:\Data Science\projects\p3-demand-forecasting\`.

---

## Contents

1. [What you will build](#what-you-will-build)
2. [Architecture](#architecture)
3. [Phase 0 — Set up the repo](#phase-0--set-up-the-repo)
4. [Phase 1 — EDA: trend, seasonality, holidays](#phase-1--eda-trend-seasonality-holidays)
5. [Phase 2 — Naive and seasonal-naive baselines](#phase-2--naive-and-seasonal-naive-baselines)
6. [Phase 3 — Prophet / ARIMA model](#phase-3--prophet--arima-model)
7. [Phase 4 — LightGBM with lag and rolling features](#phase-4--lightgbm-with-lag-and-rolling-features)
8. [Phase 5 — Rolling-origin backtest; compare MAPE](#phase-5--rolling-origin-backtest-compare-mape)
9. [Phase 6 — Streamlit dashboard with forecast and intervals](#phase-6--streamlit-dashboard-with-forecast-and-intervals)
10. [Tests, Docker and CI](#tests-docker-and-ci)
11. [Common errors and fixes](#common-errors-and-fixes)
12. [Polish for recruiters](#polish-for-recruiters)

---

## What you will build

- A data pipeline that turns 3 million store-level rows into a clean daily panel: one row per **date × product family** (33 families such as GROCERY I, BEVERAGES, PRODUCE).
- EDA charts showing trend, weekly and yearly seasonality and holiday effects.
- Four forecasting models behind one common interface:
  - **naive** (repeat the last value),
  - **seasonal naive** (repeat the same weekday from last week),
  - **Prophet** (or **ARIMA** if Prophet will not install),
  - **LightGBM** with lag, rolling and calendar features.
- A **rolling-origin backtest** over 4 forecast windows, comparing MAPE, WAPE, MAE and bias.
- A final 16-day forecast with 80% prediction intervals.
- A **Streamlit dashboard** to browse forecasts by product family.
- Unit tests (including leakage tests), a Dockerfile, and a GitHub Actions CI workflow.

Sample of the backtest summary you will produce:

```text
         model  MAPE_%  WAPE_%       MAE  Bias_%
      lightgbm   13.6     7.2    1652.4    -0.9
       prophet   17.9     9.8    2244.0     2.1
seasonal_naive   24.8    14.1    3233.1     1.4
         naive   41.3    23.5    5390.7    -3.8
```

Read this as: "LightGBM's typical daily error is about 7% of sales volume, half the error of the seasonal-naive baseline."

**Time estimate:** 25–35 hours over weeks 12–15.

---

## Architecture

```mermaid
flowchart LR
    subgraph Raw["data/raw (Kaggle, not in git)"]
        T["train.csv"]
        TE["test.csv"]
        H["holidays_events.csv"]
    end
    T --> D["src/data.py: build daily panel"]
    H --> D
    TE --> F["src/data.py: build future frame"]
    D --> P["data/processed/panel.csv"]
    P --> E["src/eda.py: charts"]
    P --> M["Forecasters: baselines.py, stat_models.py, lgbm_model.py"]
    M --> EV["src/evaluate.py: one holdout"]
    M --> BT["src/backtest.py: rolling origin"]
    BT --> A1["artifacts/backtest_metrics.csv"]
    BT --> A2["artifacts/backtest_predictions.csv"]
    F --> FC["src/forecast.py: final forecast + intervals"]
    A2 --> FC
    FC --> A3["artifacts/forecast.csv"]
    A1 --> APP["app/streamlit_app.py"]
    A3 --> APP
    APP --> U["Browser / Docker / Streamlit Cloud"]
```

The key design choice: **every model is a function with the same signature**:

```python
def forecast(history: pd.DataFrame, future: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """history: date, family, sales, onpromotion, is_holiday, is_closed (up to the cutoff)
    future:  date, family, onpromotion, is_holiday, is_closed (the days to forecast)
    returns: date, family, yhat  (optionally yhat_lower, yhat_upper)"""
```

Because they all look the same, the evaluation and backtest code never needs to know which model it is running. Adding a fifth model later is one function plus one line.

Final repo tree:

```text
demand-forecasting/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   └── streamlit_app.py
├── artifacts/                     <- small result CSVs, committed (dashboard reads them)
│   ├── backtest_metrics.csv
│   ├── backtest_fold_metrics.csv
│   ├── backtest_predictions.csv
│   ├── best_model.txt
│   ├── forecast.csv
│   └── history.csv
├── configs/
│   └── config.yaml
├── data/                          <- not in git
│   ├── raw/
│   └── processed/
├── reports/
│   └── figures/                   <- EDA and backtest charts
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── eda.py
│   ├── metrics.py
│   ├── baselines.py
│   ├── evaluate.py
│   ├── stat_models.py
│   ├── features.py
│   ├── lgbm_model.py
│   ├── backtest.py
│   └── forecast.py
├── tests/
│   ├── conftest.py
│   ├── test_metrics.py
│   ├── test_features.py
│   └── test_backtest.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── README.md                      <- the project README (template at the end)
├── requirements.txt               <- everything, for local work
├── requirements-ci.txt            <- what the tests need
└── requirements-app.txt           <- what the dashboard needs
```

---

## Phase 0 — Set up the repo

### 0.1 Create the folder and a project venv

A separate virtual environment keeps this project's versions independent from your learning venv, and `requirements.txt` then describes exactly what the project needs (Docker and CI rely on it).

Open **cmd**:

```bat
mkdir D:\Projects
cd /d D:\Projects
mkdir demand-forecasting
cd demand-forecasting
python --version
```

`python --version` should print `Python 3.12.x`. If `python` is not found, activate your learning venv first (`"D:\Data Science\venv\Scripts\activate"`), then run the next command; the new venv will use the same Python 3.12.

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Your prompt now starts with `(.venv)`.

### 0.2 Create the folder structure

```bat
mkdir src tests app configs artifacts reports\figures data\raw data\processed .github\workflows
type nul > src\__init__.py
```

### 0.3 Requirements files

Create `requirements.txt`:

```text
pandas>=2.2
numpy>=1.26
scikit-learn>=1.5
lightgbm>=4.3
statsmodels>=0.14
prophet>=1.1.5
pyyaml>=6.0
matplotlib>=3.8
streamlit>=1.36
altair>=5.3
pytest>=8.0
```

Create `requirements-ci.txt` (no Prophet or Streamlit, so CI is fast):

```text
pandas>=2.2
numpy>=1.26
scikit-learn>=1.5
lightgbm>=4.3
pyyaml>=6.0
pytest>=8.0
```

Create `requirements-app.txt` (the dashboard only reads CSVs):

```text
pandas>=2.2
streamlit>=1.36
altair>=5.3
```

Install:

```bat
pip install -r requirements.txt
```

This takes a few minutes. **If Prophet fails to install** (it bundles a C++ toolchain called CmdStan, which occasionally breaks on Windows), remove the `prophet` line, re-run the install, and set `stat_model: arima` in the config later. Everything else works the same. Once it works, freeze exact versions for reproducibility: `pip freeze > requirements.lock.txt`.

### 0.4 `.gitignore`

Create `.gitignore`:

```text
# environments
.venv/
venv/
.env

# python
__pycache__/
*.pyc
.pytest_cache/
.ipynb_checkpoints/

# data (re-download from Kaggle)
data/

# models are rebuilt by the pipeline
*.joblib
*.pkl

# OS / editors
.DS_Store
Thumbs.db
.vscode/
.idea/
```

Note: `artifacts/` is **not** ignored. Its CSVs are small (under 2 MB in total) and the dashboard needs them, both in Docker and on Streamlit Community Cloud.

### 0.5 `pyproject.toml` (pytest settings)

Create `pyproject.toml`:

```toml
[project]
name = "demand-forecasting"
version = "0.1.0"
requires-python = ">=3.11"

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

`pythonpath = ["."]` lets tests write `from src.metrics import mape` when you run `pytest` from the repo root.

### 0.6 Config file

All settings live in one YAML file, so you can change the horizon or the model list without touching code. Create `configs/config.yaml`:

```yaml
paths:
  raw_dir: data/raw
  processed_dir: data/processed
  artifacts_dir: artifacts
  figures_dir: reports/figures

data:
  start_date: "2015-01-01"   # older history is dropped to keep training fast
  families: all              # or a list, e.g. ["GROCERY I", "BEVERAGES", "PRODUCE"]

forecast:
  horizon: 16                # days ahead; Kaggle's test.csv covers 16 days
  interval: 0.8              # 80% prediction intervals

backtest:
  n_folds: 4
  step_days: 16

models:
  run: [naive, seasonal_naive, prophet, lightgbm]

arima:
  train_days: 730
  order: [1, 1, 1]
  seasonal_order: [1, 0, 1, 7]

lightgbm:
  lags: [16, 21, 28, 35, 42, 364]   # every lag must be >= horizon (no leakage)
  rolling_windows: [7, 28, 91]      # computed on sales shifted by `horizon` days
  params:
    n_estimators: 800
    learning_rate: 0.03
    num_leaves: 63
    min_child_samples: 50
    subsample: 0.8
    subsample_freq: 1
    colsample_bytree: 0.8
```

If Prophet did not install, change `run:` to `[naive, seasonal_naive, arima, lightgbm]`.

### 0.7 `src/config.py`

```python
"""Load configs/config.yaml and turn relative paths into absolute ones."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg["paths"].items():
        p = ROOT / value
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = p
    return cfg
```

### 0.8 Download the data

1. Go to <https://www.kaggle.com/competitions/store-sales-time-series-forecasting> and sign in.
2. Click **Join Competition** and accept the rules.
3. Open the **Data** tab and click **Download All** (`store-sales-time-series-forecasting.zip`, about 20 MB zipped).
4. Unzip into `D:\Projects\demand-forecasting\data\raw\`. You should have:

```text
data/raw/
├── holidays_events.csv
├── oil.csv
├── sample_submission.csv
├── stores.csv
├── test.csv
├── train.csv          (about 120 MB, 3,000,888 rows)
└── transactions.csv
```

The data is from Corporación Favorita, a large Ecuadorian grocery chain: daily unit sales for 54 stores × 33 product families from 2013-01-01 to 2017-08-15. `test.csv` lists the next 16 days (2017-08-16 to 2017-08-31) with the number of items on promotion, which is known in advance.

### 0.9 First commit and GitHub repo

```bat
cd /d D:\Projects\demand-forecasting
git init -b main
git add .
git status
git commit -m "Project skeleton: config, requirements, gitignore"
```

`git status` must **not** show anything under `data/`. Then create an **empty** repo on GitHub called `demand-forecasting` (no README, no .gitignore, so it does not conflict), and connect it:

```bat
git remote add origin https://github.com/<your-username>/demand-forecasting.git
git push -u origin main
```

(Or in GitHub Desktop: File → Add local repository → choose the folder → Publish repository.)

---

## Phase 1 — EDA: trend, seasonality, holidays

**Goal:** understand the data before modelling. You will turn store-level rows into a daily panel by product family, then answer: Is there a trend? Which days and months are busy? Do holidays matter? Which families have many zero days (which will break MAPE)?

### 1.1 `src/data.py`

Why aggregate to family level: 1,782 store × family series are noisy and slow to model; 33 family-level series are what a category manager plans with, and they keep the project laptop-friendly. (Forecasting at store level is a stretch goal.)

Why reindex to a full calendar: stores are closed on 25 December, so those dates are simply missing from `train.csv`. Lag features like "sales 7 days ago" silently break if dates are missing, so you insert the missing days with 0 sales and a flag `is_closed`.

```python
"""Load raw Kaggle files and build the daily date x family panel."""
import pandas as pd

from src.config import load_config


def load_holidays(cfg: dict) -> pd.DataFrame:
    """National holidays that were actually celebrated on that date."""
    h = pd.read_csv(cfg["paths"]["raw_dir"] / "holidays_events.csv", parse_dates=["date"])
    national = h[(h["locale"] == "National") & (~h["transferred"]) & (h["type"] != "Work Day")]
    return national[["date", "description"]].drop_duplicates("date")


def add_calendar_flags(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_holiday"] = df["date"].isin(holidays["date"]).astype(int)
    christmas = (df["date"].dt.month == 12) & (df["date"].dt.day == 25)
    new_year = (df["date"].dt.month == 1) & (df["date"].dt.day == 1)
    df["is_closed"] = (christmas | new_year).astype(int)
    return df


def _select_families(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    families = cfg["data"]["families"]
    if families != "all":
        df = df[df["family"].isin(families)]
    return df


def build_panel(cfg: dict) -> pd.DataFrame:
    raw = pd.read_csv(
        cfg["paths"]["raw_dir"] / "train.csv",
        parse_dates=["date"],
        usecols=["date", "family", "sales", "onpromotion"],
    )
    panel = raw.groupby(["date", "family"], as_index=False)[["sales", "onpromotion"]].sum()
    panel = _select_families(panel, cfg)

    # Full calendar: every date x every family, missing days filled with 0
    dates = pd.date_range(panel["date"].min(), panel["date"].max(), freq="D")
    families = sorted(panel["family"].unique())
    idx = pd.MultiIndex.from_product([dates, families], names=["date", "family"])
    panel = panel.set_index(["date", "family"]).reindex(idx, fill_value=0).reset_index()

    panel = panel[panel["date"] >= pd.Timestamp(cfg["data"]["start_date"])]
    panel = add_calendar_flags(panel, load_holidays(cfg))
    return panel.sort_values(["family", "date"]).reset_index(drop=True)


def load_panel(cfg: dict, rebuild: bool = False) -> pd.DataFrame:
    path = cfg["paths"]["processed_dir"] / "panel.csv"
    if rebuild or not path.exists():
        panel = build_panel(cfg)
        panel.to_csv(path, index=False)
        return panel
    return pd.read_csv(path, parse_dates=["date"])


def build_future(cfg: dict) -> pd.DataFrame:
    """The 16 days after the training data, with promotions known in advance."""
    test = pd.read_csv(cfg["paths"]["raw_dir"] / "test.csv", parse_dates=["date"])
    future = test.groupby(["date", "family"], as_index=False)["onpromotion"].sum()
    future = _select_families(future, cfg)
    future = add_calendar_flags(future, load_holidays(cfg))
    return future.sort_values(["family", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    cfg = load_config()
    panel = load_panel(cfg, rebuild=True)
    print(panel.head())
    print(f"\nRows: {len(panel):,}  families: {panel['family'].nunique()}  "
          f"dates: {panel['date'].min():%Y-%m-%d} to {panel['date'].max():%Y-%m-%d}")
    print(f"Holiday days: {panel.loc[panel['is_holiday'] == 1, 'date'].nunique()}  "
          f"closed days: {panel.loc[panel['is_closed'] == 1, 'date'].nunique()}")
    future = build_future(cfg)
    print(f"Future frame: {len(future)} rows, {future['date'].min():%Y-%m-%d} to "
          f"{future['date'].max():%Y-%m-%d}")
```

Run it from the repo root (always run modules with `python -m src.<name>` so `from src...` imports work):

```bat
python -m src.data
```

You should see something like:

```text
        date      family  sales  onpromotion  is_holiday  is_closed
0 2015-01-01  AUTOMOTIVE    0.0            0           1          1
1 2015-01-02  AUTOMOTIVE  329.0            0           1          0
2 2015-01-03  AUTOMOTIVE  272.0            0           0          0
3 2015-01-04  AUTOMOTIVE  222.0            0           0          0
4 2015-01-05  AUTOMOTIVE  263.0            0           0          0

Rows: 31,977  families: 33  dates: 2015-01-01 to 2017-08-15
Holiday days: 41  closed days: 6
Future frame: 528 rows, 2017-08-16 to 2017-08-31
```

**Check:** 969 days × 33 families = 31,977 rows. The future frame has 16 days × 33 families = 528 rows.

### 1.2 `src/eda.py`

```python
"""EDA: trend, seasonality, holidays, zero-sales days. Saves charts to reports/figures."""
import matplotlib

matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import STL

from src.config import load_config
from src.data import load_panel


def main() -> None:
    cfg = load_config()
    fig_dir = cfg["paths"]["figures_dir"]
    panel = load_panel(cfg)
    open_days = panel[panel["is_closed"] == 0]
    total = panel.groupby("date")["sales"].sum()
    total_open = open_days.groupby("date")["sales"].sum()

    # 1. Trend
    fig, ax = plt.subplots(figsize=(11, 4))
    total_open.plot(ax=ax, alpha=0.4, label="daily total")
    total_open.rolling(28, center=True).mean().plot(ax=ax, color="red", label="28-day mean")
    ax.set_title("Total daily unit sales (all families)")
    ax.set_ylabel("Units sold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "01_trend.png", dpi=120)

    # 2. Weekly seasonality
    by_dow = total_open.groupby(total_open.index.dayofweek).mean()
    by_dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(6, 4))
    by_dow.plot.bar(ax=ax, color="tab:blue")
    ax.set_title("Average total sales by day of week")
    ax.set_ylabel("Units sold")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_weekday.png", dpi=120)

    # 3. Yearly seasonality
    by_month = total_open.groupby(total_open.index.month).mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    by_month.plot.bar(ax=ax, color="tab:green")
    ax.set_title("Average total sales by month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Units sold")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(fig_dir / "03_month.png", dpi=120)

    # 4. Holidays vs normal days (same weekday comparison)
    daily = open_days.groupby("date").agg(sales=("sales", "sum"), is_holiday=("is_holiday", "max"))
    daily["dow"] = daily.index.dayofweek
    uplift = daily.groupby(["dow", "is_holiday"])["sales"].mean().unstack()
    uplift["holiday_uplift_%"] = (uplift[1] / uplift[0] - 1) * 100

    # 5. STL decomposition: trend + weekly seasonality + remainder
    stl = STL(total.asfreq("D"), period=7, robust=True).fit()
    fig = stl.plot()
    fig.set_size_inches(11, 7)
    fig.tight_layout()
    fig.savefig(fig_dir / "05_stl.png", dpi=120)

    # 6. Family mix and zero-sales days
    fam = panel.groupby("family").agg(
        total_sales=("sales", "sum"),
        zero_days_pct=("sales", lambda s: (s == 0).mean() * 100),
        promo_corr=("sales", lambda s: s.corr(panel.loc[s.index, "onpromotion"])),
    )
    fam["share_%"] = fam["total_sales"] / fam["total_sales"].sum() * 100
    fam = fam.sort_values("share_%", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    fam["share_%"].head(12).iloc[::-1].plot.barh(ax=ax, color="tab:purple")
    ax.set_title("Top 12 families by share of units sold")
    ax.set_xlabel("Share of total units (%)")
    fig.tight_layout()
    fig.savefig(fig_dir / "06_families.png", dpi=120)

    # Printed findings
    yearly = total_open.groupby(total_open.index.year).mean()
    print("Average daily sales by year:")
    print(yearly.round(0).to_string())
    print("\nBusiest weekday:", by_dow.idxmax(), " quietest:", by_dow.idxmin())
    print("Busiest month:", by_month.idxmax())
    print("\nHoliday uplift by weekday (%):")
    print(uplift["holiday_uplift_%"].round(1).to_string())
    print("\nTop 5 families by share (%):")
    print(fam["share_%"].head(5).round(1).to_string())
    print("\nFamilies with the most zero-sales days (%):")
    print(fam["zero_days_pct"].sort_values(ascending=False).head(5).round(1).to_string())
    print(f"\nSaved charts to {fig_dir}")


if __name__ == "__main__":
    main()
```

Run it:

```bat
python -m src.eda
```

You should see something like:

```text
Average daily sales by year:
date
2015    614512.0
2016    729872.0
2017    780116.0

Busiest weekday: Sun  quietest: Thu
Busiest month: 12

Holiday uplift by weekday (%):
dow
0    18.4
1     9.7
...

Top 5 families by share (%):
family
GROCERY I     32.0
BEVERAGES     20.2
PRODUCE       11.9
CLEANING       9.0
DAIRY          6.6

Families with the most zero-sales days (%):
family
BOOKS               60.3
BABY CARE           15.2
LAWN AND GARDEN      8.9
...

Saved charts to D:\Projects\demand-forecasting\reports\figures
```

### 1.3 Write down your EDA findings

Open each chart in `reports/figures/` and write 5–6 bullet points in a scratch file (you will paste them into the project README). Things to look for:

- **Trend:** sales grow year on year (about +10–20%). Models must follow a rising level; naive methods cannot.
- **Weekly seasonality:** weekends are much busier. This is the strongest pattern and the reason seasonal naive beats naive.
- **Yearly seasonality:** December peaks (Christmas shopping), early January dips.
- **Holidays:** most national holidays lift sales; closed days (25 Dec, 1 Jan) drop to near zero.
- **Special events:** a magnitude 7.8 earthquake hit Ecuador on 2016-04-16, followed by weeks of relief-related buying. Kaggle's data description also mentions public-sector wages paid on the 15th and last day of each month. Both appear in the STL remainder chart.
- **Zero days:** some families (BOOKS, BABY CARE) are often zero. Percentage errors explode when the actual value is near zero, so you will report **WAPE** next to MAPE.

### 1.4 Commit

```bat
git add src reports
git commit -m "Phase 1: daily panel builder and EDA charts"
git push
```

---

## Phase 2 — Naive and seasonal-naive baselines

**Goal:** set the bar every "real" model must clear. If a sophisticated model cannot beat "same as last week", it is not worth deploying. You also build the metrics and the single-holdout evaluation harness used by all later phases.

### 2.1 Metrics: `src/metrics.py`

- **MAPE** (mean absolute percentage error): average of |actual − forecast| / actual. Easy to explain ("off by 14% on average") but undefined when actual = 0 and huge when actual is tiny. We skip rows where actual = 0 and say so.
- **WAPE** (weighted absolute percentage error): total absolute error / total actual. Big families count more, zeros are fine. Many retailers use it as their headline metric.
- **MAE**: average absolute error in units.
- **Bias**: (total forecast − total actual) / total actual. Positive = over-forecasting (overstock), negative = under-forecasting (empty shelves).

```python
"""Forecast accuracy metrics."""
import numpy as np
import pandas as pd


def mape(y_true, y_pred) -> float:
    """Mean absolute percentage error in %, ignoring rows where the actual is 0."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def wape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.abs(y_true - y_pred).sum() / np.abs(y_true).sum() * 100)


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def bias(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float((y_pred.sum() - y_true.sum()) / y_true.sum() * 100)


def score(df: pd.DataFrame) -> dict:
    """df must have columns `sales` (actual) and `yhat` (forecast)."""
    return {
        "MAPE_%": mape(df["sales"], df["yhat"]),
        "WAPE_%": wape(df["sales"], df["yhat"]),
        "MAE": mae(df["sales"], df["yhat"]),
        "Bias_%": bias(df["sales"], df["yhat"]),
    }


def summarize(preds: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """One row of metrics per group, e.g. by=["model"] or by=["model", "cutoff"]."""
    rows = []
    for key, g in preds.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **score(g)})
    return pd.DataFrame(rows).sort_values(by[1:] + ["MAPE_%"] if len(by) > 1 else ["MAPE_%"])
```

### 2.2 Baselines: `src/baselines.py`

```python
"""Simple baseline forecasters. Same signature as every model in this project."""
import pandas as pd


def naive_forecast(history: pd.DataFrame, future: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Every future day = the last observed value for that family."""
    last = history.sort_values("date").groupby("family")["sales"].last()
    out = future[["date", "family"]].copy()
    out["yhat"] = out["family"].map(last)
    return out


def seasonal_naive_forecast(history: pd.DataFrame, future: pd.DataFrame, cfg: dict,
                            season: int = 7) -> pd.DataFrame:
    """Every future day = the same weekday in the last observed week."""
    last_date = history["date"].max()
    recent = history[history["date"] > last_date - pd.Timedelta(days=season)]
    lookup = recent.assign(dow=recent["date"].dt.dayofweek).set_index(["family", "dow"])["sales"]
    out = future[["date", "family"]].copy()
    keys = pd.MultiIndex.from_arrays([out["family"], out["date"].dt.dayofweek])
    out["yhat"] = lookup.reindex(keys).to_numpy()
    return out
```

### 2.3 Single holdout evaluation: `src/evaluate.py`

This splits the panel at one **cutoff** date: everything up to the cutoff is history, the next `horizon` days are the test window. The forecaster only receives the future's known columns (no `sales`), so it physically cannot peek.

`get_forecaster` imports each model lazily (inside the function). That way the baselines run today, before `stat_models.py` and `lgbm_model.py` exist, and CI does not need Prophet installed.

```python
"""Evaluate forecasters on one holdout window."""
import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config
from src.data import load_panel
from src.metrics import summarize


def get_forecaster(name: str):
    if name == "naive":
        from src.baselines import naive_forecast
        return naive_forecast
    if name == "seasonal_naive":
        from src.baselines import seasonal_naive_forecast
        return seasonal_naive_forecast
    if name == "prophet":
        from src.stat_models import prophet_forecast
        return prophet_forecast
    if name == "arima":
        from src.stat_models import arima_forecast
        return arima_forecast
    if name == "lightgbm":
        from src.lgbm_model import lgbm_forecast
        return lgbm_forecast
    raise ValueError(f"Unknown model: {name}")


def split_at(panel: pd.DataFrame, cutoff: pd.Timestamp, horizon: int):
    end = cutoff + pd.Timedelta(days=horizon)
    history = panel[panel["date"] <= cutoff].copy()
    actual = panel[(panel["date"] > cutoff) & (panel["date"] <= end)].copy()
    future = actual.drop(columns=["sales"])
    return history, future, actual


def evaluate_model(name: str, panel: pd.DataFrame, cutoff: pd.Timestamp, cfg: dict) -> pd.DataFrame:
    history, future, actual = split_at(panel, cutoff, cfg["forecast"]["horizon"])
    start = time.perf_counter()
    fc = get_forecaster(name)(history, future, cfg)
    secs = time.perf_counter() - start
    print(f"  {name:<15} cutoff {cutoff:%Y-%m-%d}  {secs:6.1f}s")
    merged = actual[["date", "family", "sales"]].merge(fc, on=["date", "family"], how="left")
    merged["yhat"] = merged["yhat"].clip(lower=0)
    merged["model"] = name
    merged["cutoff"] = cutoff
    return merged


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=cfg["models"]["run"])
    args = parser.parse_args()

    panel = load_panel(cfg)
    cutoff = panel["date"].max() - pd.Timedelta(days=cfg["forecast"]["horizon"])
    preds = pd.concat([evaluate_model(m, panel, cutoff, cfg) for m in args.models], ignore_index=True)

    table = summarize(preds, ["model"])
    print("\n" + table.to_string(index=False, float_format="%.1f"))
    preds.to_csv(cfg["paths"]["artifacts_dir"] / "holdout_predictions.csv", index=False)

    # Plot total actual vs each model
    total = preds.groupby(["model", "date"])[["sales", "yhat"]].sum().reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    actual = total.drop_duplicates("date").set_index("date")["sales"]
    actual.plot(ax=ax, color="black", linewidth=2.5, label="actual")
    for name, g in total.groupby("model"):
        g.set_index("date")["yhat"].plot(ax=ax, linestyle="--", label=name)
    ax.set_title(f"Holdout after {cutoff:%Y-%m-%d}: total units, actual vs forecast")
    ax.set_ylabel("Units sold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg["paths"]["figures_dir"] / "holdout_total.png", dpi=120)


if __name__ == "__main__":
    main()
```

Run the baselines only:

```bat
python -m src.evaluate --models naive seasonal_naive
```

You should see something like:

```text
  naive           cutoff 2017-07-30     0.0s
  seasonal_naive  cutoff 2017-07-30     0.0s

         model  MAPE_%  WAPE_%     MAE  Bias_%
seasonal_naive    23.1    13.2  3015.6     0.8
         naive    39.8    22.7  5204.9    -4.1
```

**Check:** seasonal naive should clearly beat naive, because the weekly pattern is the strongest signal you found in EDA. Look at `reports/figures/holdout_total.png`: the naive line is flat; the seasonal-naive line zig-zags with the weekend peaks.

### 2.4 First tests: `tests/test_metrics.py`

```python
import pytest

from src.metrics import bias, mape, wape


def test_mape_ignores_zero_actuals():
    # errors: 10% on the first row, the zero row is skipped, 0% on the last
    assert mape([100, 0, 50], [110, 5, 50]) == pytest.approx(5.0)


def test_wape_uses_totals():
    # |10| + |5| + 0 = 15 over a total of 150
    assert wape([100, 0, 50], [110, 5, 50]) == pytest.approx(10.0)


def test_bias_sign():
    assert bias([100, 100], [110, 110]) == pytest.approx(10.0)    # over-forecast
    assert bias([100, 100], [90, 90]) == pytest.approx(-10.0)     # under-forecast
```

```bat
pytest -q
```

You should see `3 passed`.

```bat
git add .
git commit -m "Phase 2: metrics, baselines and holdout evaluation"
git push
```

---

## Phase 3 — Prophet / ARIMA model

**Goal:** a classical statistical forecaster per family. Two options behind the same interface; use Prophet if it installed, ARIMA otherwise (or run both).

- **Prophet** (from Meta) fits trend + yearly and weekly seasonality + holiday effects + extra regressors (we add promotions). It gives prediction intervals out of the box and is robust to missing days and outliers. Good for business series with strong seasonality.
- **ARIMA / SARIMAX** (statsmodels) models each value from its own past values and past errors. `order=(1,1,1)` means 1 autoregressive term, first differencing (removes trend), 1 moving-average term; `seasonal_order=(1,0,1,7)` adds a weekly seasonal part. Also gives intervals.

Both are fitted on `log1p(sales)`: it stabilises the variance (big days vary more) and stops negative forecasts once you transform back with `expm1`.

### 3.1 `src/stat_models.py`

```python
"""Per-family statistical forecasters: Prophet and SARIMAX."""
import logging
import warnings

import numpy as np
import pandas as pd


def _holiday_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Prophet holidays table built from our flags (history + future)."""
    hol = df.loc[df["is_holiday"] == 1, "date"].drop_duplicates()
    closed = df.loc[df["is_closed"] == 1, "date"].drop_duplicates()
    return pd.concat([
        pd.DataFrame({"holiday": "national_holiday", "ds": hol}),
        pd.DataFrame({"holiday": "closed", "ds": closed}),
    ], ignore_index=True)


def prophet_forecast(history: pd.DataFrame, future: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from prophet import Prophet  # imported here so the rest of the project works without it

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
    holidays = _holiday_frame(pd.concat([history, future]))
    width = cfg["forecast"]["interval"]

    outputs = []
    for family, h in history.groupby("family"):
        f = future[future["family"] == family]
        train = pd.DataFrame({
            "ds": h["date"],
            "y": np.log1p(h["sales"]),
            "promo": np.log1p(h["onpromotion"]),
        })
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            holidays=holidays,
            interval_width=width,
        )
        model.add_regressor("promo")
        model.fit(train)
        pred = model.predict(pd.DataFrame({"ds": f["date"], "promo": np.log1p(f["onpromotion"])}))
        outputs.append(pd.DataFrame({
            "date": f["date"].to_numpy(),
            "family": family,
            "yhat": np.expm1(pred["yhat"]).clip(lower=0).to_numpy(),
            "yhat_lower": np.expm1(pred["yhat_lower"]).clip(lower=0).to_numpy(),
            "yhat_upper": np.expm1(pred["yhat_upper"]).clip(lower=0).to_numpy(),
        }))
    return pd.concat(outputs, ignore_index=True)


def arima_forecast(history: pd.DataFrame, future: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    acfg = cfg["arima"]
    alpha = 1 - cfg["forecast"]["interval"]
    outputs = []
    for family, h in history.groupby("family"):
        h = h.sort_values("date").tail(acfg["train_days"])
        f = future[future["family"] == family].sort_values("date")
        y = pd.Series(np.log1p(h["sales"].to_numpy()), index=pd.DatetimeIndex(h["date"], freq="D"))

        exog_train = pd.DataFrame({"is_holiday": h["is_holiday"].to_numpy(),
                                   "promo": np.log1p(h["onpromotion"].to_numpy())}, index=y.index)
        exog_future = pd.DataFrame({"is_holiday": f["is_holiday"].to_numpy(),
                                    "promo": np.log1p(f["onpromotion"].to_numpy())})
        keep = [c for c in exog_train.columns if exog_train[c].std() > 0]  # drop constant columns

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(
                y,
                exog=exog_train[keep] if keep else None,
                order=tuple(acfg["order"]),
                seasonal_order=tuple(acfg["seasonal_order"]),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            fc = res.get_forecast(
                steps=len(f), exog=exog_future[keep].to_numpy() if keep else None
            ).summary_frame(alpha=alpha)

        outputs.append(pd.DataFrame({
            "date": f["date"].to_numpy(),
            "family": family,
            "yhat": np.expm1(fc["mean"]).clip(lower=0).to_numpy(),
            "yhat_lower": np.expm1(fc["mean_ci_lower"]).clip(lower=0).to_numpy(),
            "yhat_upper": np.expm1(fc["mean_ci_upper"]).clip(lower=0).to_numpy(),
        }))
    return pd.concat(outputs, ignore_index=True)
```

### 3.2 Run it on the holdout

```bat
python -m src.evaluate --models seasonal_naive prophet
```

(or `--models seasonal_naive arima`). Prophet fits 33 models: about 1–3 minutes. You should see something like:

```text
  seasonal_naive  cutoff 2017-07-30     0.0s
  prophet         cutoff 2017-07-30    96.4s

         model  MAPE_%  WAPE_%     MAE  Bias_%
       prophet    16.8     9.3  2129.5     1.7
seasonal_naive    23.1    13.2  3015.6     0.8
```

**Check:**
- Prophet should beat seasonal naive. If it does not, plot one family (stretch goal: `model.plot_components(forecast)`) to see whether the yearly seasonality or trend is odd.
- Look for `yhat_lower` and `yhat_upper` in `artifacts/holdout_predictions.csv`: these are Prophet's native 80% intervals.

```bat
git add src
git commit -m "Phase 3: Prophet and SARIMAX forecasters"
git push
```

---

## Phase 4 — LightGBM with lag and rolling features

**Goal:** a single machine-learning model trained on **all families at once** (a "global" model). It learns shared patterns (weekends, holidays, promotions) from every series, which is why approaches like this did well in forecasting competitions such as M5.

The trick is to turn time series into an ordinary table:

| Feature | Example | Why |
|---|---|---|
| Lags | `lag_21` = sales 21 days earlier | Recent level and same-weekday history |
| Rolling means | `roll_mean_28` = mean of 28 days ending 16 days ago | Smooth recent level |
| Calendar | day of week, day of month, month, payday | Seasonality |
| Known future | promotions, holiday, closed flags | Planned events |
| Family | category | Lets one model serve 33 series |

**The leakage rule:** you forecast up to 16 days ahead, so on the 16th day you will not know the previous 15 days' sales. Therefore every lag must be **at least the horizon (16)**, and rolling windows are computed on sales shifted by 16 days. This makes one model valid for all 16 days ("direct" strategy) with no recursive feeding of predictions. A test in this phase enforces the rule.

### 4.1 `src/features.py`

```python
"""Turn the daily panel into a feature table for LightGBM, without leaking the future."""
import numpy as np
import pandas as pd


def check_config(cfg: dict) -> None:
    horizon = cfg["forecast"]["horizon"]
    if min(cfg["lightgbm"]["lags"]) < horizon:
        raise ValueError(
            f"All lags must be >= horizon ({horizon}); got {cfg['lightgbm']['lags']}. "
            "Shorter lags would use sales we will not know at forecast time."
        )


def feature_columns(cfg: dict) -> list[str]:
    lags = [f"lag_{lag}" for lag in cfg["lightgbm"]["lags"]]
    rolls = [f"roll_mean_{w}" for w in cfg["lightgbm"]["rolling_windows"]]
    calendar = ["dayofweek", "day", "month", "weekofyear", "dayofyear", "year", "is_payday"]
    known = ["promo_log", "is_holiday", "is_closed", "family"]
    return lags + rolls + calendar + known


def make_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """df: date, family, sales (NaN for future rows), onpromotion, is_holiday, is_closed."""
    check_config(cfg)
    horizon = cfg["forecast"]["horizon"]
    df = df.sort_values(["family", "date"]).reset_index(drop=True).copy()
    by_family = df.groupby("family", observed=True)["sales"]

    for lag in cfg["lightgbm"]["lags"]:
        df[f"lag_{lag}"] = by_family.shift(lag)

    shifted = by_family.shift(horizon)
    for w in cfg["lightgbm"]["rolling_windows"]:
        df[f"roll_mean_{w}"] = (
            shifted.groupby(df["family"], observed=True)
            .rolling(w, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

    d = df["date"].dt
    df["dayofweek"] = d.dayofweek
    df["day"] = d.day
    df["month"] = d.month
    df["weekofyear"] = d.isocalendar().week.astype(int).to_numpy()
    df["dayofyear"] = d.dayofyear
    df["year"] = d.year
    df["is_payday"] = ((d.day == 15) | d.is_month_end).astype(int)
    df["promo_log"] = np.log1p(df["onpromotion"])
    df["family"] = df["family"].astype("category")
    return df
```

### 4.2 `src/lgbm_model.py`

```python
"""Global LightGBM forecaster (one model for all families, direct multi-horizon)."""
import numpy as np
import pandas as pd

from src.features import feature_columns, make_features


def lgbm_forecast(history: pd.DataFrame, future: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from lightgbm import LGBMRegressor

    cutoff = history["date"].max()
    full = pd.concat([history, future.assign(sales=np.nan)], ignore_index=True)
    feats = make_features(full, cfg)
    cols = feature_columns(cfg)
    min_lag = min(cfg["lightgbm"]["lags"])

    train = feats[feats["date"] <= cutoff].dropna(subset=[f"lag_{min_lag}"])
    test = feats[feats["date"] > cutoff]

    model = LGBMRegressor(**cfg["lightgbm"]["params"], random_state=42, verbose=-1)
    model.fit(train[cols], np.log1p(train["sales"]))

    out = test[["date", "family"]].copy()
    out["family"] = out["family"].astype(str)
    out["yhat"] = np.expm1(model.predict(test[cols])).clip(min=0)
    out.loc[test["is_closed"].to_numpy() == 1, "yhat"] = 0.0   # stores closed
    return out.reset_index(drop=True)
```

Why `log1p` on the target: GROCERY I sells hundreds of thousands of units a day, BOOKS a handful. On the log scale, one model can learn both without the big families drowning the small ones.

### 4.3 Run it

```bat
python -m src.evaluate --models seasonal_naive prophet lightgbm
```

You should see something like:

```text
  seasonal_naive  cutoff 2017-07-30     0.0s
  prophet         cutoff 2017-07-30    95.8s
  lightgbm        cutoff 2017-07-30    14.2s

         model  MAPE_%  WAPE_%     MAE  Bias_%
      lightgbm    12.9     6.8  1561.0    -1.2
       prophet    16.8     9.3  2129.5     1.7
seasonal_naive    23.1    13.2  3015.6     0.8
```

### 4.4 Leakage tests: `tests/conftest.py` and `tests/test_features.py`

Tests use a small **synthetic** panel (two families, 400 days, trend + weekly pattern + noise), so they run in seconds and need no Kaggle data. This is also what CI will run.

`tests/conftest.py`:

```python
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def cfg() -> dict:
    return {
        "forecast": {"horizon": 16, "interval": 0.8},
        "backtest": {"n_folds": 2, "step_days": 16},
        "lightgbm": {
            "lags": [16, 21, 28, 35],
            "rolling_windows": [7, 28],
            "params": {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 15},
        },
    }


@pytest.fixture
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2016-01-01", periods=400, freq="D")
    t = np.arange(len(dates))
    frames = []
    for family, level in [("A", 100.0), ("B", 20.0)]:
        sales = level + 0.05 * t + 0.1 * level * np.sin(2 * np.pi * t / 7) + rng.normal(0, 2, len(t))
        frames.append(pd.DataFrame({
            "date": dates,
            "family": family,
            "sales": sales.clip(min=0),
            "onpromotion": rng.integers(0, 5, len(t)),
            "is_holiday": 0,
            "is_closed": 0,
        }))
    return pd.concat(frames, ignore_index=True)
```

`tests/test_features.py`:

```python
import numpy as np
import pandas as pd
import pytest

from src.features import check_config, make_features


def _family_a(feats: pd.DataFrame) -> pd.DataFrame:
    return feats[feats["family"] == "A"].set_index("date")


def test_lag_equals_value_lag_days_earlier(panel, cfg):
    a = _family_a(make_features(panel, cfg))
    day = pd.Timestamp("2016-06-01")
    assert a.loc[day, "lag_16"] == pytest.approx(a.loc[day - pd.Timedelta(days=16), "sales"])


def test_rolling_mean_ends_horizon_days_before(panel, cfg):
    a = _family_a(make_features(panel, cfg))
    day = pd.Timestamp("2016-06-01")
    end = day - pd.Timedelta(days=16)
    expected = a.loc[end - pd.Timedelta(days=6): end, "sales"].mean()
    assert a.loc[day, "roll_mean_7"] == pytest.approx(expected)


def test_lags_shorter_than_horizon_are_rejected(cfg):
    cfg["lightgbm"]["lags"] = [1, 7, 28]
    with pytest.raises(ValueError):
        check_config(cfg)


def test_future_rows_get_features_from_history_only(panel, cfg):
    data = panel.copy()
    last_16 = data["date"] > data["date"].max() - pd.Timedelta(days=16)
    data.loc[last_16, "sales"] = np.nan          # pretend these are the future
    feats = make_features(data, cfg)
    future = feats[feats["date"] > data["date"].max() - pd.Timedelta(days=16)]
    assert future["lag_16"].notna().all()
    assert future["roll_mean_28"].notna().all()
```

```bat
pytest -q
```

You should see `7 passed`.

```bat
git add .
git commit -m "Phase 4: LightGBM global model with leakage-safe features and tests"
git push
```

---

## Phase 5 — Rolling-origin backtest; compare MAPE

**Goal:** one holdout window can be lucky or unlucky (a holiday, a promotion). A **rolling-origin backtest** repeats the evaluation at several cutoffs and averages. It is the forecasting version of cross-validation, and the only honest way to compare forecasters.

```mermaid
flowchart LR
    subgraph "Fold 1 (cutoff 2017-06-28)"
    H1["train: 2015-01-01 to 2017-06-28"] --> F1["forecast 16 days"]
    end
    subgraph "Fold 2 (cutoff 2017-07-14)"
    H2["train: up to 2017-07-14"] --> F2["forecast 16 days"]
    end
    subgraph "Fold 3 (cutoff 2017-07-30)"
    H3["train: up to 2017-07-30"] --> F3["forecast 16 days"]
    end
```

With `n_folds: 4` and `step_days: 16` the cutoffs are 2017-06-12, 2017-06-28, 2017-07-14 and 2017-07-30. Every model is retrained at every cutoff using only data up to that date ("expanding window").

### 5.1 `src/backtest.py`

```python
"""Rolling-origin backtest of every configured model."""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config
from src.data import load_panel
from src.evaluate import evaluate_model
from src.metrics import summarize


def make_cutoffs(last_date: pd.Timestamp, horizon: int, n_folds: int, step: int) -> list[pd.Timestamp]:
    """Latest cutoff leaves exactly `horizon` days of actuals; earlier ones step back."""
    final = last_date - pd.Timedelta(days=horizon)
    return [final - pd.Timedelta(days=step * i) for i in reversed(range(n_folds))]


def run_backtest(panel: pd.DataFrame, cfg: dict, models: list[str]) -> pd.DataFrame:
    cutoffs = make_cutoffs(panel["date"].max(), cfg["forecast"]["horizon"],
                           cfg["backtest"]["n_folds"], cfg["backtest"]["step_days"])
    frames = []
    for cutoff in cutoffs:
        print(f"Fold with cutoff {cutoff:%Y-%m-%d}")
        for name in models:
            frames.append(evaluate_model(name, panel, cutoff, cfg))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=cfg["models"]["run"])
    args = parser.parse_args()
    art, figs = cfg["paths"]["artifacts_dir"], cfg["paths"]["figures_dir"]

    panel = load_panel(cfg)
    preds = run_backtest(panel, cfg, args.models)
    preds.to_csv(art / "backtest_predictions.csv", index=False)

    overall = summarize(preds, ["model"])
    per_fold = summarize(preds, ["model", "cutoff"])
    overall.to_csv(art / "backtest_metrics.csv", index=False)
    per_fold.to_csv(art / "backtest_fold_metrics.csv", index=False)

    print("\nOverall (all folds):")
    print(overall.to_string(index=False, float_format="%.1f"))
    pivot = per_fold.pivot(index="cutoff", columns="model", values="MAPE_%")
    print("\nMAPE % per fold:")
    print(pivot.round(1).to_string())

    best = overall.iloc[0]["model"]
    (art / "best_model.txt").write_text(best)
    print(f"\nBest model by MAPE: {best} (saved to artifacts/best_model.txt)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    overall.set_index("model")[["MAPE_%", "WAPE_%"]].plot.bar(ax=axes[0])
    axes[0].set_title("Backtest error by model (lower is better)")
    axes[0].set_ylabel("%")
    axes[0].tick_params(axis="x", rotation=0)
    pivot.index = pd.to_datetime(pivot.index).strftime("%Y-%m-%d")
    pivot.plot(ax=axes[1], marker="o")
    axes[1].set_title("MAPE per fold")
    axes[1].set_xlabel("Cutoff")
    axes[1].set_ylabel("MAPE %")
    fig.tight_layout()
    fig.savefig(figs / "backtest.png", dpi=120)


if __name__ == "__main__":
    main()
```

### 5.2 Run the full backtest

```bat
python -m src.backtest
```

This trains every model 4 times (Prophet dominates the time: about 6–10 minutes in total). You should see something like:

```text
Fold with cutoff 2017-06-12
  naive           cutoff 2017-06-12     0.0s
  seasonal_naive  cutoff 2017-06-12     0.0s
  prophet         cutoff 2017-06-12    92.3s
  lightgbm        cutoff 2017-06-12    13.8s
...

Overall (all folds):
         model  MAPE_%  WAPE_%     MAE  Bias_%
      lightgbm    13.6     7.2  1652.4    -0.9
       prophet    17.9     9.8  2244.0     2.1
seasonal_naive    24.8    14.1  3233.1     1.4
         naive    41.3    23.5  5390.7    -3.8

MAPE % per fold:
model       lightgbm  naive  prophet  seasonal_naive
cutoff
2017-06-12      14.1   38.0     18.6            25.9
2017-06-28      13.2   44.9     17.1            23.7
2017-07-14      14.0   40.6     18.9            26.2
2017-07-30      12.9   41.7     16.8            23.1

Best model by MAPE: lightgbm (saved to artifacts/best_model.txt)
```

### 5.3 Interpret the results (write this down)

- **Rank consistency:** if LightGBM wins in every fold, not just on average, the result is robust. Say so.
- **Improvement over baseline:** (24.8 − 13.6) / 24.8 ≈ 45% lower MAPE than seasonal naive. This is the single most important sentence for your README.
- **MAPE vs WAPE:** MAPE is about double WAPE because small families (BOOKS, BABY CARE) have large percentage errors on tiny volumes. For planning, WAPE better reflects the total stock error.
- **Bias:** close to 0 is good. A model with +5% bias would systematically overstock.
- Want to see where errors come from? `summarize(preds[preds.model == "lightgbm"], ["family"])` gives a per-family table (a good stretch goal for the dashboard).

### 5.4 Backtest tests: `tests/test_backtest.py`

```python
import pandas as pd

from src.backtest import make_cutoffs
from src.evaluate import evaluate_model, split_at
from src.metrics import wape


def test_cutoffs_step_back_from_the_end():
    cutoffs = make_cutoffs(pd.Timestamp("2017-08-15"), horizon=16, n_folds=3, step=16)
    assert cutoffs == [pd.Timestamp("2017-06-28"), pd.Timestamp("2017-07-14"),
                       pd.Timestamp("2017-07-30")]


def test_split_has_no_overlap_and_hides_sales(panel, cfg):
    cutoff = panel["date"].max() - pd.Timedelta(days=16)
    history, future, actual = split_at(panel, cutoff, 16)
    assert history["date"].max() < future["date"].min()
    assert "sales" not in future.columns
    assert future["date"].nunique() == 16


def test_seasonal_naive_end_to_end(panel, cfg):
    cutoff = panel["date"].max() - pd.Timedelta(days=16)
    preds = evaluate_model("seasonal_naive", panel, cutoff, cfg)
    assert len(preds) == 32                     # 16 days x 2 families
    assert preds["yhat"].notna().all()


def test_lightgbm_beats_a_loose_bar(panel, cfg):
    cutoff = panel["date"].max() - pd.Timedelta(days=16)
    preds = evaluate_model("lightgbm", panel, cutoff, cfg)
    assert preds["yhat"].notna().all()
    assert wape(preds["sales"], preds["yhat"]) < 15
```

```bat
pytest -q
```

You should see `11 passed`.

```bat
git add .
git commit -m "Phase 5: rolling-origin backtest and model comparison"
git push
```

---

## Phase 6 — Streamlit dashboard with forecast and intervals

**Goal:** produce the real forecast for the 16 days after the data ends, with 80% intervals, and show it in a dashboard a category manager could use.

### 6.1 Prediction intervals for any model

Prophet and ARIMA return intervals natively. LightGBM does not, so you build **empirical intervals** from the backtest: for each family, look at how wrong the model was historically (on the log scale), take the 10th and 90th percentiles of those errors, and add them around the new forecast. If, in the backtest, actual sales were between 8% below and 9% above the forecast 80% of the time, the interval says the same about the future. This is a simple form of **conformal prediction**: it makes no distribution assumptions and uses only out-of-sample errors, so it is honest.

### 6.2 `src/forecast.py`

```python
"""Train the chosen model on all history and forecast the next horizon with intervals."""
import argparse

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import build_future, load_panel
from src.evaluate import get_forecaster


def empirical_intervals(fc: pd.DataFrame, backtest: pd.DataFrame, model: str,
                        interval: float) -> pd.DataFrame:
    """Add yhat_lower / yhat_upper from backtest errors (log scale, per family)."""
    bt = backtest[backtest["model"] == model].copy()
    bt["resid"] = np.log1p(bt["sales"]) - np.log1p(bt["yhat"])
    lo, hi = (1 - interval) / 2, 1 - (1 - interval) / 2
    q = bt.groupby("family")["resid"].quantile([lo, hi]).unstack()
    q.columns = ["q_lo", "q_hi"]
    out = fc.merge(q, left_on="family", right_index=True, how="left").fillna({"q_lo": 0, "q_hi": 0})
    out["yhat_lower"] = np.expm1(np.log1p(out["yhat"]) + out["q_lo"]).clip(lower=0)
    out["yhat_upper"] = np.expm1(np.log1p(out["yhat"]) + out["q_hi"]).clip(lower=0)
    return out.drop(columns=["q_lo", "q_hi"])


def main() -> None:
    cfg = load_config()
    art = cfg["paths"]["artifacts_dir"]
    default_model = (art / "best_model.txt").read_text().strip() if (art / "best_model.txt").exists() \
        else "lightgbm"
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=default_model)
    args = parser.parse_args()

    panel = load_panel(cfg)
    future = build_future(cfg)
    print(f"Forecasting {future['date'].min():%Y-%m-%d} to {future['date'].max():%Y-%m-%d} "
          f"with {args.model}")

    fc = get_forecaster(args.model)(panel, future, cfg)
    if "yhat_lower" not in fc.columns:
        backtest = pd.read_csv(art / "backtest_predictions.csv")
        fc = empirical_intervals(fc, backtest, args.model, cfg["forecast"]["interval"])
    fc["model"] = args.model
    fc.to_csv(art / "forecast.csv", index=False)

    history = panel[panel["date"] > panel["date"].max() - pd.Timedelta(days=120)]
    history[["date", "family", "sales"]].to_csv(art / "history.csv", index=False)

    total = fc.groupby("date")[["yhat", "yhat_lower", "yhat_upper"]].sum()
    print(total.round(0).head().to_string())
    print(f"\nSaved artifacts/forecast.csv ({len(fc)} rows) and artifacts/history.csv")


if __name__ == "__main__":
    main()
```

Run it:

```bat
python -m src.forecast
```

You should see something like:

```text
Forecasting 2017-08-16 to 2017-08-31 with lightgbm
                yhat  yhat_lower  yhat_upper
date
2017-08-16  712403.0    648911.0    779125.0
2017-08-17  641220.0    583560.0    701305.0
2017-08-18  706532.0    642905.0    772840.0
2017-08-19  880147.0    801770.0    962215.0
2017-08-20  941865.0    857322.0   1030170.0

Saved artifacts/forecast.csv (528 rows) and artifacts/history.csv
```

(The total-level interval is the sum of family intervals, which is a bit wider than a true total interval. The dashboard labels it as approximate.)

### 6.3 `app/streamlit_app.py`

The dashboard only reads the CSVs in `artifacts/`. It does not train anything, so it starts instantly and needs only pandas, Streamlit and Altair.

```python
"""Streamlit dashboard: forecast with intervals, by product family."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
ALL = "ALL FAMILIES (total)"

st.set_page_config(page_title="Store sales demand forecast", layout="wide")


@st.cache_data
def load_artifacts():
    history = pd.read_csv(ART / "history.csv", parse_dates=["date"])
    forecast = pd.read_csv(ART / "forecast.csv", parse_dates=["date"])
    metrics = pd.read_csv(ART / "backtest_metrics.csv")
    return history, forecast, metrics


needed = ["history.csv", "forecast.csv", "backtest_metrics.csv"]
missing = [f for f in needed if not (ART / f).exists()]
if missing:
    st.error(f"Missing {missing}. Run `python -m src.backtest` then `python -m src.forecast`.")
    st.stop()

history, forecast, metrics = load_artifacts()
model = forecast["model"].iloc[0]

st.title("Store sales demand forecast")
st.caption("Corporación Favorita (Kaggle) daily unit sales, aggregated by product family. "
           "Forecast horizon: 16 days. Shaded band: 80% prediction interval.")

families = [ALL] + sorted(forecast["family"].unique())
choice = st.sidebar.selectbox("Product family", families)
days = st.sidebar.slider("Days of history to show", 28, 120, 60, step=7)


def select(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if choice == ALL:
        return df.groupby("date", as_index=False)[cols].sum()
    return df.loc[df["family"] == choice, ["date"] + cols]


h = select(history, ["sales"])
h = h[h["date"] > h["date"].max() - pd.Timedelta(days=days)]
f = select(forecast, ["yhat", "yhat_lower", "yhat_upper"])

m = metrics.set_index("model").loc[model]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", model)
c2.metric("Backtest MAPE", f"{m['MAPE_%']:.1f}%")
c3.metric("Backtest WAPE", f"{m['WAPE_%']:.1f}%")
c4.metric("Forecast total (16 days)", f"{f['yhat'].sum():,.0f}")

band = alt.Chart(f).mark_area(opacity=0.25, color="#1f77b4").encode(
    x=alt.X("date:T", title="Date"),
    y=alt.Y("yhat_lower:Q", title="Units sold"),
    y2="yhat_upper:Q",
)
fc_line = alt.Chart(f).mark_line(strokeDash=[6, 3], color="#1f77b4").encode(
    x="date:T", y="yhat:Q",
    tooltip=[alt.Tooltip("date:T"), alt.Tooltip("yhat:Q", format=",.0f", title="forecast"),
             alt.Tooltip("yhat_lower:Q", format=",.0f", title="low"),
             alt.Tooltip("yhat_upper:Q", format=",.0f", title="high")],
)
hist_line = alt.Chart(h).mark_line(color="black").encode(
    x="date:T", y="sales:Q",
    tooltip=[alt.Tooltip("date:T"), alt.Tooltip("sales:Q", format=",.0f", title="actual")],
)
st.subheader(choice)
st.altair_chart((band + hist_line + fc_line).properties(height=420).interactive())
st.caption("Black: actual sales. Dashed blue: forecast. Band: 80% interval"
           + (" (approximate for the total: sum of family intervals)." if choice == ALL else "."))

left, right = st.columns(2)
with left:
    st.subheader("Backtest comparison (4 rolling folds)")
    st.dataframe(metrics.round(2), hide_index=True)
with right:
    st.subheader("Forecast table")
    table = f.assign(date=f["date"].dt.strftime("%Y-%m-%d (%a)")).round(0)
    st.dataframe(table, hide_index=True)
    st.download_button("Download forecast CSV", table.to_csv(index=False),
                       file_name=f"forecast_{choice.replace(' ', '_')}.csv", mime="text/csv")
```

Run it:

```bat
streamlit run app/streamlit_app.py
```

Your browser opens <http://localhost:8501>. Check:
- The metric cards show your backtest MAPE and WAPE.
- The chart shows black history, a dashed forecast and a shaded band. Switch families: BEVERAGES has a strong weekly pattern; BOOKS is tiny and noisy, with a wide band.
- The download button saves a CSV.

Stop the app with `Ctrl+C` in the terminal.

```bat
git add .
git commit -m "Phase 6: final forecast with intervals and Streamlit dashboard"
git push
```

### 6.4 Deploy (free)

**Option A — Streamlit Community Cloud (easiest).** Because `artifacts/` is committed, the app runs straight from GitHub.
1. Go to <https://share.streamlit.io/> and sign in with GitHub.
2. Click **Create app** → choose your `demand-forecasting` repo, branch `main`, main file `app/streamlit_app.py`.
3. Under **Advanced settings**, choose Python 3.12. Streamlit Cloud installs from `requirements.txt` by default; to keep it light, you can point the app to a requirements file containing only the app packages (copy `requirements-app.txt` into `app/requirements.txt`, since Community Cloud looks for one in the app's folder first).
4. Deploy. Put the public URL at the top of your README.

**Option B — Docker** (next section), which you can then run on any cloud that hosts containers.

---

## Tests, Docker and CI

### Run all tests

```bat
pytest -q
```

```text
...........                                                          [100%]
11 passed in 6.8s
```

### Dockerfile

The image only contains the dashboard and its artifacts. Training stays on your machine (it needs the 120 MB Kaggle data, which must not go into an image or repo).

Create `Dockerfile`:

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ app/
COPY artifacts/ artifacts/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Create `.dockerignore` (keeps the build context small and stops data leaking into the image):

```text
.venv/
data/
.git/
__pycache__/
.pytest_cache/
reports/
tests/
*.joblib
```

Build and run (Docker Desktop must be running):

```bat
docker build -t demand-forecasting .
docker run --rm -p 8501:8501 demand-forecasting
```

Open <http://localhost:8501>. Stop with `Ctrl+C`.

### GitHub Actions CI

Every push runs the tests on a fresh Linux machine. A green tick on your repo tells a reviewer the code is not just "works on my laptop".

Create `.github/workflows/ci.yml`:

```yaml
name: ci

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
      - name: Install test dependencies
        run: pip install -r requirements-ci.txt
      - name: Run tests
        run: pytest -q

  docker:
    runs-on: ubuntu-latest
    needs: test
    steps:
      - uses: actions/checkout@v4
      - name: Build dashboard image
        run: docker build -t demand-forecasting .
```

```bat
git add .
git commit -m "Add tests, Dockerfile and CI workflow"
git push
```

On GitHub, open the **Actions** tab: both jobs should go green within a few minutes. Add the badge to your README (see the template below).

### Full pipeline, start to finish

After cloning on a new machine:

```bat
cd /d D:\Projects\demand-forecasting
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
rem put the Kaggle files in data\raw first
python -m src.data
python -m src.eda
python -m src.backtest
python -m src.forecast
pytest -q
streamlit run app/streamlit_app.py
```

---

## Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Ran `python src\backtest.py` or ran from another folder | Run from the repo root with `python -m src.backtest` |
| `FileNotFoundError: ...data\raw\train.csv` | Kaggle files not unzipped into `data\raw` | Unzip all CSVs directly into `data\raw\` (not a subfolder) |
| `pip install prophet` fails, or `RuntimeError: Error during optimization` / CmdStan errors | Prophet's compiled backend did not install correctly on Windows | `pip install --upgrade prophet`; if it still fails, remove Prophet and use `arima` in `models.run` |
| Prophet prints many `INFO cmdstanpy` lines | Default logging | Already silenced in `prophet_forecast`; harmless if some remain |
| `ValueError: All lags must be >= horizon` | You changed `horizon` or `lags` in the config | Keep every lag at least the horizon, or reduce the horizon |
| `KeyError: 'yhat'` in evaluate | A forecaster returned different column names | Every forecaster must return `date`, `family`, `yhat` |
| SARIMAX `ConvergenceWarning` / `LinAlgError` for one family | Very sparse series (for example BOOKS) | Warnings are silenced; for errors, exclude the family via `data.families` or wrap the fit in `try/except` and fall back to seasonal naive |
| MAPE is huge (hundreds of %) | A family with tiny volumes dominates | Expected for MAPE; look at WAPE and the per-family table |
| Streamlit: `Missing ['history.csv', ...]` | Ran the app before the pipeline | `python -m src.backtest` then `python -m src.forecast` |
| `docker: error during connect` | Docker Desktop not running | Start Docker Desktop and wait for "Engine running" |
| CI fails with `ModuleNotFoundError: prophet` | A test imports Prophet | Keep Prophet imports inside `prophet_forecast` and do not test Prophet in CI |
| GitHub rejects push: file larger than 100 MB | `train.csv` was committed | `git rm -r --cached data`, commit, make sure `data/` is in `.gitignore` |

---

## Stretch goals

1. **Store-level forecasts and a Kaggle submission:** forecast family totals, then split them to stores using each store's recent share of that family. Submit to the competition (metric: RMSLE) and report the score.
2. **More features:** oil price (`oil.csv`, Ecuador's economy depends on oil), transactions, local and regional holidays per store, the 2016 earthquake as an event.
3. **Hierarchical reconciliation:** make the total forecast equal the sum of family forecasts with a proper method (for example the `hierarchicalforecast` library).
4. **Interval coverage check:** in the backtest, measure how often actuals fall inside the 80% intervals (target: close to 80%) and show it on the dashboard.
5. **MLflow tracking (week 14):** log every backtest run's config and metrics so you can compare experiments.
6. **Scheduled retraining:** a GitHub Actions workflow on a weekly `schedule` trigger that re-runs the pipeline on new data (you would need the data stored somewhere other than git).

---

## Polish for recruiters

### Project README template

Replace `README.md` in your repo with this, filled in with your own numbers and screenshots:

```markdown
# Store Sales Demand Forecasting

![CI](https://github.com/<your-username>/demand-forecasting/actions/workflows/ci.yml/badge.svg)

**Live demo:** <your Streamlit Cloud URL>

Forecasts daily unit sales 16 days ahead for 33 product families of an Ecuadorian
grocery chain (Kaggle: Corporación Favorita), with rolling-origin backtesting and
an interactive dashboard showing 80% prediction intervals.

![Dashboard](reports/figures/dashboard.png)

## Results (4-fold rolling-origin backtest, 16-day horizon)

| Model | MAPE % | WAPE % | Bias % |
|---|---|---|---|
| LightGBM (global, lag + calendar + promo features) | 13.6 | 7.2 | -0.9 |
| Prophet (per family, holidays + promo regressor) | 17.9 | 9.8 | 2.1 |
| Seasonal naive (same weekday last week) | 24.8 | 14.1 | 1.4 |
| Naive (last value) | 41.3 | 23.5 | -3.8 |

LightGBM cut MAPE by 45% versus the seasonal-naive baseline and won in all 4 folds.

## Key EDA findings
- Sales grew ~X% per year; weekends are ~Y% above weekdays; December peaks.
- National holidays lift sales by ~Z%; stores close on 25 Dec and 1 Jan.
- ...

## How it works
<architecture diagram (copy the Mermaid block from the tutorial)>

- **No leakage:** every lag >= forecast horizon; rolling features use data shifted by the
  horizon; unit tests enforce both.
- **Backtesting:** expanding window, 4 cutoffs, every model retrained at each cutoff.
- **Intervals:** Prophet native; LightGBM empirical (backtest residual quantiles per family).

## Run it
    python -m venv .venv && .venv\Scripts\activate
    pip install -r requirements.txt
    # download Kaggle data into data/raw
    python -m src.data && python -m src.backtest && python -m src.forecast
    streamlit run app/streamlit_app.py

## Tech
pandas, statsmodels, Prophet, LightGBM, Streamlit, Altair, pytest, Docker, GitHub Actions

## What I would do next
Store-level forecasts, oil price and local holidays as features, interval coverage
monitoring, scheduled retraining.
```

Take a screenshot of the dashboard (Windows: `Win + Shift + S`), save it as `reports/figures/dashboard.png`, and commit it.

### Demo video (2 minutes)

Record with the Windows Game Bar (`Win + G`) or OBS Studio. Script:

1. (15 s) The problem: "Retailers need to know how much stock to order. I forecast 16 days of demand for 33 product families."
2. (30 s) EDA charts: trend, weekend peaks, holidays.
3. (30 s) Backtest chart: "I compared four models over four rolling windows; LightGBM cut error by 45% versus last-week baseline."
4. (30 s) Dashboard: switch families, point at the interval band, download the CSV.
5. (15 s) Engineering: tests that guard against leakage, CI badge, Docker.

Upload as an unlisted YouTube video or to LinkedIn, and link it at the top of the README.

### Pin and share

- Pin the repo on your GitHub profile.
- Add the repo description: "16-day demand forecasting with rolling-origin backtesting, LightGBM vs Prophet, and a Streamlit dashboard with prediction intervals."
- Add topics: `time-series`, `forecasting`, `lightgbm`, `prophet`, `streamlit`.
- Write a short LinkedIn post: the problem, the baseline-vs-model result, one chart, the demo link.

### Resume bullets

- Built a 16-day demand forecasting system for 33 product families (3M+ sales records) comparing naive, seasonal-naive, Prophet and a global LightGBM model; LightGBM reduced MAPE by 45% versus the seasonal-naive baseline across a 4-fold rolling-origin backtest.
- Engineered leakage-safe lag, rolling, calendar, holiday and promotion features, with unit tests enforcing that no feature uses data after the forecast cutoff.
- Delivered forecasts with 80% prediction intervals (Prophet native, empirical backtest-residual intervals for LightGBM) in a Streamlit dashboard, containerised with Docker and tested in GitHub Actions CI.

### Interview talking points

- Why seasonal naive is the right baseline, and why "beats the baseline by X%" is more meaningful than a raw MAPE.
- Why you used WAPE next to MAPE (zeros and tiny series).
- How you prevented leakage (lags >= horizon, direct strategy, tests).
- Why a global model works better than 33 separate models (shared patterns, more data per parameter).
- How the empirical intervals work and how you would check their coverage.

---

## Resources

- **Forecasting: Principles and Practice (free book)** — <https://otexts.com/fpp3/>. Chapters on benchmark methods, time series cross-validation, ARIMA and prediction intervals. The tutorial's backtesting approach follows its "evaluation on a rolling forecasting origin".
- **Kaggle — Store Sales time series forecasting** — <https://www.kaggle.com/competitions/store-sales-time-series-forecasting>. Data, description of the data quirks, and public notebooks for ideas.
- **LightGBM docs** — <https://lightgbm.readthedocs.io/>. Parameter reference.
- **statsmodels docs** — <https://www.statsmodels.org/>. SARIMAX and STL reference.
- **Prophet docs** — <https://facebook.github.io/prophet/>. Holidays, extra regressors, intervals.
- **Streamlit docs** — <https://docs.streamlit.io/>. Widgets, caching, deployment.
- **Part 5 study guide** — `D:\Data Science\05-supervised-ml\RESOURCES.md`, sections 23–24 (lag features, backtesting).

---

## Checklist

- [ ] Repo created with `.gitignore`; `data/` never committed.
- [ ] `python -m src.data` builds a 31,977-row panel.
- [ ] EDA charts saved and 5+ findings written down.
- [ ] Baselines evaluated; seasonal naive beats naive.
- [ ] Prophet (or ARIMA) beats seasonal naive.
- [ ] LightGBM with leakage-safe features beats Prophet.
- [ ] 4-fold rolling-origin backtest run; results interpreted (rank consistency, % improvement, bias).
- [ ] Final forecast with 80% intervals in `artifacts/forecast.csv`.
- [ ] Streamlit dashboard runs locally and is deployed.
- [ ] 11 tests pass locally and in CI; Docker image builds.
- [ ] README with results table, screenshot, demo video and live link.
