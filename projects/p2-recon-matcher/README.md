# Portfolio project 2 — Smart bank reconciliation matcher

You will build a system that matches **bank statement lines** to **ledger entries** the way a reconciliation analyst does, but automatically. It uses fuzzy text features and a LightGBM model that scores every plausible pair, then picks the best match for each bank line. Lines it cannot match get a plain-English reason. The whole thing is served through a FastAPI web service.

This is your domain edge. Most ML portfolios have Titanic and house prices. Few have a fintech matching engine built by someone who knows how reconciliation works in real life.

| | |
| --- | --- |
| Plan weeks | 10–15 (project b2) |
| Role it targets | Data scientist (fintech), ML engineer |
| Stack | pandas, Faker, rapidfuzz, LightGBM, scikit-learn, FastAPI, pytest, Docker, GitHub Actions |
| Data | Synthetic only, generated with Faker. **Never use real bank or employer data.** |
| Time | About 20–30 hours, spread over weeks 10–15 |

**What the finished API returns** for one bank line:

```json
{
  "stmt_id": "S00017",
  "decision": "matched",
  "ledger_id": "L03122",
  "score": 0.9871,
  "reason": "Matched to L03122 (score 0.99)",
  "candidates": [
    {"ledger_id": "L03122", "date": "2025-03-12", "amount": 15230.5, "counterparty": "Sharma, Rao and Iyer", "score": 0.9871},
    {"ledger_id": "L03140", "date": "2025-03-13", "amount": 14990.0, "counterparty": "Gill Group", "score": 0.0123},
    {"ledger_id": "L03101", "date": "2025-03-11", "amount": 15230.5, "counterparty": "Mehta Ltd", "score": 0.0041}
  ]
}
```

**Skills you practise:** synthetic data design, record linkage, feature engineering, gradient boosting, honest evaluation against a baseline, API design, testing, Docker, CI.

---

## Key terms (read once)

| Term | Meaning |
| --- | --- |
| Ledger | The company's own book of payments and receipts (what accounting *thinks* happened). |
| Bank statement | What the bank says actually happened. |
| Reconciliation | Pairing each bank line with the ledger entry it belongs to, and explaining whatever is left over. |
| Narration | The free-text description on a bank line, for example `NEFT/INV482913/SHARMA TRADERS`. |
| Record linkage | The general ML problem of deciding whether two records refer to the same real thing. |
| Candidate pair | One (bank line, ledger entry) pair that *might* be a match. |
| Blocking | Cheap filtering that throws away pairs that can never match (dates too far apart, amounts impossible), so you do not compare every line with every entry. |
| Fuzzy matching | Comparing text while tolerating typos, e.g. `SHRAMA TRADERS` vs `Sharma Traders`. rapidfuzz gives a 0–100 similarity score. |
| Ranker | A model that scores candidates so you can pick the best one per bank line. |
| Match rate | Share of bank lines the system matched automatically. |
| Precision | Of the matches you made, the share that were correct. Wrong matches are expensive in finance. |
| Recall | Of the bank lines that truly have a ledger partner, the share you matched correctly. |

---

## Architecture

```mermaid
flowchart LR
    A["Faker generator<br/>src/generate_data.py"] --> B[("data/ledger.csv")]
    A --> C[("data/statement.csv")]
    B --> E["Rule baseline<br/>src/baseline.py"]
    C --> E
    B --> D["Candidate pairs + features<br/>src/candidates.py"]
    C --> D
    D --> F["LightGBM training<br/>src/train.py"]
    F --> G[("models/ranker.joblib")]
    G --> H["Best match per line<br/>src/match.py"]
    H --> I["Unmatched reasons<br/>src/explain.py"]
    E --> J["Baseline vs ranker<br/>src/evaluate.py"]
    H --> J
    G --> K["FastAPI service<br/>api/main.py"]
    B --> K
    K --> L["Docker image + GitHub Actions CI"]
```

## Final repo tree

```text
recon-matcher/
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- api/
|   |-- __init__.py
|   `-- main.py
|-- configs/
|   `-- config.yaml
|-- data/                  (git-ignored: ledger.csv, statement.csv)
|-- models/                (git-ignored: ranker.joblib)
|-- reports/               (git-ignored: metrics.csv, matches.csv, unmatched_*.csv)
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- generate_data.py
|   |-- metrics.py
|   |-- baseline.py
|   |-- candidates.py
|   |-- train.py
|   |-- match.py
|   |-- evaluate.py
|   `-- explain.py
|-- tests/
|   |-- conftest.py
|   |-- test_generate.py
|   |-- test_features.py
|   `-- test_api.py
|-- .dockerignore
|-- .gitignore
|-- Dockerfile
|-- pyproject.toml
|-- requirements.txt
|-- requirements-dev.txt
|-- sample_line.json
`-- README.md
```

---

## Phase 0 — Set up an empty repo

**Why its own repo?** Recruiters open a project link and expect one project, not a learning folder. So you build the code in a separate repo called `recon-matcher`, and keep this tutorial here in `D:\Data Science\projects\p2-recon-matcher\` as your guide.

### 0.1 Create the folder and a virtual environment

Open **cmd** (not PowerShell) and run:

```bat
cd /d D:\
mkdir recon-matcher
cd recon-matcher
py -3.12 -m venv .venv
.venv\Scripts\activate
python --version
```

You should see `Python 3.12.x`. A project-local `.venv` keeps this project's library versions separate from your main `D:\Data Science\venv`. If `py` is not found, use the full path to your Python 3.12 `python.exe`.

### 0.2 Create the folder structure

```bat
mkdir configs src api tests data models reports .github\workflows
type nul > src\__init__.py
type nul > api\__init__.py
```

`__init__.py` (empty) turns `src` and `api` into Python packages, so `from src.config import load_config` works.

### 0.3 Requirements

`requirements.txt` (what the app needs to run):

```text
numpy>=1.26
pandas>=2.2
scikit-learn>=1.5
lightgbm>=4.3
rapidfuzz>=3.6
faker>=25.0
pyyaml>=6.0
joblib>=1.4
fastapi>=0.110
uvicorn[standard]>=0.29
pydantic>=2.6
```

`requirements-dev.txt` (only for development and CI):

```text
pytest>=8.0
httpx>=0.27
ruff>=0.5
```

Install both:

```bat
pip install -r requirements.txt -r requirements-dev.txt
```

When everything works, you can pin exact versions with `pip freeze > requirements-lock.txt`. Keep the short files as the ones you edit by hand.

### 0.4 `.gitignore`

```text
# environments and secrets
.venv/
venv*/
.env

# generated data and models (re-create with the scripts)
data/
models/
reports/
*.csv
*.parquet
*.joblib
*.pkl

# python and tools
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.ipynb_checkpoints/
.vscode/
.idea/
```

Data and models are never committed. Anyone (including CI and Docker) can rebuild them in about a minute with `python -m src.generate_data` and `python -m src.train`, because the generator uses a fixed random seed.

### 0.5 `pyproject.toml` (tool settings)

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F"]
```

`pythonpath = ["."]` lets pytest import `src` and `api` from the repo root. ruff is a fast linter: it flags unused imports, undefined names and style problems.

### 0.6 `configs/config.yaml`

Every number you might want to tune lives here, not inside the code.

```yaml
seed: 42

data:
  n_ledger: 5000
  start_date: "2025-01-01"
  end_date: "2025-06-30"

noise:
  missing_rate: 0.04      # ledger entries with no bank line (uncleared cheques)
  split_rate: 0.05        # one ledger entry paid as two bank lines
  fee_rate: 0.03          # bank deducted a small fee from the amount
  bank_only_rate: 0.03    # extra bank lines: charges, interest, GST
  typo_rate: 0.30         # share of bank narrations with typos
  ref_keep_rate: 0.60     # share of bank narrations that still contain the invoice number
  max_date_shift: 3       # bank date = ledger date + 0..3 days

candidates:
  date_window: 4          # compare lines within +/- 4 days
  min_ratio: 0.2          # bank amount / ledger amount must be in [0.2, 1.05]
  max_ratio: 1.05

baseline:
  window_days: 3

model:
  test_size: 0.3
  n_estimators: 300
  learning_rate: 0.05
  threshold: 0.5          # score >= this -> auto-match
  review_threshold: 0.2   # between the two -> send to a human

business:
  minutes_per_manual_line: 2

paths:
  ledger: data/ledger.csv
  statement: data/statement.csv
  model: models/ranker.joblib
  reports: reports
```

### 0.7 `src/config.py` (shared helpers)

```python
"""Shared helpers: project root, config loading and data loading."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read the YAML config into a plain dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(cfg: dict, key: str) -> Path:
    """Turn a relative path from the config into an absolute path."""
    return ROOT / cfg["paths"][key]


def load_ledger(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], dtype={"ledger_id": str, "reference": str})


def load_statement(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path, parse_dates=["date"], dtype={"stmt_id": str, "true_ledger_id": str}
    )
```

### 0.8 First commit and push

1. On github.com click **New repository**, name it `recon-matcher`, leave it empty (no README, no .gitignore), click **Create repository**.
2. In cmd:

```bat
git init
git add .
git commit -m "Project skeleton: config, requirements, gitignore"
git branch -M main
git remote add origin https://github.com/<your-username>/recon-matcher.git
git push -u origin main
```

Replace `<your-username>` with your GitHub username. GitHub Desktop works too: **File > Add local repository**, pick `D:\recon-matcher`, then **Publish repository**.

---

## Phase 1 — Generate 5,000 synthetic ledger entries and matching statement lines with noise (typos, date shifts, split payments)

**What and why.** You need realistic data with a known answer key. Real reconciliation is hard because banks shorten names, add typos, post a few days late, split one invoice into two transfers, deduct fees, and add their own lines (charges, interest). You simulate each of these on purpose. Every bank line keeps a hidden `true_ledger_id` column, the "answer key", so you can measure accuracy later. Bank-only lines have an empty `true_ledger_id`.

**File: `src/generate_data.py`**

```python
"""Generate a synthetic ledger and a noisy bank statement with an answer key."""
import numpy as np
import pandas as pd
from faker import Faker

from src.config import load_config, project_path

ROUND_AMOUNTS = [1000.0, 2500.0, 5000.0, 10000.0, 25000.0, 50000.0]
CHANNELS = ["NEFT", "IMPS", "RTGS", "UPI"]
BANK_ONLY_NARRATIONS = [
    "BANK CHARGES",
    "SMS ALERT CHARGES",
    "GST ON CHARGES",
    "INTEREST CREDIT",
    "ATM FEE",
]


def make_ledger(n: int, start_date: str, end_date: str, seed: int) -> pd.DataFrame:
    """Create n ledger entries with fake counterparties and invoice references."""
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start_date)
    n_days = (pd.Timestamp(end_date) - start).days
    parties = [fake.company() for _ in range(400)]

    rows = []
    for i in range(n):
        party = parties[int(rng.integers(len(parties)))]
        reference = f"INV{int(rng.integers(100000, 1000000))}"
        if rng.random() < 0.2:  # rent, salaries, advances: round numbers repeat a lot
            amount = float(rng.choice(ROUND_AMOUNTS))
        else:
            amount = round(float(rng.lognormal(mean=9.0, sigma=1.2)), 2)
        rows.append(
            {
                "ledger_id": f"L{i:05d}",
                "date": start + pd.Timedelta(days=int(rng.integers(0, n_days + 1))),
                "amount": amount,
                "counterparty": party,
                "reference": reference,
                "narration": f"{party} - invoice {reference}",
            }
        )
    return pd.DataFrame(rows).sort_values(["date", "ledger_id"]).reset_index(drop=True)


def add_typos(text: str, rng: np.random.Generator, n_typos: int = 1) -> str:
    """Drop, swap or double a few characters, like a tired data-entry clerk."""
    chars = list(text)
    for _ in range(n_typos):
        if len(chars) < 4:
            break
        i = int(rng.integers(1, len(chars) - 1))
        action = int(rng.integers(0, 3))
        if action == 0:
            del chars[i]
        elif action == 1:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        else:
            chars.insert(i, chars[i])
    return "".join(chars)


def bank_narration(counterparty: str, reference: str, rng: np.random.Generator,
                   noise: dict) -> str:
    """Banks upper-case, truncate and sometimes drop the invoice number."""
    channel = str(rng.choice(CHANNELS))
    name = counterparty.upper().replace(",", "")[:20].strip()
    if rng.random() < noise["typo_rate"]:
        name = add_typos(name, rng, n_typos=int(rng.integers(1, 3)))
    if rng.random() < noise["ref_keep_rate"]:
        return f"{channel}/{reference}/{name}"
    return f"{channel}/{name}"


def make_statement(ledger: pd.DataFrame, noise: dict, seed: int) -> pd.DataFrame:
    """Derive bank lines from the ledger, then add bank-only lines."""
    rng = np.random.default_rng(seed + 1)
    missing = noise["missing_rate"]
    split = missing + noise["split_rate"]
    fee = split + noise["fee_rate"]

    rows = []
    for led in ledger.itertuples(index=False):
        r = rng.random()
        if r < missing:
            continue  # never reached the bank
        if r < split:
            first = round(led.amount * float(rng.uniform(0.3, 0.7)), 2)
            parts, case = [first, round(led.amount - first, 2)], "split"
        elif r < fee and led.amount > 500:
            parts, case = [round(led.amount - float(rng.choice([5, 10, 25, 50])), 2)], "fee"
        else:
            parts, case = [led.amount], "exact"
        for part in parts:
            shift = int(rng.integers(0, noise["max_date_shift"] + 1))
            rows.append(
                {
                    "date": led.date + pd.Timedelta(days=shift),
                    "amount": part,
                    "narration": bank_narration(led.counterparty, led.reference, rng, noise),
                    "true_ledger_id": led.ledger_id,
                    "case": case,
                }
            )

    start, end = ledger["date"].min(), ledger["date"].max()
    for _ in range(int(len(ledger) * noise["bank_only_rate"])):
        rows.append(
            {
                "date": start + pd.Timedelta(days=int(rng.integers(0, (end - start).days + 1))),
                "amount": round(float(rng.uniform(10, 500)), 2),
                "narration": str(rng.choice(BANK_ONLY_NARRATIONS)),
                "true_ledger_id": None,
                "case": "bank_only",
            }
        )

    statement = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    statement.insert(0, "stmt_id", [f"S{i:05d}" for i in range(len(statement))])
    return statement


def generate(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = cfg["data"]
    ledger = make_ledger(data["n_ledger"], data["start_date"], data["end_date"], cfg["seed"])
    statement = make_statement(ledger, cfg["noise"], cfg["seed"])
    return ledger, statement


def main() -> None:
    cfg = load_config()
    ledger, statement = generate(cfg)
    ledger_path = project_path(cfg, "ledger")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(ledger_path, index=False)
    statement.to_csv(project_path(cfg, "statement"), index=False)

    print(f"Ledger rows:    {len(ledger):,}")
    print(f"Statement rows: {len(statement):,}")
    print(statement["case"].value_counts().to_string())
    print(ledger.head(3).to_string(index=False))
    print(statement.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
```

Notes on the design:

- `Faker("en_IN")` gives Indian-flavoured fake data. Where a locale has no company provider of its own, Faker falls back to the English one, so names may look mixed. That is fine; they are fake.
- `fake.seed_instance(seed)` and `np.random.default_rng(seed)` make the output identical every run. Reproducibility matters: your tests and Docker build depend on it.
- 20% of amounts are round numbers that repeat (rent, salaries). This is deliberate. It is what makes "match on exact amount" fail in real life.

**Run it:**

```bat
python -m src.generate_data
```

Always run scripts with `python -m src.<name>` from the repo root, so `from src...` imports work.

**You should see something like:**

```text
Ledger rows:    5,000
Statement rows: 5,206
case
exact        4,454
split          512
fee            150
bank_only      150
Name: count, dtype: int64
 ledger_id       date   amount          counterparty reference                       narration
    L00013 2025-01-01  9134.77   Sharma, Rao and Iyer INV482913 Sharma, Rao and Iyer - invoice INV482913
...
 stmt_id       date   amount                         narration true_ledger_id  case
  S00000 2025-04-17  2500.00        IMPS/INV771203/GILL GROUP         L02189 exact
...
```

**Quick check:** open `data\statement.csv` in VS Code. Find a `split` line, note its `true_ledger_id`, and confirm the two split amounts add up to that ledger amount.

```bat
git add .
git commit -m "Phase 1: synthetic ledger and noisy bank statement"
```

---

## Phase 2 — Rule-based baseline: exact amount + date window

**What and why.** Before any ML, build the rule most teams start with: "same amount, bank date within 3 days". This is your **baseline**. ML is only worth its complexity if it clearly beats this. Each ledger entry can be used once; closer dates win.

First, a small metrics module you will reuse for every method.

**File: `src/metrics.py`**

```python
"""Score predicted matches against the answer key."""
import pandas as pd


def _join(pred: pd.DataFrame, statement: pd.DataFrame) -> pd.DataFrame:
    df = statement[["stmt_id", "true_ledger_id", "case"]].merge(
        pred[["stmt_id", "pred_ledger_id"]], on="stmt_id", how="left"
    )
    df["predicted"] = df["pred_ledger_id"].notna()
    df["matchable"] = df["true_ledger_id"].notna()
    df["correct"] = df["predicted"] & (df["pred_ledger_id"] == df["true_ledger_id"])
    # a "right call" is a correct match, or correctly leaving a bank-only line unmatched
    df["right_call"] = df["correct"] | (~df["matchable"] & ~df["predicted"])
    return df


def score_matches(pred: pd.DataFrame, statement: pd.DataFrame) -> dict:
    df = _join(pred, statement)
    n_pred = int(df["predicted"].sum())
    n_correct = int(df["correct"].sum())
    return {
        "lines": len(df),
        "match_rate": n_pred / max(len(df), 1),
        "precision": n_correct / max(n_pred, 1),
        "recall": n_correct / max(int(df["matchable"].sum()), 1),
        "false_matches": n_pred - n_correct,
    }


def right_call_by_case(pred: pd.DataFrame, statement: pd.DataFrame) -> pd.Series:
    return _join(pred, statement).groupby("case")["right_call"].mean()
```

**File: `src/baseline.py`**

```python
"""Rule-based baseline: same exact amount and bank date within a window."""
import pandas as pd

from src.config import load_config, load_ledger, load_statement, project_path
from src.metrics import right_call_by_case, score_matches


def rule_match(ledger: pd.DataFrame, statement: pd.DataFrame, window_days: int = 3) -> pd.DataFrame:
    stmt = statement[["stmt_id", "date", "amount"]]
    led = ledger[["ledger_id", "date", "amount"]]
    pairs = stmt.merge(led, on="amount", suffixes=("_stmt", "_led"))
    pairs["gap"] = (pairs["date_stmt"] - pairs["date_led"]).dt.days.abs()
    pairs = pairs[pairs["gap"] <= window_days].sort_values(["gap", "stmt_id"])

    used_ledger, used_stmt, chosen = set(), set(), []
    for stmt_id, ledger_id in zip(pairs["stmt_id"], pairs["ledger_id"]):
        if stmt_id in used_stmt or ledger_id in used_ledger:
            continue
        used_stmt.add(stmt_id)
        used_ledger.add(ledger_id)
        chosen.append({"stmt_id": stmt_id, "pred_ledger_id": ledger_id})

    chosen_df = pd.DataFrame(chosen, columns=["stmt_id", "pred_ledger_id"])
    return statement[["stmt_id"]].merge(chosen_df, on="stmt_id", how="left")


def main() -> None:
    cfg = load_config()
    ledger = load_ledger(project_path(cfg, "ledger"))
    statement = load_statement(project_path(cfg, "statement"))
    pred = rule_match(ledger, statement, cfg["baseline"]["window_days"])
    for key, value in score_matches(pred, statement).items():
        print(f"{key:>14}: {value:.3f}" if isinstance(value, float) else f"{key:>14}: {value}")
    print(right_call_by_case(pred, statement).round(3).to_string())


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python -m src.baseline
```

**You should see something like:**

```text
         lines: 5206
    match_rate: 0.836
     precision: 0.905
        recall: 0.783
 false_matches: 413
case
bank_only    0.973
exact        0.882
fee          0.000
split        0.000
```

**Read the result like an analyst:** the rule cannot handle split payments or fee deductions at all (0%), and repeated round amounts cause hundreds of wrong matches. Write these three numbers down: match rate, precision, recall. They are the bar to beat.

```bat
git add .
git commit -m "Phase 2: rule-based baseline and metrics"
```

---

## Phase 3 — Build candidate pairs and features: amount diff, date diff, narration similarity

**What and why.** Turn matching into a normal classification problem. For each bank line, list the ledger entries that *could* be its partner (candidate pairs), describe each pair with numbers (features), and label it 1 if it is the true pair, else 0.

Comparing all 5,200 lines with all 5,000 entries is 26 million pairs. **Blocking** cuts this down: keep only pairs within +/- 4 days whose amount ratio (bank / ledger) is between 0.2 and 1.05. The low end keeps split parts; the high end allows fees.

Features per pair:

| Feature | Meaning |
| --- | --- |
| `amount_abs_diff` | Absolute amount difference |
| `amount_rel_diff` | Difference as a share of the ledger amount |
| `amount_ratio` | Bank amount / ledger amount (about 0.3–0.7 for split parts) |
| `date_diff_days` | Bank date minus ledger date (signed) |
| `name_token_set` | rapidfuzz `token_set_ratio`: word overlap, ignores order (0–100) |
| `name_partial` | rapidfuzz `partial_ratio`: best matching substring, good for truncated names (0–100) |
| `ref_in_narration` | 1 if the invoice number appears in the bank narration |
| `n_candidates` | How many candidates this bank line has (crowded = harder) |
| `amount_diff_rank` | Rank of this pair's amount difference among the line's candidates (1 = closest) |

**File: `src/candidates.py`**

```python
"""Build candidate (statement line, ledger entry) pairs and their features."""
import pandas as pd
from rapidfuzz import fuzz, utils

FEATURE_COLS = [
    "amount_abs_diff",
    "amount_rel_diff",
    "amount_ratio",
    "date_diff_days",
    "name_token_set",
    "name_partial",
    "ref_in_narration",
    "n_candidates",
    "amount_diff_rank",
]


def block_pairs(statement: pd.DataFrame, ledger: pd.DataFrame, date_window: int,
                min_ratio: float, max_ratio: float) -> pd.DataFrame:
    """Blocking: keep only pairs that are close in date and plausible in amount."""
    stmt = statement[["stmt_id", "date", "amount"]].rename(
        columns={"date": "stmt_date", "amount": "stmt_amount"}
    )
    offsets = pd.DataFrame({"offset": range(-date_window, date_window + 1)})
    stmt = stmt.merge(offsets, how="cross")
    stmt["key_date"] = stmt["stmt_date"] - pd.to_timedelta(stmt["offset"], unit="D")

    led = ledger[["ledger_id", "date", "amount"]].rename(
        columns={"date": "led_date", "amount": "led_amount"}
    )
    pairs = stmt.merge(led, left_on="key_date", right_on="led_date", how="inner")
    pairs["amount_ratio"] = pairs["stmt_amount"] / pairs["led_amount"]
    keep = pairs["amount_ratio"].between(min_ratio, max_ratio)
    return pairs.loc[keep].drop(columns=["offset", "key_date"]).reset_index(drop=True)


def add_features(pairs: pd.DataFrame, statement: pd.DataFrame,
                 ledger: pd.DataFrame) -> pd.DataFrame:
    pairs = pairs.merge(statement[["stmt_id", "narration"]], on="stmt_id", how="left")
    pairs = pairs.merge(
        ledger[["ledger_id", "counterparty", "reference"]], on="ledger_id", how="left"
    )
    pairs["amount_abs_diff"] = (pairs["stmt_amount"] - pairs["led_amount"]).abs()
    pairs["amount_rel_diff"] = pairs["amount_abs_diff"] / pairs["led_amount"]
    pairs["date_diff_days"] = (pairs["stmt_date"] - pairs["led_date"]).dt.days

    narrations = pairs["narration"].astype(str).tolist()
    names = pairs["counterparty"].astype(str).tolist()
    refs = pairs["reference"].astype(str).tolist()
    clean = utils.default_process  # lower-case, strip punctuation
    pairs["name_token_set"] = [
        fuzz.token_set_ratio(n, c, processor=clean) for n, c in zip(narrations, names)
    ]
    pairs["name_partial"] = [
        fuzz.partial_ratio(n, c, processor=clean) for n, c in zip(narrations, names)
    ]
    pairs["ref_in_narration"] = [int(r in n) for n, r in zip(narrations, refs)]

    group = pairs.groupby("stmt_id")
    pairs["n_candidates"] = group["ledger_id"].transform("size")
    pairs["amount_diff_rank"] = group["amount_abs_diff"].rank(method="min")
    return pairs


def build_candidates(statement: pd.DataFrame, ledger: pd.DataFrame, date_window: int = 4,
                     min_ratio: float = 0.2, max_ratio: float = 1.05) -> pd.DataFrame:
    """Candidate pairs with features, plus a 0/1 label when the answer key exists."""
    pairs = block_pairs(statement, ledger, date_window, min_ratio, max_ratio)
    pairs = add_features(pairs, statement, ledger)
    if "true_ledger_id" in statement.columns:
        pairs = pairs.merge(statement[["stmt_id", "true_ledger_id"]], on="stmt_id", how="left")
        pairs["label"] = (pairs["ledger_id"] == pairs["true_ledger_id"]).astype(int)
    return pairs
```

Why the cross-join trick works: each bank line is copied once per day offset (-4 to +4), and then joined to ledger entries on that exact date. That is a fast equality join instead of a slow loop.

**Run a quick look** in a Python shell (`python` at the prompt):

```python
from src.config import load_config, load_ledger, load_statement, project_path
from src.candidates import build_candidates, FEATURE_COLS

cfg = load_config()
ledger = load_ledger(project_path(cfg, "ledger"))
statement = load_statement(project_path(cfg, "statement"))
cands = build_candidates(statement, ledger, **cfg["candidates"])
print(len(cands), cands["label"].sum())
print(cands.loc[cands["label"] == 1, FEATURE_COLS].describe().round(2).T[["mean", "min", "max"]])
```

**You should see something like:**

```text
521384 4970
                    mean    min     max
amount_abs_diff   185.41   0.00  48210.33
amount_ratio        0.95   0.30     1.00
date_diff_days      1.50   0.00     3.00
name_token_set     91.22  52.00   100.00
...
```

About half a million candidates, of which about 4,970 are true pairs (one per matchable bank line). **Quick check:** the count of label-1 rows should equal the number of statement lines with a `true_ledger_id`. If it is lower, your blocking is too strict.

```bat
git add .
git commit -m "Phase 3: candidate pairs with fuzzy and numeric features"
```

---

## Phase 4 — Train a LightGBM classifier to score pairs; pick best match per line

**What and why.** LightGBM is a gradient-boosted tree model: it builds many small decision trees, each fixing the previous ones' mistakes. It is fast on half a million rows and handles features on very different scales without scaling.

**The split matters.** All candidates of one bank line must stay together, in train or in test. Otherwise the model sees the answer for a line during training and you fool yourself. `GroupShuffleSplit` with `groups=stmt_id` does exactly this. You save the training line ids inside the model file so evaluation uses only unseen lines.

**File: `src/train.py`**

```python
"""Train a LightGBM pair scorer and save it with its metadata."""
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from src.candidates import FEATURE_COLS, build_candidates
from src.config import load_config, load_ledger, load_statement, project_path


def fit_model(train_df: pd.DataFrame, seed: int, n_estimators: int = 300,
              learning_rate: float = 0.05) -> LGBMClassifier:
    model = LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=31,
        random_state=seed,
        verbose=-1,
    )
    model.fit(train_df[FEATURE_COLS], train_df["label"])
    return model


def main() -> None:
    cfg = load_config()
    ledger = load_ledger(project_path(cfg, "ledger"))
    statement = load_statement(project_path(cfg, "statement"))

    cands = build_candidates(statement, ledger, **cfg["candidates"])
    matchable = statement["true_ledger_id"].notna().sum()
    found = cands.groupby("stmt_id")["label"].max().sum()
    print(f"Candidates: {len(cands):,}  positives: {cands['label'].sum():,}")
    print(f"Candidate recall (true pair survived blocking): {found / matchable:.1%}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=cfg["model"]["test_size"],
                                 random_state=cfg["seed"])
    train_idx, test_idx = next(splitter.split(cands, groups=cands["stmt_id"]))
    train_df, test_df = cands.iloc[train_idx], cands.iloc[test_idx]

    model = fit_model(train_df, cfg["seed"], cfg["model"]["n_estimators"],
                      cfg["model"]["learning_rate"])
    proba = model.predict_proba(test_df[FEATURE_COLS])[:, 1]
    print(f"Test ROC-AUC:           {roc_auc_score(test_df['label'], proba):.4f}")
    print(f"Test average precision: {average_precision_score(test_df['label'], proba):.4f}")

    importance = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    print(importance.sort_values(ascending=False).to_string())

    bundle = {
        "model": model,
        "features": FEATURE_COLS,
        "train_stmt_ids": sorted(train_df["stmt_id"].unique()),
    }
    model_path = project_path(cfg, "model")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
```

Saving a **bundle** (a dict with the model, the feature list and the training ids) is safer than saving the bare model: whoever loads it knows exactly which columns to pass in.

Now the code that uses the model to pick one match per bank line.

**File: `src/match.py`**

```python
"""Score candidates with the trained model and pick the best ledger entry per line."""
from pathlib import Path

import joblib
import pandas as pd

from src.candidates import build_candidates
from src.config import load_config, load_ledger, load_statement, project_path


def load_model(path: Path) -> dict:
    return joblib.load(path)


def score_candidates(cands: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    cands = cands.copy()
    if cands.empty:
        cands["score"] = pd.Series(dtype=float)
        return cands
    cands["score"] = bundle["model"].predict_proba(cands[bundle["features"]])[:, 1]
    return cands


def pick_best(scored: pd.DataFrame) -> pd.DataFrame:
    """Highest-scoring candidate for each statement line."""
    return scored.sort_values("score", ascending=False).drop_duplicates("stmt_id")


def match_statement(statement: pd.DataFrame, ledger: pd.DataFrame, bundle: dict,
                    cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    cands = build_candidates(statement, ledger, **cfg["candidates"])
    scored = score_candidates(cands, bundle)
    best = pick_best(scored)[["stmt_id", "ledger_id", "score"]]
    out = statement[["stmt_id"]].merge(best, on="stmt_id", how="left")
    out["pred_ledger_id"] = out["ledger_id"].where(out["score"] >= cfg["model"]["threshold"])
    return out[["stmt_id", "pred_ledger_id", "score"]], scored


def main() -> None:
    cfg = load_config()
    ledger = load_ledger(project_path(cfg, "ledger"))
    statement = load_statement(project_path(cfg, "statement"))
    bundle = load_model(project_path(cfg, "model"))
    matches, _ = match_statement(statement, ledger, bundle, cfg)

    reports = project_path(cfg, "reports")
    reports.mkdir(parents=True, exist_ok=True)
    matches.to_csv(reports / "matches.csv", index=False)
    print(f"Matched {matches['pred_ledger_id'].notna().sum():,} of {len(matches):,} lines")
    print(f"Saved {reports / 'matches.csv'}")


if __name__ == "__main__":
    main()
```

Note one design choice: two bank lines may point at the same ledger entry. That is deliberate, because split payments really do that.

**Run it:**

```bat
python -m src.train
python -m src.match
```

**You should see something like:**

```text
Candidates: 521,384  positives: 4,970
Candidate recall (true pair survived blocking): 100.0%
Test ROC-AUC:           0.9987
Test average precision: 0.9712
name_token_set      1835
amount_abs_diff     1702
date_diff_days      1410
...
Saved model to D:\recon-matcher\models\ranker.joblib
Matched 4,942 of 5,206 lines
```

**Do not celebrate ROC-AUC.** With one positive per hundred candidates, AUC is almost always near 1. Average precision and, more importantly, the line-level precision in the next phase are what count.

```bat
git add .
git commit -m "Phase 4: LightGBM pair scorer and best-match selection"
```

---

## Phase 5 — Measure match rate and precision vs the rule baseline

**What and why.** Compare both methods on the **same held-out bank lines** (lines not used in training). Report match rate, precision, recall, false matches and how each case type is handled. Finally convert the difference into hours saved, because managers think in hours, not F1.

**File: `src/evaluate.py`**

```python
"""Compare the rule baseline and the LightGBM ranker on held-out statement lines."""
import pandas as pd

from src.baseline import rule_match
from src.config import load_config, load_ledger, load_statement, project_path
from src.match import load_model, match_statement
from src.metrics import right_call_by_case, score_matches


def main() -> None:
    cfg = load_config()
    ledger = load_ledger(project_path(cfg, "ledger"))
    statement = load_statement(project_path(cfg, "statement"))
    bundle = load_model(project_path(cfg, "model"))

    test = statement[~statement["stmt_id"].isin(bundle["train_stmt_ids"])]
    test = test.reset_index(drop=True)
    print(f"Evaluating on {len(test):,} held-out statement lines\n")

    base = rule_match(ledger, test, cfg["baseline"]["window_days"])
    ranker, _ = match_statement(test, ledger, bundle, cfg)

    table = pd.DataFrame(
        [score_matches(base, test), score_matches(ranker, test)],
        index=["rule_baseline", "lightgbm_ranker"],
    )
    print(table.round(3).to_string(), "\n")

    by_case = pd.DataFrame(
        {
            "rule_baseline": right_call_by_case(base, test),
            "lightgbm_ranker": right_call_by_case(ranker, test),
        }
    )
    print("Share of right calls by case type")
    print(by_case.round(3).to_string(), "\n")

    minutes = cfg["business"]["minutes_per_manual_line"]
    manual_base = 1 - table.loc["rule_baseline", "match_rate"]
    manual_ranker = 1 - table.loc["lightgbm_ranker", "match_rate"]
    saved = (manual_base - manual_ranker) * 1000 * minutes / 60
    print(f"Lines left for manual work per 1,000: baseline {manual_base * 1000:.0f}, "
          f"ranker {manual_ranker * 1000:.0f}")
    print(f"Time saved per 1,000 lines at {minutes} min each: {saved:.1f} hours")

    reports = project_path(cfg, "reports")
    reports.mkdir(parents=True, exist_ok=True)
    table.to_csv(reports / "metrics.csv")
    by_case.to_csv(reports / "metrics_by_case.csv")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python -m src.evaluate
```

**You should see something like** (your numbers will differ a little):

```text
Evaluating on 1,727 held-out statement lines

                 lines  match_rate  precision  recall  false_matches
rule_baseline     1727       0.834      0.903   0.782            140
lightgbm_ranker   1727       0.951      0.986   0.976             23

Share of right calls by case type
           rule_baseline  lightgbm_ranker
case
bank_only          0.970            0.960
exact              0.880            0.990
fee                0.000            0.960
split              0.000            0.930

Lines left for manual work per 1,000: baseline 166, ranker 49
Time saved per 1,000 lines at 2 min each: 3.9 hours
```

**How to read it:** precision up from about 90% to about 99% means far fewer wrong postings to fix later. The model handles splits and fees that the rule cannot see at all.

**Quick check:** try `threshold: 0.8` in the config and re-run `python -m src.evaluate` (no retraining needed). Precision should rise and match rate fall. That trade-off is a business decision; write down which threshold you would recommend and why.

```bat
git add .
git commit -m "Phase 5: evaluation of ranker vs rule baseline"
```

---

## Phase 6 — Flag unmatched items with reasons; serve via FastAPI

**What and why.** A reconciliation tool is judged by what it does with leftovers. An analyst needs to know *why* an item is open: is it a bank charge, a possible split, or just a weak match? Then you wrap everything in a web API so other systems can call it, add tests, a Docker image, and CI.

### 6a — Reasons for unmatched items

**File: `src/explain.py`**

```python
"""Explain why a statement line or ledger entry is still unmatched."""
import re

import pandas as pd

from src.config import load_config, load_ledger, load_statement, project_path
from src.match import load_model, match_statement, pick_best

CHARGE_WORDS = {"CHARGE", "CHARGES", "FEE", "GST", "INTEREST", "SMS", "ATM"}


def reason_for_line(narration: str, best: pd.Series | None, threshold: float) -> str:
    """One plain-English reason, checked in a fixed order."""
    if best is not None and best["score"] >= threshold:
        return f"Matched to {best['ledger_id']} (score {best['score']:.2f})"
    words = set(re.findall(r"[A-Z]+", narration.upper()))
    if words & CHARGE_WORDS:
        return "Bank charge or interest: post a journal entry, no ledger entry expected"
    if best is None:
        return "No ledger entry within the date window and amount range"
    if best["amount_ratio"] < 0.95 and best["name_token_set"] >= 80:
        return (f"Possible split payment: amount is {best['amount_ratio']:.0%} "
                f"of ledger entry {best['ledger_id']}")
    return f"Low confidence: best candidate {best['ledger_id']} scored only {best['score']:.2f}"


def explain_unmatched(statement: pd.DataFrame, matches: pd.DataFrame, scored: pd.DataFrame,
                      threshold: float) -> pd.DataFrame:
    best = pick_best(scored).set_index("stmt_id")
    open_lines = statement.merge(matches, on="stmt_id", how="left")
    open_lines = open_lines[open_lines["pred_ledger_id"].isna()].copy()
    reasons = []
    for row in open_lines.itertuples(index=False):
        candidate = best.loc[row.stmt_id] if row.stmt_id in best.index else None
        reasons.append(reason_for_line(row.narration, candidate, threshold))
    open_lines["reason"] = reasons
    return open_lines[["stmt_id", "date", "amount", "narration", "score", "reason"]]


def unmatched_ledger(ledger: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    used = set(matches["pred_ledger_id"].dropna())
    open_entries = ledger[~ledger["ledger_id"].isin(used)].copy()
    open_entries["reason"] = "No bank line yet: uncleared payment, timing difference or missing"
    return open_entries


def main() -> None:
    cfg = load_config()
    ledger = load_ledger(project_path(cfg, "ledger"))
    statement = load_statement(project_path(cfg, "statement"))
    bundle = load_model(project_path(cfg, "model"))
    matches, scored = match_statement(statement, ledger, bundle, cfg)

    open_lines = explain_unmatched(statement, matches, scored, cfg["model"]["threshold"])
    open_entries = unmatched_ledger(ledger, matches)

    reports = project_path(cfg, "reports")
    reports.mkdir(parents=True, exist_ok=True)
    open_lines.to_csv(reports / "unmatched_statement.csv", index=False)
    open_entries.to_csv(reports / "unmatched_ledger.csv", index=False)

    category = open_lines["reason"].str.extract(r"^([A-Za-z ]+)")[0].str.strip().rename("reason")
    print(f"Open bank lines: {len(open_lines):,}")
    print(category.value_counts().to_string())
    print(f"Open ledger entries: {len(open_entries):,}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python -m src.explain
```

**You should see something like:**

```text
Open bank lines: 264
reason
Bank charge or interest     150
Possible split payment       52
Low confidence               44
No ledger entry within the date window and amount range  18
Open ledger entries: 231
```

**Quick check:** open `reports\unmatched_ledger.csv`. Most rows should be the ~4% of ledger entries the generator never sent to the bank. That is exactly what a real "uncleared items" list looks like.

### 6b — The FastAPI service

**What and why.** FastAPI turns Python functions into web endpoints. pydantic models describe the request and response shapes, validate input (for example, `amount` must be positive) and generate interactive docs at `/docs` automatically. The **lifespan** function runs once at startup: it loads the ledger and model into memory so each request is fast. Two environment variables let tests point the app at tiny files.

**File: `api/main.py`**

```python
"""FastAPI service: match bank statement lines to ledger entries."""
import datetime as dt
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.candidates import build_candidates
from src.config import load_config, load_ledger, project_path
from src.explain import reason_for_line
from src.match import load_model, score_candidates

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    ledger_path = Path(os.getenv("RECON_LEDGER_PATH", str(project_path(cfg, "ledger"))))
    model_path = Path(os.getenv("RECON_MODEL_PATH", str(project_path(cfg, "model"))))
    STATE["cfg"] = cfg
    STATE["ledger"] = load_ledger(ledger_path)
    STATE["bundle"] = load_model(model_path)
    yield
    STATE.clear()


app = FastAPI(title="Recon Matcher", version="1.0.0", lifespan=lifespan)


class StatementLine(BaseModel):
    stmt_id: str = Field(default="line-1", min_length=1, max_length=50)
    date: dt.date
    amount: float = Field(gt=0, description="Bank line amount in rupees")
    narration: str = Field(min_length=1, max_length=200)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "stmt_id": "S00017",
                    "date": "2025-03-14",
                    "amount": 15230.5,
                    "narration": "NEFT/INV482913/SHARMA RAO AND IYER",
                }
            ]
        }
    }


class Candidate(BaseModel):
    ledger_id: str
    date: dt.date
    amount: float
    counterparty: str
    score: float


class MatchResult(BaseModel):
    stmt_id: str
    decision: str  # "matched", "review" or "unmatched"
    ledger_id: str | None = None
    score: float | None = None
    reason: str
    candidates: list[Candidate]


class ReconcileRequest(BaseModel):
    lines: list[StatementLine] = Field(min_length=1, max_length=5000)


class ReconcileResponse(BaseModel):
    total: int
    matched: int
    review: int
    unmatched: int
    results: list[MatchResult]


def decide(score: float | None, cfg: dict) -> str:
    if score is not None and score >= cfg["model"]["threshold"]:
        return "matched"
    if score is not None and score >= cfg["model"]["review_threshold"]:
        return "review"
    return "unmatched"


def match_lines(lines: list[StatementLine]) -> list[MatchResult]:
    cfg = STATE["cfg"]
    statement = pd.DataFrame([line.model_dump() for line in lines])
    statement["date"] = pd.to_datetime(statement["date"])
    cands = build_candidates(statement, STATE["ledger"], **cfg["candidates"])
    scored = score_candidates(cands, STATE["bundle"])

    results = []
    for line in lines:
        top = scored[scored["stmt_id"] == line.stmt_id].nlargest(3, "score")
        best = top.iloc[0] if not top.empty else None
        best_score = float(best["score"]) if best is not None else None
        decision = decide(best_score, cfg)
        candidates = [
            Candidate(
                ledger_id=row.ledger_id,
                date=row.led_date.date(),
                amount=float(row.led_amount),
                counterparty=row.counterparty,
                score=round(float(row.score), 4),
            )
            for row in top.itertuples(index=False)
        ]
        results.append(
            MatchResult(
                stmt_id=line.stmt_id,
                decision=decision,
                ledger_id=best["ledger_id"] if decision == "matched" else None,
                score=round(best_score, 4) if best_score is not None else None,
                reason=reason_for_line(line.narration, best, cfg["model"]["threshold"]),
                candidates=candidates,
            )
        )
    return results


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "ledger_rows": len(STATE["ledger"]),
        "features": STATE["bundle"]["features"],
    }


@app.post("/match", response_model=MatchResult)
def match(line: StatementLine) -> MatchResult:
    return match_lines([line])[0]


@app.post("/reconcile", response_model=ReconcileResponse)
def reconcile(request: ReconcileRequest) -> ReconcileResponse:
    ids = [line.stmt_id for line in request.lines]
    if len(ids) != len(set(ids)):
        raise HTTPException(status_code=422, detail="stmt_id values must be unique")
    results = match_lines(request.lines)
    counts = {k: sum(r.decision == k for r in results) for k in ("matched", "review", "unmatched")}
    return ReconcileResponse(total=len(results), results=results, **counts)
```

Three decisions instead of two is realistic: high scores auto-post, middle scores go to a human queue, low scores stay open.

**Create `sample_line.json`** in the repo root. Copy a real line from `data\statement.csv` (any `exact` row) so you get a match:

```json
{
  "stmt_id": "S00017",
  "date": "2025-03-14",
  "amount": 15230.5,
  "narration": "NEFT/INV482913/SHARMA RAO AND IYER"
}
```

**Run the API:**

```bat
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs in your browser, click **POST /match > Try it out**, paste the JSON and click **Execute**. Or from a second cmd window (Windows 11 ships `curl`):

```bat
curl -X POST http://127.0.0.1:8000/match -H "Content-Type: application/json" -d @sample_line.json
```

**You should see something like** the JSON at the top of this tutorial: `"decision": "matched"`, a ledger id and up to three candidates sorted by score. Take a screenshot of the `/docs` page for your README.

### 6c — Tests

**What and why.** Tests prove the code still works after every change, and CI runs them for you. These tests create their own tiny dataset (300 ledger entries) and train a tiny model, so they never need your `data/` folder. A **fixture** is a pytest function that prepares something (data, a client) and hands it to the tests that ask for it by name.

**File: `tests/conftest.py`**

```python
import joblib
import pytest
from fastapi.testclient import TestClient

from src.candidates import FEATURE_COLS, build_candidates
from src.config import load_config
from src.generate_data import generate
from src.train import fit_model


@pytest.fixture(scope="session")
def cfg():
    config = load_config()
    config["data"]["n_ledger"] = 300
    return config


@pytest.fixture(scope="session")
def tiny_data(cfg):
    return generate(cfg)


@pytest.fixture(scope="session")
def tiny_candidates(cfg, tiny_data):
    ledger, statement = tiny_data
    return build_candidates(statement, ledger, **cfg["candidates"])


@pytest.fixture(scope="module")
def client(cfg, tiny_data, tiny_candidates, tmp_path_factory):
    ledger, _ = tiny_data
    folder = tmp_path_factory.mktemp("api")
    ledger_path = folder / "ledger.csv"
    model_path = folder / "ranker.joblib"
    ledger.to_csv(ledger_path, index=False)
    model = fit_model(tiny_candidates, seed=cfg["seed"], n_estimators=50)
    joblib.dump({"model": model, "features": FEATURE_COLS, "train_stmt_ids": []}, model_path)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RECON_LEDGER_PATH", str(ledger_path))
        mp.setenv("RECON_MODEL_PATH", str(model_path))
        from api.main import app

        with TestClient(app) as test_client:  # "with" runs the lifespan startup
            yield test_client
```

**File: `tests/test_generate.py`**

```python
import numpy as np
import pandas as pd

from src.generate_data import generate

LEDGER_COLUMNS = ["ledger_id", "date", "amount", "counterparty", "reference", "narration"]


def test_ledger_shape_and_ids(cfg, tiny_data):
    ledger, _ = tiny_data
    assert len(ledger) == cfg["data"]["n_ledger"]
    assert list(ledger.columns) == LEDGER_COLUMNS
    assert ledger["ledger_id"].is_unique
    assert (ledger["amount"] > 0).all()


def test_statement_links_to_ledger(tiny_data):
    ledger, statement = tiny_data
    assert statement["stmt_id"].is_unique
    assert statement["true_ledger_id"].dropna().isin(ledger["ledger_id"]).all()
    bank_only = statement[statement["case"] == "bank_only"]
    assert bank_only["true_ledger_id"].isna().all()


def test_split_parts_add_up(tiny_data):
    ledger, statement = tiny_data
    splits = statement[statement["case"] == "split"]
    totals = splits.groupby("true_ledger_id")["amount"].sum()
    expected = ledger.set_index("ledger_id").loc[totals.index, "amount"]
    assert np.allclose(totals.to_numpy(), expected.to_numpy(), atol=0.01)


def test_generator_is_reproducible(cfg):
    first, _ = generate(cfg)
    second, _ = generate(cfg)
    pd.testing.assert_frame_equal(first, second)
```

**File: `tests/test_features.py`**

```python
import pandas as pd

from src.baseline import rule_match
from src.candidates import FEATURE_COLS


def test_feature_ranges(cfg, tiny_candidates):
    c = tiny_candidates
    assert c["date_diff_days"].abs().max() <= cfg["candidates"]["date_window"]
    ratio_ok = c["amount_ratio"].between(cfg["candidates"]["min_ratio"],
                                         cfg["candidates"]["max_ratio"])
    assert ratio_ok.all()
    for col in ["name_token_set", "name_partial"]:
        assert c[col].between(0, 100).all()
    assert set(c["ref_in_narration"].unique()) <= {0, 1}
    assert not c[FEATURE_COLS].isna().any().any()


def test_true_pair_survives_blocking(tiny_data, tiny_candidates):
    _, statement = tiny_data
    matchable = statement["true_ledger_id"].notna().sum()
    found = tiny_candidates.groupby("stmt_id")["label"].max().sum()
    assert found / matchable >= 0.95


def test_rule_baseline_prefers_closest_date():
    ledger = pd.DataFrame(
        {
            "ledger_id": ["L1", "L2"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-10"]),
            "amount": [100.0, 100.0],
        }
    )
    statement = pd.DataFrame(
        {
            "stmt_id": ["S1"],
            "date": pd.to_datetime(["2025-01-11"]),
            "amount": [100.0],
            "narration": ["NEFT/TEST"],
        }
    )
    pred = rule_match(ledger, statement, window_days=3)
    assert pred.loc[0, "pred_ledger_id"] == "L2"
```

**File: `tests/test_api.py`**

```python
def _payload(row) -> dict:
    return {
        "stmt_id": row["stmt_id"],
        "date": row["date"].date().isoformat(),
        "amount": float(row["amount"]),
        "narration": row["narration"],
    }


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_match_returns_sorted_top_three(client, tiny_data):
    _, statement = tiny_data
    row = statement[statement["case"] == "exact"].iloc[0]
    response = client.post("/match", json=_payload(row))
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] in {"matched", "review", "unmatched"}
    assert len(body["candidates"]) <= 3
    scores = [c["score"] for c in body["candidates"]]
    assert scores == sorted(scores, reverse=True)


def test_reconcile_counts_add_up(client, tiny_data):
    _, statement = tiny_data
    lines = [_payload(row) for _, row in statement.head(20).iterrows()]
    body = client.post("/reconcile", json={"lines": lines}).json()
    assert body["total"] == 20
    assert body["matched"] + body["review"] + body["unmatched"] == 20


def test_rejects_negative_amount(client):
    bad = {"date": "2025-03-14", "amount": -5, "narration": "NEFT/X"}
    assert client.post("/match", json=bad).status_code == 422


def test_rejects_duplicate_ids(client):
    line = {"stmt_id": "A", "date": "2025-03-14", "amount": 10, "narration": "NEFT/X"}
    assert client.post("/reconcile", json={"lines": [line, line]}).status_code == 422
```

**Run tests and the linter:**

```bat
ruff check .
pytest -q
```

**You should see something like:**

```text
All checks passed!
............                                                             [100%]
12 passed in 9.84s
```

If ruff complains, `ruff check . --fix` fixes most issues (unused imports, for example) automatically.

### 6d — Docker

**What and why.** Docker packages your code, Python and every library into one **image** that runs the same on any machine. A **container** is a running copy of an image. On Windows you need **Docker Desktop** with the **WSL 2** backend (Windows Subsystem for Linux): install Docker Desktop from docker.com, accept the WSL 2 option during setup, restart, and check with `docker --version`.

Because data and the model are git-ignored, the image **builds them itself** with your seeded scripts. That way the image works from a fresh clone, in CI or on a hosting service.

**File: `Dockerfile`**

```dockerfile
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime, which the slim image does not include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY api/ api/

# rebuild the synthetic data and the model inside the image (seeded, so reproducible)
RUN python -m src.generate_data && python -m src.train

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

`${PORT:-8000}` means "use the PORT environment variable if the host sets one, otherwise 8000". Hosting services such as Render set `PORT` for you.

**File: `.dockerignore`** (keeps the image small and secrets out)

```text
.venv/
venv*/
.git/
.env
data/
models/
reports/
__pycache__/
.pytest_cache/
.ruff_cache/
```

**Build and run:**

```bat
docker build -t recon-matcher .
docker run --rm -p 8000:8000 recon-matcher
```

Open http://127.0.0.1:8000/docs again; it is now served from the container. `-p 8000:8000` connects port 8000 on your PC to port 8000 inside the container. Stop it with `Ctrl+C`.

### 6e — GitHub Actions CI

**What and why.** CI (continuous integration) runs ruff and pytest on GitHub's servers every time you push. A green tick on your repo tells a recruiter the code actually works.

**File: `.github/workflows/ci.yml`**

```yaml
name: ci

on:
  push:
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
      - name: Install dependencies
        run: pip install -r requirements.txt -r requirements-dev.txt
      - name: Lint
        run: ruff check .
      - name: Test
        run: pytest -q
```

Push and check the **Actions** tab on GitHub:

```bat
git add .
git commit -m "Phase 6: unmatched reasons, FastAPI service, tests, Docker and CI"
git push
```

### 6f — Optional: deploy to Render

1. Sign in at https://render.com with GitHub.
2. **New > Web Service**, pick the `recon-matcher` repo. Render detects the `Dockerfile`.
3. Choose the free instance type and click **Create Web Service**. The first build takes a few minutes because it trains the model.
4. When it shows **Live**, open `https://<your-service>.onrender.com/docs`. Put this URL at the top of your README.

The free tier sleeps when idle, so the first request after a while is slow. Say so in your README so a recruiter is not surprised.

---

## Phase 7 — README explaining the business value with numbers

**What and why.** Recruiters and hiring managers read the first screen of your README and nothing else. Lead with the problem and the numbers from `reports\metrics.csv`, not with the tech stack. Replace every `<...>` below with your own results.

**File: `README.md` (in the `recon-matcher` repo)**

````markdown
# Smart bank reconciliation matcher

Matches bank statement lines to ledger entries using fuzzy text features and a LightGBM
ranker, explains every unmatched item, and serves results through a FastAPI API.
All data is synthetic (Faker); no real bank or company data is used.

**Live API:** <https://your-service.onrender.com/docs>  |  **Demo video:** <link>

## Why it matters
Finance teams reconcile thousands of bank lines a month. Simple rules (same amount,
date within 3 days) miss split payments and fee deductions and mis-match repeated
round amounts, so analysts check hundreds of lines by hand.

## Results (held-out lines, see reports/metrics.csv)
| Method | Match rate | Precision | Recall | Wrong matches |
| --- | --- | --- | --- | --- |
| Rule: exact amount + 3-day window | <0.83> | <0.90> | <0.78> | <140> |
| LightGBM ranker | <0.95> | <0.99> | <0.98> | <23> |

- Manual work drops from <166> to <49> lines per 1,000, about <3.9> hours saved per
  1,000 lines at 2 minutes per line.
- Handles split payments (<93%>) and fee deductions (<96%>) that the rule cannot match.
- Every open item gets a reason: bank charge, possible split, low confidence, or no candidate.

## How it works
<paste the architecture Mermaid diagram>

1. Generate 5,000 ledger entries and a noisy statement (typos, date shifts, splits, fees).
2. Block to plausible pairs (+/- 4 days, amount ratio 0.2-1.05).
3. Features: amount and date differences, rapidfuzz name similarity, invoice number found.
4. LightGBM scores pairs; the best pair above the threshold is the match.

## Run it
```bat
py -3.12 -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
python -m src.generate_data && python -m src.train && python -m src.evaluate
uvicorn api.main:app --reload
```
Or with Docker: `docker build -t recon-matcher . && docker run -p 8000:8000 recon-matcher`

## API
`POST /match` one line -> decision, matched ledger id, top 3 candidates, reason.
`POST /reconcile` many lines -> counts plus per-line results.  `GET /health`.

<screenshot of /docs>

## Limitations and next steps
Synthetic noise is simpler than real bank data; many-to-many matching is not handled;
thresholds should be set with the finance team's cost of a wrong match.
````

```bat
git add README.md
git commit -m "Phase 7: README with business value and results"
git push
```

---

## Run the whole thing (from a fresh clone)

```bat
cd /d D:\recon-matcher
.venv\Scripts\activate
python -m src.generate_data
python -m src.baseline
python -m src.train
python -m src.match
python -m src.evaluate
python -m src.explain
ruff check .
pytest -q
uvicorn api.main:app --reload
```

To regenerate data on another machine, just run the first command: the seed in `configs\config.yaml` gives you the same data every time.

---

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'src'` | You ran `python src\train.py` or ran from the wrong folder | `cd /d D:\recon-matcher` and use `python -m src.train` |
| `'py' is not recognized` | Python launcher not installed | Use the full path, e.g. `C:\Users\<you>\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv` |
| `.venv\Scripts\activate` does nothing in PowerShell | Script execution policy blocks it | Use cmd, or run `.venv\Scripts\Activate.ps1` after `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `FileNotFoundError: data\ledger.csv` | Data is git-ignored and was not generated | `python -m src.generate_data` |
| `FileNotFoundError: models\ranker.joblib` when starting the API | Model not trained yet | `python -m src.train` |
| `MemoryError` while building candidates | Blocking too loose | Lower `date_window` or raise `min_ratio` in the config |
| Candidate recall below 100% | Blocking removes true pairs | Make `date_window` at least `max_date_shift`; keep `min_ratio` below 0.3 |
| `OSError: libgomp.so.1` inside Docker | slim image lacks OpenMP | Keep the `apt-get install libgomp1` line in the Dockerfile |
| `docker: error during connect` | Docker Desktop not running or WSL 2 missing | Start Docker Desktop; run `wsl --install` in an admin terminal and restart |
| `Bind for 0.0.0.0:8000 failed: port is already allocated` | uvicorn still running on 8000 | Stop it, or use `docker run -p 8001:8000 ...` |
| `curl` JSON errors in cmd | cmd quoting of inline JSON | Use `-d @sample_line.json` or the `/docs` page |
| CI fails on `ruff check` but works locally | Different ruff version | Run `pip install -U ruff` and `ruff check . --fix` locally, then push |
| `422 Unprocessable Entity` | Request does not match the pydantic schema | Read the `detail` field: usually a wrong date format (`YYYY-MM-DD`) or a non-positive amount |

---

## Stretch goals

1. **True ranking objective.** Swap `LGBMClassifier` for `LGBMRanker` with `group` sizes per statement line, and compare precision at rank 1.
2. **Split-payment matcher.** For lines flagged "Possible split payment", search pairs of open bank lines whose amounts sum to one ledger amount.
3. **One-to-one assignment.** Use `scipy.optimize.linear_sum_assignment` on scores so each ledger entry is used once (except confirmed splits).
4. **Explainability.** Add SHAP values per match to the API response so an auditor sees why a pair scored high.
5. **Human review UI.** A small Streamlit page that lists "review" items and lets you accept or reject them, saving the decisions as new training labels.

---

## Polish for recruiters

**Demo video (2 minutes).** Record with the Windows Snipping Tool (screen recording) or OBS Studio:

1. 15 s: the problem, in one sentence, with the results table on screen.
2. 45 s: `/docs` page, post one clean line (matched) and one bank charge (unmatched with reason).
3. 30 s: `python -m src.evaluate` output, point at precision and hours saved.
4. 30 s: repo tour: `src/`, tests, green CI tick, Dockerfile.

Upload as an unlisted YouTube video or to Loom and link it at the top of the README.

**Checklist before you share the link:**

- [ ] README first screen shows the problem, live URL, demo link and the results table
- [ ] CI badge is green
- [ ] No data, model or `.env` files in the repo
- [ ] "Synthetic data only" stated clearly
- [ ] Repo description and topics set on GitHub (fintech, reconciliation, lightgbm, fastapi)

**Resume bullets** (put in your real numbers):

- Built a bank reconciliation matcher (Python, rapidfuzz, LightGBM, FastAPI) that raised automatic match precision from <90%> to <99%> versus an exact-amount rule on synthetic data, cutting manual review from <166> to <49> lines per 1,000.
- Designed blocking and fuzzy-text features to handle typos, date shifts, split payments and fee deductions; explained every unmatched item with rule-based reasons for analysts.
- Shipped as a Dockerised FastAPI service with pytest tests and GitHub Actions CI, deployed on Render with a live demo.

**Interview talking points:** why precision matters more than recall in finance; why the group split by statement line prevents leakage; why ROC-AUC was misleading here; how you would adapt the system to real bank formats (MT940, CSV exports) safely.
