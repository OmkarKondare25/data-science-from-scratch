# Project 4 — Support ticket classifier and router

**Role it targets:** ML / NLP engineer. **Plan weeks:** 18–19.

**Pitch:** a fine-tuned transformer that tags and routes customer messages, with a baseline comparison.

You will build `ticket-router`: a system that reads a customer support message ("I was charged twice for my order"), predicts its **intent** (one of 27, such as `payment_issue` or `track_order`), maps the intent to a **category**, and routes the ticket to a **team** (billing, logistics, accounts...). Messages the model is unsure about go to a human triage queue. You will compare a TF-IDF baseline with a fine-tuned DistilBERT, analyse its mistakes, publish the model on the Hugging Face Hub, and deploy a live Gradio demo on Hugging Face Spaces.

**What the finished project looks like:**

```text
Customer message:  "I was charged twice for my last order, can you help?"

Top intents                 Routing decision
payment_issue    0.97       {"intent": "payment_issue", "confidence": 0.97,
check_invoice    0.01        "category": "PAYMENT", "team": "billing_team",
get_refund       0.01        "needs_human": false, "reason": "intent -> category -> team"}
```

```text
model          accuracy  macro_f1
tfidf_logreg     0.9862    0.9860
distilbert       0.9958    0.9957
```

**Stack:** Python 3.12, pandas, scikit-learn, Hugging Face `datasets` and `transformers`, PyTorch, Gradio, Hugging Face Hub and Spaces, pytest, ruff, Docker, GitHub Actions.

**Time estimate:** 20–30 hours over two weeks.

**Background reading:** [Part 8 NLP study guide](../../08-nlp/RESOURCES.md), [Part 10 Transformers study guide](../../10-transformers/RESOURCES.md), and the mini projects [w18 IMDB sentiment](../../08-nlp/practice/w18-imdb-sentiment/README.md) and [w19 Fine-tune DistilBERT](../../10-transformers/practice/w19-distilbert-finetune/README.md). This project reuses their patterns.

**Course tutorial to keep open:** [Hugging Face course — fine-tuning a pretrained model](https://huggingface.co/learn).

---

## Contents

0. [Phase 0 — Set up the repo](#phase-0--set-up-the-repo)
1. [Phase 1 — Explore intents and class balance](#phase-1--explore-intents-and-class-balance)
2. [Phase 2 — TF-IDF + logistic regression baseline](#phase-2--tf-idf--logistic-regression-baseline)
3. [Phase 3 — Fine-tune DistilBERT; compare F1 per class](#phase-3--fine-tune-distilbert-compare-f1-per-class)
4. [Phase 4 — Error analysis on 20 misclassified tickets](#phase-4--error-analysis-on-20-misclassified-tickets)
5. [Phase 5 — Gradio demo on HF Spaces; model on the Hub](#phase-5--gradio-demo-on-hf-spaces-model-on-the-hub)
6. [Phase 6 — Docker and CI](#phase-6--docker-and-ci)
7. [Polish for recruiters](#polish-for-recruiters)

---

## Architecture

```mermaid
flowchart LR
    subgraph DATA["Data (Phase 1)"]
        HF["Bitext dataset<br/>Hugging Face Hub"] --> PREP["data.py<br/>clean, de-duplicate,<br/>stratified 80/10/10 split"]
        PREP --> SPLITS["data/processed/<br/>train, val, test CSV"]
        PREP --> MAP["configs/<br/>intent_to_category.json"]
    end
    subgraph TRAIN["Models (Phases 2-3)"]
        SPLITS --> BASE["baseline.py<br/>TF-IDF + LogReg (laptop)"]
        SPLITS --> FT["finetune.py<br/>DistilBERT + Trainer (Colab GPU)"]
        BASE --> REP["reports/<br/>metrics, predictions,<br/>comparison, error analysis"]
        FT --> REP
        FT --> HUB["Hugging Face Hub<br/>model repo"]
    end
    subgraph SERVE["Serving (Phase 5)"]
        USER["Customer message"] --> APP["app.py (Gradio)"]
        HUB --> APP
        APP --> ROUTE["routing.py<br/>intent to category to team,<br/>low confidence to human"]
        MAP --> ROUTE
        RJ["configs/routing.json"] --> ROUTE
        ROUTE --> OUT["Top intents +<br/>routing decision"]
    end
    APP -. "deployed to" .-> SPACE["Hugging Face Space<br/>public demo"]
```

The **routing rule** in detail:

```mermaid
flowchart TD
    A["Model output:<br/>intent + confidence"] --> B{"confidence below<br/>threshold (0.6)?"}
    B -- yes --> H["team = human_triage<br/>needs_human = true"]
    B -- no --> C["category = intent_to_category[intent]"]
    C --> D{"category has a team<br/>in routing.json?"}
    D -- yes --> T["team = category_to_team[category]"]
    D -- no --> G["team = general_support"]
```

---

## Final repo tree

```text
ticket-router/
├── .github/
│   └── workflows/
│       └── ci.yml                      Phase 6
├── .gitignore                          Phase 0
├── Dockerfile                          Phase 6
├── README.md                           Polish
├── pyproject.toml                      Phase 0
├── app/
│   ├── app.py                          Phase 5
│   └── requirements.txt                Phase 5
├── configs/
│   ├── intent_to_category.json         Phase 1 (generated)
│   └── routing.json                    Phase 5
├── data/                               git-ignored
│   └── processed/{train,val,test}.csv
├── models/                             git-ignored
│   ├── baseline.joblib
│   └── distilbert-intent/
├── notebooks/
│   └── finetune_colab.ipynb            Phase 3
├── reports/
│   ├── eda.md                          Phase 1
│   ├── metrics_baseline.json           Phase 2
│   ├── predictions_baseline.csv        Phase 2
│   ├── metrics_distilbert.json         Phase 3
│   ├── predictions_distilbert.csv      Phase 3
│   ├── comparison.md                   Phase 3
│   ├── error_analysis.csv              Phase 4
│   ├── error_analysis.md               Phase 4
│   └── figures/*.png
├── scripts/
│   ├── explore.py                      Phase 1
│   ├── compare.py                      Phase 3
│   ├── error_analysis.py               Phase 4
│   └── deploy_space.py                 Phase 5
├── src/
│   └── ticket_router/
│       ├── __init__.py                 Phase 0
│       ├── config.py                   Phase 1
│       ├── data.py                     Phase 1
│       ├── evaluate.py                 Phase 2
│       ├── baseline.py                 Phase 2
│       ├── finetune.py                 Phase 3
│       └── routing.py                  Phase 5
└── tests/
    ├── conftest.py                     Phase 2
    ├── test_data.py                    Phase 2
    ├── test_baseline.py                Phase 2
    └── test_routing.py                 Phase 5
```

Why this layout: code lives in an installable package under `src/` (so tests and scripts import it the same way), configuration is in plain JSON (no code change to re-route a category), and generated artefacts go to `reports/` (committed, small) or `data/` and `models/` (git-ignored, large).

---

## Phase 0 — Set up the repo

**Why its own repo.** Recruiters look at pinned repositories. A project with its own README, tests, CI badge and live demo link reads as real engineering work. Keep this tutorial in your learning repo; build the project in a new one.

### 0.1 Create the folder and GitHub repo

1. On GitHub: **+ > New repository**, name `ticket-router`, Public, **no** README, no .gitignore, no licence (you add them yourself). Click **Create repository**.
2. In cmd:

```bat
mkdir D:\Projects\ticket-router
cd /d D:\Projects\ticket-router
mkdir src\ticket_router tests scripts app configs notebooks reports\figures .github\workflows
git init -b main
```

### 0.2 `.gitignore`

**File:** `.gitignore`

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.ruff_cache/

# Environments and secrets
venv*/
.venv/
.env

# Data and models (re-created by the scripts; models live on the Hugging Face Hub)
data/
models/
*.joblib
*.pt
*.safetensors
*.bin

# Tools
.ipynb_checkpoints/
.vscode/
.idea/
flagged/
```

Note: unlike your learning repo, this one **does** commit the small CSV files in `reports/` (predictions and error analysis) because they are part of the evidence. Raw data stays out via `data/`.

### 0.3 `pyproject.toml`

This makes `src/ticket_router` an installable package. Core dependencies are light (so CI is fast); the heavy ML libraries are an optional extra.

**File:** `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "ticket-router"
version = "0.1.0"
description = "Support ticket intent classifier and router (TF-IDF baseline vs fine-tuned DistilBERT)"
requires-python = ">=3.10"
dependencies = [
    "pandas>=2.0",
    "scikit-learn>=1.5",
    "joblib>=1.3",
    "matplotlib>=3.8",
    "tabulate>=0.9",
]

[project.optional-dependencies]
ml = [
    "datasets>=2.19",
    "transformers>=4.44",
    "accelerate>=0.30",
    "torch>=2.2",
    "huggingface_hub>=0.23",
]
app = ["gradio>=4.0"]
dev = ["pytest>=8.0", "ruff>=0.5"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 120
target-version = "py310"
```

**File:** `src/ticket_router/__init__.py`

```python
"""Support ticket classifier and router."""
__version__ = "0.1.0"
```

### 0.4 Environment and install

Reuse your learning venv (simplest) or make a project venv. With the learning venv:

```bat
cd /d D:\Projects\ticket-router
"D:\Data Science\venv\Scripts\activate"
pip install -e ".[ml,app,dev]"
```

`-e` means *editable*: Python imports the package straight from `src/`, so your code changes apply without reinstalling. The `[ml,app,dev]` part installs all optional extras. On Windows, PyPI gives you the CPU build of PyTorch, which is all the laptop needs.

Check:

```bat
python -c "import ticket_router, transformers, gradio; print(ticket_router.__version__, transformers.__version__, gradio.__version__)"
```

You should see something like `0.1.0 4.47.1 5.9.1`.

### 0.5 First commit and push

```bat
git add .
git commit -m "Project skeleton: package layout, pyproject, gitignore"
git remote add origin https://github.com/<your-github-username>/ticket-router.git
git push -u origin main
```

(Empty folders are not committed by git; they appear on GitHub once they contain files.)

---

## Phase 1 — Explore intents and class balance

**Goal:** know the data before modelling. How many intents and categories, how balanced, how long the messages are, and what the labels look like.

### The dataset

[Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) on Hugging Face: about 27,000 synthetic customer messages (column `instruction`), each labelled with an `intent` (27 values) and a `category` (about 11 values), plus a model `response` you will not use. It is synthetic and English-only, which makes it safe to publish (no real customer data) and well balanced. It also means scores will be very high; Phase 4 discusses what that does and does not prove.

You do not download it by hand. `load_dataset` fetches it into your Hugging Face cache the first time `data.py` runs.

### 1.1 Settings in one place

**File:** `src/ticket_router/config.py`

```python
"""Project-wide paths and settings. Every module imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # src/ticket_router/config.py -> repo root
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CONFIG_DIR = ROOT / "configs"

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
TEXT_COL = "text"          # the customer's message (renamed from "instruction")
LABEL_COL = "intent"       # what the model predicts (27 intents)
CATEGORY_COL = "category"  # coarser group used for routing

SEED = 42
VAL_SIZE = 0.10
TEST_SIZE = 0.10

BASE_MODEL = "distilbert-base-uncased"
```

`parents[2]` walks up from `src/ticket_router/config.py` to the repo root, so paths work from any working directory.

### 1.2 Download, clean, split

What `data.py` does and why:
- **Renames** `instruction` to `text` and keeps only `text`, `intent`, `category`.
- **Drops duplicate texts.** Bitext is template-generated, so identical messages appear more than once. If the same text sits in train and test, the test score is inflated (*leakage*).
- **Stratified split** 80/10/10 by intent, so every intent has the same share in train, validation and test.
- **Saves `configs/intent_to_category.json`**, the mapping routing needs, and checks that each intent belongs to exactly one category.
- **Warns** if `configs/routing.json` (Phase 5) has no team for some category.

**File:** `src/ticket_router/data.py`

```python
"""Download the Bitext dataset, clean it, split it and save the splits.

Run:  python -m ticket_router.data
"""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from ticket_router.config import (CATEGORY_COL, CONFIG_DIR, DATASET_ID, LABEL_COL, PROCESSED_DIR,
                                  SEED, TEST_SIZE, TEXT_COL, VAL_SIZE)

SPLITS = ("train", "val", "test")


def download_raw() -> pd.DataFrame:
    """Download the dataset from the Hugging Face Hub (cached after the first run)."""
    from datasets import load_dataset  # imported here so tests do not need `datasets`

    return load_dataset(DATASET_ID, split="train").to_pandas()


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep text, intent and category; strip whitespace; drop empty and duplicate texts."""
    df = raw.rename(columns={"instruction": TEXT_COL})[[TEXT_COL, LABEL_COL, CATEGORY_COL]].copy()
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    df = df[df[TEXT_COL].str.len() > 0]
    df = df.drop_duplicates(subset=TEXT_COL, keep="first").reset_index(drop=True)
    return df


def split(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Stratified train / validation / test split by intent (80 / 10 / 10)."""
    train_val, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[LABEL_COL], random_state=seed)
    val_share = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(train_val, test_size=val_share, stratify=train_val[LABEL_COL],
                                  random_state=seed)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


def intent_to_category(df: pd.DataFrame) -> dict[str, str]:
    """Each intent belongs to exactly one category; return that mapping."""
    pairs = df[[LABEL_COL, CATEGORY_COL]].drop_duplicates()
    clashes = pairs[pairs[LABEL_COL].duplicated(keep=False)]
    if not clashes.empty:
        raise ValueError(f"Intents with more than one category:\n{clashes}")
    return dict(sorted(zip(pairs[LABEL_COL], pairs[CATEGORY_COL])))


def save_splits(splits: dict[str, pd.DataFrame]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)


def load_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m ticket_router.data")
    return pd.read_csv(path)


def check_routing_covers(categories: set[str]) -> None:
    """Warn if configs/routing.json has no team for some category."""
    routing_path = CONFIG_DIR / "routing.json"
    if not routing_path.exists():
        return
    mapped = set(json.loads(routing_path.read_text(encoding="utf-8"))["category_to_team"])
    missing = sorted(categories - mapped)
    if missing:
        print(f"WARNING: no team in configs/routing.json for categories: {missing}")


def main() -> None:
    raw = download_raw()
    print(f"Raw rows: {len(raw):,}  columns: {list(raw.columns)}")
    df = prepare(raw)
    print(f"After cleaning and de-duplication: {len(df):,} rows")
    print(f"{df[LABEL_COL].nunique()} intents, {df[CATEGORY_COL].nunique()} categories: "
          f"{sorted(df[CATEGORY_COL].unique())}")

    splits = split(df)
    save_splits(splits)
    for name in SPLITS:
        print(f"{name:5s}: {len(splits[name]):,} rows")

    mapping = intent_to_category(df)
    CONFIG_DIR.mkdir(exist_ok=True)
    (CONFIG_DIR / "intent_to_category.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"Saved data/processed/*.csv and configs/intent_to_category.json ({len(mapping)} intents)")
    check_routing_covers(set(mapping.values()))


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python -m ticket_router.data
```

**You should see something like:**

```text
Raw rows: 26,872  columns: ['flags', 'instruction', 'category', 'intent', 'response']
After cleaning and de-duplication: 24,635 rows
27 intents, 11 categories: ['ACCOUNT', 'CANCEL', 'CONTACT', 'DELIVERY', 'FEEDBACK', 'INVOICE', 'ORDER', 'PAYMENT', 'REFUND', 'SHIPPING', 'SUBSCRIPTION']
train: 19,707 rows
val  : 2,464 rows
test : 2,464 rows
Saved data/processed/*.csv and configs/intent_to_category.json (27 intents)
```

**Write down the exact category list your run prints.** You use it in Phase 5's `routing.json`. Exact row counts after de-duplication may differ from the example.

### 1.3 Explore

**File:** `scripts/explore.py`

```python
"""Phase 1: explore intents, categories, class balance and text length.

Run:  python scripts/explore.py
"""
import matplotlib.pyplot as plt
import pandas as pd

from ticket_router.config import CATEGORY_COL, FIGURES_DIR, LABEL_COL, REPORTS_DIR, TEXT_COL
from ticket_router.data import SPLITS, load_split


def main() -> None:
    df = pd.concat([load_split(s).assign(split=s) for s in SPLITS], ignore_index=True)
    df["n_words"] = df[TEXT_COL].str.split().str.len()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    intent_counts = df[LABEL_COL].value_counts()
    category_counts = df[CATEGORY_COL].value_counts()
    ratio = intent_counts.max() / intent_counts.min()
    print(f"{len(df):,} tickets | {len(intent_counts)} intents | {len(category_counts)} categories")
    print(f"Largest intent {intent_counts.idxmax()} ({intent_counts.max()}), smallest "
          f"{intent_counts.idxmin()} ({intent_counts.min()}), imbalance ratio {ratio:.1f}x")
    print("\nTickets per category:\n" + category_counts.to_string())
    print("\nWords per ticket:\n" + df["n_words"].describe().round(1).to_string())

    fig, ax = plt.subplots(figsize=(8, 9))
    intent_counts.sort_values().plot.barh(ax=ax, color="#4C78A8")
    ax.set_title("Tickets per intent")
    ax.set_xlabel("tickets")
    fig.savefig(FIGURES_DIR / "intent_counts.png", dpi=120, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7, 4))
    df["n_words"].clip(upper=40).plot.hist(bins=40, ax=ax, color="#4C78A8")
    ax.set_title("Words per ticket (clipped at 40)")
    ax.set_xlabel("words")
    fig.savefig(FIGURES_DIR / "text_length.png", dpi=120, bbox_inches="tight")

    examples = df.groupby(LABEL_COL).head(1).sort_values(LABEL_COL)[[LABEL_COL, CATEGORY_COL, TEXT_COL]]
    lines = [
        "# Exploration", "",
        f"- Tickets after de-duplication: {len(df):,}",
        f"- Intents: {len(intent_counts)}; categories: {len(category_counts)}",
        f"- Imbalance ratio (largest / smallest intent): {ratio:.1f}x",
        f"- Median words per ticket: {df['n_words'].median():.0f}", "",
        "![intents](figures/intent_counts.png)", "",
        "## Category counts", "", category_counts.to_frame("tickets").to_markdown(), "",
        "## One example per intent", "", examples.to_markdown(index=False), "",
    ]
    (REPORTS_DIR / "eda.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved reports/eda.md and reports/figures/*.png")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python scripts/explore.py
```

**You should see something like:**

```text
24,635 tickets | 27 intents | 11 categories
Largest intent check_invoice (980), smallest edit_account (890), imbalance ratio 1.1x

Tickets per category:
category
ACCOUNT         5,400
ORDER           1,900
...

Words per ticket:
count    24635.0
mean         8.8
50%          9.0
max         27.0
...
Saved reports/eda.md and reports/figures/*.png
```

**Quick check.** Open `reports/eda.md` in VS Code (**Ctrl+Shift+V** for preview). Questions to answer in your own words at the top of the file:
1. Is the dataset balanced across intents? (Nearly; macro F1 and accuracy will be close.)
2. Are categories balanced? (No: ACCOUNT has many intents, so many tickets. Routing errors there affect more customers.)
3. How long are messages? (Short: a `max_length` of 64 tokens is plenty for DistilBERT.)
4. Which intents look easy to confuse? (Read the examples: `get_refund` vs `track_refund`, `contact_customer_service` vs `contact_human_agent`.)

```bat
git add .
git commit -m "Phase 1: data download, cleaning, stratified split, EDA report"
git push
```

---

## Phase 2 — TF-IDF + logistic regression baseline

**Goal:** a fast, honest baseline that any fancy model must beat, with metrics saved in a standard format and tests that run in CI.

### 2.1 Metric helpers

Both models write the **same JSON layout** (`accuracy`, `macro_f1`, `weighted_f1`, `f1_per_class`) and the **same predictions CSV** (`text, true, pred, confidence`), so comparison and error analysis work on either.

**File:** `src/ticket_router/evaluate.py`

```python
"""Metric helpers shared by the baseline and the transformer."""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(y_true, y_pred, labels: list[str], model_name: str) -> dict:
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "model": model_name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_per_class": {label: round(float(score), 4) for label, score in zip(labels, per_class)},
    }


def predictions_frame(texts, y_true, y_pred, confidence) -> pd.DataFrame:
    return pd.DataFrame({"text": list(texts), "true": list(y_true), "pred": list(y_pred),
                         "confidence": [round(float(c), 4) for c in confidence]})


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
```

### 2.2 The baseline

TF-IDF over word unigrams and bigrams, then multinomial logistic regression. It trains on the train split, reports on validation (for tuning) and finally on test.

**File:** `src/ticket_router/baseline.py`

```python
"""TF-IDF + logistic regression baseline.

Run:  python -m ticket_router.baseline
"""
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from ticket_router.config import LABEL_COL, MODELS_DIR, REPORTS_DIR, TEXT_COL
from ticket_router.data import load_split
from ticket_router.evaluate import compute_metrics, predictions_frame, save_json


def build_pipeline(C: float = 10.0, min_df: int = 2) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)),
        ("clf", LogisticRegression(C=C, max_iter=2000)),
    ])


def fit_and_predict(train, test, **pipeline_kwargs):
    """Fit on train, predict test. Returns (pipeline, predictions, confidences)."""
    pipe = build_pipeline(**pipeline_kwargs)
    pipe.fit(train[TEXT_COL], train[LABEL_COL])
    probs = pipe.predict_proba(test[TEXT_COL])
    preds = pipe.classes_[probs.argmax(axis=1)]
    return pipe, preds, probs.max(axis=1)


def main() -> None:
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    start = time.time()
    pipe, val_preds, _ = fit_and_predict(train, val)
    labels = sorted(train[LABEL_COL].unique())
    val_metrics = compute_metrics(val[LABEL_COL], val_preds, labels, "tfidf_logreg")
    print(f"Validation macro F1: {val_metrics['macro_f1']:.4f}  (trained in {time.time() - start:.0f}s)")

    probs = pipe.predict_proba(test[TEXT_COL])
    test_preds = pipe.classes_[probs.argmax(axis=1)]
    metrics = compute_metrics(test[LABEL_COL], test_preds, labels, "tfidf_logreg")
    print(classification_report(test[LABEL_COL], test_preds, digits=3, zero_division=0))
    print(f"TEST accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / "baseline.joblib")
    save_json(metrics, REPORTS_DIR / "metrics_baseline.json")
    predictions_frame(test[TEXT_COL], test[LABEL_COL], test_preds, probs.max(axis=1)).to_csv(
        REPORTS_DIR / "predictions_baseline.csv", index=False)
    print("Saved models/baseline.joblib, reports/metrics_baseline.json, reports/predictions_baseline.csv")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python -m ticket_router.baseline
```

**You should see something like** (about 30 seconds):

```text
Validation macro F1: 0.9861  (trained in 24s)
                          precision    recall  f1-score   support

            cancel_order      0.989     0.989     0.989        95
            change_order      0.979     0.989     0.984        94
 change_shipping_address      0.990     0.980     0.985       100
...
      contact_human_agent     0.946     0.957     0.952        92
...
                accuracy                          0.986      2464
               macro avg      0.986     0.986     0.986      2464
            weighted avg      0.986     0.986     0.986      2464

TEST accuracy 0.9862 | macro F1 0.9860
Saved models/baseline.joblib, reports/metrics_baseline.json, reports/predictions_baseline.csv
```

**Quick check.** About 98–99%. That is high because the data is synthetic and templated; the weakest intents are pairs that share words (contact a human vs contact customer service, refund vs track refund). Note the lowest three F1 scores in your notes.

**Tuning (optional):** try `build_pipeline(C=1.0)` and `C=30.0` and compare **validation** macro F1. Keep the best. Never tune on test.

### 2.3 Tests

Tests use a tiny synthetic dataset (a pytest *fixture*) so they run in seconds without downloading anything. That matters for CI.

**File:** `tests/conftest.py`

```python
import pandas as pd
import pytest

TEMPLATES = {
    "track_order": ("ORDER", ["where is my order {}", "track my package {}", "has order {} shipped yet"]),
    "get_refund": ("REFUND", ["I want my money back for {}", "refund order {} please", "how do I get a refund for {}"]),
    "delete_account": ("ACCOUNT", ["delete my account {}", "close my profile {}", "remove my user account {}"]),
}


@pytest.fixture
def tickets() -> pd.DataFrame:
    """30 synthetic tickets per intent, in the same column layout as the processed data."""
    rows = []
    for intent, (category, templates) in TEMPLATES.items():
        for i in range(30):
            rows.append({"text": templates[i % 3].format(1000 + i), "intent": intent, "category": category})
    return pd.DataFrame(rows)
```

**File:** `tests/test_data.py`

```python
import pandas as pd

from ticket_router.data import intent_to_category, prepare, split


def test_prepare_renames_strips_and_deduplicates():
    raw = pd.DataFrame({
        "flags": ["B", "B", "B", "B"],
        "instruction": ["  where is my order ", "where is my order", "", "cancel it"],
        "category": ["ORDER", "ORDER", "ORDER", "ORDER"],
        "intent": ["track_order", "track_order", "track_order", "cancel_order"],
        "response": ["...", "...", "...", "..."],
    })
    df = prepare(raw)
    assert list(df.columns) == ["text", "intent", "category"]
    assert df["text"].tolist() == ["where is my order", "cancel it"]


def test_split_is_stratified_and_disjoint(tickets):
    parts = split(tickets)
    assert sum(len(p) for p in parts.values()) == len(tickets)
    assert set(parts["train"]["text"]).isdisjoint(parts["test"]["text"])
    for part in parts.values():
        assert set(part["intent"]) == set(tickets["intent"])   # every intent in every split


def test_intent_to_category(tickets):
    mapping = intent_to_category(tickets)
    assert mapping == {"delete_account": "ACCOUNT", "get_refund": "REFUND", "track_order": "ORDER"}
```

**File:** `tests/test_baseline.py`

```python
from ticket_router.baseline import fit_and_predict
from ticket_router.data import split
from ticket_router.evaluate import compute_metrics


def test_baseline_learns_synthetic_intents(tickets):
    parts = split(tickets)
    _, preds, confidence = fit_and_predict(parts["train"], parts["test"], min_df=1)
    labels = sorted(tickets["intent"].unique())
    metrics = compute_metrics(parts["test"]["intent"], preds, labels, "tfidf_logreg")
    assert metrics["macro_f1"] >= 0.9
    assert set(metrics["f1_per_class"]) == set(labels)
    assert ((confidence > 0) & (confidence <= 1)).all()
```

**Run them:**

```bat
pytest -q
```

**You should see:**

```text
....                                                                     [100%]
4 passed in 2.31s
```

```bat
git add .
git commit -m "Phase 2: TF-IDF + logistic regression baseline, metrics, tests"
git push
```

---

## Phase 3 — Fine-tune DistilBERT; compare F1 per class

**Goal:** a transformer that beats the baseline, trained on a free GPU, compared per intent.

### 3.1 The fine-tuning module

Same recipe as week 19, packaged as a module so it runs identically on Colab, Kaggle or a GPU server. Differences from week 19: 27 labels built from the training split, `max_length=64` (messages are short), learning rate `5e-5` with 10% warm-up, best epoch picked on validation macro F1, and outputs written in the shared report format.

**File:** `src/ticket_router/finetune.py`

```python
"""Fine-tune DistilBERT on the ticket intents. Run on a GPU (Colab or Kaggle).

Run:  python -m ticket_router.finetune --epochs 3 --push-to-hub ticket-router-distilbert
"""
import argparse

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

from ticket_router.config import BASE_MODEL, LABEL_COL, MODELS_DIR, REPORTS_DIR, SEED, TEXT_COL
from ticket_router.data import load_split
from ticket_router.evaluate import compute_metrics, predictions_frame, save_json

OUTPUT_DIR = MODELS_DIR / "distilbert-intent"


def to_hf_dataset(df, label2id, tokenizer, max_length):
    ds = Dataset.from_pandas(
        df.assign(label=df[LABEL_COL].map(label2id))[[TEXT_COL, "label"]], preserve_index=False)
    return ds.map(lambda b: tokenizer(b[TEXT_COL], truncation=True, max_length=max_length), batched=True)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--push-to-hub", metavar="REPO_NAME", default=None,
                        help="model repo name on your Hugging Face account")
    args = parser.parse_args()

    train, val, test = load_split("train"), load_split("val"), load_split("test")
    labels = sorted(train[LABEL_COL].unique())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    train_ds, val_ds, test_ds = (to_hf_dataset(d, label2id, tokenizer, args.max_length)
                                 for d in (train, val, test))
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(labels), id2label=id2label, label2id=label2id)

    def hf_metrics(eval_pred):
        logits, y = eval_pred
        preds = logits.argmax(axis=-1)
        return {"accuracy": accuracy_score(y, preds), "macro_f1": f1_score(y, preds, average="macro")}

    training_args = TrainingArguments(
        output_dir=str(MODELS_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=128,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=hf_metrics)
    trainer.train()

    out = trainer.predict(test_ds)
    probs = softmax(out.predictions)
    test_preds = [id2label[i] for i in probs.argmax(axis=1)]
    metrics = compute_metrics(test[LABEL_COL], test_preds, labels, "distilbert")
    print(f"TEST accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}")

    save_json(metrics, REPORTS_DIR / "metrics_distilbert.json")
    predictions_frame(test[TEXT_COL], test[LABEL_COL], test_preds, probs.max(axis=1)).to_csv(
        REPORTS_DIR / "predictions_distilbert.csv", index=False)
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"Saved model to {OUTPUT_DIR} and reports/metrics_distilbert.json")

    if args.push_to_hub:
        trainer.model.push_to_hub(args.push_to_hub, commit_message="Fine-tuned on Bitext intents")
        tokenizer.push_to_hub(args.push_to_hub)
        print(f"Pushed to the Hub as <your-username>/{args.push_to_hub}")


if __name__ == "__main__":
    main()
```

You cannot run this usefully on a laptop CPU (it would take hours). Commit and push it, then use Colab.

```bat
git add .
git commit -m "Phase 3: DistilBERT fine-tuning module"
git push
```

### 3.2 Run it on Colab

1. https://colab.research.google.com > **File > New notebook**. Rename it `finetune_colab.ipynb`.
2. **Runtime > Change runtime type > T4 GPU > Save.**
3. Run these cells one by one:

**Cell 1 — get the code (your repo is public):**

```python
!git clone https://github.com/<your-github-username>/ticket-router.git
%cd ticket-router
!pip install -q -e ".[ml]"
import torch; print("GPU:", torch.cuda.is_available())
```

**Cell 2 — log in to Hugging Face** (create a **Write** token first: huggingface.co > profile > **Settings > Access Tokens**):

```python
from huggingface_hub import notebook_login
notebook_login()
```

**Cell 3 — rebuild the same splits** (same seed, same data, so identical to your laptop's):

```python
!python -m ticket_router.data
```

**Cell 4 — fine-tune, evaluate on test, push to the Hub:**

```python
!python -m ticket_router.finetune --epochs 3 --push-to-hub ticket-router-distilbert
```

**You should see something like** (about 6–10 minutes on a T4):

```text
{'loss': 1.2843, 'grad_norm': ..., 'learning_rate': ..., 'epoch': 1.0}
{'eval_loss': 0.0412, 'eval_accuracy': 0.9915, 'eval_macro_f1': 0.9914, 'epoch': 1.0}
{'loss': 0.0391, ..., 'epoch': 2.0}
{'eval_loss': 0.0215, 'eval_accuracy': 0.9951, 'eval_macro_f1': 0.9951, 'epoch': 2.0}
{'loss': 0.0122, ..., 'epoch': 3.0}
{'eval_loss': 0.0198, 'eval_accuracy': 0.9959, 'eval_macro_f1': 0.9959, 'epoch': 3.0}
TEST accuracy 0.9958 | macro F1 0.9957
Saved model to /content/ticket-router/models/distilbert-intent and reports/metrics_distilbert.json
Pushed to the Hub as <your-username>/ticket-router-distilbert
```

**Cell 5 — download the reports to your laptop:**

```python
from google.colab import files
files.download("reports/metrics_distilbert.json")
files.download("reports/predictions_distilbert.csv")
```

Move both files into `D:\Projects\ticket-router\reports\`. Then **File > Download > Download .ipynb** and save it as `notebooks\finetune_colab.ipynb`.

**Quick check.** Open `https://huggingface.co/<your-username>/ticket-router-distilbert`. You see `config.json`, `model.safetensors` and tokenizer files. Test it on your laptop (downloads about 270 MB once):

```bat
python -c "from transformers import pipeline; print(pipeline('text-classification', model='<your-username>/ticket-router-distilbert')('where is my parcel'))"
```

You should see something like `[{'label': 'track_order', 'score': 0.99}]`.

### 3.3 Compare per class

**File:** `scripts/compare.py`

```python
"""Phase 3: compare baseline and DistilBERT F1 per class.

Run:  python scripts/compare.py
"""
import matplotlib.pyplot as plt
import pandas as pd

from ticket_router.config import FIGURES_DIR, REPORTS_DIR
from ticket_router.evaluate import load_json


def main() -> None:
    base = load_json(REPORTS_DIR / "metrics_baseline.json")
    bert = load_json(REPORTS_DIR / "metrics_distilbert.json")

    overall = pd.DataFrame([base, bert]).set_index("model")[["accuracy", "macro_f1", "weighted_f1"]]
    per_class = pd.DataFrame({"tfidf_logreg": base["f1_per_class"], "distilbert": bert["f1_per_class"]})
    per_class["gain"] = per_class["distilbert"] - per_class["tfidf_logreg"]
    per_class = per_class.sort_values("gain", ascending=False)

    print(overall.to_string(float_format="%.4f"))
    print("\nIntents where the models differ most:")
    print(per_class.head(8).to_string(float_format="%.3f"))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 9))
    per_class[["tfidf_logreg", "distilbert"]].sort_values("distilbert").plot.barh(ax=ax)
    ax.set_xlim(max(0.0, per_class[["tfidf_logreg", "distilbert"]].min().min() - 0.05), 1.0)
    ax.set_title("F1 per intent (test set)")
    fig.savefig(FIGURES_DIR / "f1_per_class.png", dpi=120, bbox_inches="tight")

    lines = ["# Baseline vs DistilBERT", "", overall.to_markdown(floatfmt=".4f"), "",
             "![F1 per intent](figures/f1_per_class.png)", "",
             "## F1 per intent", "", per_class.to_markdown(floatfmt=".3f"), ""]
    (REPORTS_DIR / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved reports/comparison.md and reports/figures/f1_per_class.png")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python scripts/compare.py
```

**You should see something like:**

```text
              accuracy  macro_f1  weighted_f1
model
tfidf_logreg    0.9862    0.9860       0.9862
distilbert      0.9958    0.9957       0.9958

Intents where the models differ most:
                          tfidf_logreg  distilbert   gain
contact_human_agent              0.952       0.989  0.037
contact_customer_service         0.957       0.990  0.033
track_refund                     0.968       0.995  0.027
get_refund                       0.971       0.994  0.023
...
Saved reports/comparison.md and reports/figures/f1_per_class.png
```

**Quick check.** DistilBERT's biggest gains are on the confusable pairs: it understands "a real person" and "customer service" differently, while TF-IDF only sees shared words. Write this down; it is your main interview story.

```bat
git add .
git commit -m "Phase 3: DistilBERT results and per-class comparison with baseline"
git push
```

---

## Phase 4 — Error analysis on 20 misclassified tickets

**Goal:** understand *why* the models fail, and whether the failures matter for routing. Numbers alone do not tell you that.

The script collects up to 20 misclassified **test** tickets: first all of DistilBERT's errors (it makes few), then a random sample of the baseline's. For each it adds the true and predicted **category** and a `same_team` flag: a wrong intent that still lands in the right team is a much smaller problem than one that sends a refund request to logistics. You then read each ticket and write a short **reason** by hand.

**File:** `scripts/error_analysis.py`

```python
"""Phase 4: pull 20 misclassified tickets for manual error analysis.

Run:  python scripts/error_analysis.py            (creates reports/error_analysis.csv)
      python scripts/error_analysis.py --summary  (after you fill in the 'reason' column)
"""
import argparse

import pandas as pd

from ticket_router.config import CONFIG_DIR, REPORTS_DIR
from ticket_router.evaluate import load_json

OUT_CSV = REPORTS_DIR / "error_analysis.csv"


def collect(n: int, seed: int = 42) -> pd.DataFrame:
    """Most errors come from the weaker model, so take DistilBERT's errors first, then the baseline's."""
    frames = []
    for model in ["distilbert", "baseline"]:
        path = REPORTS_DIR / f"predictions_{model}.csv"
        if path.exists():
            preds = pd.read_csv(path)
            frames.append(preds[preds["true"] != preds["pred"]].assign(model=model))
    if not frames:
        raise SystemExit("No predictions found. Run the baseline (and fine-tuning) first.")
    errors = pd.concat(frames, ignore_index=True).drop_duplicates(subset="text", keep="first")
    first = errors[errors["model"] == "distilbert"]
    rest = errors[errors["model"] != "distilbert"].sample(frac=1, random_state=seed)
    picked = pd.concat([first, rest]).head(n).reset_index(drop=True)

    intent_to_category = load_json(CONFIG_DIR / "intent_to_category.json")
    picked["true_category"] = picked["true"].map(intent_to_category)
    picked["pred_category"] = picked["pred"].map(intent_to_category)
    picked["same_team"] = picked["true_category"] == picked["pred_category"]
    picked["reason"] = ""   # you fill this in by hand
    cols = ["model", "text", "true", "pred", "confidence", "true_category", "pred_category", "same_team", "reason"]
    return picked[cols]


def summarise() -> None:
    df = pd.read_csv(OUT_CSV)
    df["reason"] = df["reason"].fillna("").astype(str).str.strip()
    if (df["reason"] == "").all():
        raise SystemExit("Fill in the 'reason' column of reports/error_analysis.csv first.")
    print(df["reason"].value_counts().to_string())
    print(f"\nErrors that still reach the right team: {df['same_team'].mean():.0%}")
    lines = ["# Error analysis (20 misclassified tickets)", "",
             df["reason"].value_counts().to_frame("count").to_markdown(), "",
             f"Errors that still reach the right team: {df['same_team'].mean():.0%}", "",
             df[["model", "text", "true", "pred", "confidence", "same_team", "reason"]].to_markdown(index=False)]
    (REPORTS_DIR / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved reports/error_analysis.md")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarise()
        return
    picked = collect(args.n)
    if picked.empty:
        raise SystemExit("No misclassified tickets in the test predictions. Nothing to analyse.")
    picked.to_csv(OUT_CSV, index=False)
    print(picked["model"].value_counts().to_string())
    print(f"Same team despite wrong intent: {picked['same_team'].sum()} of {len(picked)}")
    print(f"Saved {OUT_CSV.name}. Open it, fill in 'reason', then run with --summary.")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python scripts/error_analysis.py
```

**You should see something like:**

```text
model
distilbert    10
baseline      10
Same team despite wrong intent: 13 of 20
Saved error_analysis.csv. Open it, fill in 'reason', then run with --summary.
```

**Label the errors.** Open `reports\error_analysis.csv` in Excel or VS Code. For each row, read `text`, `true` and `pred`, and type one short reason in the `reason` column. Use a small fixed set so they can be counted, for example:

| Reason | Meaning | Example |
| --- | --- | --- |
| `ambiguous` | A human could argue for either label | "I need help with my order and the refund" |
| `label_noise` | The dataset label looks wrong | "track my refund" labelled `get_refund` |
| `near_duplicate_intent` | Two intents mean almost the same | `contact_customer_service` vs `contact_human_agent` |
| `typo_or_noise` | Spelling errors or slang confuse the model | "wher is my ordr" |
| `keyword_trap` | A strong word points to the wrong intent | "cancel the newsletter" predicted `cancel_order` |
| `model_error` | Clear text, clear label, model just wrong | |

Save the CSV (keep the format CSV UTF-8), then:

```bat
python scripts/error_analysis.py --summary
```

**You should see something like:**

```text
reason
near_duplicate_intent    7
ambiguous                5
keyword_trap             4
typo_or_noise            3
label_noise              1

Errors that still reach the right team: 65%
Saved reports/error_analysis.md
```

**Write your conclusions** at the bottom of `reports/error_analysis.md` (3–6 bullet points). Good findings to look for:
- Most DistilBERT errors are between intents of the **same category**, so routing is unaffected; the business impact is lower than the error rate suggests.
- Near-duplicate intents could be **merged** or handled with a clarifying question.
- The confidence of wrong predictions: if many are below 0.6, the human-triage threshold catches them. Check with `pd.read_csv("reports/predictions_distilbert.csv").query("true != pred")["confidence"].describe()`.
- **Limitation:** Bitext is synthetic and templated, so 99% here does not mean 99% on real tickets. Real messages are longer, messier and multi-intent. Say so in your README; interviewers respect it.

```bat
git add .
git commit -m "Phase 4: error analysis of 20 misclassified tickets"
git push
```

---

## Phase 5 — Gradio demo on HF Spaces; model on the Hub

**Goal:** a public URL where anyone can type a message and see the predicted intent and routing decision. The model is already on the Hub (Phase 3); the app downloads it from there.

### 5.1 Routing logic

Routing is pure Python with no ML dependencies, so it is easy to test and runs anywhere. The rules live in data (`routing.json`), not code, so operations staff could re-route a category without a code change.

**File:** `src/ticket_router/routing.py`

```python
"""Turn a predicted intent + confidence into a routing decision.

Pure Python (standard library only) so it runs anywhere: tests, the Gradio app,
Hugging Face Spaces and Docker.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RoutingConfig:
    intent_to_category: dict[str, str]
    category_to_team: dict[str, str]
    confidence_threshold: float = 0.6
    default_team: str = "general_support"
    human_review_team: str = "human_triage"

    @classmethod
    def from_dir(cls, config_dir: Path) -> RoutingConfig:
        config_dir = Path(config_dir)
        routing = json.loads((config_dir / "routing.json").read_text(encoding="utf-8"))
        intents = json.loads((config_dir / "intent_to_category.json").read_text(encoding="utf-8"))
        return cls(
            intent_to_category=intents,
            category_to_team=routing["category_to_team"],
            confidence_threshold=float(routing.get("confidence_threshold", 0.6)),
            default_team=routing.get("default_team", "general_support"),
            human_review_team=routing.get("human_review_team", "human_triage"),
        )


@dataclass(frozen=True)
class RoutingDecision:
    intent: str
    confidence: float
    category: str
    team: str
    needs_human: bool
    reason: str = field(default="")

    def to_dict(self) -> dict:
        return asdict(self)


def route(intent: str, confidence: float, config: RoutingConfig) -> RoutingDecision:
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    category = config.intent_to_category.get(intent, "UNKNOWN")

    if confidence < config.confidence_threshold:
        return RoutingDecision(intent, confidence, category, config.human_review_team, True,
                               f"low confidence ({confidence:.2f} < {config.confidence_threshold:.2f})")
    if category not in config.category_to_team:
        return RoutingDecision(intent, confidence, category, config.default_team, False,
                               f"no team mapped for category {category}")
    return RoutingDecision(intent, confidence, category, config.category_to_team[category], False,
                           "intent -> category -> team")
```

**File:** `configs/routing.json`. **Make the keys match the category names printed in Phase 1.** Any category missing here goes to `default_team`, and `python -m ticket_router.data` warns you about it.

```json
{
  "confidence_threshold": 0.6,
  "default_team": "general_support",
  "human_review_team": "human_triage",
  "category_to_team": {
    "ACCOUNT": "accounts_team",
    "CANCEL": "orders_team",
    "CONTACT": "customer_care",
    "DELIVERY": "logistics_team",
    "FEEDBACK": "customer_care",
    "INVOICE": "billing_team",
    "ORDER": "orders_team",
    "PAYMENT": "billing_team",
    "REFUND": "billing_team",
    "SHIPPING": "logistics_team",
    "SUBSCRIPTION": "marketing_team"
  }
}
```

**File:** `tests/test_routing.py`

```python
import json

import pytest

from ticket_router.routing import RoutingConfig, route

CONFIG = RoutingConfig(
    intent_to_category={"get_refund": "REFUND", "track_order": "ORDER", "newsletter_subscription": "SUBSCRIPTION"},
    category_to_team={"REFUND": "billing_team", "ORDER": "orders_team"},
    confidence_threshold=0.6,
)


def test_confident_prediction_goes_to_mapped_team():
    decision = route("get_refund", 0.95, CONFIG)
    assert decision.team == "billing_team"
    assert decision.category == "REFUND"
    assert not decision.needs_human


def test_low_confidence_goes_to_human_triage():
    decision = route("get_refund", 0.41, CONFIG)
    assert decision.team == "human_triage"
    assert decision.needs_human
    assert "low confidence" in decision.reason


def test_unmapped_category_goes_to_default_team():
    decision = route("newsletter_subscription", 0.9, CONFIG)
    assert decision.team == "general_support"


def test_unknown_intent_is_handled():
    assert route("something_new", 0.9, CONFIG).category == "UNKNOWN"


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_invalid_confidence_raises(bad):
    with pytest.raises(ValueError):
        route("get_refund", bad, CONFIG)


def test_from_dir_reads_json(tmp_path):
    (tmp_path / "routing.json").write_text(json.dumps(
        {"confidence_threshold": 0.7, "category_to_team": {"ORDER": "orders_team"}}))
    (tmp_path / "intent_to_category.json").write_text(json.dumps({"track_order": "ORDER"}))
    config = RoutingConfig.from_dir(tmp_path)
    assert config.confidence_threshold == 0.7
    assert route("track_order", 0.8, config).team == "orders_team"
```

```bat
pytest -q
```

You should see `11 passed`.

### 5.2 The Gradio app

`app.py` works in three places: your laptop (imports from the installed package), the Space and Docker (imports `routing.py` copied next to it). The model id comes from the `MODEL_ID` environment variable, so you never hard-code it in two places.

**File:** `app/app.py`

```python
"""Gradio demo: classify a support ticket and route it to a team.

Local:  python app/app.py
Space:  this file is uploaded as app.py next to routing.py and configs/.
"""
import os
from pathlib import Path

import gradio as gr
from transformers import pipeline

try:  # local repo (package installed with pip install -e .)
    from ticket_router.routing import RoutingConfig, route
except ImportError:  # Hugging Face Space / Docker: routing.py sits next to app.py
    from routing import RoutingConfig, route

HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "configs" if (HERE / "configs").exists() else HERE.parent / "configs"
MODEL_ID = os.getenv("MODEL_ID", "your-username/ticket-router-distilbert")

CONFIG = RoutingConfig.from_dir(CONFIG_DIR)
CLASSIFIER = pipeline("text-classification", model=MODEL_ID, top_k=3)

EXAMPLES = [
    "I was charged twice for my last order, can you help?",
    "where is my package?? it was supposed to arrive monday",
    "how do I delete my account and all my data",
    "I want to talk to a real person",
    "the item arrived broken and I'd like my money back",
]


def classify(text: str):
    text = (text or "").strip()
    if not text:
        return {}, {"error": "Type a customer message first."}
    top = CLASSIFIER([text])[0]                      # list of {label, score}, best first
    best = top[0]
    decision = route(best["label"], float(best["score"]), CONFIG)
    scores = {item["label"]: float(item["score"]) for item in top}
    return scores, decision.to_dict()


with gr.Blocks(title="Support ticket router") as demo:
    gr.Markdown("# Support ticket classifier and router\n"
                "DistilBERT fine-tuned on 27 customer-support intents. "
                f"Tickets below {CONFIG.confidence_threshold:.0%} confidence go to human triage.")
    with gr.Row():
        with gr.Column():
            message = gr.Textbox(label="Customer message", lines=4)
            button = gr.Button("Classify and route", variant="primary")
            gr.Examples(EXAMPLES, inputs=message)
        with gr.Column():
            intents = gr.Label(label="Top intents")
            decision = gr.JSON(label="Routing decision")
    button.click(classify, inputs=message, outputs=[intents, decision])
    message.submit(classify, inputs=message, outputs=[intents, decision])

if __name__ == "__main__":
    demo.launch()
```

**File:** `app/requirements.txt` (what the Space installs; Gradio itself comes from the Space SDK)

```text
transformers>=4.44
torch
```

**Run locally:**

```bat
set MODEL_ID=<your-username>/ticket-router-distilbert
python app/app.py
```

**You should see something like:**

```text
Device set to use cpu
* Running on local URL:  http://127.0.0.1:7860
```

Open http://127.0.0.1:7860, click an example, then **Classify and route**. Try your own messages, including something off-topic ("what's the weather"): confidence should drop and the ticket should go to `human_triage`. Press `Ctrl+C` to stop.

### 5.3 Deploy to Hugging Face Spaces

The deploy script stages exactly the files the Space needs (`app.py`, `routing.py`, `requirements.txt`, `configs/`, a Space `README.md` with the required settings header), uploads them, and sets the `MODEL_ID` variable on the Space.

**File:** `scripts/deploy_space.py`

```python
"""Phase 5: upload the Gradio app to a Hugging Face Space.

Run:  python scripts/deploy_space.py --space ticket-router --model your-username/ticket-router-distilbert
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from ticket_router.config import CONFIG_DIR, ROOT

SPACE_README = """---
title: Support Ticket Router
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

DistilBERT fine-tuned on the Bitext customer-support dataset to classify 27 intents and
route tickets to teams. Source code: https://github.com/{github_user}/ticket-router
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", default="ticket-router", help="Space name on your account")
    parser.add_argument("--model", required=True, help="Hub model id, e.g. your-username/ticket-router-distilbert")
    parser.add_argument("--github-user", default="your-github-username")
    args = parser.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    space_id = f"{user}/{args.space}"
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy(ROOT / "app" / "app.py", stage / "app.py")
        shutil.copy(ROOT / "src" / "ticket_router" / "routing.py", stage / "routing.py")
        shutil.copy(ROOT / "app" / "requirements.txt", stage / "requirements.txt")
        shutil.copytree(CONFIG_DIR, stage / "configs")
        (stage / "README.md").write_text(SPACE_README.format(github_user=args.github_user), encoding="utf-8")
        api.upload_folder(folder_path=stage, repo_id=space_id, repo_type="space",
                          commit_message="Deploy ticket router")

    api.add_space_variable(space_id, "MODEL_ID", args.model)
    print(f"Deployed: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python -c "from huggingface_hub import login; login()"
python scripts/deploy_space.py --space ticket-router --model <your-username>/ticket-router-distilbert --github-user <your-github-username>
```

Paste your Write token when asked (it is not shown as you type). **You should see something like:**

```text
Deployed: https://huggingface.co/spaces/<your-username>/ticket-router
```

Open the link. The Space shows **Building**, then **Running** after 2–5 minutes (it installs PyTorch and downloads the model the first time). If it shows **Runtime error**, open the **Logs** tab.

**Quick check.** Open the Space in a private browser window and classify the 5 examples. Each should get the expected team.

```bat
git add .
git commit -m "Phase 5: routing logic, Gradio app, Hugging Face Space deployment"
git push
```

---

## Phase 6 — Docker and CI

**Goal:** show you can ship: the app runs in a container, and every push is automatically linted and tested.

### 6.1 Dockerfile

The image installs the **CPU** build of PyTorch (much smaller than the default CUDA build) and runs the same `app.py` as the Space.

**File:** `Dockerfile`

```dockerfile
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

COPY app/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && pip install --no-cache-dir "gradio>=4.0"

COPY app/app.py ./app.py
COPY src/ticket_router/routing.py ./routing.py
COPY configs ./configs

EXPOSE 7860
CMD ["python", "app.py"]
```

Build and run (Docker Desktop must be running):

```bat
docker build -t ticket-router .
docker run --rm -p 7860:7860 -e MODEL_ID=<your-username>/ticket-router-distilbert ticket-router
```

Open http://localhost:7860. The first request is slow while the model downloads inside the container.

Optional `.dockerignore` (keeps the build context small):

```text
data/
models/
venv*/
.git/
notebooks/
reports/
```

### 6.2 GitHub Actions CI

On every push and pull request, GitHub installs the light dependencies, runs `ruff` (lint) and `pytest`. The tests do not need `transformers` or a model, which keeps CI under a minute.

**File:** `.github/workflows/ci.yml`

```yaml
name: CI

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
          cache-dependency-path: pyproject.toml
      - name: Install
        run: pip install -e ".[dev]"
      - name: Lint
        run: ruff check .
      - name: Test
        run: pytest -q
```

Run the same checks locally first:

```bat
ruff check .
pytest -q
```

If ruff reports something, `ruff check . --fix` fixes most issues automatically.

```bat
git add .
git commit -m "Phase 6: Dockerfile and GitHub Actions CI"
git push
```

On GitHub, open the **Actions** tab: the CI run should turn green within a minute or two.

---

## Run the whole thing

From an empty clone on your laptop:

```bat
cd /d D:\Projects\ticket-router
"D:\Data Science\venv\Scripts\activate"
pip install -e ".[ml,app,dev]"
python -m ticket_router.data
python scripts/explore.py
python -m ticket_router.baseline
pytest -q
rem Phase 3 runs on Colab: python -m ticket_router.finetune --push-to-hub ticket-router-distilbert
python scripts/compare.py
python scripts/error_analysis.py
python scripts/error_analysis.py --summary
set MODEL_ID=<your-username>/ticket-router-distilbert
python app/app.py
python scripts/deploy_space.py --model %MODEL_ID%
```

---

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'ticket_router'` | Package not installed in the active venv | `pip install -e ".[ml,app,dev]"` from the repo root with `(venv)` active |
| `FileNotFoundError: data\processed\train.csv` | Phase 1 not run (or on a new machine) | `python -m ticket_router.data` |
| `ImportError: Missing optional dependency 'tabulate'` | Needed by `to_markdown` | `pip install tabulate` (it is in the core dependencies; reinstall with `pip install -e .`) |
| `WARNING: no team in configs/routing.json for categories: [...]` | Category names differ from the example | Edit `routing.json` keys to the printed names |
| `ValueError: Intents with more than one category` | Dataset changed upstream | Inspect the printed rows; pick one category per intent in `data.py` |
| Colab: `GPU: False` | Runtime type | **Runtime > Change runtime type > T4 GPU**, rerun from Cell 1 |
| Colab: `fatal: repository not found` | Repo is private or URL typo | Make the repo public, or clone with a GitHub token |
| `401 Unauthorized` when pushing to the Hub | Read-only token or not logged in | Create a **Write** token; rerun `notebook_login()` / `login()` |
| Space **Runtime error**: `OSError: ... is not a valid model identifier` | `MODEL_ID` wrong or model private | Check the Space **Settings > Variables**; make the model public |
| Space build fails on `torch` | Typo in `requirements.txt` | Keep it to `transformers` and `torch`, one per line |
| `docker: error during connect` | Docker Desktop not running | Start Docker Desktop, wait for "Engine running" |
| CI fails on `ruff check` | Lint errors (unused import, line too long) | Run `ruff check . --fix` locally, commit, push |
| Excel breaks `error_analysis.csv` (strange characters) | Saved in a non-UTF-8 format | **Save As > CSV UTF-8**, or edit in VS Code |

---

## Polish for recruiters

### README template for the `ticket-router` repo

Replace the placeholders with your own numbers and links.

````markdown
# Support ticket classifier and router

![CI](https://github.com/<your-github-username>/ticket-router/actions/workflows/ci.yml/badge.svg)

Fine-tuned DistilBERT that classifies customer-support messages into 27 intents and routes them
to the right team, with low-confidence tickets sent to human triage.

**Live demo:** https://huggingface.co/spaces/<your-username>/ticket-router
**Model:** https://huggingface.co/<your-username>/ticket-router-distilbert

## Results (test set, 2,464 tickets)

| model | accuracy | macro F1 |
| --- | --- | --- |
| TF-IDF + logistic regression | 0.986 | 0.986 |
| DistilBERT (fine-tuned, 3 epochs) | 0.996 | 0.996 |

Biggest gains on confusable intents (contact a human vs customer service, get vs track refund).
See [reports/comparison.md](reports/comparison.md) and [reports/error_analysis.md](reports/error_analysis.md).

## How it works

(architecture diagram from the tutorial)

## Run it

```bash
pip install -e ".[ml,app,dev]"
python -m ticket_router.data
python -m ticket_router.baseline
MODEL_ID=<your-username>/ticket-router-distilbert python app/app.py
```

## Limitations

- Bitext is synthetic and templated; real tickets are longer, noisier and can contain several intents.
- Single-label only; English only.

## Next steps

Multi-label intents, a clarifying question for low-confidence tickets, evaluation on real (anonymised) tickets.
````

### Demo video (2 minutes)

Record with the Windows **Snipping Tool** (record mode) or **Xbox Game Bar** (`Win+G`):
1. 15 s — the problem: "support teams waste time routing tickets by hand".
2. 45 s — the live Space: three messages, including one low-confidence that goes to human triage.
3. 30 s — `reports/comparison.md`: baseline vs DistilBERT per intent.
4. 30 s — the error analysis finding and the limitation.

Upload it to YouTube as **Unlisted** or to LinkedIn, and link it at the top of the README.

### Pin and share

- Pin `ticket-router` on your GitHub profile.
- Add the Space and model links to your LinkedIn **Featured** section.
- Update [LEARNING_PLAN.md](../../LEARNING_PLAN.md) Project 4 checkboxes and add a link to the repo.

### Resume bullets

- Built a support-ticket intent classifier and router: fine-tuned DistilBERT (Hugging Face Transformers) on 27 intents, reaching **0.996 macro F1** vs **0.986** for a TF-IDF + logistic regression baseline, with the largest gains on semantically similar intents.
- Designed confidence-based routing (intent to category to team, human triage below 0.6) in a tested, config-driven module; deployed a Gradio demo on Hugging Face Spaces and published the model on the Hub.
- Performed error analysis on misclassified tickets, showing most errors stayed within the correct team; shipped with pytest, ruff, GitHub Actions CI and a CPU Docker image.

(Use your own numbers.)

### Interview talking points

- Why a baseline first, and why it was already 98.6%.
- Why macro F1, and why you de-duplicated *before* splitting (otherwise identical texts leak from train into test).
- How you would handle a new intent (add labelled examples, retrain; meanwhile low confidence goes to humans).
- What you would change for real tickets: multi-label, longer context, data drift monitoring (Part 7 MLOps), and an LLM fallback for rare cases (Part 12).

---

## Stretch goals

1. Predict **category** directly with a second head or model and compare routing accuracy with intent-to-category mapping.
2. Add a noisy test set (typos, slang, lowercased, no punctuation) and measure how much each model degrades.
3. Calibrate confidence (temperature scaling) and pick the human-triage threshold from a cost table.
4. Add an LLM zero-shot baseline with the Claude API (`claude-haiku-5-5`) on 200 test tickets and compare cost, latency and F1.
5. Serve the model with FastAPI (Part 7) and log predictions for monitoring.
