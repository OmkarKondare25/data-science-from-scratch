# Week 18 mini project — Movie review sentiment

**Why this project:** it is the baseline you will beat next week with transformers.

You will classify 50,000 IMDB movie reviews as positive or negative in two ways: a classic TF-IDF + logistic regression model and an LSTM neural network that starts from pretrained GloVe word vectors. You will compare them, study the reviews they get wrong, and record the F1 score that week 19's DistilBERT has to beat.

**What the end result looks like:**

```text
(venv) ...\w18-imdb-sentiment>python compare.py
model            accuracy  f1
tfidf_logreg     0.893     0.893
lstm_glove       0.866     0.868

Score to beat in week 19: TF-IDF + logistic regression, F1 = 0.893

5 reviews the TF-IDF model got wrong:
[true=neg pred=pos p=0.71] "I really wanted to love this film. The cast is great, the sets are gorgeous ..."
...
Saved results\comparison.md
```

**Skills practised:** spaCy cleaning with `nlp.pipe`, lemmatisation, stop words (keeping negations), TF-IDF, logistic regression, F1 and confusion matrix, vocabularies and padding, `nn.Embedding` with GloVe, LSTM training in PyTorch, error analysis.

**Time estimate:** 6–8 hours (spaCy cleaning of 50,000 reviews takes about 10–20 minutes; LSTM training about 15 minutes on CPU).

Study guide: [../../RESOURCES.md](../../RESOURCES.md). LSTM background: [Part 9 study guide](../../../09-deep-learning/RESOURCES.md).

---

## Setup

Open **cmd**:

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install pandas scikit-learn spacy torch matplotlib joblib
python -m spacy download en_core_web_sm
```

Optional: `pip freeze > requirements.txt` in the project folder to record versions.

Create the folders:

```bat
cd /d "D:\Data Science\08-nlp\practice\w18-imdb-sentiment"
mkdir data data\glove models results
```

### Download the IMDB dataset (about 84 MB)

1. Open https://ai.stanford.edu/~amaas/data/sentiment/ in your browser.
2. Click **Large Movie Review Dataset v1.0**. The file `aclImdb_v1.tar.gz` downloads.
3. Move it into `D:\Data Science\08-nlp\practice\w18-imdb-sentiment\data\`.
4. Extract it (Windows 10/11 have `tar` built in):

```bat
cd /d "D:\Data Science\08-nlp\practice\w18-imdb-sentiment\data"
tar -xzf aclImdb_v1.tar.gz
cd ..
```

You now have `data\aclImdb\train\pos`, `train\neg`, `test\pos`, `test\neg` (12,500 text files each) plus `train\unsup` (not used). Extraction takes a few minutes because there are 100,000 small files.

### Download GloVe vectors (about 820 MB, needed in Step 3)

1. Open https://nlp.stanford.edu/projects/glove/.
2. Under "Download pre-trained word vectors", click **glove.6B.zip** (Wikipedia + Gigaword, 6B tokens, 400K words).
3. Put the zip in `data\glove\` and extract only the 100-dimension file:

```bat
cd /d "D:\Data Science\08-nlp\practice\w18-imdb-sentiment\data\glove"
tar -xf glove.6B.zip glove.6B.100d.txt
cd ..\..
```

You can start Steps 1–2 while it downloads.

Folder tree at the start:

```text
w18-imdb-sentiment/
├── README.md
├── data/                          git-ignored
│   ├── aclImdb/{train,test}/{pos,neg}/*.txt
│   └── glove/glove.6B.100d.txt
├── models/                        git-ignored model files
└── results/                       scores, plots, comparison (committed)
```

`data/`, `*.csv`, `*.joblib` and `*.pt` are in `.gitignore`, so the dataset and models stay on your computer. To rebuild on another machine, repeat the downloads above.

---

## Step 1 — Clean text with spaCy (lemmatise, remove stop words)

**What and why.** Raw reviews contain HTML line breaks (`<br />`), punctuation and many forms of the same word. Cleaning gives TF-IDF a smaller, more meaningful vocabulary: lemmatise ("loved", "loving" become "love"), drop stop words and punctuation. **Keep negations** ("not", "no", "never"), otherwise "not good" turns into "good". spaCy splits "didn't" into "did" + "n't", and the lemma of "n't" is "not", so it survives.

`nlp.pipe` with the parser and NER switched off is many times faster than calling `nlp()` in a loop. The result is cached to `data/imdb_clean.csv` so you run this once.

**File:** `clean_text.py`

```python
"""Load the IMDB reviews and clean them with spaCy. Writes data/imdb_clean.csv."""
import argparse
import re
import time
from pathlib import Path

import pandas as pd
import spacy
from spacy.lang.en.stop_words import STOP_WORDS

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "aclImdb"
CLEAN_CSV = ROOT / "data" / "imdb_clean.csv"

NEGATIONS = {"not", "no", "never", "nor"}
STOPS = STOP_WORDS - NEGATIONS
HTML_TAG = re.compile(r"<[^>]+>")


def load_raw() -> pd.DataFrame:
    rows = []
    for split in ["train", "test"]:
        for label_name, label in [("neg", 0), ("pos", 1)]:
            for path in (RAW_DIR / split / label_name).glob("*.txt"):
                rows.append({"split": split, "label": label,
                             "text": path.read_text(encoding="utf-8")})
    if not rows:
        raise SystemExit(f"No reviews found in {RAW_DIR}. Did you extract aclImdb_v1.tar.gz into data/?")
    return pd.DataFrame(rows)


def clean_texts(texts, nlp, batch_size=500):
    """Lowercase lemmas, no punctuation/numbers/stop words, negations kept."""
    texts = (HTML_TAG.sub(" ", t) for t in texts)
    cleaned = []
    for doc in nlp.pipe(texts, batch_size=batch_size):
        tokens = []
        for tok in doc:
            lemma = tok.lemma_.lower()
            if lemma in NEGATIONS:
                tokens.append(lemma)
            elif tok.is_alpha and lemma not in STOPS and len(lemma) > 1:
                tokens.append(lemma)
        cleaned.append(" ".join(tokens))
    return cleaned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=0,
                        help="use only N reviews per split for a quick test run")
    args = parser.parse_args()

    df = load_raw()
    if args.sample:
        df = df.groupby("split", group_keys=False).sample(n=args.sample, random_state=42)
    print(f"Loaded {len(df):,} reviews:", df.groupby(["split", "label"]).size().to_dict())

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    start = time.time()
    df["clean"] = clean_texts(df["text"].tolist(), nlp)
    print(f"Cleaned in {time.time() - start:.0f}s")

    df = df.reset_index(drop=True)
    df.to_csv(CLEAN_CSV, index=False)
    print(f"Saved {CLEAN_CSV.relative_to(ROOT)}")
    example = df.iloc[0]
    print("\nBEFORE:", example["text"][:200])
    print("AFTER: ", example["clean"][:200])


if __name__ == "__main__":
    main()
```

**Run it** (first a 1,000-review test, then the full data):

```bat
python clean_text.py --sample 500
python clean_text.py
```

**You should see something like:**

```text
Loaded 50,000 reviews: {('test', 0): 12500, ('test', 1): 12500, ('train', 0): 12500, ('train', 1): 12500}
Cleaned in 812s
Saved data\imdb_clean.csv

BEFORE: Story of a man who has unnatural feelings for a pig. Starts out with a opening scene that is a terrific example of absurd comedy. A formal orchestra audience is turned into an insane, violent mob by the crazy chantings of it's singers ...
AFTER:  story man unnatural feeling pig start opening scene terrific example absurd comedy formal orchestra audience turn insane violent mob crazy chanting singer ...
```

**Quick check.** Open `data\imdb_clean.csv` in VS Code (not Excel; it is large). Columns are `split, label, text, clean`. Search one cleaned review for "not": negations are there. Classes are perfectly balanced (12,500 each).

---

## Step 2 — TF-IDF + logistic regression baseline; report F1

**What and why.** This is the classic baseline: TF-IDF on unigrams and bigrams (bigrams catch "not good", "must see") feeding logistic regression, all in one scikit-learn `Pipeline` so the vectoriser is fitted on training data only. You train on the official 25,000 training reviews and report on the 25,000 test reviews. F1 is the main metric (classes are balanced, so accuracy will be almost the same).

The script saves the score to `results/scores.json` (Step 4 and week 19 read it) and the test predictions to `results/preds_tfidf_logreg.csv`.

**File:** `common.py` (small helpers shared by Steps 2–4)

```python
"""Shared paths and helpers."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
CLEAN_CSV = ROOT / "data" / "imdb_clean.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SCORES_JSON = RESULTS_DIR / "scores.json"


def load_clean():
    if not CLEAN_CSV.exists():
        raise SystemExit("data/imdb_clean.csv not found. Run clean_text.py first.")
    df = pd.read_csv(CLEAN_CSV)
    df["clean"] = df["clean"].fillna("")
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    return train, test


def save_score(model_name: str, metrics: dict):
    RESULTS_DIR.mkdir(exist_ok=True)
    scores = json.loads(SCORES_JSON.read_text()) if SCORES_JSON.exists() else {}
    scores[model_name] = metrics
    SCORES_JSON.write_text(json.dumps(scores, indent=2))


def save_predictions(model_name: str, test: pd.DataFrame, preds, probs):
    out = pd.DataFrame({"id": test.index, "label": test["label"], "pred": preds, "prob_pos": probs})
    out.to_csv(RESULTS_DIR / f"preds_{model_name}.csv", index=False)
```

**File:** `baseline_tfidf.py`

```python
"""TF-IDF + logistic regression baseline for IMDB sentiment."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.pipeline import Pipeline

from common import MODELS_DIR, RESULTS_DIR, load_clean, save_predictions, save_score

MODEL_NAME = "tfidf_logreg"


def main():
    train, test = load_clean()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                                  max_features=100_000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=4.0, max_iter=1000)),
    ])
    pipe.fit(train["clean"], train["label"])

    probs = pipe.predict_proba(test["clean"])[:, 1]
    preds = (probs >= 0.5).astype(int)
    f1 = f1_score(test["label"], preds)
    acc = accuracy_score(test["label"], preds)
    print(classification_report(test["label"], preds, target_names=["neg", "pos"], digits=3))
    print(f"TF-IDF + LogReg  accuracy {acc:.3f}  F1 {f1:.3f}")

    # Most informative words
    words = pipe.named_steps["tfidf"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_[0]
    order = np.argsort(coefs)
    print("Most negative:", ", ".join(words[order[:10]]))
    print("Most positive:", ", ".join(words[order[-10:][::-1]]))

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / f"{MODEL_NAME}.joblib")
    save_score(MODEL_NAME, {"accuracy": round(acc, 4), "f1": round(f1, 4)})
    save_predictions(MODEL_NAME, test, preds, probs)

    disp = ConfusionMatrixDisplay.from_predictions(test["label"], preds, display_labels=["neg", "pos"])
    disp.ax_.set_title("TF-IDF + logistic regression (test set)")
    disp.figure_.savefig(RESULTS_DIR / f"confusion_{MODEL_NAME}.png", dpi=120, bbox_inches="tight")
    print("Saved model, scores.json, predictions and confusion matrix")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python baseline_tfidf.py
```

**You should see something like** (takes about a minute):

```text
              precision    recall  f1-score   support

         neg      0.896     0.889     0.893     12500
         pos      0.890     0.897     0.893     12500

    accuracy                          0.893     25000
   macro avg      0.893     0.893     0.893     25000
weighted avg      0.893     0.893     0.893     25000

TF-IDF + LogReg  accuracy 0.893  F1 0.893
Most negative: bad, worst, waste, awful, boring, poor, terrible, not, disappointment, dull
Most positive: great, excellent, perfect, wonderful, best, amazing, love, favorite, highly recommend, enjoy
Saved model, scores.json, predictions and confusion matrix
```

**Quick check.** F1 should be roughly 0.88–0.90. The top words make sense. If F1 is around 0.5, the labels are probably all one value; check Step 1's counts.

---

## Step 3 — Train an LSTM with pretrained GloVe embeddings

**What and why.** TF-IDF ignores word order. An LSTM reads the review in order and keeps a memory. Instead of learning word meanings from scratch (25,000 reviews is not much), you initialise the embedding layer with GloVe vectors trained on billions of words, and freeze it so only the LSTM and output layer train.

Pipeline: tokens (from the cleaned text) → vocabulary of the 20,000 most frequent training words (id 0 = padding, id 1 = unknown) → first 250 ids per review, padded → frozen GloVe `nn.Embedding` → bidirectional LSTM → linear layer. 10% of the training set is held out as validation to pick the best epoch. The test set is used once at the end.

It runs on CPU in roughly 2–4 minutes per epoch. If you have a Colab GPU handy, it is 10x faster (upload `data/imdb_clean.csv`, `glove.6B.100d.txt` and the three `.py` files).

**File:** `train_lstm.py`

```python
"""Bidirectional LSTM with frozen GloVe embeddings for IMDB sentiment."""
import time
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import MODELS_DIR, ROOT, load_clean, save_predictions, save_score

MODEL_NAME = "lstm_glove"
GLOVE_PATH = ROOT / "data" / "glove" / "glove.6B.100d.txt"
VOCAB_SIZE, MAX_LEN, EMB_DIM = 20_000, 250, 100
PAD, UNK = 0, 1


def build_vocab(texts):
    counts = Counter(w for t in texts for w in t.split())
    return {w: i + 2 for i, (w, _) in enumerate(counts.most_common(VOCAB_SIZE))}


def encode(texts, vocab):
    ids = torch.full((len(texts), MAX_LEN), PAD, dtype=torch.long)
    for i, text in enumerate(texts):
        seq = [vocab.get(w, UNK) for w in text.split()][:MAX_LEN]
        if seq:
            ids[i, :len(seq)] = torch.tensor(seq)
    return ids


def load_glove_matrix(vocab):
    rng = np.random.default_rng(42)
    matrix = rng.normal(0, 0.1, (len(vocab) + 2, EMB_DIM)).astype(np.float32)
    matrix[PAD] = 0.0
    found = 0
    with GLOVE_PATH.open(encoding="utf-8") as f:
        for line in f:
            word, *nums = line.rstrip().split(" ")
            idx = vocab.get(word)
            if idx is not None and len(nums) == EMB_DIM:
                matrix[idx] = np.asarray(nums, dtype=np.float32)
                found += 1
    print(f"GloVe vectors found for {found:,} of {len(vocab):,} words")
    return torch.from_numpy(matrix)


class LSTMClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden=128):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(embedding_matrix, freeze=True, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding_matrix.shape[1], hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(2 * hidden, 1)          # one logit: positive vs negative

    def forward(self, ids):
        _, (h, _) = self.lstm(self.emb(ids))         # h: (2 directions, batch, hidden)
        last = torch.cat([h[-2], h[-1]], dim=1)
        return self.out(self.drop(last)).squeeze(1)


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    return torch.cat([torch.sigmoid(model(x.to(device))).cpu() for x, _ in loader]).numpy()


def main(epochs=5):
    if not GLOVE_PATH.exists():
        raise SystemExit(f"{GLOVE_PATH} not found. See the GloVe download in Setup.")
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = load_clean()
    tr, val = train_test_split(train, test_size=0.1, stratify=train["label"], random_state=42)

    vocab = build_vocab(tr["clean"])
    emb = load_glove_matrix(vocab)

    def loader(df, shuffle):
        ds = TensorDataset(encode(df["clean"].tolist(), vocab),
                           torch.tensor(df["label"].values, dtype=torch.float32))
        return DataLoader(ds, batch_size=64, shuffle=shuffle)

    train_dl, val_dl, test_dl = loader(tr, True), loader(val, False), loader(test, False)

    model = LSTMClassifier(emb).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best_f1 = 0.0
    MODELS_DIR.mkdir(exist_ok=True)
    print(f"Training on {device}: {len(tr):,} train, {len(val):,} val")

    for epoch in range(1, epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # keeps LSTM training stable
            opt.step()
            total += loss.item() * len(y)
        val_f1 = f1_score(val["label"], predict_probs(model, val_dl, device) >= 0.5)
        mark = ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), MODELS_DIR / f"{MODEL_NAME}.pt")
            mark = "  <- saved best"
        print(f"epoch {epoch} | train loss {total / len(tr):.4f} | val F1 {val_f1:.3f} "
              f"| {time.time() - start:.0f}s{mark}")

    model.load_state_dict(torch.load(MODELS_DIR / f"{MODEL_NAME}.pt", map_location=device, weights_only=True))
    probs = predict_probs(model, test_dl, device)
    preds = (probs >= 0.5).astype(int)
    f1, acc = f1_score(test["label"], preds), accuracy_score(test["label"], preds)
    print(f"LSTM + GloVe  test accuracy {acc:.3f}  F1 {f1:.3f}")
    save_score(MODEL_NAME, {"accuracy": round(acc, 4), "f1": round(f1, 4)})
    save_predictions(MODEL_NAME, test, preds, probs)


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python train_lstm.py
```

**You should see something like:**

```text
GloVe vectors found for 19,212 of 20,000 words
Training on cpu: 22,500 train, 2,500 val
epoch 1 | train loss 0.5521 | val F1 0.802 | 171s  <- saved best
epoch 2 | train loss 0.4097 | val F1 0.841 | 168s  <- saved best
epoch 3 | train loss 0.3614 | val F1 0.859 | 170s  <- saved best
epoch 4 | train loss 0.3302 | val F1 0.866 | 169s  <- saved best
epoch 5 | train loss 0.3078 | val F1 0.864 | 170s
LSTM + GloVe  test accuracy 0.866  F1 0.868
```

**Quick check.** Over 90% of the vocabulary should have a GloVe vector. Validation F1 rises over the first epochs. It is normal for the LSTM to land a little *below* TF-IDF here: frozen embeddings, cleaned text without word order cues like "but", and only 25,000 reviews. That is an honest, useful finding.

---

## Step 4 — Compare both and show 5 wrong predictions

**What and why.** A score is not enough; you need to know *where* models fail. This script prints both scores side by side, shows 5 reviews the TF-IDF model got wrong (the most confident mistakes, which are the most interesting), and counts how often the two models disagree. It writes everything to `results/comparison.md` for your README.

**File:** `compare.py`

```python
"""Compare the TF-IDF and LSTM models and show wrong predictions."""
import json

import pandas as pd

from common import RESULTS_DIR, SCORES_JSON, load_clean

LABELS = {0: "neg", 1: "pos"}


def main(n_wrong=5):
    scores = json.loads(SCORES_JSON.read_text())
    table = pd.DataFrame(scores).T[["accuracy", "f1"]].sort_values("f1", ascending=False)
    print(table.to_string(float_format="%.3f"))
    best_name = table.index[0]
    print(f"\nScore to beat in week 19: {best_name}, F1 = {table.loc[best_name, 'f1']:.3f}")

    _, test = load_clean()
    tfidf = pd.read_csv(RESULTS_DIR / "preds_tfidf_logreg.csv")
    lstm = pd.read_csv(RESULTS_DIR / "preds_lstm_glove.csv")
    merged = tfidf.merge(lstm[["id", "pred"]], on="id", suffixes=("_tfidf", "_lstm"))
    merged["text"] = test.loc[merged["id"], "text"].values

    wrong = merged[merged["pred_tfidf"] != merged["label"]].copy()
    wrong["confidence"] = (wrong["prob_pos"] - 0.5).abs()
    worst = wrong.sort_values("confidence", ascending=False).head(n_wrong)

    lines = ["# Week 18 results", "", table.to_markdown(floatfmt=".3f"), "",
             f"**Score to beat in week 19:** {best_name}, F1 = {table.loc[best_name, 'f1']:.3f}", "",
             f"## {n_wrong} confident mistakes by the TF-IDF model", ""]
    print(f"\n{n_wrong} reviews the TF-IDF model got wrong:")
    for _, r in worst.iterrows():
        snippet = r["text"].replace("<br />", " ")[:300]
        head = (f"[true={LABELS[r['label']]} pred={LABELS[r['pred_tfidf']]} "
                f"p={r['prob_pos']:.2f} lstm={LABELS[r['pred_lstm']]}]")
        print(f'{head} "{snippet}..."\n')
        lines += [f"- {head} {snippet}...", ""]

    both_wrong = ((merged["pred_tfidf"] != merged["label"]) & (merged["pred_lstm"] != merged["label"])).mean()
    disagree = (merged["pred_tfidf"] != merged["pred_lstm"]).mean()
    summary = f"Both models wrong: {both_wrong:.1%} of reviews. Models disagree: {disagree:.1%}."
    print(summary)
    lines += ["## Agreement", "", summary, ""]
    (RESULTS_DIR / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved results\\comparison.md")


if __name__ == "__main__":
    main()
```

`to_markdown` needs one small package:

```bat
pip install tabulate
python compare.py
```

**You should see something like:**

```text
              accuracy    f1
tfidf_logreg     0.893 0.893
lstm_glove       0.866 0.868

Score to beat in week 19: tfidf_logreg, F1 = 0.893

5 reviews the TF-IDF model got wrong:
[true=neg pred=pos p=0.97 lstm=pos] "I really wanted to love this film. The cast is great, the sets are gorgeous and the first hour is excellent, but ..."

[true=pos pred=neg p=0.04 lstm=neg] "This is the worst kind of movie: the one you can't stop watching. Bad acting, awful script, and I loved every minute ..."
...
Both models wrong: 6.9% of reviews. Models disagree: 10.4%.
Saved results\comparison.md
```

**Quick check.** Read the 5 mistakes. Write in your notes what they have in common. Typical patterns: sarcasm, "great cast, but..." reviews where the verdict comes at the end, and reviews that describe the plot with negative words. These are exactly the cases transformers handle better.

---

## Step 5 — Push, noting the score to beat

**What and why.** Week 19 fine-tunes DistilBERT and must beat this number. Write it where you will find it.

Create `RESULTS.md` in the project folder (copy the table from `results\comparison.md` and add your own words):

```markdown
# Week 18 — IMDB sentiment

| model | accuracy | F1 |
| --- | --- | --- |
| TF-IDF (1-2 grams) + logistic regression | 0.893 | 0.893 |
| BiLSTM + frozen GloVe 100d | 0.866 | 0.868 |

**Score to beat in week 19: F1 = 0.893 (TF-IDF + logistic regression).**

What I learned: ...
Typical mistakes: sarcasm, "good cast but bad film" ...
```

Also add one line to `08-nlp/notes.md` yourself, for example "W18 score to beat: F1 0.893".

---

## Run the whole thing

```bat
cd /d "D:\Data Science\08-nlp\practice\w18-imdb-sentiment"
"D:\Data Science\venv\Scripts\activate"
python clean_text.py
python baseline_tfidf.py
python train_lstm.py
python compare.py
```

Final folder tree:

```text
w18-imdb-sentiment/
├── README.md
├── RESULTS.md
├── clean_text.py                 Step 1
├── common.py                     Steps 2-4
├── baseline_tfidf.py             Step 2
├── train_lstm.py                 Step 3
├── compare.py                    Step 4
├── data/                         git-ignored
│   ├── aclImdb/...
│   ├── glove/glove.6B.100d.txt
│   └── imdb_clean.csv
├── models/                       git-ignored
│   ├── tfidf_logreg.joblib
│   └── lstm_glove.pt
└── results/
    ├── scores.json
    ├── confusion_tfidf_logreg.png
    ├── comparison.md
    ├── preds_tfidf_logreg.csv    git-ignored (*.csv)
    └── preds_lstm_glove.csv      git-ignored (*.csv)
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 08-nlp/practice/w18-imdb-sentiment
git commit -m "Week 18: IMDB sentiment, TF-IDF baseline F1 0.893 vs BiLSTM+GloVe; score to beat for week 19"
git push
```

Check `git status` does not show `data/`, `.joblib` or `.pt` files.

---

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `OSError: [E050] Can't find model 'en_core_web_sm'` | spaCy model not downloaded in this venv | `python -m spacy download en_core_web_sm` with `(venv)` active |
| `No reviews found in data\aclImdb` | Extracted to the wrong place | You need `data\aclImdb\train\pos\*.txt`; rerun `tar` inside `data` |
| `tar: Error opening archive` | Download incomplete | Delete and download again; the file is about 84 MB |
| Cleaning takes over 30 minutes | Parser and NER running, or a slow laptop | Check `disable=["parser", "ner"]`; try `--sample 2000` first |
| `UnicodeDecodeError` reading files | Windows default encoding | Always pass `encoding="utf-8"` (the scripts do) |
| `MemoryError` in TF-IDF | Too many n-grams | Lower `max_features` to 50,000 or set `min_df=5` |
| `ImportError: Missing optional dependency 'tabulate'` | `to_markdown` needs it | `pip install tabulate` |
| LSTM val F1 stuck around 0.5 | Learning rate too high or labels wrong type | Labels must be float for `BCEWithLogitsLoss`; try lr `5e-4` |
| `FileNotFoundError: preds_lstm_glove.csv` in compare | Step 3 not run | Run `train_lstm.py` first |

---

## Stretch goals

1. Try `LinearSVC` and `MultinomialNB` instead of logistic regression; tune `C` with `GridSearchCV`.
2. Feed the LSTM the raw (HTML-stripped, lowercased) text instead of the lemmatised text, and unfreeze the embeddings. Does it beat TF-IDF?
3. Keep the *last* 250 tokens instead of the first 250 and compare.
4. Use spaCy NER to list the 20 most mentioned actors/directors (`PERSON`) in positive vs negative reviews.
5. Wrap the TF-IDF model in a tiny Gradio app.

---

## What to write in the project README / resume

- Built an IMDB sentiment classifier on 50,000 reviews: spaCy preprocessing and a TF-IDF + logistic regression baseline reaching **F1 0.89**, compared with a PyTorch BiLSTM using pretrained GloVe embeddings.
- Performed error analysis on confident misclassifications (sarcasm, mixed reviews) to motivate a transformer model.
- Set a clear baseline that a fine-tuned DistilBERT model later beat (see week 19).

(Use your own numbers.)
