# Week 19 mini project — Fine-tune DistilBERT

**Why this project:** it beats week 18 and gives you a model on the Hub.

You will fine-tune the pretrained transformer `distilbert-base-uncased` to recognise six emotions in short English texts (the `dair-ai/emotion` dataset), using Hugging Face `datasets` and `Trainer` on a free Colab GPU. You will evaluate it per class with F1 and a confusion matrix, publish it on your Hugging Face Hub account, and compare it with a TF-IDF baseline on the *same* data.

**What the end result looks like:**

```text
>>> from transformers import pipeline
>>> clf = pipeline("text-classification", model="your-username/distilbert-emotion")
>>> clf("I can't believe they forgot my birthday again")
[{'label': 'sadness', 'score': 0.62}]

model                       accuracy  macro_f1
distilbert-emotion            0.931     0.887
tfidf_logreg (same data)      0.876     0.831
```

**Skills practised:** `datasets`, subword tokenisation, `AutoModelForSequenceClassification`, `TrainingArguments` and `Trainer`, GPU mixed precision, macro F1 and per-class metrics, confusion matrix, Hugging Face Hub, fair model comparison.

**Time estimate:** 4–6 hours (training takes about 5–8 minutes on a Colab T4 GPU).

Study guide: [../../RESOURCES.md](../../RESOURCES.md). Baseline from last week: [../../../08-nlp/practice/w18-imdb-sentiment/](../../../08-nlp/practice/w18-imdb-sentiment/).

---

## Setup

You work in two places:

| Where | What |
| --- | --- |
| Google Colab (GPU) | Steps 1–4: load, fine-tune, evaluate, push to Hub |
| Your laptop (CPU) | Step 5: TF-IDF baseline on the same data, and the final comparison |

### Laptop

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install datasets scikit-learn pandas matplotlib transformers torch
```

Optional: `pip freeze > requirements.txt` inside the project folder.

```bat
cd /d "D:\Data Science\10-transformers\practice\w19-distilbert-finetune"
mkdir results
```

```text
w19-distilbert-finetune/
├── README.md                     (this file)
├── finetune_distilbert.ipynb     downloaded from Colab after Step 4
├── baseline_tfidf.py             Step 5
├── compare.py                    Step 5
└── results/                      metrics JSON and plots (committed)
```

### Hugging Face account and token

1. Sign up at https://huggingface.co and verify your email.
2. Profile picture > **Settings > Access Tokens > Create new token**. Type **Write**, name `colab`. Copy it; you paste it in Step 4. Never put it in code or git.

### Colab

1. https://colab.research.google.com > **File > New notebook**, rename it `finetune_distilbert.ipynb`.
2. **Runtime > Change runtime type > T4 GPU > Save.**
3. First cell:

```python
!pip install -q -U transformers datasets accelerate
import torch, transformers, datasets
print("transformers", transformers.__version__, "| datasets", datasets.__version__,
      "| GPU:", torch.cuda.is_available())
```

You should see something like `transformers 4.47.1 | datasets 3.2.0 | GPU: True`. If `GPU: False`, fix the runtime type before continuing.

**Dataset.** `dair-ai/emotion` (https://huggingface.co/datasets/dair-ai/emotion) is 20,000 English tweets labelled with one of six emotions, already split into train (16,000), validation (2,000) and test (2,000). `load_dataset` downloads it (a few MB) into the Hugging Face cache; nothing goes into this repo.

---

## Step 1 — Load the dataset with the datasets library

**What and why.** `load_dataset` returns a `DatasetDict` of Arrow-backed tables: fast, memory-mapped, and easy to transform with `.map`. Before training anything, look at the label names, the class balance and the text lengths. Emotion is **imbalanced** (lots of joy and sadness, little surprise), which is why you will report **macro F1**, not just accuracy.

**Colab cell 1.1:**

```python
from datasets import load_dataset
import pandas as pd

ds = load_dataset("dair-ai/emotion")
print(ds)
LABELS = ds["train"].features["label"].names
print(LABELS)

df = ds["train"].to_pandas()
df["label_name"] = df["label"].map(dict(enumerate(LABELS)))
print(df["label_name"].value_counts(normalize=True).round(3))
print(df.sample(3, random_state=1)[["text", "label_name"]].to_string())
```

**You should see something like:**

```text
DatasetDict({
    train: Dataset({features: ['text', 'label'], num_rows: 16000})
    validation: Dataset({features: ['text', 'label'], num_rows: 2000})
    test: Dataset({features: ['text', 'label'], num_rows: 2000})
})
['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
label_name
joy         0.335
sadness     0.292
anger       0.135
fear        0.121
love        0.082
surprise    0.036
                                                text label_name
...  i feel like i am still looking at a blank canvas ...    sadness
```

**Colab cell 1.2 — text length in words:**

```python
df["words"] = df["text"].str.split().str.len()
print(df["words"].describe().round(1))
```

**Quick check.** Texts are short (median about 17 words, max under 70), so `max_length=128` tokens will never cut anything. "surprise" is under 4% of the data: expect it to be the hardest class.

---

## Step 2 — Tokenise and fine-tune distilbert-base-uncased with Trainer on Colab

**What and why.** The model only understands token ids from its own tokeniser, so you tokenise every split with `AutoTokenizer` for the same checkpoint. `AutoModelForSequenceClassification` loads the pretrained DistilBERT body and adds a new, randomly initialised classification head with 6 outputs; `id2label` makes predictions readable. `Trainer` runs the training loop for you: 3 epochs, learning rate 2e-5 (small, so pretrained knowledge is kept), evaluation on the validation split after each epoch, and the best epoch (by macro F1) is kept. `fp16=True` uses mixed precision on the GPU for about 2x speed.

**Colab cell 2.1 — tokenise:**

```python
from transformers import AutoTokenizer

CHECKPOINT = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)

print(tokenizer.tokenize("i didnt feel humiliated"))

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128)

encoded = ds.map(tokenize, batched=True)
print(encoded["train"].column_names)
```

You should see something like:

```text
['i', 'didn', '##t', 'feel', 'humiliated']
['text', 'label', 'input_ids', 'attention_mask']
```

No padding yet: `DataCollatorWithPadding` pads each batch to its own longest text during training, which is faster.

**Colab cell 2.2 — model, metrics, Trainer:**

```python
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

id2label = dict(enumerate(LABELS))
label2id = {name: i for i, name in id2label.items()}
model = AutoModelForSequenceClassification.from_pretrained(
    CHECKPOINT, num_labels=len(LABELS), id2label=id2label, label2id=label2id)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="macro")}

args = TrainingArguments(
    output_dir="distilbert-emotion",
    num_train_epochs=3,
    learning_rate=2e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=42,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=encoded["train"],
    eval_dataset=encoded["validation"],
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)
trainer.train()
```

**You should see something like:**

```text
Some weights of DistilBertForSequenceClassification were not initialized from the model checkpoint
at distilbert-base-uncased and are newly initialized: ['classifier.bias', 'classifier.weight', ...]
You should probably TRAIN this model on a down-stream task ...

 [1500/1500 04:52, Epoch 3/3]
Epoch   Training Loss   Validation Loss   Accuracy   F1
1       0.8211          0.2894            0.9095     0.8781
2       0.2304          0.1788            0.9330     0.9083
3       0.1461          0.1627            0.9375     0.9121
```

The warning about newly initialised weights is expected: that is the new classification head you are training.

**Quick check.** Validation F1 climbs above 0.90. Training takes under 10 minutes; if it says hours, the GPU is off. `1500` steps = 16,000 / 32 per batch × 3 epochs.

---

## Step 3 — Evaluate F1 per class and a confusion matrix

**What and why.** Overall F1 hides which emotions get confused. Evaluate once on the **test** split (never used during training), print precision, recall and F1 per class, and draw a *normalised* confusion matrix (each row sums to 1, so you read "of all real love texts, X% were predicted as joy").

**Colab cell 3.1:**

```python
import json
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

out = trainer.predict(encoded["test"])
y_true = out.label_ids
y_pred = out.predictions.argmax(-1)
print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))

RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)
metrics = {
    "model": "distilbert-emotion",
    "accuracy": round(accuracy_score(y_true, y_pred), 4),
    "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
    "f1_per_class": dict(zip(LABELS, f1_score(y_true, y_pred, average=None).round(4).tolist())),
}
(RESULTS / "distilbert_metrics.json").write_text(json.dumps(metrics, indent=2))

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=LABELS,
                                        normalize="true", values_format=".2f",
                                        cmap="Blues", ax=ax, colorbar=False)
ax.set_title("DistilBERT on dair-ai/emotion (test, row-normalised)")
fig.savefig(RESULTS / "confusion_distilbert.png", dpi=120, bbox_inches="tight")
plt.show()
print(metrics)
```

**You should see something like:**

```text
              precision    recall  f1-score   support

     sadness      0.966     0.962     0.964       581
         joy      0.950     0.950     0.950       695
        love      0.826     0.849     0.837       159
       anger      0.925     0.927     0.926       275
        fear      0.884     0.884     0.884       224
    surprise      0.750     0.773     0.761        66

    accuracy                          0.931      2000
   macro avg      0.884     0.891     0.887      2000
weighted avg      0.932     0.931     0.931      2000
```

**Download the results.** In the Colab left sidebar click the **folder icon**, open `results`, and for each file click the three dots > **Download**. Save `distilbert_metrics.json` and `confusion_distilbert.png` into the project's `results\` folder on your laptop.

**Quick check.** The confusion matrix shows the main mistakes are **love vs joy** and **surprise vs fear/joy**. That makes sense: they are close emotions and the rare classes have few examples. Write one sentence about this in your notes.

---

## Step 4 — Push the model to your Hugging Face Hub account

**What and why.** Publishing the model gives you a public, versioned artefact with a model card and a hosted inference widget, which is a strong signal on a CV. Anyone (including your future projects) can load it with one line.

**Colab cell 4.1 — log in:**

```python
from huggingface_hub import notebook_login
notebook_login()
```

Paste your **Write** token into the box and click **Login**.

**Colab cell 4.2 — push the model and tokeniser:**

```python
REPO_NAME = "distilbert-emotion"
trainer.model.push_to_hub(REPO_NAME, commit_message="DistilBERT fine-tuned on dair-ai/emotion")
tokenizer.push_to_hub(REPO_NAME)
```

**You should see something like:**

```text
model.safetensors: 100%|██████████| 268M/268M [00:09<00:00, 28.1MB/s]
CommitInfo(commit_url='https://huggingface.co/your-username/distilbert-emotion/commit/...', ...)
```

**Colab cell 4.3 — load it back from the Hub, like a stranger would:**

```python
from transformers import pipeline
from huggingface_hub import whoami
repo_id = f"{whoami()['name']}/{REPO_NAME}"
clf = pipeline("text-classification", model=repo_id, device=0 if torch.cuda.is_available() else -1)
for text in ["I can't believe they forgot my birthday again",
             "I am so excited for the trip tomorrow",
             "That noise downstairs is really scaring me"]:
    print(text, "->", clf(text)[0])
```

You should see something like:

```text
I can't believe they forgot my birthday again -> {'label': 'sadness', 'score': 0.62}
I am so excited for the trip tomorrow -> {'label': 'joy', 'score': 0.99}
That noise downstairs is really scaring me -> {'label': 'fear', 'score': 0.99}
```

**Write the model card.** Open `https://huggingface.co/your-username/distilbert-emotion`, click **Edit model card**, and add: base model, dataset, training settings (3 epochs, lr 2e-5, batch 32), test accuracy and macro F1, the per-class table, and limitations (English tweets only, weak on surprise/love). Commit.

Finally: **File > Download > Download .ipynb** and save `finetune_distilbert.ipynb` in the project folder.

**Quick check.** Open the model page in a private browser window. The **Inference** widget on the right (if enabled for your account) or the `pipeline` cell above returns sensible emotions.

---

## Step 5 — Compare with a TF-IDF baseline on the same data

**What and why.** Week 18's F1 (0.893) was on IMDB, a *different* dataset and task (2 classes), so it cannot be compared directly with this model. A fair comparison uses the same train/test split and the same metric. Run the week 18 recipe (TF-IDF + logistic regression) on `dair-ai/emotion` on your laptop. No spaCy cleaning this time, so the comparison is "classic model vs transformer" on the same raw text.

**File:** `baseline_tfidf.py`

```python
"""TF-IDF + logistic regression baseline on dair-ai/emotion (same splits as DistilBERT)."""
import json
from pathlib import Path

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

RESULTS = Path(__file__).parent / "results"


def main():
    ds = load_dataset("dair-ai/emotion")
    labels = ds["train"].features["label"].names
    train, test = ds["train"], ds["test"]

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced")),
    ])
    pipe.fit(train["text"], train["label"])
    preds = pipe.predict(test["text"])

    print(classification_report(test["label"], preds, target_names=labels, digits=3))
    metrics = {
        "model": "tfidf_logreg",
        "accuracy": round(accuracy_score(test["label"], preds), 4),
        "macro_f1": round(f1_score(test["label"], preds, average="macro"), 4),
        "f1_per_class": dict(zip(labels, f1_score(test["label"], preds, average=None).round(4).tolist())),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tfidf_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"TF-IDF  accuracy {metrics['accuracy']:.3f}  macro F1 {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
```

**File:** `compare.py`

```python
"""Compare DistilBERT and the TF-IDF baseline on the same dair-ai/emotion test set."""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"
W18_SCORE_TO_BEAT = 0.893   # week 18 TF-IDF F1 on IMDB (different dataset, for reference only)


def main():
    runs = [json.loads((RESULTS / f).read_text())
            for f in ["distilbert_metrics.json", "tfidf_metrics.json"]]
    summary = pd.DataFrame(runs).set_index("model")[["accuracy", "macro_f1"]]
    per_class = pd.DataFrame({r["model"]: r["f1_per_class"] for r in runs})
    per_class["gain"] = per_class["distilbert-emotion"] - per_class["tfidf_logreg"]

    print(summary.to_string(float_format="%.3f"))
    print("\nF1 per class:")
    print(per_class.sort_values("gain", ascending=False).to_string(float_format="%.3f"))
    gain = summary.loc["distilbert-emotion", "macro_f1"] - summary.loc["tfidf_logreg", "macro_f1"]
    print(f"\nDistilBERT beats TF-IDF by {gain:+.3f} macro F1 on the same test set.")
    print(f"(Week 18 IMDB TF-IDF F1 was {W18_SCORE_TO_BEAT}; different task, not directly comparable.)")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python baseline_tfidf.py
python compare.py
```

**You should see something like:**

```text
TF-IDF  accuracy 0.876  macro F1 0.831

                    accuracy  macro_f1
model
distilbert-emotion     0.931     0.887
tfidf_logreg           0.876     0.831

F1 per class:
          distilbert-emotion  tfidf_logreg   gain
surprise               0.761         0.652  0.109
love                   0.837         0.743  0.094
fear                   0.884         0.829  0.055
anger                  0.926         0.874  0.052
joy                    0.950         0.912  0.038
sadness                0.964         0.930  0.034

DistilBERT beats TF-IDF by +0.056 macro F1 on the same test set.
(Week 18 IMDB TF-IDF F1 was 0.893; different task, not directly comparable.)
```

**Quick check.** DistilBERT wins overall, and the biggest gains are on the rare, subtle classes. TF-IDF is still respectable and trains in seconds on a CPU; mention that trade-off. If you want a direct check against week 18, stretch goal 1 fine-tunes DistilBERT on IMDB.

Create `RESULTS.md` with the table, the confusion matrix image (`![confusion](results/confusion_distilbert.png)`) and the Hub link.

---

## Run the whole thing

1. Colab (T4 GPU): cells 1.1 to 4.3, download `results/*` and the notebook.
2. Laptop:

```bat
cd /d "D:\Data Science\10-transformers\practice\w19-distilbert-finetune"
"D:\Data Science\venv\Scripts\activate"
python baseline_tfidf.py
python compare.py
```

Final folder tree:

```text
w19-distilbert-finetune/
├── README.md
├── RESULTS.md
├── finetune_distilbert.ipynb
├── baseline_tfidf.py
├── compare.py
└── results/
    ├── distilbert_metrics.json
    ├── tfidf_metrics.json
    └── confusion_distilbert.png
```

The model itself lives on the Hub (`your-username/distilbert-emotion`), not in git.

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 10-transformers/practice/w19-distilbert-finetune
git commit -m "Week 19: fine-tuned DistilBERT on emotion (macro F1 0.89 vs 0.83 TF-IDF), model on HF Hub"
git push
```

Before committing, open the notebook in VS Code and make sure no output cell shows your token. `notebook_login()` does not print it, but check anyway.

---

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `TypeError: __init__() got an unexpected keyword argument 'eval_strategy'` | Old transformers on Colab | Run the `pip install -U transformers` cell, then **Runtime > Restart session** |
| `TypeError: ... unexpected keyword argument 'evaluation_strategy'` | Old tutorial code on a new version | Use `eval_strategy` |
| `ImportError: Using the Trainer with PyTorch requires accelerate` | `accelerate` missing or old | `!pip install -U accelerate` then restart the session |
| Training will take hours | GPU not enabled | **Runtime > Change runtime type > T4 GPU** |
| `CUDA out of memory` | Batch too large | `per_device_train_batch_size=16` |
| `ValueError: Expected input batch_size ... to match target` | Label column renamed or missing | Keep the `label` column; `DataCollatorWithPadding` renames it to `labels` |
| `401 Client Error` / `403 Forbidden` on push | Read-only token or not logged in | Create a **Write** token and rerun `notebook_login()` |
| Predictions show `LABEL_0` ... | `id2label` not passed | Pass `id2label` and `label2id` to `from_pretrained`, retrain or edit `config.json` on the Hub |
| `DatasetNotFoundError: dair-ai/emotion` | Typo or old `datasets` | Check spelling; `pip install -U datasets` |
| Colab disconnected mid-training | Idle timeout or quota | Rerun cells; keep the tab active; training is short enough to restart |

---

## Stretch goals

1. Fine-tune DistilBERT on IMDB (the week 18 data, `load_dataset("stanfordnlp/imdb")`) and beat week 18's F1 directly. Long reviews: use `max_length=512` and batch size 16.
2. Try `bert-base-uncased` or `roberta-base`; compare accuracy, training time and model size.
3. Handle the imbalance: a weighted loss (subclass `Trainer` and override `compute_loss`) and check whether surprise F1 improves.
4. Build a Gradio Space that loads your Hub model with `pipeline` (reuse the week 17 deployment steps).
5. Export to ONNX with `optimum` and compare CPU latency.

---

## What to write in the project README / resume

- Fine-tuned DistilBERT with Hugging Face `Trainer` on a 6-class emotion dataset (20k texts) on a Colab GPU, reaching **0.93 accuracy / 0.89 macro F1**, +0.06 macro F1 over a TF-IDF + logistic regression baseline on the same test set.
- Analysed per-class F1 and the confusion matrix (love vs joy, surprise vs fear) and documented limitations in a model card.
- Published the model on the Hugging Face Hub: [link], loadable with one `pipeline` call.

(Use your own numbers and link.)
