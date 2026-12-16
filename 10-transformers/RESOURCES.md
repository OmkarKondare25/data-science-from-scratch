# Part 10 — Transformers and Hugging Face: study guide

The transformer is the neural network architecture behind BERT, GPT, Claude, translation systems and modern speech and vision models. It replaced RNNs because its *attention* mechanism lets every word look at every other word at once, and it trains fast on GPUs.

Employers care because "fine-tune a pretrained model with Hugging Face" and "explain attention" are standard tasks and interview questions for ML and GenAI engineers. Parts 12–14 (LLMs, RAG, agents) all sit on top of what you learn here.

---

## Where it fits

| Plan week | Title | Mini project |
| --- | --- | --- |
| Week 19 | Transformers | [Fine-tune DistilBERT](practice/w19-distilbert-finetune/README.md) |

- **Course part:** Part 10 — Transformers.
- **Builds on:** Part 9 (training loop, softmax, embeddings, GPU on Colab) and Part 8 (tokenisation, TF-IDF baseline, F1).
- **Leads to:** portfolio project 4 (support ticket classifier, weeks 18–19), Part 12 GenAI and LLMs, Part 13 RAG (embeddings).
- **Install (once, on your laptop; Colab already has most of it):**

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install torch transformers datasets accelerate scikit-learn
```

The first time you use a model, Hugging Face downloads it to a cache folder in your user profile (`C:\Users\<you>\.cache\huggingface`). Models are not stored in this repo.

---

## The big picture

The original transformer (2017, "Attention Is All You Need") has an **encoder** that reads the input and a **decoder** that writes the output, one token at a time.

```mermaid
flowchart LR
    subgraph ENC["Encoder (x N layers) - BERT family"]
        E1["Input tokens<br/>'I love cats'"] --> E2["Token embeddings<br/>+ positional encoding"]
        E2 --> E3["Multi-head<br/>self-attention"]
        E3 --> E4["Add and norm"]
        E4 --> E5["Feed-forward"]
        E5 --> E6["Add and norm"]
    end
    subgraph DEC["Decoder (x N layers) - GPT family"]
        D1["Output so far<br/>'J aime'"] --> D2["Token embeddings<br/>+ positional encoding"]
        D2 --> D3["Masked multi-head<br/>self-attention"]
        D3 --> D4["Cross-attention<br/>(looks at encoder output)"]
        D4 --> D5["Feed-forward"]
        D5 --> D6["Linear + softmax<br/>next token: 'les'"]
    end
    E6 -- "keys and values" --> D4
```

How one attention head works inside:

```mermaid
flowchart TD
    X["Token vectors X<br/>(one row per token)"] --> Q["Q = X Wq<br/>queries: what am I looking for?"]
    X --> K["K = X Wk<br/>keys: what do I contain?"]
    X --> V["V = X Wv<br/>values: what do I pass on?"]
    Q --> S["Scores = Q K^T / sqrt(d_k)<br/>how well each query matches each key"]
    K --> S
    S --> M["Optional mask<br/>(decoder hides future tokens)"]
    M --> W["Softmax per row<br/>attention weights, each row sums to 1"]
    W --> O["Output = weights x V<br/>a context-aware vector per token"]
    V --> O
```

---

## Concepts

### 1. Attention and self-attention

**Plain English.** For each token, attention computes a weighted average of all tokens' information, where the weights say how relevant each other token is. In *self-attention*, the sentence attends to itself. In "The animal didn't cross the street because **it** was tired", self-attention lets "it" put a high weight on "animal".

Each token vector is turned into three vectors with learned weight matrices:
- **Query (Q):** what this token is looking for.
- **Key (K):** what this token offers, used for matching.
- **Value (V):** the information this token passes on.

`Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V`. Dividing by `√d_k` (the key size) keeps scores from getting huge, which would make softmax too peaky.

**Analogy.** A library search: your query is matched against every book's catalogue entry (key); you take a mix of the books' contents (values), mostly from the best matches.

```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def attention(Q, K, V):
    d_k = Q.shape[-1]
    weights = softmax(Q @ K.T / np.sqrt(d_k))
    return weights @ V, weights

X = np.array([[1.0, 0.0, 1.0, 0.0],      # token 1
              [0.0, 2.0, 0.0, 2.0],      # token 2
              [1.0, 1.0, 1.0, 1.0]])     # token 3
out, w = attention(X, X, X)              # real models use X@Wq, X@Wk, X@Wv
print(w.round(2))
# [[0.42 0.16 0.42]
#  [0.02 0.87 0.12]
#  [0.16 0.42 0.42]]
print(out.round(2))
# [[0.84 0.73 0.84 0.73]
#  [0.13 1.85 0.13 1.85]
#  [0.58 1.27 0.58 1.27]]
```

Each row of `w` sums to 1 (up to rounding) and says how much that token "listens" to each token.

**Why it beat RNNs.** An RNN passes information step by step, so word 1 reaches word 200 through 199 steps. Attention connects them in one step, and all positions are computed in parallel.

**Common mistakes**
- Thinking attention weights are a reliable explanation of the model's decision. They are a hint, not proof.
- Forgetting the cost: attention compares every token with every token, so memory grows with the square of sequence length. That is why models have a maximum length (512 tokens for BERT).

### 2. Positional encoding and multi-head attention

**Positional encoding.** Attention by itself ignores order: "dog bites man" and "man bites dog" would look the same. So a position signal is added to each token embedding. The original paper used fixed sine and cosine waves of different frequencies; BERT and GPT-2 learn a position embedding instead; newer LLMs use *rotary* position embeddings (RoPE).

```python
import math
def positional_encoding(pos, d_model):
    return [round(math.sin(pos / 10000 ** (i / d_model)) if i % 2 == 0
                  else math.cos(pos / 10000 ** ((i - 1) / d_model)), 3)
            for i in range(d_model)]
for pos in range(3):
    print(pos, positional_encoding(pos, 4))
# 0 [0.0, 1.0, 0.0, 1.0]
# 1 [0.841, 0.54, 0.01, 1.0]
# 2 [0.909, -0.416, 0.02, 1.0]
```

**Analogy.** Seat numbers added to each guest's name badge so the model knows who sits where.

**Multi-head attention.** Instead of one attention, run several (*heads*, e.g. 12 in BERT-base) in parallel on smaller slices of the vector, each with its own Q, K, V weights, then concatenate the results. Different heads learn different relationships: one tracks the previous word, one links pronouns to nouns, one follows syntax.

```python
import torch
from torch import nn
mha = nn.MultiheadAttention(embed_dim=64, num_heads=8, batch_first=True)
x = torch.randn(2, 10, 64)                  # 2 sentences, 10 tokens, 64 dims
out, weights = mha(x, x, x)                 # self-attention: Q = K = V = x
print(out.shape, weights.shape)             # torch.Size([2, 10, 64]) torch.Size([2, 10, 10])
```

A full **transformer block** = multi-head attention, add the input back (residual) and layer-normalise, then a small feed-forward network, add and normalise again. Models stack 6 to 100+ such blocks.

**Common mistakes**
- Assuming more heads always helps. Head count is a design choice tied to the embedding size (`embed_dim` must divide evenly by `num_heads`).
- Forgetting the maximum sequence length: positions beyond it have no embedding, so inputs must be truncated.

### 3. Encoder vs decoder; BERT vs GPT

| | Encoder-only | Decoder-only | Encoder-decoder |
| --- | --- | --- | --- |
| Examples | BERT, DistilBERT, RoBERTa | GPT family, Llama, Claude | T5, BART, original transformer |
| Attention | Bidirectional: each token sees left and right | Causal (masked): each token sees only earlier tokens | Encoder bidirectional, decoder causal + cross-attention |
| Pretraining task | Masked language modelling: fill in hidden words | Next-token prediction | Text-to-text (corrupt and restore, translate) |
| Best at | Understanding: classification, NER, embeddings, search | Generation: chat, code, writing | Translation, summarisation |
| Week 19 use | Fine-tune DistilBERT for emotion classification | Part 12 (LLMs via the Claude API) | Optional |

**Analogy.** BERT reads the whole page before answering a question about it. GPT writes a story one word at a time and is not allowed to peek ahead.

**DistilBERT** is a smaller BERT made by *knowledge distillation* (a small student model learns to copy a big teacher): about 40% smaller and 60% faster, keeping about 97% of BERT's accuracy on standard benchmarks. Perfect for a free Colab GPU.

**Common mistakes**
- Using a generative LLM for a simple, high-volume classification task where a fine-tuned DistilBERT is cheaper, faster and more accurate.
- Saying "BERT generates text". It fills in masked words; it is not built for generation.

### 4. Tokenisers: BPE and WordPiece

**Plain English.** Transformers do not use whole words. A *subword tokeniser* splits text into pieces from a fixed vocabulary (about 30,000 for BERT, 50,000 for GPT-2). Common words stay whole; rare words are split into known pieces, so there is never an "unknown word".
- **BPE (byte-pair encoding)** — GPT-2, RoBERTa, Llama: start from characters (or bytes) and repeatedly merge the most frequent adjacent pair into a new token.
- **WordPiece** — BERT, DistilBERT: similar merging, but picks merges that most increase the likelihood of the training data. Continuation pieces start with `##`.

**Analogy.** Lego again, but with a fixed box of bricks: common words have their own big brick; rare words are built from smaller bricks.

```python
from transformers import AutoTokenizer
bert = AutoTokenizer.from_pretrained("bert-base-uncased")
print(bert.tokenize("Tokenization is fun"))
# ['token', '##ization', 'is', 'fun']
enc = bert("Hello world")
print(enc["input_ids"])                       # [101, 7592, 2088, 102]
print(bert.convert_ids_to_tokens(enc["input_ids"]))
# ['[CLS]', 'hello', 'world', '[SEP]']

gpt2 = AutoTokenizer.from_pretrained("gpt2")
print(gpt2.tokenize("Hello world"))           # ['Hello', 'Ġworld']   (Ġ marks a space)

batch = bert(["short one", "a slightly longer sentence here"],
             padding=True, truncation=True, max_length=16, return_tensors="pt")
print(batch["input_ids"].shape, batch["attention_mask"][0].tolist())
# torch.Size([2, 7]) [1, 1, 1, 1, 0, 0, 0]
```

- `[CLS]` starts every BERT input; its final vector is used for classification. `[SEP]` ends a sentence. `[PAD]` fills short inputs; the **attention mask** (1 = real token, 0 = padding) tells the model to ignore padding.
- Always use the tokeniser that matches the model (`AutoTokenizer.from_pretrained(same_name)`).

**Common mistakes**
- Cleaning text (lemmatising, removing stop words) before a transformer. Feed natural text; the model was pretrained on it.
- Mixing tokenisers and models from different checkpoints, which gives nonsense ids.
- Counting words instead of tokens when checking length limits. One word can be several tokens.

### 5. Hugging Face pipelines, datasets and Trainer

Hugging Face is the main hub for open models and datasets, with three libraries you use together:

| Library | What it does | Key objects |
| --- | --- | --- |
| `transformers` | Load and run models and tokenisers | `pipeline`, `AutoTokenizer`, `AutoModelFor...`, `Trainer`, `TrainingArguments` |
| `datasets` | Load, process and cache datasets fast | `load_dataset`, `Dataset.map`, `DatasetDict` |
| `huggingface_hub` | Log in, upload and download models and Spaces | `login`, `HfApi`, `push_to_hub` |

**Pipelines** — inference in three lines:

```python
from transformers import pipeline
clf = pipeline("sentiment-analysis")   # downloads a default English sentiment model
print(clf("I loved this film, the ending was perfect."))
# something like [{'label': 'POSITIVE', 'score': 0.9998}]

zero = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
print(zero("My card was charged twice", candidate_labels=["billing", "delivery", "account"])["labels"][0])
# billing
```

**Datasets** — load and transform:

```python
from datasets import load_dataset
ds = load_dataset("dair-ai/emotion")
print(ds)
# DatasetDict({
#     train: Dataset({features: ['text', 'label'], num_rows: 16000})
#     validation: Dataset({features: ['text', 'label'], num_rows: 2000})
#     test: Dataset({features: ['text', 'label'], num_rows: 2000})
# })
print(ds["train"].features["label"].names)
# ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
tokenised = ds.map(lambda b: bert(b["text"], truncation=True), batched=True)
```

`Dataset.map(..., batched=True)` processes thousands of rows at a time and caches the result on disk. `ds["train"].to_pandas()` gives a DataFrame for exploration.

**Trainer** — the training loop from Part 9, packaged: batching, GPU, mixed precision, evaluation each epoch, checkpointing, logging, and pushing to the Hub.

```python
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          Trainer, TrainingArguments)
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=6)
args = TrainingArguments(output_dir="out", eval_strategy="epoch", num_train_epochs=2,
                         per_device_train_batch_size=32, learning_rate=2e-5)
trainer = Trainer(model=model, args=args,
                  train_dataset=tokenised["train"], eval_dataset=tokenised["validation"],
                  data_collator=DataCollatorWithPadding(bert), compute_metrics=None)
# trainer.train()
```

`DataCollatorWithPadding` pads each batch only to its own longest sequence (*dynamic padding*), which is faster than padding everything to 512.

**Common mistakes**
- Old tutorials use `evaluation_strategy=`; current versions use `eval_strategy=`.
- Running `Trainer` on a laptop CPU for a full fine-tune. Use Colab or Kaggle with a GPU.
- Forgetting `num_labels` (and `id2label`/`label2id`), which gives a head of the wrong size or unreadable labels like `LABEL_3`.

### 6. Fine-tuning a pretrained model

**Plain English.** Take a model pretrained on huge amounts of text (it already "understands" English), add a small classification head on top of the `[CLS]` vector, and train the whole thing for 2–4 epochs on your labelled data with a small learning rate (about 2e-5 to 5e-5). It is transfer learning (Part 9, concept 10) for text.

```mermaid
flowchart LR
    A["Pretrained checkpoint<br/>distilbert-base-uncased"] --> B["Add classification head<br/>Linear 768 to n_labels"]
    C["Your labelled data<br/>dair-ai/emotion"] --> D["Tokenise<br/>same tokeniser"]
    B --> E["Trainer<br/>2-4 epochs, lr 2e-5, GPU"]
    D --> E
    E --> F["Evaluate<br/>macro F1, confusion matrix"]
    F --> G["push_to_hub<br/>your-username/model-name"]
    G --> H["pipeline('text-classification',<br/>model='your-username/model-name')"]
```

| Approach | Labelled data needed | Cost | When |
| --- | --- | --- | --- |
| Zero-shot pipeline or LLM prompt | None | Slow / pay per call | Prototype, few examples |
| Frozen embeddings + logistic regression | Hundreds | Cheap | Quick strong baseline |
| Full fine-tune (DistilBERT, BERT) | Thousands | One GPU-hour | Best accuracy at low inference cost |
| Parameter-efficient (LoRA) | Thousands | Cheaper for big models | Large models (Part 12) |

**Typical results to expect** on dair-ai/emotion: TF-IDF + logistic regression about 0.86–0.88 accuracy; fine-tuned DistilBERT about 0.92–0.93 accuracy.

**Common mistakes**
- Learning rate like 1e-3 (fine for training from scratch) destroys pretrained weights. Use 2e-5 to 5e-5.
- Too many epochs on a small dataset: validation loss rises after epoch 2–3. Keep the best checkpoint (`load_best_model_at_end=True`).
- Comparing a fine-tuned model on one dataset with a baseline on a different dataset. Always compare on the same test split.

---

## Cheat sheet

| Task | Code |
| --- | --- |
| Quick inference | `pipeline("text-classification", model="name")(texts)` |
| Load tokeniser / model | `AutoTokenizer.from_pretrained(name)`, `AutoModelForSequenceClassification.from_pretrained(name, num_labels=n, id2label=..., label2id=...)` |
| Tokenise | `tok(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")` |
| See tokens | `tok.tokenize(text)`, `tok.convert_ids_to_tokens(ids)`, `tok.decode(ids)` |
| Load dataset | `load_dataset("dair-ai/emotion")`, `load_dataset("csv", data_files="x.csv")` |
| Transform dataset | `ds.map(fn, batched=True)`, `ds.remove_columns([...])`, `ds.rename_column("label", "labels")` |
| To pandas | `ds["train"].to_pandas()` |
| Train | `Trainer(model, args, train_dataset, eval_dataset, data_collator, compute_metrics)`, `trainer.train()` |
| Key args | `eval_strategy="epoch"`, `save_strategy="epoch"`, `load_best_model_at_end=True`, `metric_for_best_model="f1"`, `fp16=True`, `report_to="none"` |
| Evaluate / predict | `trainer.evaluate()`, `trainer.predict(ds).predictions.argmax(-1)` |
| Save locally | `trainer.save_model("dir")`, `tok.save_pretrained("dir")` |
| Log in to Hub | `from huggingface_hub import notebook_login; notebook_login()` (Colab) or `login()` |
| Push | `model.push_to_hub("name")`, `tok.push_to_hub("name")` |
| Attention in PyTorch | `nn.MultiheadAttention(d, heads, batch_first=True)` |
| GPU check | `torch.cuda.is_available()` |

---

## Practice exercises

1. **(Easy)** Run `pipeline("sentiment-analysis")` on 5 sentences you write, including one sarcastic one. Which does it get wrong?
2. **(Easy)** Tokenise "Unbelievably, the transformer tokenised everything" with `bert-base-uncased` and `gpt2`. Count tokens for each.
3. **(Easy)** Load `dair-ai/emotion`, convert the training split to pandas and print the class counts with label names.
4. **(Medium)** Extend the NumPy attention function with a *causal mask* so token *i* can only attend to tokens 0..*i*. Check the weight matrix is lower-triangular.
5. **(Medium)** Implement multi-head attention in NumPy with 2 heads on 4-dimensional vectors (split the last dimension in two, attend, concatenate).
6. **(Medium)** Use the zero-shot pipeline to label 10 customer messages into "billing", "delivery", "account", "other".
7. **(Medium)** Compute the token-length distribution of the emotion training set with the DistilBERT tokeniser. What `max_length` covers 99% of texts?
8. **(Hard)** Fine-tune `distilbert-base-uncased` on 2,000 emotion training examples only, and compare with the full-data model. How much does data size matter?
9. **(Hard)** Get the `[CLS]` vectors (`model.distilbert(**batch).last_hidden_state[:, 0]`) from a *frozen* DistilBERT, train logistic regression on them and compare with full fine-tuning.
10. **(Hard)** Watch Karpathy's "Let's build GPT" and train the tiny character-level model on a text of your choice in Colab.

<details>
<summary>Answers</summary>

1. Sarcasm ("Great, another two-hour delay") is usually labelled POSITIVE; the model reads surface words.
2. Use `len(tok.tokenize(text))` for each. BERT lowercases and uses `##` pieces; GPT-2 keeps case and marks spaces with `Ġ`. Counts differ by a few tokens.
3. ```python
   df = load_dataset("dair-ai/emotion")["train"].to_pandas()
   names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
   print(df["label"].map(dict(enumerate(names))).value_counts())
   # joy and sadness are the largest classes; surprise the smallest
   ```
4. ```python
   n = len(X); mask = np.triu(np.ones((n, n)), k=1).astype(bool)
   scores = X @ X.T / np.sqrt(X.shape[1]); scores[mask] = -np.inf
   w = softmax(scores)   # upper triangle is 0
   ```
5. `heads = [attention(X[:, i*2:(i+1)*2], X[:, i*2:(i+1)*2], X[:, i*2:(i+1)*2])[0] for i in range(2)]; out = np.concatenate(heads, axis=1)`. Real models also apply learned projections before and after.
6. `zero(msgs, candidate_labels=[...])` returns a list of dicts; take `["labels"][0]` from each.
7. `lens = [len(x) for x in tok(df["text"].tolist())["input_ids"]]; np.percentile(lens, 99)`. Emotion texts are short; a `max_length` of about 64–90 covers 99%.
8. `ds["train"].shuffle(seed=42).select(range(2000))`. Expect a few points lower F1, with the rare classes (surprise, love) hurt most.
9. Frozen `[CLS]` features + logistic regression typically land between TF-IDF and full fine-tuning.
10. Follow the video's notebook; the loss falls from about 4.2 to under 2 and the samples start to look like the source text.

</details>

---

## Interview questions

1. **Explain self-attention in simple terms. What are Q, K and V?**
2. **Why divide by √d_k in scaled dot-product attention?**
3. **Why do transformers need positional encoding?**
4. **What is multi-head attention and why use several heads?**
5. **Compare BERT and GPT.**
6. **What is a subword tokeniser and why do transformers use one?**
7. **Walk me through fine-tuning BERT for text classification.**
8. **What is DistilBERT and when would you choose it?**
9. **What are the main limitations of transformers?**
10. **When would you NOT fine-tune a transformer?**

<details>
<summary>Model answers</summary>

1. Each token builds a query (what it looks for), a key (what it offers) and a value (its content). Its output is the average of all values, weighted by softmax of query-key similarity, so each token's new vector mixes in information from the tokens most relevant to it.
2. Dot products grow with vector size. Large scores push softmax into regions where one weight is about 1 and gradients are tiny. Dividing by √d_k keeps the variance stable.
3. Attention treats the input as an unordered set. Adding position information (sinusoidal, learned or rotary) lets the model distinguish word order.
4. Several attention operations run in parallel on lower-dimensional projections, each with its own weights, and their outputs are concatenated. Different heads can capture different relationships (syntax, coreference, nearby words).
5. BERT is an encoder trained with masked language modelling and sees context in both directions, which is good for understanding tasks. GPT is a decoder trained to predict the next token with causal masking, which is good for generation.
6. It splits words into frequent pieces from a fixed vocabulary (BPE, WordPiece). This keeps the vocabulary small, handles rare and new words without an "unknown" token, and shares pieces across related words.
7. Load the checkpoint's tokeniser and a sequence-classification model with `num_labels`. Tokenise with truncation, use dynamic padding, train 2–4 epochs with AdamW at about 2e-5 on a GPU, evaluate macro F1 on a validation set each epoch, keep the best checkpoint, report on the test set, then push to the Hub or serve.
8. A distilled BERT, about 40% smaller and 60% faster with about 97% of the quality. Choose it when latency, cost or a small GPU matter more than the last point of accuracy.
9. Attention cost grows with the square of the sequence length; fixed context limits; large compute and memory; need for lots of pretraining data; hard to interpret; can learn biases from the data.
10. When there are very few labels (use zero-shot or an LLM prompt), when a TF-IDF baseline already meets the requirement at a fraction of the cost, when latency or hardware is very constrained, or when the task needs explainable features.

</details>

---

## Resources

**Watch**
- 3Blue1Brown — Transformers explained visually — search YouTube for "3Blue1Brown transformers explained visually attention" (channel: [3Blue1Brown](https://www.youtube.com/@3blue1brown)); watch first for intuition about attention.
- Karpathy — Let's build GPT from scratch — search YouTube for "Karpathy let's build GPT from scratch in code" (channel: [Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy)); about 2 hours, builds a small decoder-only transformer. Best after concepts 1–3.
- [Andrej Karpathy — Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) — the series that contains the GPT video, if you want the full path.

**Read**
- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/) — the clearest picture-by-picture explanation of the encoder-decoder and attention. Read before the mini project.
- [Free book: Dive into Deep Learning](https://d2l.ai/) — attention and transformer chapters with runnable code.
- [Build a Large Language Model from Scratch (Raschka) — code repo](https://github.com/rasbt/LLMs-from-scratch) — notebooks that implement attention and GPT in PyTorch step by step.

**Do**
- [Hugging Face courses (LLM / NLP course)](https://huggingface.co/learn) — chapters on pipelines, tokenisers, datasets and fine-tuning with Trainer; do the fine-tuning chapter alongside the mini project.
- Mini project: [w19 Fine-tune DistilBERT](practice/w19-distilbert-finetune/README.md).
- Portfolio: [Project 4 — Support ticket classifier and router](../projects/p4-ticket-classifier/README.md).

---

## Self-check

- [ ] I can explain self-attention, Q/K/V and the √d_k scaling, and code it in NumPy.
- [ ] I can explain why positional encoding is needed and what multi-head attention adds.
- [ ] I can draw the encoder-decoder diagram and say where BERT and GPT fit.
- [ ] I can explain BPE and WordPiece and read `[CLS]`, `[SEP]`, `##` and attention masks.
- [ ] I can use `pipeline`, `load_dataset`, `Dataset.map` and `AutoTokenizer`.
- [ ] I can fine-tune DistilBERT with `Trainer` on a Colab GPU and report macro F1 and a confusion matrix.
- [ ] I can push a model to the Hugging Face Hub and load it back with `pipeline`.
- [ ] I can say when a TF-IDF baseline, a fine-tuned transformer or an LLM prompt is the right choice.
