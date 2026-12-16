# Part 8 — NLP (natural language processing): study guide

NLP is how computers read text: emails, reviews, support tickets, contracts, chat messages. Classic NLP (this part) turns words into numbers with counting tricks and word vectors, then uses normal ML models on top.

Employers care because most company data is text, and classic NLP is still the fast, cheap, explainable *baseline* every transformer or LLM project is compared against. Knowing TF-IDF, spaCy and embeddings is expected in ML and GenAI engineer interviews.

---

## Where it fits

| Plan week | Title | Mini project |
| --- | --- | --- |
| Week 18 | Classic NLP | [Movie review sentiment](practice/w18-imdb-sentiment/README.md) |

- **Course part:** Part 8 — NLP.
- **Builds on:** Part 5 (logistic regression, F1) and Part 9 (PyTorch training loop, LSTM).
- **Leads to:** Part 10 Transformers (week 19 beats this week's TF-IDF score with DistilBERT) and portfolio project 4 (support ticket classifier, weeks 18–19).
- **Install (once):**

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install scikit-learn pandas nltk spacy
python -m spacy download en_core_web_sm
```

`en_core_web_sm` is spaCy's small English model (about 12 MB). For word vectors inside spaCy use `en_core_web_md` (about 40 MB) instead.

---

## The big picture

Every classic NLP project follows the same pipeline:

```mermaid
flowchart LR
    A["Raw text<br/>'Loved it!! 10/10'"] --> B["Clean<br/>lowercase, strip HTML"]
    B --> C["Tokenise<br/>split into words"]
    C --> D["Normalise<br/>stop words, lemmatise"]
    D --> E{"Turn into numbers"}
    E --> F["Bag of words / TF-IDF<br/>sparse counts"]
    E --> G["Word embeddings<br/>word2vec, GloVe"]
    F --> H["Linear model<br/>logistic regression, SVM"]
    G --> I["Neural model<br/>LSTM"]
    H --> J["Evaluate<br/>F1, confusion matrix,<br/>wrong predictions"]
    I --> J
```

Which approach when:

```mermaid
flowchart TD
    Q1{"How much labelled text?"} -- "under ~1,000 examples" --> R1["TF-IDF + logistic regression<br/>or zero-shot with an LLM (Part 12)"]
    Q1 -- "thousands or more" --> Q2{"Need best accuracy<br/>and have a GPU?"}
    Q2 -- no --> R2["TF-IDF + linear model<br/>(fast, explainable baseline)"]
    Q2 -- yes --> R3["Fine-tune a transformer (Part 10)<br/>LSTM + GloVe is the classic middle ground"]
    Q1 -- "need entities (names, places, amounts)" --> R4["spaCy NER, or train a custom NER"]
```

---

## Concepts

### 1. Tokenisation

**Plain English.** Splitting text into units called *tokens*, usually words and punctuation. Everything else in NLP works on tokens.

**Analogy.** Cutting a sentence into Lego bricks before you can sort them.

Naive `split()` fails on punctuation and contractions. Use a real tokeniser:

```python
import re
text = "I didn't like it. Worst film of 2024!"
print(text.split())
# ['I', "didn't", 'like', 'it.', 'Worst', 'film', 'of', '2024!']
print(re.findall(r"[a-z0-9']+", text.lower()))
# ['i', "didn't", 'like', 'it', 'worst', 'film', 'of', '2024']

import spacy
nlp = spacy.load("en_core_web_sm")
print([t.text for t in nlp(text)])
# ['I', 'did', "n't", 'like', 'it', '.', 'Worst', 'film', 'of', '2024', '!']
```

Transformers use *subword* tokenisers (BPE, WordPiece) instead; see Part 10.

**Common mistakes**
- Using `str.split()` in a real project: "it." and "it" become different words.
- Tokenising training and new data differently. Put cleaning inside one function and reuse it.

### 2. Stop words

**Plain English.** Very common words ("the", "is", "and") that carry little meaning on their own. Removing them shrinks the vocabulary.

```python
from spacy.lang.en.stop_words import STOP_WORDS
print(len(STOP_WORDS))                       # 326 (varies a little by version)
print({"the", "not", "no", "never"} <= STOP_WORDS)   # True
```

**Warning for sentiment:** "not", "no" and "never" are stop words in spaCy and NLTK, but "not good" means the opposite of "good". Keep negations when the task is sentiment:

```python
NEGATIONS = {"not", "no", "never", "nor"}
custom_stops = STOP_WORDS - NEGATIONS
```

**Common mistakes**
- Removing stop words before a transformer or LSTM. Those models use grammar; keep the text natural.
- Removing negations for sentiment (see above).

### 3. Stemming and lemmatisation

**Plain English.** Both reduce words to a base form so "run", "runs" and "running" count as one word.
- **Stemming** chops endings with rules. Fast, but produces non-words ("studies" to "studi").
- **Lemmatisation** looks the word up using grammar to get the dictionary form (*lemma*): "studies" to "study", "were" to "be". Slower, cleaner.

**Analogy.** Stemming is cutting a word with scissors at a fixed spot. Lemmatisation is looking it up in a dictionary.

```python
from nltk.stem import PorterStemmer
ps = PorterStemmer()
print([ps.stem(w) for w in ["running", "studies", "connection", "happily"]])
# ['run', 'studi', 'connect', 'happili']

import spacy
nlp = spacy.load("en_core_web_sm")
print([t.lemma_ for t in nlp("The cats were running")])
# ['the', 'cat', 'be', 'run']
```

**Common mistakes**
- Lemmatising word by word without context; spaCy needs the whole sentence to know whether "saw" is a noun or a verb.
- Stemming text that users will see. Stems are for models only.

### 4. Bag of words (BoW)

**Plain English.** Build a vocabulary of every word in the training texts. Represent each document as a vector of word counts. Word order is ignored, hence "bag".

**Analogy.** Tipping a sentence's words into a bag and counting how many of each you have.

```python
from sklearn.feature_extraction.text import CountVectorizer
docs = ["the movie was great", "the movie was boring", "great acting great story"]
cv = CountVectorizer()
X = cv.fit_transform(docs)          # sparse matrix: 3 documents x 7 words
print(cv.get_feature_names_out())
# ['acting' 'boring' 'great' 'movie' 'story' 'the' 'was']
print(X.toarray())
# [[0 0 1 1 0 1 1]
#  [0 1 0 1 0 1 1]
#  [1 0 2 0 1 0 0]]
```

**N-grams** keep a little word order by also counting pairs (bigrams):

```python
cv2 = CountVectorizer(ngram_range=(1, 2)).fit(["not good at all"])
print(cv2.get_feature_names_out())
# ['all' 'at' 'at all' 'good' 'good at' 'not' 'not good']
```

**Common mistakes**
- Calling `fit_transform` on test data. Fit the vocabulary on training data only, then `transform` the test data.
- Converting the sparse matrix to dense with `.toarray()` on large data, which can use gigabytes of RAM.

### 5. TF-IDF

**Plain English.** *Term frequency × inverse document frequency.* Like bag of words, but each count is weighted down if the word appears in many documents. Words that are common everywhere ("the", "movie") get low weight; words that are frequent in *this* document but rare overall ("boring") get high weight.

`tfidf(word, doc) = tf(word, doc) × log((1 + N) / (1 + df(word))) + ...` (scikit-learn adds smoothing, then scales each row to length 1).

**Analogy.** At a film-review party everyone says "movie". The person who says "boring" five times is the one telling you something.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
tf = TfidfVectorizer()
T = tf.fit_transform(docs)
print(T.toarray().round(2))
# [[0.   0.   0.5  0.5  0.   0.5  0.5 ]
#  [0.   0.6  0.   0.46 0.   0.46 0.46]
#  [0.48 0.   0.73 0.   0.48 0.   0.  ]]
```

In row 2, "boring" (only in one document) gets 0.6, more than "movie" (0.46).

Useful settings: `ngram_range=(1, 2)`, `min_df=2` (drop words seen in fewer than 2 documents), `max_df=0.9`, `max_features=50_000`, `sublinear_tf=True`.

**Common mistakes**
- Fitting TF-IDF on all data before the train/test split (data leakage). Put it inside a scikit-learn `Pipeline`.
- Expecting TF-IDF to know synonyms. "Great" and "excellent" are unrelated columns; embeddings fix that.

### 6. Word embeddings: word2vec and GloVe

**Plain English.** An *embedding* is a dense vector (for example 100 numbers) for each word, learned so that words used in similar contexts get similar vectors. "King" and "queen" end up close; "king" and "banana" far apart.
- **word2vec** (Google, 2013) trains a small neural network to predict a word from its neighbours (CBOW) or neighbours from a word (skip-gram).
- **GloVe** (Stanford, 2014) learns vectors from global word co-occurrence counts.
- Both give **one vector per word**, whatever the context, so "bank" (river) and "bank" (money) share a vector. Transformers (Part 10) fix that with *contextual* embeddings.

**Analogy.** A map where every word has a location; neighbours on the map mean similar things. Directions on the map carry meaning: king − man + woman ≈ queen.

**Measuring closeness:** cosine similarity, from −1 (opposite) to 1 (same direction).

```python
import numpy as np
def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
print(round(cosine(np.array([1.0, 2.0]), np.array([2.0, 4.1])), 3))   # 1.0
print(round(cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 3))   # 0.0

# Pretrained vectors through spaCy (python -m spacy download en_core_web_md)
import spacy
nlp = spacy.load("en_core_web_md")
print(nlp("king").similarity(nlp("queen")))    # something like 0.73
print(nlp("king").similarity(nlp("banana")))   # something like 0.17
```

**Reading GloVe files.** The GloVe download (week 18) is a text file: each line is a word followed by its numbers.

```python
from pathlib import Path
def load_glove(path: Path, dim: int = 100) -> dict[str, np.ndarray]:
    vectors = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            word, *nums = line.rstrip().split(" ")
            if len(nums) == dim:
                vectors[word] = np.asarray(nums, dtype=np.float32)
    return vectors
```

**Common mistakes**
- Averaging word vectors of a whole review and expecting it to capture negation ("not good" averages close to "good").
- Opening GloVe files without `encoding="utf-8"` on Windows (`UnicodeDecodeError`).

### 7. spaCy pipelines and named entity recognition (NER)

**Plain English.** `spacy.load()` returns a *pipeline*: a tokenizer followed by components (part-of-speech tagger, dependency parser, lemmatizer, NER). Calling `nlp(text)` runs them all and returns a `Doc` whose tokens carry `.lemma_`, `.pos_`, `.is_stop`, and whose `.ents` hold the *named entities*: people, organisations, places, money, dates.

**Analogy.** An assembly line: each station adds one label to every word.

```python
import spacy
nlp = spacy.load("en_core_web_sm")
print(nlp.pipe_names)
# ['tok2vec', 'tagger', 'parser', 'attribute_ruler', 'lemmatizer', 'ner']

doc = nlp("Apple is looking at buying U.K. startup for $1 billion")
for ent in doc.ents:
    print(ent.text, ent.label_)
# Apple ORG
# U.K. GPE
# $1 billion MONEY

for tok in doc[:3]:
    print(tok.text, tok.lemma_, tok.pos_, tok.is_stop)
# Apple Apple PROPN False
# is be AUX True
# looking look VERB False
```

**Speed.** For many texts, use `nlp.pipe` and switch off components you do not need:

```python
texts = ["first review ...", "second review ..."] * 1000
for doc in nlp.pipe(texts, batch_size=500, disable=["parser", "ner"]):
    lemmas = [t.lemma_ for t in doc if not t.is_punct]
```

`spacy.explain("GPE")` prints "Countries, cities, states".

**Common mistakes**
- Calling `nlp(text)` in a Python loop over 50,000 texts with all components on. Use `nlp.pipe` and `disable`.
- Expecting the small model to recognise domain entities (invoice numbers, product codes). Train a custom NER or use rules (`EntityRuler`).

### 8. Text classification with TF-IDF + linear models

**Plain English.** Put TF-IDF and a linear classifier (logistic regression or linear SVM) in one scikit-learn `Pipeline`. Each word gets a learned weight; positive weights push towards one class. It trains in seconds, handles 100,000 features easily, and you can read the top words per class, which makes it explainable.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

texts = ["loved it", "great film", "wonderful acting", "awful film",
         "boring plot", "hated it", "great plot", "terrible acting"]
y = [1, 1, 1, 0, 0, 0, 1, 0]
clf = make_pipeline(TfidfVectorizer(), LogisticRegression())
clf.fit(texts, y)
print(clf.predict(["great acting", "boring film"]))    # [1 0]
print(clf.predict_proba(["great acting"]).round(2))    # [[0.41 0.59]]
```

**Evaluate with F1.** *Precision* = of the items predicted positive, how many were right. *Recall* = of the real positives, how many were found. *F1* = their harmonic mean. For several classes use **macro F1** (average over classes, each class counts equally) when classes are imbalanced.

```python
from sklearn.metrics import classification_report, f1_score
# print(classification_report(y_test, y_pred, digits=3))
# f1_score(y_test, y_pred, average="macro")
```

**Most informative words:**

```python
import numpy as np
vec, lr = clf.named_steps["tfidfvectorizer"], clf.named_steps["logisticregression"]
words = vec.get_feature_names_out()
order = np.argsort(lr.coef_[0])
print("negative:", words[order[:3]], "positive:", words[order[-3:]])
```

**Common mistakes**
- Reporting accuracy only on imbalanced data. Report F1 (macro) and a confusion matrix.
- Tuning `C` on the test set. Use cross-validation or a validation split.

### 9. Sequence models for text (LSTM)

**Plain English.** Bag-of-words ignores order. An LSTM (see Part 9, concept 12) reads tokens one at a time and keeps a memory, so "not good" and "good, not" can differ. The text pipeline for an LSTM:

1. Build a vocabulary from training tokens (top 20,000 words); map each word to an integer id. Id 0 = padding, id 1 = unknown word.
2. Cut or pad every review to the same length (for example 200 tokens).
3. `nn.Embedding` turns ids into vectors. Initialise it with GloVe vectors so the model starts knowing word meanings.
4. `nn.LSTM` reads the vectors; its last hidden state goes into `nn.Linear` for the class.

```python
import torch
from torch import nn

class LSTMClassifier(nn.Module):
    def __init__(self, embedding_matrix: torch.Tensor, hidden=128, n_classes=2):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(embedding_matrix, freeze=True, padding_idx=0)
        self.lstm = nn.LSTM(embedding_matrix.shape[1], hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids):                     # ids: (batch, seq_len)
        _, (h, _) = self.lstm(self.emb(ids))    # h: (2, batch, hidden)
        return self.out(torch.cat([h[-2], h[-1]], dim=1))

model = LSTMClassifier(torch.randn(20_000, 100))
print(model(torch.randint(0, 20_000, (4, 200))).shape)   # torch.Size([4, 2])
```

**Keras equivalent (course):** `layers.Embedding(20000, 100, weights=[matrix], trainable=False)`, `layers.Bidirectional(layers.LSTM(128))`, `layers.Dense(1, activation="sigmoid")`.

**Common mistakes**
- Building the vocabulary on all data (leakage) or forgetting an "unknown" id for new words.
- Cutting long reviews from the *end* when the verdict is often in the last sentences. Try keeping the last 200 tokens instead.
- Expecting an LSTM to beat TF-IDF easily on 25,000 reviews. Often it only matches it; transformers are the real jump.

---

## Cheat sheet

| Task | Code |
| --- | --- |
| Load spaCy | `nlp = spacy.load("en_core_web_sm")` |
| Process many texts | `nlp.pipe(texts, batch_size=500, disable=["parser", "ner"])` |
| Token attributes | `t.text, t.lemma_, t.pos_, t.is_stop, t.is_punct, t.like_num` |
| Entities | `[(e.text, e.label_) for e in doc.ents]`, `spacy.explain(label)` |
| Stop words | `from spacy.lang.en.stop_words import STOP_WORDS` |
| Stemming | `nltk.stem.PorterStemmer().stem(word)` |
| Bag of words | `CountVectorizer(ngram_range=(1, 2), min_df=2)` |
| TF-IDF | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)` |
| Vocabulary | `vec.get_feature_names_out()` |
| Classifier | `make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))` |
| Metrics | `classification_report(y, p, digits=3)`, `f1_score(y, p, average="macro")`, `ConfusionMatrixDisplay.from_predictions(y, p)` |
| Cosine similarity | `a @ b / (norm(a) * norm(b))` |
| Remove HTML tags | `re.sub(r"<[^>]+>", " ", text)` |
| Embedding layer | `nn.Embedding.from_pretrained(matrix, freeze=True, padding_idx=0)` |
| LSTM | `nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)` |

---

## Practice exercises

1. **(Easy)** Tokenise "Dr. Smith paid $40 for 2 tickets!" with `split()`, a regex and spaCy. Compare.
   *Hint:* look at how "$40" and "Dr." are handled.
2. **(Easy)** Lemmatise "The children were playing with their toys" and remove stop words, keeping negations.
3. **(Easy)** Run `CountVectorizer` on three short sentences of your own and explain one row of the matrix.
4. **(Medium)** Show that TF-IDF gives a lower weight to a word that appears in every document. Use 4 sentences that all contain "movie".
5. **(Medium)** Extract all `ORG` and `MONEY` entities from 5 news-style sentences you write.
6. **(Medium)** Train TF-IDF + logistic regression on the 20 Newsgroups data (`sklearn.datasets.fetch_20newsgroups(subset="train", categories=[...4 categories...])`) and report macro F1 on `subset="test"`.
7. **(Medium)** Print the 10 most positive and 10 most negative words from exercise 6's model for one category.
8. **(Hard)** Compare unigrams vs `ngram_range=(1, 2)` on the same data. Which wins and why?
9. **(Hard)** Using GloVe 100d, find the 5 nearest words to "excellent" by cosine similarity.
10. **(Hard)** Write a function that turns a list of texts into padded id tensors (vocabulary from training texts only, 0 = pad, 1 = unknown).

<details>
<summary>Answers</summary>

1. `split()` keeps "tickets!" with punctuation; the regex `[a-z0-9']+` loses "$"; spaCy gives `['Dr.', 'Smith', 'paid', '$', '40', 'for', '2', 'tickets', '!']`.
2. ```python
   doc = nlp("The children were playing with their toys")
   keep = STOP_WORDS - {"not", "no", "never", "nor"}
   print([t.lemma_ for t in doc if t.lemma_.lower() not in keep and not t.is_punct])
   # ['child', 'play', 'toy']
   ```
3. Each row is a sentence; each column a vocabulary word (alphabetical); each value the count of that word in that sentence.
4. "movie" has document frequency = N, so its IDF is the minimum (1.0 after smoothing) and its normalised weight is lower than rarer words in the same row.
5. `[(e.text, e.label_) for doc in nlp.pipe(sents) for e in doc.ents if e.label_ in {"ORG", "MONEY"}]`
6. ```python
   from sklearn.datasets import fetch_20newsgroups
   cats = ["sci.space", "rec.autos", "comp.graphics", "talk.politics.misc"]
   tr = fetch_20newsgroups(subset="train", categories=cats, remove=("headers", "footers", "quotes"))
   te = fetch_20newsgroups(subset="test", categories=cats, remove=("headers", "footers", "quotes"))
   clf = make_pipeline(TfidfVectorizer(min_df=2), LogisticRegression(max_iter=1000)).fit(tr.data, tr.target)
   print(f1_score(te.target, clf.predict(te.data), average="macro"))   # around 0.85
   ```
7. `order = np.argsort(lr.coef_[k]); words[order[-10:]], words[order[:10]]` for class index `k`.
8. Bigrams usually win by 1–2 points because they capture phrases like "not good" and "space shuttle", at the cost of a larger vocabulary.
9. Load with `load_glove`, stack into a matrix, normalise rows, take dot products with the normalised "excellent" vector, `argsort` descending, skip itself. Expect words like "superb", "outstanding", "good".
10. ```python
    from collections import Counter
    def build_vocab(tokenised, size=20_000):
        counts = Counter(w for toks in tokenised for w in toks)
        return {w: i + 2 for i, (w, _) in enumerate(counts.most_common(size))}
    def encode(tokenised, vocab, max_len=200):
        out = torch.zeros(len(tokenised), max_len, dtype=torch.long)
        for i, toks in enumerate(tokenised):
            ids = [vocab.get(w, 1) for w in toks][-max_len:]
            out[i, :len(ids)] = torch.tensor(ids)
        return out
    ```

</details>

---

## Interview questions

1. **What is the difference between stemming and lemmatisation?**
2. **Explain TF-IDF. Why is it better than raw counts?**
3. **What are the limitations of bag of words?**
4. **What is a word embedding, and how does word2vec learn one?**
5. **word2vec vs GloVe vs BERT embeddings?**
6. **How would you build a quick baseline for a text classification problem?**
7. **Why might you NOT remove stop words?**
8. **What is NER, and how would you extract invoice numbers that spaCy does not know?**
9. **Why use macro F1 instead of accuracy for text classification?**
10. **Why did transformers replace LSTMs for most NLP tasks?**

<details>
<summary>Model answers</summary>

1. Stemming cuts word endings with fixed rules and can produce non-words ("studi"); lemmatisation uses vocabulary and part of speech to return the dictionary form ("study"). Lemmatisation is more accurate but slower.
2. TF-IDF weights each word's count by how rare it is across documents, so common words that appear everywhere count less and distinctive words count more. Rows are normalised, so long documents do not dominate.
3. It ignores word order and context, treats synonyms as unrelated, produces huge sparse vectors, and cannot handle words not seen in training.
4. A dense, low-dimensional vector per word where similar words are close. word2vec trains a shallow network to predict context words from a word (skip-gram) or a word from its context (CBOW); the learned weights become the vectors.
5. word2vec learns from local context windows; GloVe from global co-occurrence statistics; both give one fixed vector per word. BERT gives *contextual* vectors: the same word gets different vectors in different sentences.
6. Clean text, split train/test with stratification, TF-IDF (1–2 grams) + logistic regression in a Pipeline, cross-validate `C`, report macro F1 and a confusion matrix, look at top features and wrong predictions.
7. Stop words such as "not" and "no" carry sentiment, and sequence models and transformers rely on grammar words. Removing them can hurt accuracy.
8. Named entity recognition finds spans of text that name things and labels their type (PERSON, ORG, MONEY). For invoice numbers, add rules with spaCy's `EntityRuler` or regex, or annotate examples and train a custom NER component.
9. With imbalanced classes, accuracy can look high while rare classes are ignored. Macro F1 averages F1 per class, so every class counts equally.
10. Attention lets every token look at every other token directly, captures long-range context, trains in parallel on GPUs, and benefits from large-scale pretraining and fine-tuning.

</details>

---

## Resources

**Watch**
- StatQuest — word embeddings and word2vec — search YouTube for "StatQuest word embedding word2vec" (channel: [StatQuest with Josh Starmer](https://www.youtube.com/@statquest)); watch before concept 6.
- [Krish Naik](https://www.youtube.com/@krishnaik06) — your course instructor's channel; NLP playlists that match the Udemy part.

**Read**
- [NLTK book (free)](https://www.nltk.org/book/) — classic tokenising, stemming and corpus work; chapters 1–3 are enough.
- [Python for Data Analysis — Wes McKinney](https://wesmckinney.com/book/) — the string methods and regex chapter for text cleaning in pandas.
- [Hands-On Machine Learning (Géron) — code repo](https://github.com/ageron/handson-ml3) — the RNN and NLP chapter notebooks (Keras).

**Do**
- [spaCy free course](https://course.spacy.io/) — interactive; chapters 1–2 cover everything in concept 7. Do it before the mini project.
- [Kaggle Learn](https://www.kaggle.com/learn) — short NLP exercises in free notebooks.
- Mini project: [w18 Movie review sentiment](practice/w18-imdb-sentiment/README.md).

---

## Self-check

- [ ] I can tokenise text with spaCy and explain why `split()` is not enough.
- [ ] I can explain stop words, stemming and lemmatisation, and when to keep negations.
- [ ] I can build bag-of-words and TF-IDF features and explain one row of the matrix.
- [ ] I can explain what TF-IDF rewards and penalises, without leakage (fit on train only).
- [ ] I can explain word embeddings, cosine similarity and the word2vec vs GloVe difference.
- [ ] I can run a spaCy pipeline quickly with `nlp.pipe` and extract named entities.
- [ ] I can train and evaluate a TF-IDF + logistic regression classifier with macro F1 and a confusion matrix.
- [ ] I can turn text into padded id tensors and feed them to an LSTM with pretrained GloVe embeddings.
- [ ] I can say when I would use TF-IDF, an LSTM or a transformer.
