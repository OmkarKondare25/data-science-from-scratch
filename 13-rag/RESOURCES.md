# Part 13 — RAG (retrieval-augmented generation): study guide

RAG lets an LLM answer questions from **your** documents — policies, notes, manuals, circulars — instead of only from what it memorised in training. You search your documents for the most relevant passages, paste them into the prompt, and ask the model to answer *only* from them, with citations.

RAG is the most common GenAI pattern in industry. Banks, fintechs and consultancies all want "chat with our documents" systems that are accurate, cite sources and admit when they don't know. Being able to build **and evaluate** one is a core GenAI engineer skill.

---

## Where it fits

| Item | Detail |
|---|---|
| Course part | Part 13 — RAG (beyond the Udemy course) |
| Plan weeks | **Week 21 — RAG** (build), **Week 23 — LLMOps and evaluation** (measure and improve) |
| Mini projects | `13-rag/practice/w21-chat-with-notes/` and `13-rag/practice/w23-rag-evaluation/` |
| Portfolio | `projects/p5-rag-assistant/` — Production RAG assistant (weeks 21–23) |
| Builds on | Part 12 (LLM API, prompting, structured output), Part 8 (TF-IDF, tokenisation), Part 10 (transformers) |

**Setup used in this guide**

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install anthropic python-dotenv sentence-transformers chromadb rank_bm25 pypdf numpy
```

The first time you use `sentence-transformers` it downloads the `all-MiniLM-L6-v2` model (about 90 MB) to your user cache. After that it works offline.

---

## The RAG pipeline in one picture

```mermaid
flowchart LR
    subgraph Indexing["Indexing (run once, or when docs change)"]
        A["Documents: PDF, Markdown"] --> B["Load + clean text"]
        B --> C["Chunk (with metadata: file, page)"]
        C --> D["Embed each chunk"]
        D --> E[("Vector DB: Chroma")]
        C --> F[("Keyword index: BM25")]
    end
    subgraph Query["Answering (every question)"]
        Q["User question"] --> QE["Embed question"]
        QE --> VS["Vector search top-k"]
        Q --> KS["BM25 search top-k"]
        E --> VS
        F --> KS
        VS --> H["Hybrid merge (RRF)"]
        KS --> H
        H --> R["Rerank (cross-encoder)"]
        R --> P["Prompt = instructions + top chunks + question"]
        P --> L["LLM"]
        L --> ANS["Answer with citations [1][2] or 'I don't know'"]
    end
```

Keep this picture in mind. Every concept below is one box.

---

## Concepts

### 1. Why RAG? (and why not just fine-tune)

**Plain English.** An LLM only knows its training data, which is old and doesn't include your private files. You could paste all your documents into every prompt, but that's slow, costly and may exceed the context window. RAG retrieves just the few passages that matter for each question.

**Analogy.** An open-book exam. The student (LLM) is smart, but the textbook (your documents) has the facts. RAG is the skill of flipping to the right pages fast.

| Approach | Good for | Weak at |
|---|---|---|
| Prompt only | General knowledge | Private or recent facts |
| Paste everything | A few short docs | Cost, latency, context limits |
| **RAG** | Large or changing document sets; citations | Retrieval can miss; more moving parts |
| Fine-tuning | Style, format, narrow tasks | Adding facts that change; citing sources |

**Common mistakes**
- Fine-tuning to "teach facts". It's expensive and the model still can't cite where a fact came from.
- Assuming RAG removes hallucination. It reduces it; you must still instruct, check and evaluate.

---

### 2. Embeddings and similarity search

**Plain English.** An **embedding** is a list of numbers (a vector) that represents the *meaning* of a text. Texts with similar meaning get vectors pointing in similar directions. **Cosine similarity** measures that: 1 = same direction, 0 = unrelated.

**Analogy.** GPS coordinates for meaning. "Car loan interest" and "auto loan rate" are in the same neighbourhood even though they share few words.

```python
# cosine.py — pure Python
import math

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return round(dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))), 3)

print(cosine([1, 2, 0], [2, 4, 0]))   # 1.0   same direction
print(cosine([1, 0, 0], [0, 1, 0]))   # 0.0   unrelated
print(cosine([1, 1, 0], [1, 0, 0]))   # 0.707 partly similar
```

**Real embeddings with sentence-transformers** (free, runs locally):

```python
# embed_demo.py
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
texts = ["What is the penalty for late loan repayment?",
         "Borrowers who pay EMIs late are charged a fee.",
         "The cricket match was cancelled due to rain."]
emb = model.encode(texts, normalize_embeddings=True)   # shape (3, 384)
print(emb.shape)
print(round(float(emb[0] @ emb[1]), 2), round(float(emb[0] @ emb[2]), 2))
# (3, 384)
# 0.6 0.02      <- your exact numbers will differ slightly; the first pair is far higher
```

With `normalize_embeddings=True` every vector has length 1, so the dot product `@` *is* the cosine similarity.

**Common mistakes**
- Embedding questions and documents with different models. They must use the same model.
- Forgetting the model has a maximum input length (for `all-MiniLM-L6-v2`, about 256 word pieces); longer text is cut off silently. That's one reason to chunk.

---

### 3. Chunking strategies

**Plain English.** You split each document into **chunks** — small passages — and embed each one. Chunk size is a trade-off: too small and a chunk lacks context; too big and it mixes topics, so its embedding is blurry and you waste prompt tokens. **Overlap** repeats a bit of text between neighbouring chunks so a sentence cut at a boundary isn't lost.

```python
# chunk_demo.py — fixed-size character chunks with overlap
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks

print(chunk_text("abcdefghijklmnopqrstuvwxyz", size=10, overlap=3))
# ['abcdefghij', 'hijklmnopq', 'opqrstuvwx', 'vwxyz']
```

| Strategy | How | Use when |
|---|---|---|
| Fixed size + overlap | Every N characters / tokens | Baseline; quick |
| Recursive / paragraph-aware | Split on headings, then paragraphs, then sentences, then characters until under size | Most text; keeps ideas together |
| Structure-aware | One chunk per Markdown section or PDF page | Docs with clear headings |
| Semantic | Split where meaning changes (embedding distance jumps) | Long unstructured text; more complex |

Typical starting point: **500–1000 characters with 10–20% overlap**, then measure (week 23 compares two sizes).

**Always store metadata with each chunk**: source file, page number, heading, chunk index. You need it for citations and filters.

**Common mistakes**
- Splitting mid-table or mid-sentence with no overlap.
- Dropping metadata, then being unable to show "source: policy.pdf p.4".
- Choosing chunk size by gut feel and never measuring.

---

### 4. Vector databases: Chroma, FAISS, pgvector

**Plain English.** A vector database stores embeddings plus text and metadata, and finds the nearest vectors to a query vector quickly. For thousands to millions of vectors it uses *approximate nearest neighbour* (ANN) indexes such as HNSW.

| Option | What it is | Pick it when |
|---|---|---|
| **Chroma** | Embedded vector DB for Python; persists to a folder | Learning, prototypes, small apps (this plan) |
| **FAISS** | Facebook's similarity-search library (an index, not a full DB) | Fast in-memory search; you manage storage |
| **pgvector** | Postgres extension adding a vector column type | You already use Postgres; need SQL + vectors together |
| Managed services | Hosted vector DBs | Large scale with no ops |

**Chroma in 15 lines**

```python
# chroma_demo.py
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")          # saved to ./chroma_db
col = client.get_or_create_collection("demo")

docs = ["KYC must be updated every 2 years for high-risk customers.",
        "NEFT transfers are settled in half-hourly batches.",
        "Late EMI payments attract a penal charge."]
col.add(ids=["d1", "d2", "d3"], documents=docs,
        embeddings=model.encode(docs, normalize_embeddings=True).tolist(),
        metadatas=[{"source": "kyc.md"}, {"source": "payments.md"}, {"source": "loans.md"}])

q = model.encode(["How often should KYC be refreshed?"], normalize_embeddings=True).tolist()
res = col.query(query_embeddings=q, n_results=2)
print(res["ids"][0], res["metadatas"][0][0], [round(d, 2) for d in res["distances"][0]])
# ['d1', 'd3'] {'source': 'kyc.md'} [0.62, 1.7]     <- smaller distance = closer; numbers vary
```

By default Chroma uses squared Euclidean (L2) distance. For normalised vectors that ranks results exactly like cosine similarity (cosine = 1 − distance / 2), so you can convert if you want a similarity score.

**Common mistakes**
- Running ingestion twice with `add` and the same ids → duplicate-id errors. Use `upsert`, or delete the collection first.
- Committing the `chroma_db/` folder to Git. It's a build artefact — add it to `.gitignore`.
- Passing `query_texts=` without an embedding function you control, so Chroma silently uses a different embedding model than you used for documents. Pass `query_embeddings=` yourself.

---

### 5. Retrieval + generation with citations

**Plain English.** Take the top-k chunks, number them, put them in the prompt, and instruct the model: answer only from these sources, cite them like `[1]`, and say "I don't know" if the answer isn't there.

```python
# answer_demo.py (continues from chroma_demo.py)
from dotenv import load_dotenv
import anthropic

load_dotenv()
llm = anthropic.Anthropic()

SYSTEM = """Answer the question using ONLY the numbered sources.
Cite sources inline like [1] or [2]. If the sources do not contain the answer,
reply exactly: I don't know based on the provided documents."""

def answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[{i}] (source: {c['source']})\n{c['text']}"
                          for i, c in enumerate(chunks, start=1))
    resp = llm.messages.create(
        model="claude-haiku-5-5", max_tokens=1000, system=SYSTEM,
        messages=[{"role": "user",
                   "content": f"<sources>\n{context}\n</sources>\n\nQuestion: {question}"}],
    )
    return next(b.text for b in resp.content if b.type == "text")

chunks = [{"text": docs[0], "source": "kyc.md"}, {"text": docs[2], "source": "loans.md"}]
print(answer("How often should KYC be refreshed?", chunks))
# For high-risk customers, KYC must be updated every 2 years [1].
print(answer("What is the repo rate?", chunks))
# I don't know based on the provided documents.
```

**Check citations in code.** Parse `[n]` from the answer and make sure every `n` is between 1 and k. An answer citing `[7]` when you gave 5 sources is a red flag.

**Common mistakes**
- Not telling the model what to do when the answer is missing → it guesses.
- Too many chunks (k = 20) → the right one gets lost in the middle and cost goes up. Start with k = 4–6.
- Showing citations that point to chunk numbers the user can't see. Map them back to file and page.

---

### 6. Hybrid search (BM25 + vectors)

**Plain English.** Vector search is great at *meaning* but can miss exact terms: codes, IDs, rare names ("Circular DBR.No.123", "Form 15G"). **BM25** is classic keyword search (an improved TF-IDF) that excels at exact terms. **Hybrid search** runs both and merges the results.

**Analogy.** Two librarians: one understands what you *mean*, one is brilliant at matching exact words. Ask both and combine their lists.

```python
# bm25_demo.py
from rank_bm25 import BM25Okapi

corpus = ["KYC must be updated every 2 years for high-risk customers.",
          "Form 15G lets eligible depositors avoid TDS on interest.",
          "Late EMI payments attract a penal charge."]
tokenized = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized)
scores = bm25.get_scores("form 15g tds".split())
print([round(s, 2) for s in scores])
# [0.0, 2.9, 0.0]     <- only the doc with the exact words scores; your value may differ
```

**Merging with Reciprocal Rank Fusion (RRF).** Scores from BM25 and vectors are on different scales, so merge by *rank*: each document gets `1 / (k + rank)` from each list (k is usually 60), and you sum.

```python
# rrf_demo.py
def rrf(*ranked_lists, k=60):
    scores = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

vector_hits = ["a", "b", "c"]
bm25_hits = ["c", "a", "d"]
print(rrf(vector_hits, bm25_hits))
# ['a', 'c', 'b', 'd']   <- 'a' and 'c' are in both lists, so they rise to the top
```

**Common mistakes**
- Adding raw BM25 scores to cosine similarities (different scales). Use RRF or normalise first.
- Tokenising with `.split()` only, so "TDS," and "TDS" differ. Lowercase and strip punctuation.

---

### 7. Reranking

**Plain English.** Retrieval (vectors or BM25) is fast but rough. A **reranker** is a slower, more accurate model that reads the question and each candidate chunk *together* and scores how well the chunk answers the question. You retrieve, say, 20 candidates, rerank, and keep the top 5.

| | Bi-encoder (embedding model) | Cross-encoder (reranker) |
|---|---|---|
| Input | Question and chunk encoded separately | Question + chunk together |
| Speed | Very fast (chunk vectors pre-computed) | Slow (one model run per pair) |
| Accuracy | Good | Better |
| Use for | First-stage retrieval over everything | Second stage over 10–50 candidates |

```python
# rerank_demo.py
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")   # ~90 MB download first time
q = "How often must KYC be updated?"
candidates = ["Late EMI payments attract a penal charge.",
              "KYC must be updated every 2 years for high-risk customers."]
scores = reranker.predict([(q, c) for c in candidates])
best = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
print(best[0][0], round(float(best[0][1]), 1))
# KYC must be updated every 2 years for high-risk customers. 7.3   <- score scale is arbitrary
```

Reranker scores are not probabilities; compare them only to each other. A very low top score is a useful "probably not in the documents" signal for refusing.

**Common mistakes**
- Reranking only 3 candidates — nothing to reorder. Retrieve 15–30.
- Forgetting the latency cost; measure it.

---

### 8. Common RAG failure modes

| Failure | Symptom | Likely cause | Fix |
|---|---|---|---|
| Missed retrieval | "I don't know" though the doc has it | Bad chunking; exact term missed by vectors; k too small | Hybrid search, better chunks, larger k + rerank |
| Wrong chunk retrieved | Confident wrong answer | Similar-sounding text; no metadata filter | Reranking, metadata filters (year, doc type) |
| Hallucination | Facts not in any source | Weak instructions; model fills gaps | Strict "only from sources" prompt; refusal; faithfulness eval |
| Lost in the middle | Right chunk retrieved but ignored | Too many chunks | Fewer, reranked chunks; best first |
| Stale index | Old answers after docs change | Didn't re-ingest | Re-index on change; store doc version/date |
| Bad PDF text | Garbled answers | Scanned PDFs, tables, columns | Check extracted text; OCR; table handling |
| Prompt injection in docs | Model follows text inside a document | Docs treated as instructions | Tag sources as data; restrict tools |
| Wrong citations | `[3]` points to an unrelated chunk | Model mis-cites | Validate citation numbers; faithfulness check per citation |

**Debug order:** first check *retrieval* (were the right chunks in the top-k?), then *generation* (did the model use them correctly?). Most RAG bugs are retrieval bugs.

```mermaid
flowchart TD
    A["Bad answer"] --> B{"Is the needed fact in the retrieved chunks?"}
    B -- "No" --> C{"Is it in the document text at all?"}
    C -- "No" --> D["Fix loading: PDF extraction, missing files"]
    C -- "Yes" --> E["Fix retrieval: chunk size, hybrid, k, reranking, filters"]
    B -- "Yes" --> F{"Did the answer use it faithfully?"}
    F -- "No" --> G["Fix generation: prompt, fewer chunks, stronger model"]
    F -- "Yes" --> H["Check the question or the reference answer"]
```

---

### 9. Evaluating RAG (week 23)

**Plain English.** You can't improve what you don't measure. Build an **evaluation set** of 30+ questions with reference answers (and ideally the source each answer comes from), run your pipeline on all of them, and score.

**Retrieval metrics** (no LLM needed if you know which chunk/source is relevant):

| Metric | Meaning |
|---|---|
| Hit rate @k (recall@k) | Share of questions where a relevant source is in the top k |
| Precision @k | Share of the top k that are relevant |
| MRR | Average of 1 / rank of the first relevant result |

```python
relevant = {"kyc.md", "loans.md"}
retrieved = ["kyc.md", "payments.md", "faq.md"]
hits = len(set(retrieved) & relevant)
print(hits / len(retrieved), hits / len(relevant))   # precision@3, recall@3
# 0.3333333333333333 0.5
```

**Generation metrics** (usually LLM-as-judge):

| Metric | Question it answers |
|---|---|
| **Faithfulness** | Is every claim in the answer supported by the retrieved context? (hallucination check) |
| **Answer relevance** | Does the answer actually address the question? |
| **Context recall** | Does the retrieved context contain the facts in the reference answer? |
| **Context precision** | Are the retrieved chunks mostly relevant, with the best ones ranked first? |
| Correctness | Does the answer agree with the reference answer? |

**Ragas** is a popular library that implements these metrics with an LLM judge. Its API has changed between versions, so always follow the docs for your installed version. The week 23 project also shows a small **self-built judge** so you understand what the metrics do and aren't blocked by library changes.

**LLM-as-judge limits:** judges can be biased and inconsistent. Use a rubric, low-variance scales, and hand-check a sample.

**Tracing (Langfuse).** Log each query: question, retrieved chunk ids, prompt, answer, tokens, latency, cost. When a user reports a bad answer, the trace shows whether retrieval or generation failed.

**Common mistakes**
- Writing eval questions by copying sentences from chunks — too easy; real users paraphrase.
- Comparing configurations on different question sets.
- Reporting one average and hiding a few catastrophic failures. Look at the worst cases.

---

### 10. Frameworks: LangChain and LlamaIndex

**Plain English.** LangChain and LlamaIndex provide ready-made loaders, splitters, retrievers and chains. They save time on big projects but hide details. In this plan you build RAG **from scratch first** (week 21) so you understand every step, then you can use a framework knowingly.

| | From scratch | Framework |
|---|---|---|
| Learning | Best | Hides steps |
| Speed to prototype | Slower | Faster |
| Debugging | Easy — your code | Harder — layers of abstraction |
| Interviews | Shows understanding | Shows tool familiarity |

**Common mistake:** copying a 10-line framework tutorial and being unable to explain chunking or retrieval in an interview.

---

## Cheat sheet

| Task | Code |
|---|---|
| Load embedding model | `SentenceTransformer("all-MiniLM-L6-v2")` |
| Embed (cosine-ready) | `model.encode(texts, normalize_embeddings=True)` |
| Cosine of normalised vectors | `a @ b` |
| Chroma client | `chromadb.PersistentClient(path="chroma_db")` |
| Collection | `client.get_or_create_collection("name")` |
| Add / update | `col.upsert(ids=..., documents=..., embeddings=..., metadatas=...)` |
| Query | `col.query(query_embeddings=[vec], n_results=k)` |
| Count | `col.count()` |
| Delete collection | `client.delete_collection("name")` |
| BM25 index | `BM25Okapi([doc.lower().split() for doc in docs])` |
| BM25 scores | `bm25.get_scores(query.lower().split())` |
| RRF score | `sum(1 / (60 + rank))` across lists |
| Rerank | `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2").predict(pairs)` |
| Read PDF page | `PdfReader(path).pages[i].extract_text()` |
| Starting values | chunk 500–1000 chars, overlap 10–20%, retrieve 20, rerank to 5 |
| Recall@k | `len(set(top_k) & relevant) / len(relevant)` |

---

## Practice exercises

1. **(Easy)** Embed 5 sentences about banking and 1 about sports. Print the cosine similarity matrix. Which pair is most similar?
   *Hint:* `emb @ emb.T` on normalised embeddings.

2. **(Easy)** Run `chunk_text` on a 3,000-character note with sizes 300, 800 and 1500 (overlap 15%). How many chunks each?
   *Hint:* Roughly `len(text) / (size - overlap)`.

3. **(Easy)** Store 10 short passages in Chroma with a `source` metadata field. Query 3 questions and print the top source for each.
   *Hint:* `res["metadatas"][0][0]["source"]`.

4. **(Medium)** Find a question where BM25 beats vectors (an exact code or name) and one where vectors beat BM25 (paraphrase).
   *Hint:* Try "Form 15G" vs "how to avoid tax deducted on my deposit interest".

5. **(Medium)** Implement `hybrid_search(query, k)` with RRF over vector and BM25 results and compare the top 3 with each method alone.
   *Hint:* Use chunk ids as the common key.

6. **(Medium)** Add the "I don't know" rule to your prompt. Ask 5 questions whose answers are NOT in your documents. How many does it refuse correctly?
   *Hint:* Also test one that's *partly* answerable.

7. **(Hard)** Add a cross-encoder reranker: retrieve 20, rerank to 5. Measure added latency with `time.perf_counter()`.
   *Hint:* Load the CrossEncoder once, not per query.

8. **(Hard)** Write 10 questions with the source file that answers each. Compute hit rate @5 for vector-only vs hybrid.
   *Hint:* A hit = the expected source appears in the top 5 metadata.

9. **(Hard)** Write a faithfulness judge: given context + answer, the LLM lists each claim and marks it supported or not; score = supported / total.
   *Hint:* Ask for JSON and validate with pydantic.

<details>
<summary>Answers / what to expect</summary>

1. Two banking sentences on the same topic usually score 0.5–0.8; banking vs sports usually under 0.15.
2. About 12, 4–5 and 2–3 chunks respectively for 3,000 characters.
3. If a top source is wrong, check whether the passage text really answers the question.
4. Exact codes favour BM25; paraphrases favour vectors — this is the case for hybrid.
5. Hybrid usually keeps the best result from both; ties are broken by rank in each list.
6. A good prompt refuses 4–5/5. Partly answerable questions should answer the part that's supported and say what's missing.
7. Expect roughly tens to a few hundred milliseconds for 20 pairs on a laptop CPU.
8. Hybrid is usually equal or better; if not, inspect the misses.
9. Typical faithfulness for a good RAG prompt: 0.9+. Lower scores point to hallucinated details.
</details>

---

## Interview questions

1. **Explain RAG end to end.**
   <details><summary>Model answer</summary>
   Offline: load documents, chunk with metadata, embed chunks, store in a vector index (and a keyword index). Online: embed the question, retrieve top-k (often hybrid), optionally rerank, build a prompt with numbered sources and instructions to answer only from them with citations, call the LLM, return the answer and sources. Evaluate retrieval and generation separately.
   </details>

2. **How do you choose chunk size?**
   <details><summary>Model answer</summary>
   Start around 500–1000 characters with 10–20% overlap, respect document structure (headings, paragraphs), then compare sizes on an eval set using retrieval hit rate and answer quality. The best size depends on document type and question style.
   </details>

3. **Why use hybrid search?**
   <details><summary>Model answer</summary>
   Dense vectors capture meaning but miss exact terms like IDs and codes; BM25 catches exact terms but misses paraphrases. Combining them (e.g. with reciprocal rank fusion) improves recall.
   </details>

4. **What is a reranker and why not use it for everything?**
   <details><summary>Model answer</summary>
   A cross-encoder that scores question–passage pairs jointly; more accurate than embedding similarity but too slow to run over the whole corpus, so it's applied to a short candidate list.
   </details>

5. **How do you reduce hallucination in RAG?**
   <details><summary>Model answer</summary>
   Better retrieval (hybrid, reranking), fewer but relevant chunks, strict instructions to use only sources and cite them, a refusal path when evidence is weak, validating citations, and measuring faithfulness on an eval set.
   </details>

6. **What metrics would you use to evaluate a RAG system?**
   <details><summary>Model answer</summary>
   Retrieval: hit rate/recall@k, precision@k, MRR. Generation: faithfulness, answer relevance, correctness vs reference. Plus operational: latency, cost per query, refusal rate.
   </details>

7. **Chroma vs FAISS vs pgvector?**
   <details><summary>Model answer</summary>
   Chroma: easy embedded DB with persistence and metadata, great for prototypes. FAISS: a fast similarity-search library; you handle storage and metadata. pgvector: vectors inside Postgres, good when you need SQL joins, transactions and one database.
   </details>

8. **Your RAG gives wrong answers. How do you debug?**
   <details><summary>Model answer</summary>
   Look at traces. First check whether the needed text was extracted and whether it was in the retrieved chunks. If not, fix loading/chunking/retrieval. If it was, fix the prompt or model. Add the case to the eval set so it stays fixed.
   </details>

9. **What is context recall vs context precision?**
   <details><summary>Model answer</summary>
   Recall: did the retrieved context contain the information needed for the reference answer? Precision: how much of the retrieved context is relevant, and are relevant chunks ranked high?
   </details>

---

## Resources

**Read**
- [Chroma docs](https://docs.trychroma.com/) — collections, persistence, queries. Check here first if a Chroma call errors after an upgrade.
- [LangChain docs (RAG tutorial)](https://python.langchain.com/) — see how a framework packages the same steps you built by hand.
- [LlamaIndex docs](https://docs.llamaindex.ai/) — another RAG framework, strong on document loading and indexing.
- [Ragas docs](https://docs.ragas.io/) — RAG evaluation metrics (week 23). Match the docs to your installed version.
- [Langfuse docs](https://langfuse.com/docs) — tracing and observability (week 23).
- [Book: AI Engineering (Chip Huyen, 2025)](https://www.oreilly.com/library/view/ai-engineering/9781098166298/) — chapters on RAG and evaluation are excellent.
- [Anthropic — Claude docs](https://docs.anthropic.com/) — prompting, citations and prompt caching for the generation step.

**Watch**
- YouTube search: [RAG from scratch tutorial python](https://www.youtube.com/results?search_query=RAG+from+scratch+tutorial+python) — pick a recent from-scratch walkthrough; skip ones that only use a framework.
- [Krish Naik](https://www.youtube.com/@krishnaik06) — end-to-end RAG project videos.

**Do**
- [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/) — several short RAG and evaluation courses; good before the p5 project.
- [Hugging Face Learn](https://huggingface.co/learn) — embeddings and transformer background.

---

## Self-check

- [ ] I can draw the RAG pipeline from memory and explain each box.
- [ ] I can explain embeddings and cosine similarity with a small example.
- [ ] I can chunk text with overlap and store metadata with each chunk.
- [ ] I can store and query embeddings in Chroma, and I keep `chroma_db/` out of Git.
- [ ] I can write a RAG prompt with numbered sources, citations and an "I don't know" rule.
- [ ] I can implement BM25 + vector hybrid search with RRF.
- [ ] I can add a cross-encoder reranker and measure its latency.
- [ ] I can list 6 RAG failure modes and how to debug them in order.
- [ ] I can explain faithfulness, answer relevance, context recall and context precision.
- [ ] I can build a 30-question eval set and compare two configurations fairly.
