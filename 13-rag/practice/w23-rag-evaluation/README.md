# Week 23 mini project — Evaluate and improve the RAG

In week 21 you built "Chat with my notes". It *seems* to work — but how well? This week you turn "seems" into numbers. You'll write a 30-question test set, score the baseline, try two chunk sizes and a reranker, add tracing so you can see inside every request, and finish with a before/after table.

Most candidates skip evaluation. A RAG project with a measured before/after table sets you apart in GenAI interviews.

**What you'll build — sample final output** (`results/summary.md`):

| Config | Chunk | Retrieval | Hit@5 | Faithfulness | Relevance (1-5) | Context recall | Correctness (1-5) | Refusal acc | Latency (s) | Cost / query ($) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 800 | hybrid | 0.80 | 0.91 | 4.3 | 0.74 | 3.9 | 0.90 | 2.1 | 0.00028 |
| small_chunks | 400 | hybrid | 0.84 | 0.93 | 4.4 | 0.71 | 3.9 | 0.93 | 2.0 | 0.00019 |
| rerank | 800 | hybrid_rerank | 0.88 | 0.95 | 4.5 | 0.82 | 4.3 | 0.93 | 2.6 | 0.00028 |
| small_rerank | 400 | hybrid_rerank | 0.88 | 0.94 | 4.5 | 0.79 | 4.2 | 0.97 | 2.5 | 0.00019 |

(Illustrative numbers — yours will differ. That's the point: you'll measure your own.)

**Skills practised:** building an evaluation set, retrieval metrics (hit rate), RAG metrics (faithfulness, answer relevance, context recall), LLM-as-judge and its limits, Ragas, cross-encoder reranking, Langfuse tracing, latency/cost/quality trade-offs, prompt and config versioning.

**Time:** about 7–8 hours. Writing good questions takes the longest — don't rush it.

---

## Setup

### 1. Install packages

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install "langfuse>=3,<4" ragas langchain-anthropic langchain-huggingface
```

You already have `anthropic`, `sentence-transformers`, `chromadb`, `rank_bm25`, `pypdf`, `pandas` and `streamlit` from weeks 20–21. Optional: `pip freeze > 13-rag\practice\w23-rag-evaluation\requirements.txt`.

> Ragas pulls in LangChain packages. If the install fails or the Ragas API differs from what's shown in Step 2, don't worry — Step 2 also has a self-built judge that works without Ragas, and every later step uses that judge.

### 2. Start from your week 21 code

This project **builds on week 21**. Copy the code, documents and settings into a new folder so week 21 stays untouched:

```bat
cd /d "D:\Data Science\13-rag\practice"
mkdir w23-rag-evaluation
cd w23-rag-evaluation
copy ..\w21-chat-with-notes\*.py .
copy ..\w21-chat-with-notes\.env .
copy ..\w21-chat-with-notes\.gitignore .
xcopy /E /I ..\w21-chat-with-notes\data\docs data\docs
mkdir eval results
```

All paths in `config.py` are relative to the file's own folder (`Path(__file__).parent`), so the copied code automatically uses this folder's `data\` and `chroma_db\`.

Build the baseline index here (same settings as week 21: 800-character chunks):

```bat
python ingest.py
python rag.py "What is reciprocal rank fusion?"
```

You should see `Stored ... chunks ... in collection 'notes_800'` and a cited answer, exactly as in week 21.

### 3. Add settings for this week

Append to **`config.py`**:

```python
# --- week 23 additions ---
JUDGE_MODEL = "claude-sonnet-5-5"     # a stronger model grades the cheap model's answers
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EVAL_FILE = BASE_DIR / "eval" / "qa.jsonl"
PROMPT_VERSION = "rag-v1"

# USD per 1M tokens (input, output). Check current pricing before quoting numbers.
PRICE_PER_M = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICE_PER_M[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
```

Final layout you'll reach:

```text
w23-rag-evaluation/
├── .env, .gitignore
├── README.md
├── config.py, collect_docs.py, loaders.py, ingest.py, compare.py, app.py   (from w21)
├── retrieve.py          # + reranking (Step 3)
├── rag.py               # + tracing (Step 4)
├── tracing.py           # Step 4: optional Langfuse wrapper
├── draft_questions.py   # Step 1: LLM drafts candidate Q&A pairs
├── judge.py             # Step 2: self-built LLM-as-judge
├── run_eval.py          # Step 2: runs a config over the eval set
├── ragas_eval.py        # Step 2: same answers scored with Ragas
├── eval/
│   ├── qa_draft.jsonl   # drafted, unreviewed
│   └── qa.jsonl         # your 30 reviewed questions
├── data/  chroma_db/    # gitignored
└── results/
    ├── <config>.csv, <config>_answers.jsonl   (csv gitignored)
    ├── summary.json
    └── summary.md
```

---

## Step 1 — Write 30 question–answer pairs for your week 21 corpus

**What and why.** An **evaluation set** is a fixed list of questions with reference answers that you re-run after every change. Without it, you can't tell if a change helped or you just got lucky on the question you tried.

A good set has:
- **25 answerable questions** whose answers are in your documents. Mix easy fact lookups, "why/how" explanations, and exact-term questions (function names, acronyms).
- **5 unanswerable questions** whose answers are *not* in your notes (to test refusals).
- Questions **paraphrased** the way a real user would ask, not copied from the text.
- For each: a short **reference answer** and the **source file** it comes from.

Format — one JSON object per line in `eval/qa.jsonl`:

```json
{"id": 1, "type": "answerable", "question": "Why combine BM25 with vector search?", "reference": "Vectors capture meaning but miss exact terms like codes and names; BM25 matches exact terms, so combining them improves recall.", "source": "13-rag__RESOURCES.md"}
{"id": 26, "type": "unanswerable", "question": "What is the current RBI repo rate?", "reference": "I don't know based on my notes.", "source": ""}
```

Writing 30 from scratch is slow, so let an LLM **draft** candidates from random chunks — then **you** review every one. Create **`draft_questions.py`**:

```python
"""Draft candidate Q&A pairs from random chunks. YOU must review and edit them before use."""
import json
import random

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

from config import BASE_DIR, CHUNK_SIZE, LLM_MODEL, chunks_path

load_dotenv()
client = anthropic.Anthropic()

N_DRAFTS = 40
OUT = BASE_DIR / "eval" / "qa_draft.jsonl"


class QAPair(BaseModel):
    question: str
    answer: str


PROMPT = """Below is a passage from a learner's study notes.
Write ONE question a learner might naturally ask whose answer is in this passage,
phrased in your own words (do not copy sentences), and a 1-2 sentence answer.
If the passage has no useful fact (e.g. only a heading or a link list), ask about anything concrete in it.

<passage>
{text}
</passage>"""


def main() -> None:
    records = json.loads(chunks_path(CHUNK_SIZE).read_text(encoding="utf-8"))
    random.seed(42)
    sample = random.sample(records, min(N_DRAFTS, len(records)))
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(sample, start=1):
            resp = client.messages.parse(
                model=LLM_MODEL,
                max_tokens=2000,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": PROMPT.format(text=rec["text"])}],
                output_format=QAPair,
            )
            qa = resp.parsed_output
            row = {"id": i, "type": "answerable", "question": qa.question,
                   "reference": qa.answer, "source": rec["source"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{i:>2}. [{rec['source']}] {qa.question}")
    print(f"\nWrote {OUT}. Now review it and save your final 30 as eval/qa.jsonl")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python draft_questions.py
```

**You should see something like:**

```text
 1. [12-genai-llms__RESOURCES.md] Why might a cheap model with retries end up costing more than a bigger one?
 2. [13-rag__RESOURCES.md] What problem does overlap between chunks solve?
 3. [01-python__notes.md] ...
...
Wrote ...\eval\qa_draft.jsonl. Now review it and save your final 30 as eval/qa.jsonl
```

**Now the important human part** (about 1–2 hours):

1. Open `eval\qa_draft.jsonl` in VS Code. Copy it to `eval\qa.jsonl`.
2. **Delete** weak drafts: trivial, ambiguous, or about link lists.
3. **Check every reference answer** against the source file. Fix wrong ones. You are the ground truth.
4. **Rewrite** a few questions to be harder: paraphrase, or need two chunks.
5. Add 3–4 **exact-term** questions yourself (e.g. "Which Python package provides `BM25Okapi`?").
6. Add **5 unanswerable** questions (`"type": "unanswerable"`, reference `"I don't know based on my notes."`, source `""`).
7. Renumber ids 1–30. Each line must be valid JSON.

Check the file:

```bat
python -c "import json; rows=[json.loads(l) for l in open('eval/qa.jsonl', encoding='utf-8') if l.strip()]; print(len(rows), sum(r['type']=='answerable' for r in rows), 'answerable')"
```

**You should see:** `30 25 answerable`

**Quick check:** could a friend who read your notes answer each question from *one or two* places? If a question needs your whole notes folder, split it.

> **Why not just use the LLM drafts as-is?** Then the eval tests whether the LLM agrees with itself. Your review is what makes it a real benchmark — and in interviews, "I hand-verified the references" is a strong line.

---

## Step 2 — Score baseline with Ragas

**What and why.** You'll run the week 21 pipeline (800-character chunks, hybrid search) over all 30 questions and score each answer on four metrics:

| Metric | Question it answers | How |
|---|---|---|
| **Hit@5** | Was the right source file in the top 5 retrieved chunks? | Code — no LLM |
| **Faithfulness** (0–1) | Is every claim in the answer supported by the retrieved context? | LLM judge |
| **Answer relevance** (1–5) | Does the answer address the question? | LLM judge |
| **Context recall** (0–1) | Does the retrieved context contain the facts in the reference answer? | LLM judge |
| **Correctness** (1–5) | Does the answer agree with the reference? | LLM judge |
| **Refusal accuracy** | Refused the unanswerable ones and answered the rest? | Code |

You'll score in two ways:
- **A. Self-built judge** (`judge.py`) — you see exactly how each metric is computed; it's what `run_eval.py` uses for every config, so comparisons stay consistent.
- **B. Ragas** (`ragas_eval.py`) — the popular library, scoring the *same* saved answers. Good for your CV and as a cross-check.

### 2A. The self-built judge

A judge is a stronger model (`claude-sonnet-5-5`) grading the cheap model's (`claude-haiku-5-5`) answers with a rubric. Using a *different, stronger* model reduces "grading its own homework" bias. Structured outputs (`messages.parse`) guarantee the scores come back in the right shape.

Create **`judge.py`**:

```python
"""Self-built LLM-as-judge for RAG answers."""
import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from config import JUDGE_MODEL

load_dotenv()
client = anthropic.Anthropic()


class Judgement(BaseModel):
    faithfulness: float = Field(description="0.0-1.0: share of claims in ANSWER supported by CONTEXT")
    answer_relevance: int = Field(description="1-5: how directly ANSWER addresses QUESTION")
    context_recall: float = Field(description="0.0-1.0: share of facts in REFERENCE present in CONTEXT")
    correctness: int = Field(description="1-5: agreement of ANSWER with REFERENCE")
    reason: str = Field(description="One sentence explaining the lowest score")


JUDGE_SYSTEM = """You are a strict evaluator of a retrieval-augmented QA system.
Score using these rubrics:

faithfulness: List the factual claims in ANSWER. Count how many are directly supported by CONTEXT.
  Score = supported / total. Citation markers like [1] are not claims. If ANSWER is a refusal, score 1.0.
answer_relevance: 5 = fully and directly answers QUESTION; 3 = partly or with padding; 1 = off-topic or refusal.
context_recall: List the key facts in REFERENCE. Score = share of them that appear in CONTEXT.
correctness: 5 = same meaning as REFERENCE; 3 = partly right or missing key detail; 1 = wrong or refused.

Judge only from the texts given. Do not use outside knowledge."""


def judge(question: str, contexts: list[str], answer: str, reference: str) -> Judgement:
    context_text = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    resp = client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=4000,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content":
                   f"QUESTION:\n{question}\n\nCONTEXT:\n{context_text}\n\n"
                   f"ANSWER:\n{answer}\n\nREFERENCE:\n{reference}"}],
        output_format=Judgement,
    )
    j = resp.parsed_output
    if j is None:
        raise RuntimeError(f"Judge returned no parsable output (stop_reason={resp.stop_reason})")
    # Clamp in case the judge strays outside the scale
    j.faithfulness = min(max(j.faithfulness, 0.0), 1.0)
    j.context_recall = min(max(j.context_recall, 0.0), 1.0)
    j.answer_relevance = min(max(j.answer_relevance, 1), 5)
    j.correctness = min(max(j.correctness, 1), 5)
    return j


if __name__ == "__main__":
    print(judge(
        question="Why combine BM25 with vector search?",
        contexts=["Vector search understands meaning but can miss exact terms such as codes. "
                  "BM25 is keyword search that excels at exact terms."],
        answer="Because BM25 catches exact terms that vectors miss [1]. It is also 10x faster.",
        reference="Vectors miss exact terms; BM25 matches them, so together recall improves.",
    ))
```

**Run the judge on its own test:**

```bat
python judge.py
```

**You should see something like:**

```text
faithfulness=0.5 answer_relevance=5 context_recall=1.0 correctness=4 reason='The claim that BM25 is 10x faster is not supported by the context.'
```

Faithfulness is 0.5 because one of the two claims ("10x faster") isn't in the context — the judge caught a hallucination. That's how faithfulness works.

### 2B. The evaluation runner

Create **`run_eval.py`**. It answers every question with a chosen config, judges it, saves per-question results, and updates a summary table:

```python
"""Run one RAG configuration over the eval set, judge it, and update results/summary.md."""
import argparse
import json
import time

import pandas as pd

from config import (EVAL_FILE, JUDGE_MODEL, LLM_MODEL, PROMPT_VERSION, RESULTS_DIR,
                    TOP_K, cost_usd)
from judge import judge
from rag import answer
from tracing import flush

SUMMARY_JSON = RESULTS_DIR / "summary.json"
SUMMARY_MD = RESULTS_DIR / "summary.md"


def load_eval(limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in EVAL_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def write_summary_md(summaries: dict) -> None:
    header = ("| Config | Chunk | Retrieval | Hit@5 | Faithfulness | Relevance (1-5) | Context recall "
              "| Correctness (1-5) | Refusal acc | Latency (s) | Cost / query ($) |")
    lines = ["# RAG evaluation summary", "",
             f"Generator: {LLM_MODEL} · Judge: {JUDGE_MODEL} · Prompt: {PROMPT_VERSION}", "",
             header, "|" + "---|" * 11]
    for name, s in summaries.items():
        lines.append(f"| {name} | {s['chunk_size']} | {s['mode']} | {s['hit_at_k']:.2f} | "
                     f"{s['faithfulness']:.2f} | {s['answer_relevance']:.1f} | {s['context_recall']:.2f} | "
                     f"{s['correctness']:.1f} | {s['refusal_accuracy']:.2f} | {s['latency_s']:.1f} | "
                     f"{s['cost_per_query']:.5f} |")
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(name: str, chunk_size: int, mode: str, k: int, limit: int | None) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows, saved = [], []
    for item in load_eval(limit):
        start = time.perf_counter()
        res = answer(item["question"], mode=mode, k=k, chunk_size=chunk_size)
        latency = time.perf_counter() - start

        answerable = item["type"] == "answerable"
        row = {
            "id": item["id"], "type": item["type"], "question": item["question"],
            "answer": res["answer"], "refused": res["refused"],
            "refusal_correct": res["refused"] != answerable,
            "hit": item["source"] in {h["source"] for h in res["sources"]} if answerable else None,
            "latency_s": latency,
            "cost_usd": cost_usd(LLM_MODEL, res["input_tokens"], res["output_tokens"]),
        }
        if answerable:
            j = judge(item["question"], [h["text"] for h in res["sources"]], res["answer"], item["reference"])
            row.update(faithfulness=j.faithfulness, answer_relevance=j.answer_relevance,
                       context_recall=j.context_recall, correctness=j.correctness, judge_reason=j.reason)
        rows.append(row)
        saved.append({"id": item["id"], "type": item["type"], "user_input": item["question"],
                      "response": res["answer"], "reference": item["reference"],
                      "retrieved_contexts": [h["text"] for h in res["sources"]]})
        print(f"{item['id']:>2} {item['type'][:4]} hit={row['hit']} refused={res['refused']} "
              f"faith={row.get('faithfulness', '-')} correct={row.get('correctness', '-')} "
              f"{latency:.1f}s")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    with (RESULTS_DIR / f"{name}_answers.jsonl").open("w", encoding="utf-8") as f:
        for s in saved:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    ans = df[df["type"] == "answerable"]
    summary = {
        "chunk_size": chunk_size, "mode": mode, "k": k, "n_questions": len(df),
        "hit_at_k": ans["hit"].astype(float).mean(),
        "faithfulness": ans["faithfulness"].mean(),
        "answer_relevance": ans["answer_relevance"].mean(),
        "context_recall": ans["context_recall"].mean(),
        "correctness": ans["correctness"].mean(),
        "refusal_accuracy": df["refusal_correct"].mean(),
        "latency_s": df["latency_s"].mean(),
        "cost_per_query": df["cost_usd"].mean(),
    }
    summaries = json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else {}
    summaries[name] = summary
    SUMMARY_JSON.write_text(json.dumps(summaries, indent=2))
    write_summary_md(summaries)
    flush()   # send any pending traces (Step 4)

    print(f"\n=== {name} ===")
    for key, value in summary.items():
        print(f"{key:18s}: {value:.5f}" if isinstance(value, float) else f"{key:18s}: {value}")
    print(f"\nUpdated {SUMMARY_MD}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="label for this configuration")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (for a quick test)")
    args = parser.parse_args()
    main(args.name, args.chunk_size, args.mode, args.k, args.limit)
```

`run_eval.py` imports `tracing.flush`, which you write properly in Step 4. For now create a placeholder **`tracing.py`** so it runs:

```python
"""Placeholder — replaced in Step 4."""
def flush() -> None:
    pass
```

**Run a quick test, then the full baseline:**

```bat
python run_eval.py --name smoke --limit 3
python run_eval.py --name baseline --chunk-size 800 --mode hybrid
```

**You should see something like:**

```text
 1 answ hit=True refused=False faith=1.0 correct=5 2.3s
 2 answ hit=True refused=False faith=0.75 correct=4 1.9s
 ...
26 unan hit=None refused=True faith=- correct=- 1.4s
 ...

=== baseline ===
chunk_size        : 800
mode              : hybrid
k                 : 5
n_questions       : 30
hit_at_k          : 0.80000
faithfulness      : 0.91000
answer_relevance  : 4.32000
context_recall    : 0.74000
correctness       : 3.92000
refusal_accuracy  : 0.90000
latency_s         : 2.10512
cost_per_query    : 0.00028

Updated ...\results\summary.md
```

Delete the smoke row afterwards so it doesn't clutter the table: open `results\summary.json`, remove the `"smoke"` entry, and re-run any config (or just leave it and ignore it).

**Judge cost:** the judge uses Sonnet, so judging 25 answers costs more than generating them — roughly a few US cents per full run. Use `--limit` while debugging.

### 2C. The same answers scored with Ragas

Ragas implements the same ideas (faithfulness, response relevancy, context recall) with its own prompts. Its API has changed across versions; the code below follows the `EvaluationDataset` + metric-class style. **If an import or argument fails in your installed version, check https://docs.ragas.io/ for the current names** — your self-built judge above keeps the project moving regardless.

Create **`ragas_eval.py`**:

```python
"""Score saved answers (results/<name>_answers.jsonl) with Ragas.

Ragas' API changes between versions. If something here fails, compare with
https://docs.ragas.io/ for your installed version (pip show ragas).
"""
import argparse
import json

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy

from config import EMBED_MODEL, JUDGE_MODEL, RESULTS_DIR

load_dotenv()


def main(name: str) -> None:
    rows = [json.loads(line) for line in
            (RESULTS_DIR / f"{name}_answers.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [{k: r[k] for k in ("user_input", "response", "retrieved_contexts", "reference")}
            for r in rows if r["type"] == "answerable"]
    dataset = EvaluationDataset.from_list(rows)

    llm = LangchainLLMWrapper(ChatAnthropic(model=JUDGE_MODEL, max_tokens=4000))
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=f"sentence-transformers/{EMBED_MODEL}"))

    result = evaluate(dataset,
                      metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall()],
                      llm=llm, embeddings=embeddings)
    print(result)
    df = result.to_pandas()
    df.to_csv(RESULTS_DIR / f"{name}_ragas.csv", index=False)
    print(f"Saved per-question Ragas scores to results/{name}_ragas.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    main(parser.parse_args().name)
```

**Run it:**

```bat
python ragas_eval.py --name baseline
```

**You should see something like:**

```text
Evaluating: 100%|██████████████████| 75/75 [01:40<00:00,  1.3s/it]
{'faithfulness': 0.8934, 'answer_relevancy': 0.8120, 'context_recall': 0.7600}
Saved per-question Ragas scores to results/baseline_ragas.csv
```

**Quick check:** Ragas' faithfulness and context recall should land in the same ballpark as your judge's (within ~0.1). Ragas' answer relevancy is on a 0–1 scale computed differently (it generates questions from the answer and compares embeddings), so don't compare it directly with your 1–5 score. If they disagree a lot, open both CSVs and read 3 questions where they differ — who's right?

**If Ragas fails** (import error, a parameter error such as one mentioning `temperature`, or a timeout): note it in your README, keep your judge's numbers, and move on. That's a realistic engineering decision — say so in interviews.

**Hand-check the judge (important).** Open `results\baseline.csv`, pick 8 answerable rows, and score faithfulness and correctness yourself *before* looking at the judge. Count agreements. If you agree on fewer than 6 of 8, improve the rubric in `JUDGE_SYSTEM` and re-run. Write the agreement rate in your README — it's the honest limit of LLM-as-judge.

---

## Step 3 — Try 2 chunk sizes and reranking; re-score

**What and why.** Now you experiment, changing **one thing at a time** and re-running the *same* 30 questions:

1. **Chunk size 400** vs the baseline 800. Smaller chunks are more precise (and cheaper to send) but may lose context.
2. **Reranking:** retrieve 20 hybrid candidates, then a cross-encoder reads each (question, chunk) pair and keeps the best 5. More accurate, but adds latency.

### 3A. Add reranking to `retrieve.py`

Add these imports at the top of **`retrieve.py`**:

```python
from sentence_transformers import CrossEncoder

from config import RERANK_MODEL
```

Add these functions below `hybrid_search()`:

```python
@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL)


def rerank(query: str, hits: list[dict], k: int) -> list[dict]:
    """Re-score candidates with a cross-encoder and keep the best k."""
    if not hits:
        return hits
    scores = get_reranker().predict([(query, h["text"]) for h in hits])
    ranked = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)[:k]
    return [{**hit, "score": round(float(score), 3)} for hit, score in ranked]


def hybrid_rerank_search(query: str, k: int = TOP_K, chunk_size: int = CHUNK_SIZE,
                         candidates: int = 20) -> list[dict]:
    return rerank(query, hybrid_search(query, candidates, chunk_size), k)
```

And add one branch to `search()`, before the final `raise`:

```python
    if mode == "hybrid_rerank":
        return hybrid_rerank_search(query, k, chunk_size)
```

Check it works:

```bat
python rag.py "Which Python package provides BM25Okapi?" --mode hybrid_rerank
```

The first call downloads the cross-encoder (~90 MB). You should see a cited answer naming `rank_bm25`, with source scores now on the reranker's scale (e.g. `score 6.8`).

### 3B. Build a second index with 400-character chunks

```bat
python ingest.py --chunk-size 400 --overlap 60
```

You should see `Stored ... chunks ... in collection 'notes_400'` — roughly twice as many chunks as `notes_800`. Both collections now live side by side in `chroma_db\`, and `data\chunks_400.json` sits next to `data\chunks_800.json`.

### 3C. Run the experiments

```bat
python run_eval.py --name small_chunks --chunk-size 400 --mode hybrid
python run_eval.py --name rerank       --chunk-size 800 --mode hybrid_rerank
python run_eval.py --name small_rerank --chunk-size 400 --mode hybrid_rerank
```

Then open `results\summary.md` (`Ctrl+Shift+V` in VS Code for preview).

**You should see something like** the table at the top of this README: reranking usually lifts hit rate, context recall and correctness, while adding a few hundred milliseconds of latency; smaller chunks usually cut tokens (and cost) per query.

**Quick check — read the failures, not just the averages:**

```bat
python -c "import pandas as pd; df = pd.read_csv('results/rerank.csv'); print(df[df['correctness'] <= 2][['id','question','judge_reason']].to_string())"
```

For each low-scoring question decide: retrieval miss (`hit` False), generation problem (hit True but low faithfulness), or a bad reference answer in your eval set (fix the eval and note it). Most RAG bugs are retrieval bugs.

> **Fair comparison rules:** same 30 questions, same generator and judge models, same prompt version, one change per config. If you change the prompt, bump `PROMPT_VERSION` in `config.py` and re-run *all* configs.

---

## Step 4 — Add tracing with Langfuse

**What and why.** Averages tell you *that* something failed; a **trace** tells you *why*. A trace records each request as a tree of steps: retrieval (which chunks, what scores) → LLM call (prompt, answer, tokens, cost, latency). When a user reports a bad answer, you open its trace and see whether retrieval or generation went wrong. Langfuse is an open-source LLM observability tool with a free cloud tier (you can also self-host it).

### 4A. Create a Langfuse project

1. Go to https://langfuse.com/ and sign up (free tier). Create an organisation and a project, e.g. `chat-with-notes`.
2. In the project settings, create **API keys**. You get a public key (`pk-lf-...`) and a secret key (`sk-lf-...`).
3. Add them to your **`.env`** (never commit it):

```text
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

Use the host your project page shows (the EU and US clouds have different addresses; see https://langfuse.com/docs).

### 4B. A tracing wrapper that's safe when keys are missing

Replace the placeholder **`tracing.py`**:

```python
"""Optional Langfuse tracing. If the keys aren't set, everything becomes a no-op,
so the app and the eval still run without a Langfuse account."""
import os

from dotenv import load_dotenv

load_dotenv()
ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))

if ENABLED:
    from langfuse import get_client, observe   # Langfuse Python SDK v3
    _langfuse = get_client()
else:
    _langfuse = None

    def observe(*args, **kwargs):
        """No-op stand-in for langfuse.observe, usable as @observe or @observe(...)."""
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn


def update_generation(**kwargs) -> None:
    if _langfuse:
        _langfuse.update_current_generation(**kwargs)


def update_trace(**kwargs) -> None:
    if _langfuse:
        _langfuse.update_current_trace(**kwargs)


def flush() -> None:
    """Send buffered traces before a script exits."""
    if _langfuse:
        _langfuse.flush()
```

### 4C. Instrument `rag.py`

Replace the `answer()` function in **`rag.py`** with three traced functions, and update the imports:

```python
# --- imports at the top of rag.py ---
import argparse
import re

import anthropic
from dotenv import load_dotenv

from config import CHUNK_SIZE, LLM_MODEL, PROMPT_VERSION, TOP_K, cost_usd
from retrieve import search
from tracing import flush, observe, update_generation, update_trace
```

```python
@observe(name="retrieve")
def retrieve_chunks(question: str, mode: str, k: int, chunk_size: int) -> list[dict]:
    return search(question, mode=mode, k=k, chunk_size=chunk_size)


@observe(name="generate", as_type="generation")
def generate(question: str, hits: list[dict]):
    user_content = f"<sources>\n{format_sources(hits)}\n</sources>\n\nQuestion: {question}"
    response = client.messages.create(
        model=LLM_MODEL,
        max_tokens=2000,
        output_config={"effort": "low"},
        system=SYSTEM,
        messages=[{"role": "user", "content": user_content}],
    )
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    update_generation(
        model=LLM_MODEL,
        input=user_content,
        output=text,
        usage_details={"input": response.usage.input_tokens, "output": response.usage.output_tokens},
        cost_details={"total": cost_usd(LLM_MODEL, response.usage.input_tokens, response.usage.output_tokens)},
        metadata={"prompt_version": PROMPT_VERSION},
    )
    return text, response.usage


@observe(name="rag-answer")
def answer(question: str, mode: str = "hybrid", k: int = TOP_K, chunk_size: int = CHUNK_SIZE) -> dict:
    update_trace(tags=[mode, f"chunk{chunk_size}", PROMPT_VERSION])
    hits = retrieve_chunks(question, mode, k, chunk_size)
    text, usage = generate(question, hits)
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    return {
        "question": question,
        "answer": text,
        "sources": hits,
        "cited": [n for n in cited if 1 <= n <= len(hits)],
        "bad_citations": [n for n in cited if not 1 <= n <= len(hits)],
        "refused": REFUSAL.lower() in text.lower(),
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }
```

At the very end of the `if __name__ == "__main__":` block in `rag.py`, add `flush()` after `print_result(...)` so the trace is sent before the script exits.

**Run it:**

```bat
python rag.py "What does a reranker do?" --mode hybrid_rerank
python run_eval.py --name rerank --chunk-size 800 --mode hybrid_rerank --limit 5
```

Then open your Langfuse project → **Tracing**.

**You should see something like:** one trace per question named `rag-answer`, tagged `hybrid_rerank`, `chunk800`, `rag-v1`. Click one: a `retrieve` span (its output shows the 5 chunks with sources and scores) and a `generate` generation showing the model `claude-haiku-5-5`, the full prompt, the answer, input/output tokens, cost and latency.

**Quick check:**
- Find the slowest trace. Is the time in `retrieve` (reranking) or `generate` (the LLM)?
- Open a trace for a question your eval marked wrong. Can you see from the retrieved chunks whether it was a retrieval miss?
- Remove the Langfuse keys from `.env` temporarily and run `rag.py` — it must still work (tracing just switches off). Put the keys back.

> If `update_current_generation` or `get_client` raises an `ImportError`/`AttributeError`, you likely have a different major version of the Langfuse SDK. Run `pip show langfuse`, and either install `"langfuse>=3,<4"` or follow the decorator docs for your version at https://langfuse.com/docs.

---

## Step 5 — Write a before/after table in the README

**What and why.** The table is the deliverable recruiters will read. It must show what you changed, what improved, what it cost, and what you chose — with honest caveats.

1. Open `results\summary.md` and copy the table.
2. Add a **Results** section at the top of this README using this template:

```markdown
## Results

**Eval set:** 30 hand-reviewed questions (25 answerable, 5 unanswerable) over 14 of my study documents.
**Generator:** claude-haiku-5-5 · **Judge:** claude-sonnet-5-5 (self-built rubric) · **Prompt:** rag-v1

| Config | Chunk | Retrieval | Hit@5 | Faithfulness | Correctness (1-5) | Refusal acc | Latency (s) | Cost / query ($) |
|---|---|---|---|---|---|---|---|---|
| baseline (week 21) | 800 | hybrid | 0.80 | 0.91 | 3.9 | 0.90 | 2.1 | 0.00028 |
| **chosen: rerank** | 800 | hybrid + rerank | **0.88** | **0.95** | **4.3** | 0.93 | 2.6 | 0.00028 |

**What changed:** reranking 20 hybrid candidates with a cross-encoder raised hit rate by 8 points and
correctness from 3.9 to 4.3, for +0.5 s latency and no extra LLM cost. 400-char chunks cut cost per
query by about a third but lowered context recall, so I kept 800.

**Ragas cross-check (baseline):** faithfulness 0.89, context recall 0.76 — close to my judge.

**Judge reliability:** I hand-scored 8 answers; the judge agreed with me on 7/8.

**Remaining failures:** 3 questions need facts spread across two files; the next step is
query rewriting or larger k for "compare" questions.
```

3. Replace every number with **your** numbers. If something didn't improve, say so — "smaller chunks made it worse because..." is a great interview answer.
4. Update `config.py` so the defaults match your chosen config (e.g. keep `CHUNK_SIZE = 800`, and in `rag.py` set the default `mode` to `"hybrid_rerank"`), so the Streamlit app (`streamlit run app.py`) uses the winner. Add `"hybrid_rerank"` to the radio options in `app.py`.

**Quick check:** could someone who has never seen your project understand from the table alone what you tried and what you picked? Ask Claude to role-play a hiring manager reading it (see Part 11).

---

## Run the whole thing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
cd 13-rag\practice\w23-rag-evaluation
python ingest.py --chunk-size 800 --overlap 120
python ingest.py --chunk-size 400 --overlap 60
python run_eval.py --name baseline     --chunk-size 800 --mode hybrid
python run_eval.py --name small_chunks --chunk-size 400 --mode hybrid
python run_eval.py --name rerank       --chunk-size 800 --mode hybrid_rerank
python run_eval.py --name small_rerank --chunk-size 400 --mode hybrid_rerank
python ragas_eval.py --name baseline
streamlit run app.py
```

Final folder:

```text
w23-rag-evaluation/
├── .env  .gitignore  README.md
├── app.py  collect_docs.py  compare.py  config.py  ingest.py  loaders.py
├── retrieve.py  rag.py  tracing.py
├── draft_questions.py  judge.py  run_eval.py  ragas_eval.py
├── eval/
│   ├── qa_draft.jsonl
│   └── qa.jsonl
├── data/                 (gitignored)
├── chroma_db/            (gitignored)
└── results/
    ├── baseline.csv ... (gitignored by *.csv)
    ├── baseline_answers.jsonl ...
    ├── summary.json
    └── summary.md
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
```

Check that `.env`, `data/`, `chroma_db/` and the CSVs are **not** listed. `eval/qa.jsonl`, `results/summary.md` and `results/summary.json` **should** be committed — they're your evidence.

```bat
git add 13-rag/practice/w23-rag-evaluation
git commit -m "Week 23: RAG eval set, LLM-judge + Ragas scoring, reranking and chunk-size experiments, Langfuse tracing"
git push
```

---

## Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `Collection notes_400 does not exist` | Second index not built | `python ingest.py --chunk-size 400 --overlap 60` |
| `FileNotFoundError: eval\qa.jsonl` | Step 1 not finished | Review drafts and save `eval\qa.jsonl` |
| `json.decoder.JSONDecodeError` loading `qa.jsonl` | A line isn't valid JSON (trailing comma, smart quotes) | Check the line number in the error; each line must be one JSON object |
| `KeyError: 'type'` | A row missing a field | Every row needs `id, type, question, reference, source` |
| Ragas `ImportError` / unexpected keyword | Ragas API differs in your version | Check https://docs.ragas.io/ for your version; use `judge.py` results meanwhile |
| Ragas error mentioning `temperature` | Newer Claude models reject sampling parameters | Keep your judge's numbers; note it in the README |
| `RuntimeError: Judge returned no parsable output` | Judge refused or hit `max_tokens` | Re-run that question; raise `max_tokens` |
| Langfuse traces don't appear | Keys missing, wrong host, or script exited before sending | Check `.env`, `LANGFUSE_HOST`, and that `flush()` runs at the end |
| `AttributeError: ... update_current_generation` | Different Langfuse SDK major version | `pip install "langfuse>=3,<4"` or follow the docs for your version |
| Reranker very slow | Loading the model every call | It's cached with `lru_cache`; the first call is slow, later calls fast |
| Scores jump around between identical runs | LLM judge and generator vary | Re-run twice and average; report the spread |
| `RateLimitError` during a long eval | Many calls quickly | Wait and re-run, or use `--limit` while debugging |

---

## Stretch goals

1. **Retrieval-only metrics at scale.** Compute MRR and hit@1/@3/@10 for all four configs without any LLM calls — instant and free.
2. **Prompt v2.** Change the generator prompt (e.g. "quote the exact phrase you rely on"), bump `PROMPT_VERSION`, re-run the winning config, and add a row.
3. **Model comparison.** Run the winning config with `LLM_MODEL = "claude-sonnet-5-5"` and compare correctness gain vs cost increase.
4. **Judge calibration.** Hand-score 20 answers and compute the correlation between your scores and the judge's.
5. **Langfuse scores.** Attach each judge score to its trace (see "scores" in the Langfuse docs) so you can filter traces by low faithfulness.

---

## What to write in the project README / resume

- Built a **30-question hand-verified evaluation set** for a RAG app and scored it with a custom LLM-as-judge (faithfulness, relevance, context recall, correctness) cross-checked with **Ragas**; hand-checked judge agreement at 7/8.
- Ran controlled experiments on chunk size and **cross-encoder reranking**: reranking raised retrieval hit rate from **0.80 to 0.88** and answer correctness from **3.9 to 4.3 / 5** for +0.5 s latency and no extra LLM cost.
- Added **Langfuse tracing** (retrieval spans, LLM generations with tokens, cost and latency) to debug failures and track **cost per query (~$0.0003)**.

(Replace the numbers with your own.)
