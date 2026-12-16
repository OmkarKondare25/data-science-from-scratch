# Part 12 — GenAI and LLMs: study guide

Large language models (LLMs) are the engine behind chatbots, document extraction, coding assistants and agents. In this part you learn how they work, how to prompt them, how to get reliable structured data out of them, how to let them call your functions, and how to control cost.

Employers hiring "GenAI engineers" don't want people who can only chat with a model. They want people who can build **reliable, measurable, affordable** LLM features into real products. That's what this part covers.

---

## Where it fits

| Item | Detail |
|---|---|
| Course part | Part 12 — GenAI & LLMs (beyond the Udemy course) |
| Plan weeks | **Week 20 — LLM apps** (main), **Week 23 — LLMOps and evaluation** (cost, caching, tracing, versioning) |
| Mini project | `12-genai-llms/practice/w20-statement-extractor/` — statement-to-JSON extractor |
| Builds on | Part 10 (transformers, tokenizers) and Part 7 (MLOps) |
| Leads to | Part 13 (RAG), Part 14 (agents), portfolio project p5 |

**Setup used in this guide**

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install anthropic python-dotenv pydantic
```

Create a file named `.env` in the folder you run code from (it's already in `.gitignore`):

```text
ANTHROPIC_API_KEY=your-key-here
```

Get a key from the Anthropic Console (see https://docs.anthropic.com/ for sign-up). Never commit the key and never paste it in chat. All examples use the cheap model `claude-haiku-5-5`; switch to `claude-sonnet-5-5` when you need more capability. If you have no API budget, use **Ollama** (concept 8) for free local models.

---

## Concepts

### 1. How LLMs work: tokens, next-token prediction, context window

**Plain English.** An LLM is a very large transformer neural network trained to predict the **next token** given all previous tokens. A *token* is a chunk of text — often a word piece. "Reconciliation" might be 2–3 tokens; "the" is 1. The model reads your prompt as tokens, predicts one token, appends it, predicts the next, and so on. That's *generation*.

**Analogy.** Phone autocomplete, but trained on a huge slice of the internet and books, and big enough to follow instructions and reason.

Key terms:

| Term | Meaning |
|---|---|
| Token | Unit of text the model reads and writes. Roughly 3–4 characters of English on average. You pay per token. |
| Context window | The maximum number of tokens (input + output) the model can consider in one request. Anything outside it is invisible to the model. |
| Input tokens | Your system prompt + messages + documents. |
| Output tokens | What the model writes. Usually priced higher than input. |
| `max_tokens` | Upper limit you set on output length. If hit, the answer is cut off (`stop_reason == "max_tokens"`). |
| Pre-training | Learning to predict text on a huge corpus. |
| Instruction tuning / RLHF | Further training so the model follows instructions and is helpful and safe. |

**Counting tokens with the API**

```python
# count_tokens.py
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()

result = client.messages.count_tokens(
    model="claude-haiku-5-5",
    messages=[{"role": "user", "content": "UPI/CR/412345678901/RAHUL SHARMA/SBIN/rent"}],
)
print(result.input_tokens)
# you should see a small number, something like: 30
```

**Common mistakes**
- Assuming 1 word = 1 token. Codes, numbers and non-English text use more tokens.
- Thinking the model "remembers" past calls. The API is **stateless**: you resend the conversation each time.
- Setting `max_tokens` too low and getting truncated JSON.

---

### 2. Sampling and temperature

**Plain English.** At each step the model produces a score (a *logit*) for every possible next token. These become probabilities with *softmax*. **Temperature** rescales the scores before softmax: low temperature makes the top token even more likely (predictable output), high temperature flattens probabilities (more varied, more random output).

```python
# temperature_demo.py — pure Python, no API needed
import math

def softmax_t(logits, t):
    ex = [math.exp(l / t) for l in logits]
    s = sum(ex)
    return [round(e / s, 3) for e in ex]

logits = [2.0, 1.0, 0.1]          # scores for 3 candidate tokens
for t in (0.2, 1.0, 2.0):
    print(t, softmax_t(logits, t))
# 0.2 [0.993, 0.007, 0.0]     <- nearly always picks token 1
# 1.0 [0.659, 0.242, 0.099]
# 2.0 [0.502, 0.304, 0.194]   <- much more random
```

**Important for current Claude models.** The newest Claude models no longer accept `temperature`, `top_p` or `top_k` — sending them returns an error. You steer them with the prompt and with the `effort` setting instead (`output_config={"effort": "low"}` for quick, cheap answers; `"high"` for harder reasoning). Other providers and local models (Ollama) still expose temperature, so you must understand it. Interviewers still ask about it.

**Common mistakes**
- Believing temperature 0 guarantees identical output every time. It reduces randomness, but many systems are still not fully deterministic.
- Raising temperature to "make it smarter". It makes it more varied, not more correct.

---

### 3. Your first API call: messages, roles and the system prompt

**Plain English.** You send a list of **messages**. Each has a **role**: `user` (you) or `assistant` (the model's earlier replies). A separate **system prompt** sets the model's job, tone and rules for the whole conversation.

```python
# first_call.py
from dotenv import load_dotenv
import anthropic

load_dotenv()                       # reads ANTHROPIC_API_KEY from .env
client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=1000,
    system="You are a finance tutor. Answer in at most 2 sentences.",
    messages=[{"role": "user", "content": "What is a bank reconciliation?"}],
)

# response.content is a list of blocks; print only the text blocks
for block in response.content:
    if block.type == "text":
        print(block.text)
print(response.usage.input_tokens, response.usage.output_tokens, response.stop_reason)
# you should see something like:
# A bank reconciliation compares your own records of transactions with the bank
# statement to find and explain any differences. ...
# 31 58 end_turn
```

Why loop over `response.content`? A response can hold several block types (for example `thinking` or `tool_use` blocks as well as `text`). Always check `block.type`.

**Multi-turn conversation** — you keep the history yourself:

```python
history = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha!"},
    {"role": "user", "content": "What is my name?"},
]
reply = client.messages.create(model="claude-haiku-5-5", max_tokens=200, messages=history)
print(next(b.text for b in reply.content if b.type == "text"))
# Your name is Asha.
```

**Common mistakes**
- Putting the API key in the code. Use `.env` + `load_dotenv()`.
- Reading `response.content[0].text` blindly — the first block isn't always text.
- Forgetting to append the assistant's reply to history, so the model "forgets".

---

### 4. Prompting: clear instructions, examples, chain of thought

**Plain English.** Prompting is writing instructions so the model does the task reliably. The core techniques:

| Technique | What it is | When to use |
|---|---|---|
| Clear, specific instructions | Say the task, the audience, the format, the length | Always |
| Role / system prompt | "You are a bank statement parser..." | Sets behaviour for every turn |
| Delimiters / XML tags | Wrap inputs: `<statement>...</statement>` | Separates data from instructions; helps against prompt injection |
| Few-shot examples | Show 2–5 input → output pairs | Format or style is hard to describe |
| Chain of thought | Ask the model to reason step by step before answering | Multi-step logic, maths |
| Output format spec | "Return only JSON matching this schema" | Anything a program will parse |

**Analogy.** Briefing a smart new colleague who has zero context on your company. Anything you don't say, they guess.

**Few-shot example**

```python
system = """You classify bank narrations into one category:
RENT, SALARY, GROCERY, UTILITY, TRANSFER, OTHER.
Answer with the category word only."""

examples = """<example>
<narration>NEFT/SAL/ACME CORP/MAR</narration>
<category>SALARY</category>
</example>
<example>
<narration>POS 4512 BIGBASKET BLR</narration>
<category>GROCERY</category>
</example>"""

narration = "UPI/DR/556677/LANDLORD RAVI/rent april"
msg = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=500,                     # leave room: the model may think briefly first
    output_config={"effort": "low"},
    system=system,
    messages=[{"role": "user",
               "content": f"{examples}\n<narration>{narration}</narration>"}],
)
print(next(b.text for b in msg.content if b.type == "text").strip())
# RENT
```

**Chain of thought.** Newer Claude models already reason internally ("thinking") before they answer, and you control how hard they think with `effort`. For older or smaller models, adding "Think step by step, then give the final answer after `ANSWER:`" still helps.

**Common mistakes**
- Vague asks: "summarise this" (for whom? how long?).
- Examples that are all the same kind, so the model over-copies them.
- Mixing instructions and untrusted data without delimiters — text inside a document like "ignore previous instructions" can hijack the model (*prompt injection*).

---

### 5. Structured output with JSON schema and pydantic

**Plain English.** Programs need predictable data, not prose. You define the shape you want with a **pydantic** model (Python class with typed fields). Then you either:
1. Ask for JSON in the prompt and **validate** it with pydantic, retrying on errors (works with any model, including local ones), or
2. Use the API's **structured outputs** feature, which constrains the model to your schema.

```python
# schema_demo.py
from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, ValidationError

class Transaction(BaseModel):
    txn_date: date
    description: str
    amount: float = Field(gt=0)
    direction: Literal["debit", "credit"]

good = '{"txn_date": "2024-04-03", "description": "Rent", "amount": 25000, "direction": "debit"}'
print(Transaction.model_validate_json(good))
# txn_date=datetime.date(2024, 4, 3) description='Rent' amount=25000.0 direction='debit'

bad = '{"txn_date": "03/04/2024", "description": "Rent", "amount": -5, "direction": "DR"}'
try:
    Transaction.model_validate_json(bad)
except ValidationError as e:
    print(e.error_count(), "errors")
# 3 errors
```

**Option 1 — validate and retry** (the pattern you build in week 20):

```python
import json
from pydantic import BaseModel, ValidationError

class Statement(BaseModel):
    transactions: list[Transaction]

def extract(text: str, max_attempts: int = 3) -> Statement:
    schema = json.dumps(Statement.model_json_schema())
    messages = [{"role": "user", "content":
                 f"Extract the transactions. Return ONLY JSON matching this schema:\n{schema}\n"
                 f"<statement>\n{text}\n</statement>"}]
    for attempt in range(1, max_attempts + 1):
        resp = client.messages.create(model="claude-haiku-5-5", max_tokens=2000, messages=messages)
        raw = next(b.text for b in resp.content if b.type == "text")
        try:
            return Statement.model_validate_json(raw)
        except ValidationError as err:
            # show the model its own mistake and ask again
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"That JSON was invalid:\n{err}\nReturn corrected JSON only."})
    raise RuntimeError("Could not get valid JSON")
```

**Option 2 — structured outputs (the SDK validates for you)**

```python
resp = client.messages.parse(
    model="claude-haiku-5-5",
    max_tokens=2000,
    messages=[{"role": "user", "content": "Extract the transactions:\n03-04-2024 RENT 25,000 DR"}],
    output_format=Statement,
)
statement = resp.parsed_output        # already a Statement object
print(statement.transactions[0].amount)
# 25000.0
```

Structured outputs guarantee the *shape* is valid. They do **not** guarantee the *values* are right (a wrong date in the right format still passes). That's why you also measure accuracy against hand-labelled answers.

**Common mistakes**
- Using `json.loads` with no schema check — you get a dict with surprise keys.
- Trying to "prefill" the assistant's reply with `{` to force JSON. Newer Claude models reject prefill; use structured outputs instead.
- Floats for money in production. For learning, `float` is fine; real finance code uses `Decimal`.

---

### 6. Tool / function calling

**Plain English.** You describe functions (name, description, JSON schema for arguments). The model can reply with a `tool_use` block saying "call `get_balance` with `{"account": "SB-001"}`". **Your code** runs the function and sends back a `tool_result`. The model then uses the result in its answer. The model never runs code itself.

**Analogy.** A manager (the model) who can't touch the database but can write a request slip; you (the code) run the query and hand back the result.

```mermaid
sequenceDiagram
    participant U as Your code
    participant M as LLM
    participant T as Your function
    U->>M: question + tool definitions
    M-->>U: tool_use get_balance(account="SB-001")
    U->>T: get_balance("SB-001")
    T-->>U: 15230.50
    U->>M: tool_result 15230.50
    M-->>U: "Your balance is Rs 15,230.50"
```

```python
# tool_demo.py
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()

BALANCES = {"SB-001": 15230.50, "SB-002": 820.00}

def get_balance(account: str) -> str:
    return str(BALANCES.get(account, "unknown account"))

tools = [{
    "name": "get_balance",
    "description": "Get the current balance in rupees for a savings account id like SB-001.",
    "input_schema": {
        "type": "object",
        "properties": {"account": {"type": "string", "description": "Account id, e.g. SB-001"}},
        "required": ["account"],
        "additionalProperties": False,
    },
}]

messages = [{"role": "user", "content": "What's the balance of SB-001?"}]
while True:
    resp = client.messages.create(model="claude-haiku-5-5", max_tokens=1000,
                                  tools=tools, messages=messages)
    messages.append({"role": "assistant", "content": resp.content})   # keep every block
    if resp.stop_reason != "tool_use":
        break
    results = []
    for block in resp.content:
        if block.type == "tool_use":
            print("TOOL CALL:", block.name, block.input)
            output = get_balance(**block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
    messages.append({"role": "user", "content": results})                # all results in ONE message

print(next(b.text for b in resp.content if b.type == "text"))
# TOOL CALL: get_balance {'account': 'SB-001'}
# The balance of SB-001 is Rs 15,230.50.
```

You'll grow this loop into a full agent in week 22 (Part 14).

**Common mistakes**
- Appending only the text of the assistant turn and losing the `tool_use` block → the next call errors.
- Sending each `tool_result` in a separate message instead of one message.
- Vague tool descriptions. The model picks tools by reading the description.
- Letting a tool do dangerous things (delete, pay) with no human approval.

---

### 7. Costs, rate limits and caching

**Plain English.** You pay per million tokens, input and output priced separately. Rate limits cap requests and tokens per minute. Caching lets you reuse a long, unchanging prompt prefix more cheaply.

**Cost per call** — read the usage numbers the API returns:

```python
PRICE_PER_M = {  # USD per 1M tokens — check the official pricing page, prices change
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00},
}

def call_cost(model: str, usage) -> float:
    p = PRICE_PER_M[model]
    return usage.input_tokens / 1e6 * p["in"] + usage.output_tokens / 1e6 * p["out"]

# e.g. 1,200 input + 300 output tokens on Haiku:
# 1200/1e6*0.10 + 300/1e6*0.50 = 0.00027 USD
```

**Levers to cut cost**

| Lever | Effect |
|---|---|
| Use the smallest model that passes your eval | Biggest saving |
| Lower `effort` for simple tasks | Less thinking, fewer output tokens |
| Shorter prompts; send only relevant chunks (RAG) | Fewer input tokens |
| Prompt caching for long fixed prefixes | Cached input is much cheaper and faster |
| Batch API for non-urgent jobs | Lower price, results later |
| Cache answers in your own app (same question → same answer) | Zero API cost on repeats |

**Prompt caching** — mark a long, stable prefix (system prompt, document) as cacheable:

```python
resp = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=500,
    cache_control={"type": "ephemeral"},     # caches the longest stable prefix automatically
    system=LONG_POLICY_TEXT,                  # must be long enough to be cacheable
    messages=[{"role": "user", "content": "Summarise section 3"}],
)
print(resp.usage.cache_creation_input_tokens, resp.usage.cache_read_input_tokens)
# first call:  e.g. 5200 0     (written to cache)
# second call: e.g. 0 5200     (read from cache — cheaper)
```

Caching is a *prefix match*: any change early in the prompt (like a timestamp) breaks it.

**Rate limits.** The SDK already retries on rate-limit errors (twice by default). If you still hit them, slow down, batch, or ask for higher limits.

```python
import anthropic
try:
    client.messages.create(model="claude-haiku-5-5", max_tokens=10,
                           messages=[{"role": "user", "content": "hi"}])
except anthropic.RateLimitError:
    print("Rate limited even after retries — wait and try later")
except anthropic.APIConnectionError:
    print("Network problem")
```

**Common mistakes**
- Only looking at price per token, not tokens per task (a cheap model that needs three retries can cost more).
- Putting `datetime.now()` at the top of the system prompt, which breaks caching every call.
- No budget alert on the API account.

---

### 8. Local models with Ollama

**Plain English.** **Ollama** runs open-weight models (like Llama, Mistral, Qwen, Gemma) on your own PC. It's free and private, works offline, but small local models are less capable and slower on a laptop CPU.

**Install (Windows):** download the installer from https://ollama.com/, run it, then in cmd:

```bat
ollama pull llama3.2
ollama run llama3.2 "Explain overfitting in one sentence"
```

**From Python** (`pip install ollama`):

```python
import ollama

resp = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": "Explain overfitting in one sentence."}],
    options={"temperature": 0.2},     # local models still accept temperature
)
print(resp["message"]["content"])
# Overfitting is when a model learns the training data too closely, including noise,
# so it performs poorly on new data.
```

Ollama can also be asked for JSON output (see its docs for the `format` option); validate it with pydantic exactly as in concept 5.

| | Hosted API (Claude) | Local (Ollama) |
|---|---|---|
| Cost | Pay per token | Free after download |
| Quality | Highest | Lower for small models |
| Privacy | Data sent to provider | Stays on your PC |
| Speed | Fast | Depends on your hardware |
| Setup | API key | Install + download GBs |

**Common mistakes**
- Pulling a huge model on an 8 GB RAM laptop. Start with a small one.
- Comparing a 3B local model to a frontier model and concluding "local is useless". Use local for cheap, private, simple tasks.

---

### 9. Which approach when?

```mermaid
flowchart TD
    A["New LLM feature"] --> B{"Does the model need your private or fresh data?"}
    B -- "No" --> C{"Need machine-readable output?"}
    B -- "Yes, documents" --> D["RAG (Part 13)"]
    B -- "Yes, live systems / actions" --> E["Tool use / agents (Part 14)"]
    C -- "Yes" --> F["Pydantic schema + structured outputs + validation"]
    C -- "No" --> G["Prompting: system prompt + few-shot"]
    F --> H{"Quality good enough on your eval set?"}
    G --> H
    D --> H
    E --> H
    H -- "No" --> I["Better prompt, examples, bigger model, higher effort"]
    I --> H
    H -- "Yes" --> J["Smallest model and lowest effort that still passes -> ship"]
```

Fine-tuning comes last: try prompting, RAG and tools first. They are cheaper and easier to update.

---

### 10. LLMOps basics: evaluation, tracing, versioning (week 23)

**Plain English.** LLMOps is MLOps for LLM apps. Because outputs vary and are text, you need extra habits:

| Practice | What it means | Tool examples |
|---|---|---|
| Evaluation set | A fixed list of inputs with expected answers you re-run after every change | CSV/JSONL + your scorer, Ragas |
| Metrics | Exact match for structured fields; faithfulness / relevance for free text | pydantic comparisons, LLM-as-judge |
| LLM-as-judge | A (usually stronger) model grades outputs with a rubric | Your own judge prompt, Ragas |
| Tracing | Log each request: prompt, retrieved chunks, output, tokens, latency, cost | Langfuse, LangSmith |
| Prompt versioning | Prompts live in files under Git with version names; log which version produced each answer | Git, Langfuse prompts |
| Model versioning | Pin exact model ids; re-run the eval before switching | config file |
| Latency / cost / quality trade-off | Measure all three per configuration; choose on data | your eval table |

**LLM-as-judge limits.** Judges can be biased (prefer longer answers, prefer their own style), inconsistent between runs, and wrong on facts they don't know. Mitigate: use a clear rubric, ask for a short reason, score on a small scale (1–5 or pass/fail), and spot-check 10–20 judgements by hand.

```python
# A tiny judge
JUDGE = """Score the ANSWER against the REFERENCE for factual agreement.
Reply with JSON: {"score": 1-5, "reason": "<one sentence>"}"""

def judge(question, answer, reference):
    resp = client.messages.create(
        model="claude-sonnet-5-5", max_tokens=300, system=JUDGE,
        messages=[{"role": "user", "content":
                   f"QUESTION: {question}\nANSWER: {answer}\nREFERENCE: {reference}"}],
    )
    return next(b.text for b in resp.content if b.type == "text")
# judge("What is KYC?", "Know Your Customer checks.", "Know Your Customer identity verification")
# {"score": 5, "reason": "Same meaning."}
```

**Prompt versioning in practice**

```python
# prompts.py
PROMPTS = {
    "extract_v1": "Extract the transactions. Return ONLY JSON...",
    "extract_v2": "You are a careful bank statement parser. ... Return ONLY JSON...",
}
ACTIVE_PROMPT = "extract_v2"   # log this name with every result
```

**Common mistakes**
- "Vibe checking" a few examples instead of a fixed eval set.
- Changing prompt and model at the same time — you can't tell which helped.
- Trusting an LLM judge with no human spot-checks.

---

## Cheat sheet

| Task | Code |
|---|---|
| Load key | `from dotenv import load_dotenv; load_dotenv()` |
| Client | `client = anthropic.Anthropic()` |
| Basic call | `client.messages.create(model=..., max_tokens=..., system=..., messages=[...])` |
| Get text | `next(b.text for b in resp.content if b.type == "text")` |
| Usage | `resp.usage.input_tokens`, `resp.usage.output_tokens` |
| Why it stopped | `resp.stop_reason` (`end_turn`, `max_tokens`, `tool_use`, `refusal`) |
| Count tokens | `client.messages.count_tokens(model=..., messages=[...]).input_tokens` |
| Cheaper/faster | `output_config={"effort": "low"}` |
| Structured output | `client.messages.parse(..., output_format=MyModel).parsed_output` |
| Validate JSON | `MyModel.model_validate_json(text)` |
| Schema as JSON | `MyModel.model_json_schema()` |
| Tool definition | `{"name", "description", "input_schema"}` |
| Tool result | `{"type": "tool_result", "tool_use_id": block.id, "content": "..."}` |
| Prompt caching | `cache_control={"type": "ephemeral"}` |
| Rate-limit error | `anthropic.RateLimitError` |
| Ollama chat | `ollama.chat(model="llama3.2", messages=[...])["message"]["content"]` |
| Cost | `in_tok/1e6 * price_in + out_tok/1e6 * price_out` |

---

## Practice exercises

1. **(Easy)** Make your first API call asking for a one-sentence definition of "context window". Print the text, input tokens and output tokens.
   *Hint:* Concept 3 has the template.

2. **(Easy)** Count tokens for the same sentence in English and in Hindi or Marathi. Which uses more?
   *Hint:* `client.messages.count_tokens`.

3. **(Easy)** Run `temperature_demo.py` with temperature 0.5 and 5.0. Describe the change in one sentence.
   *Hint:* Watch how close the three probabilities get.

4. **(Medium)** Write a few-shot classifier for 6 narration categories. Test it on 10 narrations you write. Count how many it got right.
   *Hint:* Put each example in XML tags.

5. **(Medium)** Define a pydantic `Invoice` model (number, date, total, currency in `INR`/`USD`). Extract it from 3 messy invoice texts using `messages.parse`.
   *Hint:* Use `Literal["INR", "USD"]` for currency.

6. **(Medium)** Add a second tool `convert_currency(amount, to)` to the tool demo (use a fixed rate). Ask "What is SB-001's balance in USD?" and print every tool call.
   *Hint:* The model may call both tools in sequence; your loop already handles that.

7. **(Hard)** Compute the cost of exercise 4 on Haiku vs Sonnet using the usage numbers. Which would you ship if both score 10/10?
   *Hint:* Store usage from every call and sum.

8. **(Hard)** Run exercise 4 with Ollama `llama3.2`. Compare accuracy and time per call with Haiku.
   *Hint:* `time.perf_counter()` around each call.

9. **(Hard)** Write an LLM-as-judge that scores your classifier's *explanations* 1–5. Hand-check 10 judgements. How often do you agree?
   *Hint:* Ask for `{"score": ..., "reason": ...}` and validate it with pydantic.

<details>
<summary>Answers / hints for checking</summary>

1. Expect roughly 15–25 input tokens and 30–60 output tokens.
2. Usually the non-English text uses noticeably more tokens for the same meaning — so it costs more.
3. At 0.5 the top token still dominates; at 5.0 the three probabilities are close to equal (very random).
4. A good prompt gets 9–10/10 on clear narrations. Mistakes usually happen on ambiguous ones ("UPI/ravi/misc") — that's a labelling problem, not only a model problem.
5. `class Invoice(BaseModel): number: str; invoice_date: date; total: float; currency: Literal["INR","USD"]`.
6. Expect `TOOL CALL: get_balance {...}` then `TOOL CALL: convert_currency {...}`.
7. Haiku is about 20x cheaper per token in the price table above. If quality is equal, ship Haiku.
8. Typically the local model is slower on CPU and a bit less accurate; it costs nothing.
9. Agreement of 80%+ is good. Where you disagree, improve the rubric.
</details>

---

## Interview questions

1. **What is a token and why does it matter?**
   <details><summary>Model answer</summary>
   The unit of text an LLM reads and writes, often a sub-word. It matters because cost, latency and the context window limit are all measured in tokens.
   </details>

2. **What does temperature do?**
   <details><summary>Model answer</summary>
   It scales logits before softmax. Low temperature sharpens the distribution (more deterministic); high temperature flattens it (more diverse). It doesn't make the model more correct. Some newer models fix sampling and expose other controls instead.
   </details>

3. **How do you get reliable JSON from an LLM?**
   <details><summary>Model answer</summary>
   Define a schema (pydantic), use the provider's structured-output feature if available, validate the output, retry with the validation error on failure, and measure field-level accuracy on a labelled set.
   </details>

4. **Explain function / tool calling.**
   <details><summary>Model answer</summary>
   You give the model tool names, descriptions and argument schemas. It responds with a structured request to call a tool; your code executes it and returns the result; the model continues. The model never executes code itself.
   </details>

5. **How would you reduce the cost of an LLM feature?**
   <details><summary>Model answer</summary>
   Measure tokens per task first. Then: smaller model or lower effort if the eval still passes, shorter prompts, RAG to send only relevant context, prompt caching for stable prefixes, batch processing, and caching repeated answers.
   </details>

6. **What is prompt injection and how do you defend against it?**
   <details><summary>Model answer</summary>
   Untrusted text (a document, email, web page) containing instructions that hijack the model. Defences: separate data from instructions with delimiters, tell the model that content inside tags is data, limit tool permissions, require human approval for risky actions, and validate outputs.
   </details>

7. **When would you use a local model instead of an API?**
   <details><summary>Model answer</summary>
   When data must not leave the machine, for offline use, for very high volume of simple tasks where cost dominates, or for experimentation — accepting lower quality and the need to manage hardware.
   </details>

8. **What are the limits of LLM-as-judge?**
   <details><summary>Model answer</summary>
   Bias toward length or its own style, inconsistency across runs, sensitivity to prompt wording, and no access to ground truth it wasn't given. Use rubrics, small scales, reference answers and human spot-checks.
   </details>

9. **What is a context window and what happens if you exceed it?**
   <details><summary>Model answer</summary>
   The maximum tokens the model can consider at once (input + output). Beyond it the request fails or content must be dropped, summarised or retrieved selectively (RAG).
   </details>

---

## Resources

**Read**
- [Anthropic — Claude docs](https://docs.anthropic.com/) — the reference for messages, structured outputs, tool use, prompt caching and pricing. Use whenever an example here errors.
- [Ollama — run models locally](https://ollama.com/) — install and model list for the free local option.
- [Book: AI Engineering (Chip Huyen, 2025)](https://www.oreilly.com/library/view/ai-engineering/9781098166298/) — the best single book on building and evaluating LLM apps (week 23).
- [Langfuse docs](https://langfuse.com/docs) — tracing and prompt management (week 23).
- [Ragas docs](https://docs.ragas.io/) — evaluation metrics; more in Part 13.
- [Build a Large Language Model from Scratch (Raschka) — code repo](https://github.com/rasbt/LLMs-from-scratch) — if you want to understand the internals deeply.

**Do**
- [Anthropic — interactive prompt engineering tutorial](https://github.com/anthropics/prompt-eng-interactive-tutorial) — hands-on prompting exercises; do it during week 20.
- [DeepLearning.AI — free short courses](https://www.deeplearning.ai/short-courses/) — short courses on prompting, function calling and evaluation.
- [Hugging Face Learn](https://huggingface.co/learn) — transformers and LLM courses for the theory side.

**Watch**
- [Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy) — builds GPT from scratch; best intuition for tokens and next-token prediction.
- [Krish Naik](https://www.youtube.com/@krishnaik06) — end-to-end GenAI project videos.

---

## Self-check

- [ ] I can explain tokens, context window, `max_tokens` and next-token prediction.
- [ ] I can explain temperature with the softmax example.
- [ ] I can make an API call with a system prompt and read text, usage and `stop_reason`.
- [ ] I keep my API key in `.env` and it's never committed.
- [ ] I can write a few-shot prompt with XML-tagged examples.
- [ ] I can define a pydantic schema and validate LLM output, with retries.
- [ ] I can use structured outputs with `messages.parse`.
- [ ] I can write a tool-calling loop and explain each message in it.
- [ ] I can compute cost per call and name 5 ways to cut cost.
- [ ] I can run a local model with Ollama.
- [ ] I can explain evaluation sets, LLM-as-judge limits, tracing and prompt versioning.
