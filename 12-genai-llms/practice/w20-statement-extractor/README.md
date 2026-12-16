# Week 20 mini project — Statement-to-JSON extractor

You'll build a small "document AI" tool: paste a messy bank-statement snippet, and an LLM turns it into clean, validated JSON transactions. Then you measure how accurate it is against answers you labelled by hand, and wrap it in a Streamlit app.

This is exactly what fintechs build for reconciliation, lending and expense apps — real document AI.

**What you'll build — sample final output**

Input (messy text):

```text
15/04/2024 UPI/DR/4199887766/SWIGGY
           BANGALORE/food order        456.00 DR
16/04/2024 UPI/CR/4199001122/PRIYA S/split
           dinner                      228.00 CR
```

Output (validated JSON):

```json
{
  "transactions": [
    {"txn_date": "2024-04-15", "description": "UPI/DR/4199887766/SWIGGY BANGALORE/food order",
     "amount": 456.0, "direction": "debit", "balance": null},
    {"txn_date": "2024-04-16", "description": "UPI/CR/4199001122/PRIYA S/split dinner",
     "amount": 228.0, "direction": "credit", "balance": null}
  ]
}
```

And an evaluation report like:

```text
Snippets fully correct : 9 / 10
Field accuracy         : 99.2%  (124 / 125 fields)
Total tokens           : 8,640 in / 2,050 out
Estimated cost         : $0.0019
```

**Skills practised:** LLM API calls, prompt design, pydantic v2 schemas, validation and retries, accuracy measurement, cost tracking, Streamlit.

**Time:** about 5–6 hours (Saturday 3 h + Sunday 2 h).

> All statement data here is **synthetic** — invented by you. Never paste real bank statements into an LLM.

---

## Setup

### 1. Activate the venv and install packages

Open **cmd**:

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install anthropic python-dotenv pydantic pandas streamlit
```

Optional: save exact versions for this project later with
`pip freeze > 12-genai-llms\practice\w20-statement-extractor\requirements.txt`.

### 2. Create the folder structure

```bat
cd /d "D:\Data Science\12-genai-llms\practice"
mkdir w20-statement-extractor
cd w20-statement-extractor
mkdir results
type nul > .env
```

You'll end up with:

```text
w20-statement-extractor/
├── .env               # your API key (gitignored — never committed)
├── README.md          # this tutorial
├── samples.py         # Step 1: 10 fake snippets + hand-labelled answers
├── schema.py          # Step 2: pydantic models
├── extractor.py       # Steps 2-3: LLM call, validation, retries
├── check_validation.py# Step 3: offline test of the validation logic
├── evaluate.py        # Step 4: accuracy + cost report
├── app.py             # Step 5: Streamlit UI
└── results/           # eval_results.csv (gitignored by *.csv)
```

### 3. Add your API key

Get an API key from the Anthropic Console (see https://docs.anthropic.com/). Open `.env` in VS Code and add one line:

```text
ANTHROPIC_API_KEY=paste-your-key-here
```

`.env` is already in the repo `.gitignore`. Check with:

```bat
cd /d "D:\Data Science"
git check-ignore -v 12-genai-llms\practice\w20-statement-extractor\.env
```

You should see a line mentioning `.gitignore` and `.env`. If you see nothing, **stop** and fix `.gitignore` before going on.

### 4. Dataset

There's no download this week. You write the data yourself in Step 1 — that's the point: you control the "truth" you measure against.

> **No API budget?** You can do every step with a free local model via Ollama — see Stretch goal 1. The code structure stays the same.

---

## Step 1 — Write 10 fake statement snippets with messy narrations

**What and why.** An extractor is only as good as the test data you check it on. Real statements are messy: different date formats (`03/04/24`, `12 Apr 2024`, `27.04.2024`), Indian number grouping (`1,02,450.00`), `Dr`/`Cr` suffixes, narrations broken across lines, opening/closing balance lines that are *not* transactions. You'll write 10 snippets that cover these cases and label the correct answer for each by hand.

Labelling rules (decide them now and stick to them):
- Dates are day-first (Indian format). Store them as ISO `YYYY-MM-DD`.
- `amount` is always positive; `direction` says `debit` or `credit`.
- `balance` is the running balance after the transaction, or `None` if the line doesn't show one.
- Opening / closing balance lines are not transactions.
- `keyword` is one lowercase word that must appear in the extracted description (used to check the description loosely).

Create **`samples.py`**:

```python
"""Ten synthetic bank-statement snippets with hand-labelled answers.

All names, accounts and numbers are invented.
"""

SAMPLES = [
    {
        "id": 1,
        "text": """Date       Narration                              Debit      Credit     Balance
01/04/2024 NEFT/SAL/ACME TECH PVT LTD/MAR24                  85,000.00  1,02,450.00
03/04/2024 UPI/DR/412345678901/RAVI KUMAR/rent    25,000.00             77,450.00
05/04/2024 POS 4512XXXX1234 BIGBASKET BLR         2,349.50              75,100.50""",
        "expected": [
            {"date": "2024-04-01", "amount": 85000.00, "direction": "credit", "balance": 102450.00, "keyword": "acme"},
            {"date": "2024-04-03", "amount": 25000.00, "direction": "debit", "balance": 77450.00, "keyword": "ravi"},
            {"date": "2024-04-05", "amount": 2349.50, "direction": "debit", "balance": 75100.50, "keyword": "bigbasket"},
        ],
    },
    {
        "id": 2,
        "text": """10-04-24  ATM WDL SBI MG ROAD 0042        5,000.00 Dr   Bal 70,100.50 Cr
11-04-24  IMPS/P2A/4101/MOM/gift          2,000.00 Cr   Bal 72,100.50 Cr""",
        "expected": [
            {"date": "2024-04-10", "amount": 5000.00, "direction": "debit", "balance": 70100.50, "keyword": "atm"},
            {"date": "2024-04-11", "amount": 2000.00, "direction": "credit", "balance": 72100.50, "keyword": "mom"},
        ],
    },
    {
        "id": 3,
        "text": """12 Apr 2024 | ACH D- BAJAJ FIN EMI 0099 | -4,567.00 | 67,533.50
14 Apr 2024 | INT CREDIT Q4 | +312.40 | 67,845.90""",
        "expected": [
            {"date": "2024-04-12", "amount": 4567.00, "direction": "debit", "balance": 67533.50, "keyword": "bajaj"},
            {"date": "2024-04-14", "amount": 312.40, "direction": "credit", "balance": 67845.90, "keyword": "int"},
        ],
    },
    {
        "id": 4,
        "text": """15/04/2024 UPI/DR/4199887766/SWIGGY
           BANGALORE/food order        456.00 DR
16/04/2024 UPI/CR/4199001122/PRIYA S/split
           dinner                      228.00 CR""",
        "expected": [
            {"date": "2024-04-15", "amount": 456.00, "direction": "debit", "balance": None, "keyword": "swiggy"},
            {"date": "2024-04-16", "amount": 228.00, "direction": "credit", "balance": None, "keyword": "priya"},
        ],
    },
    {
        "id": 5,
        "text": """On 18-Apr-2024 Rs.1,299.00 debited from a/c XX1234 to NETFLIX via card. Avl bal Rs.66,360.90
On 19-Apr-2024 Rs.15,000.00 credited to a/c XX1234 by NEFT from FREELANCE CLIENT LLP. Avl bal Rs.81,360.90""",
        "expected": [
            {"date": "2024-04-18", "amount": 1299.00, "direction": "debit", "balance": 66360.90, "keyword": "netflix"},
            {"date": "2024-04-19", "amount": 15000.00, "direction": "credit", "balance": 81360.90, "keyword": "freelance"},
        ],
    },
    {
        "id": 6,
        "text": """Date      Description                 Withdrawal  Deposit
20/04/24  BBPS/BESCOM/ELEC BILL/APR    1,845.00    -
20/04/24  BBPS/AIRTEL/POSTPAID           599.00    -
22/04/24  REFUND/AMAZON/ORD 402-11          -      749.00""",
        "expected": [
            {"date": "2024-04-20", "amount": 1845.00, "direction": "debit", "balance": None, "keyword": "bescom"},
            {"date": "2024-04-20", "amount": 599.00, "direction": "debit", "balance": None, "keyword": "airtel"},
            {"date": "2024-04-22", "amount": 749.00, "direction": "credit", "balance": None, "keyword": "amazon"},
        ],
    },
    {
        "id": 7,
        "text": """2024-04-23  CHQ DEP 000123 CLG HDFC       CR  12,500.00
2024-04-24  CHQ PAID 000045 SELF          DR  10,000.00
2024-04-24  CHRGS/SMS ALERT Q4 +GST        DR      17.70""",
        "expected": [
            {"date": "2024-04-23", "amount": 12500.00, "direction": "credit", "balance": None, "keyword": "chq"},
            {"date": "2024-04-24", "amount": 10000.00, "direction": "debit", "balance": None, "keyword": "chq"},
            {"date": "2024-04-24", "amount": 17.70, "direction": "debit", "balance": None, "keyword": "sms"},
        ],
    },
    {
        "id": 8,
        "text": """Opening Balance as on 25/04/2024: 50,000.00
25/04/2024  NACH/LIC PREMIUM/POL 7788        3,210.00 Dr
26/04/2024  RTGS/CR/UTIB0000123/ABC TRADERS  2,50,000.00 Cr
Closing Balance: 2,96,790.00""",
        "expected": [
            {"date": "2024-04-25", "amount": 3210.00, "direction": "debit", "balance": None, "keyword": "lic"},
            {"date": "2024-04-26", "amount": 250000.00, "direction": "credit", "balance": None, "keyword": "abc"},
        ],
    },
    {
        "id": 9,
        "text": """27.04.2024 upi-paytm-zomato-orderid 88 inr 389.00 debit
28.04.2024 cashback paytm inr 25.00 credit
29.04.2024 upi-gpay-electrician ramesh inr 1,200 debit""",
        "expected": [
            {"date": "2024-04-27", "amount": 389.00, "direction": "debit", "balance": None, "keyword": "zomato"},
            {"date": "2024-04-28", "amount": 25.00, "direction": "credit", "balance": None, "keyword": "cashback"},
            {"date": "2024-04-29", "amount": 1200.00, "direction": "debit", "balance": None, "keyword": "ramesh"},
        ],
    },
    {
        "id": 10,
        "text": """30/04/2024 UPI/DR/4300112233/FLIPKART/order     3,499.00 Dr
30/04/2024 UPI/REV/4300112233/FLIPKART/failed   3,499.00 Cr
30/04/2024 GST ON CHGS                             2.70 Dr""",
        "expected": [
            {"date": "2024-04-30", "amount": 3499.00, "direction": "debit", "balance": None, "keyword": "flipkart"},
            {"date": "2024-04-30", "amount": 3499.00, "direction": "credit", "balance": None, "keyword": "flipkart"},
            {"date": "2024-04-30", "amount": 2.70, "direction": "debit", "balance": None, "keyword": "gst"},
        ],
    },
]

if __name__ == "__main__":
    n_txn = sum(len(s["expected"]) for s in SAMPLES)
    print(f"{len(SAMPLES)} snippets, {n_txn} labelled transactions")
```

Feel free to change narrations and names — just keep `expected` in sync with `text`.

**Run it:**

```bat
cd /d "D:\Data Science\12-genai-llms\practice\w20-statement-extractor"
python samples.py
```

**You should see:**

```text
10 snippets, 25 labelled transactions
```

**Quick check:** pick 2 snippets and re-read your labels against the text. A wrong label will make a correct model look wrong later.

---

## Step 2 — Prompt an LLM to return transactions as JSON matching a pydantic schema

**What and why.** First you define *exactly* what a transaction looks like with pydantic. The schema does two jobs: it's included in the prompt so the model knows the format, and it validates what comes back. Then you write a prompt and make one call.

Create **`schema.py`**:

```python
"""Pydantic models describing the JSON we want from the LLM."""
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Transaction(BaseModel):
    txn_date: date = Field(description="Transaction date in ISO format YYYY-MM-DD")
    description: str = Field(description="Narration text, joined into one line")
    amount: float = Field(gt=0, description="Positive amount in rupees")
    direction: Literal["debit", "credit"]
    balance: Optional[float] = Field(default=None, description="Running balance after the transaction, if shown")


class Statement(BaseModel):
    transactions: list[Transaction]
```

Create **`extractor.py`** (first version — one call, no retries yet):

```python
"""Extract transactions from a statement snippet with an LLM."""
import json

import anthropic
from dotenv import load_dotenv

from schema import Statement

load_dotenv()
client = anthropic.Anthropic()

MODEL = "claude-haiku-5-5"
PROMPT_VERSION = "v1"

SYSTEM = """You are a careful bank statement parser for Indian bank statements.
Rules:
- Dates are DAY-FIRST (03/04/2024 means 3 April 2024). Output ISO dates YYYY-MM-DD.
- amount is always positive. direction is "debit" for money out (Dr, DR, withdrawal, -) and "credit" for money in (Cr, CR, deposit, +).
- Remove thousands separators: 1,02,450.00 -> 102450.00
- If a narration continues on the next line, join it into one description.
- balance is the running balance after the transaction, or null if not shown on that line.
- Opening and closing balance lines are NOT transactions.
Return ONLY a JSON object. No explanation, no markdown fences."""


def build_user_message(text: str) -> str:
    schema = json.dumps(Statement.model_json_schema(), indent=2)
    return f"JSON schema to follow:\n{schema}\n\n<statement>\n{text}\n</statement>"


def get_text(response) -> str:
    """Return the text blocks of a response (skips thinking / other blocks)."""
    return "".join(b.text for b in response.content if b.type == "text")


def call_once(text: str) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        output_config={"effort": "low"},   # simple task: keep it fast and cheap
        system=SYSTEM,
        messages=[{"role": "user", "content": build_user_message(text)}],
    )
    print("tokens in/out:", response.usage.input_tokens, response.usage.output_tokens)
    return get_text(response)


if __name__ == "__main__":
    from samples import SAMPLES

    raw = call_once(SAMPLES[3]["text"])    # snippet 4: narration split over lines
    print(raw)
    statement = Statement.model_validate_json(raw)
    for t in statement.transactions:
        print(t.txn_date, t.direction, t.amount, "|", t.description)
```

Why `effort: "low"`? Newer Claude models think before answering; for a simple, well-specified extraction, low effort is faster and cheaper. Why `max_tokens=4000`? Too low a limit cuts the JSON off half-way.

**Run it:**

```bat
python extractor.py
```

**You should see something like:**

```text
tokens in/out: 742 168
{"transactions": [{"txn_date": "2024-04-15", "description": "UPI/DR/4199887766/SWIGGY BANGALORE/food order", "amount": 456.0, "direction": "debit", "balance": null}, {"txn_date": "2024-04-16", "description": "UPI/CR/4199001122/PRIYA S/split dinner", "amount": 228.0, "direction": "credit", "balance": null}]}
2024-04-15 debit 456.0 | UPI/DR/4199887766/SWIGGY BANGALORE/food order
2024-04-16 credit 228.0 | UPI/CR/4199001122/PRIYA S/split dinner
```

**Quick check:** the dates are 15 and 16 **April**, not 4 March / 4 April mix-ups, and the split narration is joined. If you get `AuthenticationError`, your `.env` key is wrong or not loaded.

---

## Step 3 — Validate output; retry on schema errors

**What and why.** LLM output is *usually* right, but sometimes it wraps JSON in ```` ```json ```` fences, misses a field, or writes `"DR"` instead of `"debit"`. A production extractor must never crash on that. You'll:

1. Clean the text (strip code fences).
2. Validate with pydantic.
3. If validation fails, send the **error message back to the model** and ask it to fix its own JSON — up to 3 attempts.
4. Track tokens across all attempts (retries cost money).

Replace **`extractor.py`** with this full version:

```python
"""Extract transactions from a statement snippet with an LLM, with validation and retries."""
import json
import re
from dataclasses import dataclass

import anthropic
from dotenv import load_dotenv
from pydantic import ValidationError

from schema import Statement

load_dotenv()
client = anthropic.Anthropic()

MODEL = "claude-haiku-5-5"
PROMPT_VERSION = "v1"
MAX_ATTEMPTS = 3
PRICE_PER_M = {"input": 0.10, "output": 0.50}   # USD per 1M tokens for MODEL — check current pricing

SYSTEM = """You are a careful bank statement parser for Indian bank statements.
Rules:
- Dates are DAY-FIRST (03/04/2024 means 3 April 2024). Output ISO dates YYYY-MM-DD.
- amount is always positive. direction is "debit" for money out (Dr, DR, withdrawal, -) and "credit" for money in (Cr, CR, deposit, +).
- Remove thousands separators: 1,02,450.00 -> 102450.00
- If a narration continues on the next line, join it into one description.
- balance is the running balance after the transaction, or null if not shown on that line.
- Opening and closing balance lines are NOT transactions.
Return ONLY a JSON object. No explanation, no markdown fences."""


@dataclass
class ExtractionResult:
    statement: Statement | None
    attempts: int
    input_tokens: int
    output_tokens: int
    error: str | None = None

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * PRICE_PER_M["input"]
                + self.output_tokens * PRICE_PER_M["output"]) / 1_000_000


def build_user_message(text: str) -> str:
    schema = json.dumps(Statement.model_json_schema(), indent=2)
    return f"JSON schema to follow:\n{schema}\n\n<statement>\n{text}\n</statement>"


def get_text(response) -> str:
    """Return the text blocks of a response (skips thinking / other blocks)."""
    return "".join(b.text for b in response.content if b.type == "text")


def clean_json_text(raw: str) -> str:
    """Strip ```json fences and any text before the first { or after the last }."""
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return raw
    return raw[start:end + 1]


def parse_and_validate(raw: str) -> Statement:
    """Raise pydantic.ValidationError if raw is not a valid Statement."""
    return Statement.model_validate_json(clean_json_text(raw))


def extract(text: str, max_attempts: int = MAX_ATTEMPTS) -> ExtractionResult:
    messages = [{"role": "user", "content": build_user_message(text)}]
    tokens_in = tokens_out = 0
    last_error = None

    for attempt in range(1, max_attempts + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=4000,
            output_config={"effort": "low"},
            system=SYSTEM,
            messages=messages,
        )
        tokens_in += response.usage.input_tokens
        tokens_out += response.usage.output_tokens
        raw = get_text(response)

        if response.stop_reason == "max_tokens":
            last_error = "Output was cut off (max_tokens). Return shorter JSON."
        else:
            try:
                statement = parse_and_validate(raw)
                return ExtractionResult(statement, attempt, tokens_in, tokens_out)
            except ValidationError as err:
                last_error = str(err)

        # Feed the model its own answer and the error, then ask again.
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content":
                         f"Your JSON failed validation:\n{last_error}\n"
                         "Return the corrected JSON object only."})

    return ExtractionResult(None, max_attempts, tokens_in, tokens_out, error=last_error)


if __name__ == "__main__":
    from samples import SAMPLES

    result = extract(SAMPLES[7]["text"])    # snippet 8: has opening/closing balance lines
    print(f"attempts={result.attempts} tokens={result.input_tokens}/{result.output_tokens} "
          f"cost=${result.cost_usd:.5f}")
    if result.statement:
        print(result.statement.model_dump_json(indent=2))
    else:
        print("FAILED:", result.error)
```

Notes on the design:
- `messages.append({"role": "assistant", "content": response.content})` keeps every block of the model's reply (including any thinking blocks), which is what the API expects when you continue a conversation.
- `ValidationError` covers both "not JSON at all" and "JSON but wrong shape".

Now test the validation logic **offline** (no API cost) with deliberately bad strings. Create **`check_validation.py`**:

```python
"""Offline checks of clean_json_text / parse_and_validate. No API calls."""
from pydantic import ValidationError

from extractor import parse_and_validate

GOOD_FENCED = '```json\n{"transactions": [{"txn_date": "2024-04-01", "description": "Rent", "amount": 25000, "direction": "debit", "balance": null}]}\n```'
BAD_DIRECTION = '{"transactions": [{"txn_date": "2024-04-01", "description": "Rent", "amount": 25000, "direction": "DR"}]}'
BAD_AMOUNT = '{"transactions": [{"txn_date": "2024-04-01", "description": "Rent", "amount": -5, "direction": "debit"}]}'
NOT_JSON = "Sure! Here are the transactions: Rent 25000 debit"

for name, raw in [("good_fenced", GOOD_FENCED), ("bad_direction", BAD_DIRECTION),
                  ("bad_amount", BAD_AMOUNT), ("not_json", NOT_JSON)]:
    try:
        s = parse_and_validate(raw)
        print(f"{name:14s} OK   -> {len(s.transactions)} transaction(s)")
    except ValidationError as err:
        print(f"{name:14s} FAIL -> {err.error_count()} error(s): {err.errors()[0]['type']}")
```

> Importing `extractor` creates the API client but makes no call, so this costs nothing. It does need `.env` to exist.

**Run both:**

```bat
python check_validation.py
python extractor.py
```

**You should see something like:**

```text
good_fenced    OK   -> 1 transaction(s)
bad_direction  FAIL -> 1 error(s): literal_error
bad_amount     FAIL -> 1 error(s): greater_than
not_json       FAIL -> 1 error(s): json_invalid
```

```text
attempts=1 tokens=815/190 cost=$0.00018
{
  "transactions": [
    {
      "txn_date": "2024-04-25",
      "description": "NACH/LIC PREMIUM/POL 7788",
      "amount": 3210.0,
      "direction": "debit",
      "balance": null
    },
    {
      "txn_date": "2024-04-26",
      "description": "RTGS/CR/UTIB0000123/ABC TRADERS",
      "amount": 250000.0,
      "direction": "credit",
      "balance": null
    }
  ]
}
```

**Quick check:** exactly 2 transactions — the opening and closing balance lines are excluded. `attempts=1` is normal; retries are rare but they *will* happen on a big batch.

> **Alternative you should know:** the API also has *structured outputs*, which constrain the model to your schema so the shape is always valid:
>
> ```python
> resp = client.messages.parse(model=MODEL, max_tokens=4000, system=SYSTEM,
>                              messages=[{"role": "user", "content": f"<statement>\n{text}\n</statement>"}],
>                              output_format=Statement)
> statement = resp.parsed_output
> ```
>
> You still need the retry pattern for local models and other providers, and you still need Step 4 — a valid shape can still contain wrong values.

---

## Step 4 — Measure accuracy against hand-labelled answers

**What and why.** "It looks right" is not a metric. You'll compare every extracted field to your labels:

- **date**, **amount** (within 1 paisa), **direction**, **balance** (both `None`, or within 1 paisa), **description** (contains your keyword).
- 5 fields × 25 transactions = 125 fields. Missing or extra transactions count as wrong.
- A snippet is **fully correct** only if the transaction count matches and every field is right.

You'll also record attempts, tokens and cost, and save everything to `results/eval_results.csv`.

Create **`evaluate.py`**:

```python
"""Evaluate the extractor on all labelled samples: accuracy, retries, tokens and cost."""
from pathlib import Path

import pandas as pd

from extractor import MODEL, PROMPT_VERSION, extract
from samples import SAMPLES

RESULTS_DIR = Path(__file__).parent / "results"
FIELDS = ["date", "amount", "direction", "balance", "description"]


def close(a, b, tol=0.01) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def compare(expected: dict, got) -> dict:
    """Return {field: True/False} for one expected vs one extracted transaction."""
    return {
        "date": got.txn_date.isoformat() == expected["date"],
        "amount": close(got.amount, expected["amount"]),
        "direction": got.direction == expected["direction"],
        "balance": close(got.balance, expected["balance"]),
        "description": expected["keyword"] in got.description.lower(),
    }


def score_sample(sample: dict, statement) -> tuple[int, int, list[str]]:
    """Return (correct_fields, total_fields, list of problems)."""
    expected = sample["expected"]
    got = statement.transactions if statement else []
    total = len(FIELDS) * max(len(expected), len(got))
    correct, problems = 0, []
    if len(got) != len(expected):
        problems.append(f"count: expected {len(expected)}, got {len(got)}")
    for i, (exp, txn) in enumerate(zip(expected, got), start=1):
        checks = compare(exp, txn)
        correct += sum(checks.values())
        problems += [f"txn {i} {field}" for field, ok in checks.items() if not ok]
    return correct, total, problems


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for sample in SAMPLES:
        result = extract(sample["text"])
        correct, total, problems = score_sample(sample, result.statement)
        rows.append({
            "id": sample["id"],
            "fully_correct": correct == total and not problems,
            "correct_fields": correct,
            "total_fields": total,
            "attempts": result.attempts,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "problems": "; ".join(problems) or "-",
        })
        print(f"snippet {sample['id']:>2}: {correct}/{total} fields, attempts={result.attempts}, "
              f"problems: {rows[-1]['problems']}")

    df = pd.DataFrame(rows)
    df["model"] = MODEL
    df["prompt_version"] = PROMPT_VERSION
    df.to_csv(RESULTS_DIR / "eval_results.csv", index=False)

    field_acc = df["correct_fields"].sum() / df["total_fields"].sum()
    print("\n=== Summary ===")
    print(f"Model / prompt         : {MODEL} / {PROMPT_VERSION}")
    print(f"Snippets fully correct : {df['fully_correct'].sum()} / {len(df)}")
    print(f"Field accuracy         : {field_acc:.1%}  ({df['correct_fields'].sum()} / {df['total_fields'].sum()} fields)")
    print(f"Retries needed         : {(df['attempts'] > 1).sum()} snippet(s)")
    print(f"Total tokens           : {df['input_tokens'].sum():,} in / {df['output_tokens'].sum():,} out")
    print(f"Estimated cost         : ${df['cost_usd'].sum():.4f}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python evaluate.py
```

**You should see something like:**

```text
snippet  1: 15/15 fields, attempts=1, problems: -
snippet  2: 10/10 fields, attempts=1, problems: -
snippet  3: 10/10 fields, attempts=1, problems: -
snippet  4: 10/10 fields, attempts=1, problems: -
snippet  5: 10/10 fields, attempts=1, problems: -
snippet  6: 15/15 fields, attempts=1, problems: -
snippet  7: 15/15 fields, attempts=1, problems: -
snippet  8: 9/10 fields, attempts=1, problems: txn 2 balance
snippet  9: 15/15 fields, attempts=1, problems: -
snippet 10: 15/15 fields, attempts=1, problems: -

=== Summary ===
Model / prompt         : claude-haiku-5-5 / v1
Snippets fully correct : 9 / 10
Field accuracy         : 99.2%  (124 / 125 fields)
Retries needed         : 0 snippet(s)
Total tokens           : 8,640 in / 2,050 out
Estimated cost         : $0.0019
```

Your numbers will differ. In this example the model put the closing balance on the last transaction of snippet 8 — arguably reasonable! That's a **labelling-rule** question, not just a model error. Decide the rule, then either fix the label or add the rule to the prompt (and bump `PROMPT_VERSION` to `"v2"`).

**Quick check:**
- Open `results/eval_results.csv` in VS Code and read the `problems` column.
- Change one label on purpose (e.g. an amount) and re-run: accuracy should drop by exactly one field. That proves your scorer works. Then change it back.
- Try `MODEL = "claude-sonnet-5-5"` (update `PRICE_PER_M` to `{"input": 2.00, "output": 10.00}`) and compare accuracy vs cost. Write both results in your README.

---

## Step 5 — Wrap it in a Streamlit app and push

**What and why.** A demo people can click is far more convincing than a script. Streamlit turns a Python file into a web app with no HTML. Users pick a sample or paste text, click **Extract**, and see a table plus the raw JSON, attempts and cost.

Create **`app.py`**:

```python
"""Streamlit UI for the statement extractor. Run: streamlit run app.py"""
import pandas as pd
import streamlit as st

from extractor import MODEL, PROMPT_VERSION, extract
from samples import SAMPLES

st.set_page_config(page_title="Statement-to-JSON extractor", layout="wide")
st.title("Statement-to-JSON extractor")
st.caption(f"Model: {MODEL} · prompt {PROMPT_VERSION} · synthetic data only — never paste real statements")

choice = st.selectbox("Start from a sample (or paste your own below)",
                      ["(blank)"] + [f"Sample {s['id']}" for s in SAMPLES])
default_text = "" if choice == "(blank)" else SAMPLES[int(choice.split()[1]) - 1]["text"]
text = st.text_area("Statement snippet", value=default_text, height=200)

if st.button("Extract", type="primary", disabled=not text.strip()):
    with st.spinner("Calling the LLM..."):
        result = extract(text)

    col1, col2, col3 = st.columns(3)
    col1.metric("Attempts", result.attempts)
    col2.metric("Tokens (in / out)", f"{result.input_tokens} / {result.output_tokens}")
    col3.metric("Cost (USD)", f"{result.cost_usd:.5f}")

    if result.statement is None:
        st.error(f"Could not get valid JSON after {result.attempts} attempts:\n\n{result.error}")
    else:
        df = pd.DataFrame([t.model_dump() for t in result.statement.transactions])
        st.subheader(f"{len(df)} transaction(s)")
        st.dataframe(df, use_container_width=True)
        debits = df.loc[df["direction"] == "debit", "amount"].sum()
        credits = df.loc[df["direction"] == "credit", "amount"].sum()
        st.write(f"Total debits: **₹{debits:,.2f}** · Total credits: **₹{credits:,.2f}**")
        with st.expander("Raw JSON"):
            st.code(result.statement.model_dump_json(indent=2), language="json")
```

**Run it:**

```bat
streamlit run app.py
```

Your browser opens at `http://localhost:8501`. Choose **Sample 4**, click **Extract**.

**You should see something like:** three metric boxes (Attempts 1, Tokens ~740 / ~170, Cost ~0.00016), a 2-row table with dates 2024-04-15 and 2024-04-16, totals "Total debits: ₹456.00 · Total credits: ₹228.00", and a "Raw JSON" expander.

Stop the app with `Ctrl+C` in cmd.

**Quick check:** paste something that isn't a statement ("hello world"). The app should show 0 transactions or a clear error, **not** crash.

> If Streamlit warns that `use_container_width` is deprecated in your version, replace it with `width="stretch"`.

---

## Run the whole thing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
cd 12-genai-llms\practice\w20-statement-extractor
python samples.py
python check_validation.py
python evaluate.py
streamlit run app.py
```

Final folder:

```text
w20-statement-extractor/
├── .env                 (gitignored)
├── README.md
├── app.py
├── check_validation.py
├── evaluate.py
├── extractor.py
├── samples.py
├── schema.py
└── results/
    └── eval_results.csv (gitignored by *.csv)
```

---

## Push to GitHub

Before pushing, add a short **Results** section at the top of this README (your accuracy, cost, model, prompt version). Then:

```bat
cd /d "D:\Data Science"
git status
```

Check that `.env` and `eval_results.csv` are **not** listed. Then:

```bat
git add 12-genai-llms/practice/w20-statement-extractor
git commit -m "Week 20: statement-to-JSON extractor with validation, retries, eval and Streamlit"
git push
```

(Or use GitHub Desktop: review the changed files, write the same summary, Commit, Push.)

---

## Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `anthropic.AuthenticationError` | Key missing or wrong | Check `.env` is in the folder you run from, spelled `ANTHROPIC_API_KEY=...`, no quotes or spaces |
| `TypeError: Could not resolve authentication method` | `load_dotenv()` didn't find `.env` | Run from the project folder, or use `load_dotenv(Path(__file__).parent / ".env")` |
| `ModuleNotFoundError: No module named 'anthropic'` | venv not active | `cd /d "D:\Data Science"` then `venv\Scripts\activate` |
| `BadRequestError` mentioning `temperature` | Newer Claude models don't accept sampling params | Remove `temperature` / `top_p` |
| `ValidationError ... json_invalid` every attempt | Model adds prose; or output cut off | Check `clean_json_text`; raise `max_tokens` |
| Dates swapped (April becomes March) | Day-first vs month-first confusion | Keep the "DAY-FIRST" rule in the prompt; add a few-shot example |
| `RateLimitError` | Too many calls quickly | Wait and re-run; the SDK already retries twice |
| `streamlit` is not recognized | venv not active in this cmd window | Activate the venv, or run `python -m streamlit run app.py` |
| `UnicodeEncodeError` printing `₹` in cmd | Windows console code page | Run `chcp 65001` first, or avoid printing `₹` in scripts (Streamlit is fine) |
| `.env` shows in `git status` | `.gitignore` missing the rule | Add `.env` to `.gitignore`; if already committed, `git rm --cached .env` and **rotate the key** |

---

## Stretch goals

1. **Free local version with Ollama.** Install Ollama, `ollama pull llama3.2`, and add a `PROVIDER` switch in `extractor.py` that calls `ollama.chat(model="llama3.2", messages=[...], format="json")`. Re-run `evaluate.py` and compare accuracy and speed.
2. **Structured outputs vs prompt + retry.** Add `extract_structured()` using `client.messages.parse(..., output_format=Statement)`. Compare accuracy, retries and tokens.
3. **Prompt v2.** Add two few-shot examples to the system prompt for the hardest snippets. Bump `PROMPT_VERSION`, re-run, and keep a results table per version.
4. **Balance check.** Add a validator that checks `previous_balance ± amount == balance` when balances are present, and flag inconsistencies in the app — a real reconciliation check.
5. **Twenty more snippets** generated with Faker (random merchants, amounts and date formats) to make the eval set harder and bigger.

---

## What to write in the project README / resume

- Built an LLM-powered bank-statement extractor that converts messy narrations into validated JSON (pydantic v2), with automatic retry on schema errors; **99% field-level accuracy** on a hand-labelled set of 25 transactions across 10 formats.
- Measured accuracy, retries, tokens and **cost per document (~$0.0002)**, and compared a small vs a larger model to choose the cheapest one that met the accuracy bar.
- Shipped a Streamlit demo showing extracted transactions, totals and raw JSON; all data synthetic, API key kept out of Git.

(Replace the numbers with your own results.)
