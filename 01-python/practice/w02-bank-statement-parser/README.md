# Week 2 mini project — Bank statement parser

You will build a small Python program that reads a bank statement CSV, turns each line into a validated `Transaction` object, skips and logs bad lines instead of crashing, and prints a summary with an **opening + credits − debits = closing** balance check.

This is the reconciliation logic you already know from work, written as clean, testable Python. That makes it a strong first portfolio piece: it shows object-oriented code, error handling and logging, which interviewers look for in anyone who will write production ML code.

> **Data rule:** you will generate a **fake** statement with a script. Never use a real bank statement, a real customer file, or anything from your employer, even for practice. Everything in this project is made up.

**What the finished program prints:**

```text
21:45:58 INFO    statement: Reading D:\Data Science\01-python\practice\w02-bank-statement-parser\data\statement.csv
21:45:58 WARNING parser: Line 15 skipped: need exactly one of debit or credit above 0
21:45:58 WARNING parser: Line 23 skipped: bad date: '31-02-2024'
21:45:58 WARNING parser: Line 36 skipped: amounts cannot be negative
21:45:58 WARNING parser: Line 42 skipped: debit is not a number: 'abc'
21:45:58 INFO    parser: Parsed 40 transactions, skipped 4 rows

=== Statement summary ===
Period           : 03 Apr 2024 to 15 May 2024
Transactions     : 40  (skipped rows: 4)
Opening balance  :    25,000.00
Total credits    :    69,292.89
Total debits     :    89,096.94
Expected closing :     5,195.95
Closing balance  :     5,195.95
Balance check    : OK - opening + credits - debits = closing
```

| | |
| --- | --- |
| Skills practised | Classes, `__init__`, `@property`, `@classmethod`, dunder methods (`__repr__`, `__eq__`), custom exceptions, `try` / `except` / `raise ... from`, `csv.DictReader` / `csv.writer`, `pathlib`, `decimal.Decimal` for money, `logging`, modules and imports, `if __name__ == "__main__"`, `sys.argv`, exit codes |
| Time | About 3–4 hours (Saturday), plus 1 hour on Sunday to tidy and push |
| Libraries | Standard library only. Nothing to install. |

---

## Setup

Open Command Prompt (or the VS Code terminal set to Command Prompt):

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
cd 01-python\practice\w02-bank-statement-parser
mkdir data
```

Everything this project uses ships with Python, so there is no `pip install`. This week's topic list includes **venv, pip and requirements.txt**, so here is the short version of how they fit together:

- A **virtual environment (venv)** is a private copy of Python for one project. Packages you install go into `D:\Data Science\venv`, not into your system Python, so projects cannot break each other.
- **pip** installs packages into whichever Python is active. Always check for `(venv)` in your prompt before `pip install`.
- **requirements.txt** lists the packages a project needs. `pip freeze > requirements.txt` writes everything installed; `pip install -r requirements.txt` installs from the list on another machine.

You will create a `requirements.txt` for this project in Step 5.

Folder structure you are building:

```text
01-python/practice/w02-bank-statement-parser/
├── README.md                 <- this tutorial
├── make_fake_statement.py    <- Step 1: writes data/statement.csv
├── models.py                 <- Step 2: Transaction class + custom error
├── parser.py                 <- Step 3: read CSV, skip and log bad rows
├── main.py                   <- Step 4 and 5: summary + entry point
├── requirements.txt          <- Step 5
├── .gitignore                <- Step 5 (ignores parser.log)
├── parser.log                <- created when you run main.py
└── data/
    └── statement.csv         <- generated, git-ignored
```

There is no dataset to download. The repo's `.gitignore` ignores `data/` and `*.csv`, so the statement never goes to GitHub. That is fine: anyone can recreate it by running `make_fake_statement.py`.

---

## Step 1 — Create a small fake statement CSV (date, narration, debit, credit, balance) — never use real bank data

**What and why.** A parser needs input, and good tests need *bad* input too. This script writes about 40 realistic-looking transactions with a correct running balance, then inserts 4 deliberately broken rows (an impossible date, a negative amount, text where a number should be, and a row with no amount). Each broken row repeats the previous balance, so skipping it does not break the balance chain of the good rows.

Three new tools:

- `random.seed(42)` makes the "random" numbers the same every run, so your output matches this tutorial.
- `decimal.Decimal` stores money exactly. Floats cannot: `0.1 + 0.2` is `0.30000000000000004`. In finance code, always use `Decimal` (or integer paise).
- `csv.writer` writes rows correctly quoted. `newline=""` when opening the file stops Windows adding blank lines between rows.

Create `make_fake_statement.py`:

```python
"""Create a FAKE bank statement CSV for practice.

Every name and number here is made up with the random module.
Never use a real bank statement for practice projects.
"""
import csv
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

OUT_FILE = Path(__file__).parent / "data" / "statement.csv"
HEADER = ["date", "narration", "debit", "credit", "balance"]

DEBITS = [
    ("UPI/SWIGGY/food order", 150, 900),
    ("UPI/ZOMATO/food order", 150, 900),
    ("POS/BIGBAZAAR/groceries", 500, 4000),
    ("NEFT/LANDLORD/rent", 15000, 15000),
    ("ACH/ELECTRICITY BOARD/bill", 800, 2500),
    ("ATM/CASH WITHDRAWAL", 1000, 5000),
    ("UPI/UBER/ride", 120, 700),
]
CREDITS = [
    ("NEFT/ACME ANALYTICS PVT LTD/salary", 65000, 65000),
    ("UPI/FRIEND/split bill", 200, 1500),
    ("IMPS/REFUND/online order", 300, 2000),
]


def money(low: int, high: int) -> Decimal:
    """Random amount between low and high, with 2 decimal places."""
    cents = random.randint(low * 100, high * 100)
    return (Decimal(cents) / 100).quantize(Decimal("0.01"))


def make_rows(n_rows: int = 40, opening: Decimal = Decimal("25000.00")) -> list[list[str]]:
    rows = []
    balance = opening
    day = date(2024, 4, 1)
    for i in range(n_rows):
        day += timedelta(days=random.randint(0, 2))
        if i == 0 or random.random() < 0.2:          # about 1 in 5 rows is a credit
            narration, low, high = CREDITS[0] if i == 0 else random.choice(CREDITS[1:])
            amount = money(low, high)
            balance += amount
            rows.append([day.strftime("%d-%m-%Y"), narration, "", f"{amount}", f"{balance}"])
        else:
            narration, low, high = random.choice(DEBITS)
            amount = money(low, high)
            balance -= amount
            rows.append([day.strftime("%d-%m-%Y"), narration, f"{amount}", "", f"{balance}"])
    return rows


def add_bad_rows(rows: list[list[str]]) -> list[list[str]]:
    """Insert a few broken rows so the parser has something to catch.

    Each bad row repeats the previous balance, so skipping it does not
    break the running balance of the good rows.
    """
    bad_templates = [
        ["31-02-2024", "UPI/TYPO/impossible date", "250.00", ""],
        ["05-04-2024", "UPI/TYPO/negative amount", "-99.00", ""],
        ["07-04-2024", "UPI/TYPO/amount is text", "abc", ""],
        ["09-04-2024", "UPI/TYPO/no amount at all", "", ""],
    ]
    for template in bad_templates:
        pos = random.randint(1, len(rows) - 1)
        previous_balance = rows[pos - 1][4]
        rows.insert(pos, template + [previous_balance])
    return rows


def main() -> None:
    random.seed(42)  # same "random" data every run
    rows = add_bad_rows(make_rows())
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT_FILE}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python make_fake_statement.py
```

**You should see something like:**

```text
Wrote 44 rows to D:\Data Science\01-python\practice\w02-bank-statement-parser\data\statement.csv
```

Open `data\statement.csv` in VS Code (not Excel; Excel may silently reformat dates). The top should look like:

```text
date,narration,debit,credit,balance
03-04-2024,NEFT/ACME ANALYTICS PVT LTD/salary,,65000.00,90000.00
03-04-2024,UPI/ZOMATO/food order,442.56,,89557.44
03-04-2024,ATM/CASH WITHDRAWAL,4883.23,,84674.21
05-04-2024,IMPS/REFUND/online order,,383.31,85057.52
```

**Quick check.** 40 good rows + 4 bad rows = 44. Find the four `UPI/TYPO/...` rows by searching the file (Ctrl+F `TYPO`).

---

## Step 2 — Write a Transaction class with validation (amount > 0, valid date)

**What and why.** A **class** is a blueprint for objects that bundle data with the rules about that data. Instead of passing around loose strings, you create a `Transaction` that *cannot exist* in an invalid state: its `__init__` (the constructor, which runs when you create an object) checks the rules and raises an error if they are broken. Every later part of the program can then trust any `Transaction` it receives.

Pieces you will use:

| Piece | What it does here |
| --- | --- |
| `class InvalidTransactionError(ValueError)` | A **custom exception**. Inheriting from `ValueError` means "this is a kind of bad value". The parser can catch exactly this and nothing else. |
| `__init__` | Validates: no negative amounts; exactly one of debit / credit above 0. |
| `@classmethod from_row` | A second way to build an object, from a CSV row of strings. Converts text to `date` and `Decimal`. |
| `@property amount` | Looks like an attribute (`t.amount`) but is calculated: credit minus debit. |
| `__repr__` | What you see when you `print` the object. Without it you get `<Transaction object at 0x...>`. |
| `__eq__` | Lets you compare two transactions with `==`. Handy in tests. |
| `raise ... from None` | Replaces the low-level error with your clear one, and hides the noisy original traceback. |

Create `models.py`:

```python
"""The Transaction class: one validated line of a bank statement."""
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

DATE_FORMAT = "%d-%m-%Y"


class InvalidTransactionError(ValueError):
    """Raised when a statement row cannot become a valid Transaction."""


def to_money(text: str, field: str) -> Decimal:
    """Turn '1,250.50' or '' into a Decimal. Empty means 0."""
    text = text.strip().replace(",", "")
    if text == "":
        return Decimal("0")
    try:
        return Decimal(text)
    except InvalidOperation:
        raise InvalidTransactionError(f"{field} is not a number: {text!r}") from None


class Transaction:
    """One statement line. Exactly one of debit / credit must be above 0."""

    def __init__(self, txn_date: date, narration: str,
                 debit: Decimal, credit: Decimal, balance: Decimal):
        if debit < 0 or credit < 0:
            raise InvalidTransactionError("amounts cannot be negative")
        if (debit > 0) == (credit > 0):
            raise InvalidTransactionError("need exactly one of debit or credit above 0")
        self.date = txn_date
        self.narration = narration.strip()
        self.debit = debit
        self.credit = credit
        self.balance = balance

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "Transaction":
        """Build a Transaction from one csv.DictReader row (all strings)."""
        try:
            txn_date = datetime.strptime(row["date"].strip(), DATE_FORMAT).date()
        except ValueError:
            raise InvalidTransactionError(f"bad date: {row['date']!r}") from None
        return cls(
            txn_date=txn_date,
            narration=row["narration"],
            debit=to_money(row["debit"], "debit"),
            credit=to_money(row["credit"], "credit"),
            balance=to_money(row["balance"], "balance"),
        )

    @property
    def amount(self) -> Decimal:
        """Signed amount: money in is positive, money out is negative."""
        return self.credit - self.debit

    @property
    def kind(self) -> str:
        return "CR" if self.credit > 0 else "DR"

    def __repr__(self) -> str:
        return (f"Transaction({self.date.isoformat()}, {self.kind}, "
                f"{self.amount}, {self.narration!r})")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Transaction):
            return NotImplemented
        return (self.date, self.narration, self.debit, self.credit, self.balance) == (
            other.date, other.narration, other.debit, other.credit, other.balance)


if __name__ == "__main__":
    # Quick self-test: python models.py
    good = Transaction.from_row({"date": "01-04-2024", "narration": "UPI/TEST",
                                 "debit": "150.00", "credit": "", "balance": "24850.00"})
    print(good)
    print("amount:", good.amount, "kind:", good.kind)
    for bad in [
        {"date": "31-02-2024", "narration": "x", "debit": "1", "credit": "", "balance": "0"},
        {"date": "01-04-2024", "narration": "x", "debit": "-5", "credit": "", "balance": "0"},
        {"date": "01-04-2024", "narration": "x", "debit": "", "credit": "", "balance": "0"},
    ]:
        try:
            Transaction.from_row(bad)
        except InvalidTransactionError as err:
            print("rejected:", err)
```

Why `(debit > 0) == (credit > 0)` works: if both are above 0 the two sides are `True == True`; if both are 0 they are `False == False`. Either way the row is invalid. It is valid only when exactly one side is `True`.

**Run the self-test:**

```bat
python models.py
```

**You should see:**

```text
Transaction(2024-04-01, DR, -150.00, 'UPI/TEST')
amount: -150.00 kind: DR
rejected: bad date: '31-02-2024'
rejected: amounts cannot be negative
rejected: need exactly one of debit or credit above 0
```

**Quick check.** Open a Python prompt (`python`), then:

```python
>>> from models import Transaction, InvalidTransactionError
>>> from decimal import Decimal
>>> from datetime import date
>>> Transaction(date(2024, 4, 1), "x", Decimal("10"), Decimal("10"), Decimal("0"))
```

It must raise `InvalidTransactionError: need exactly one of debit or credit above 0`. Type `exit()` to leave.

---

## Step 3 — Parse the file; log and skip bad rows instead of crashing

**What and why.** Real files always contain a few bad lines. A parser that crashes on line 23 of 10,000 is useless; one that silently drops lines is dangerous (in reconciliation, a dropped line is a missing transaction). The right behaviour: **skip the bad row, log exactly which line and why, and report a count** so a human can follow up.

There are two kinds of problems, handled differently:

- **Row problems** (bad date, bad amount): catch `InvalidTransactionError`, log a warning, carry on.
- **File problems** (file missing, wrong columns): these make the whole run meaningless, so let the error go up to the caller.

**Logging instead of print.** The `logging` module gives each message a **level** (`DEBUG` < `INFO` < `WARNING` < `ERROR` < `CRITICAL`), a timestamp and a source name, and can send messages to the console, a file, or both. You can switch detail up or down without editing every `print`. Each module gets its own logger with `logging.getLogger(__name__)`; `__name__` is the module's name, here `parser`.

`csv.DictReader` reads each row as a dict keyed by the header, so you write `row["debit"]` instead of `row[2]`. That survives someone reordering columns.

Create `parser.py`:

```python
"""Read a statement CSV into Transaction objects, skipping bad rows."""
import csv
import logging
from pathlib import Path

from models import InvalidTransactionError, Transaction

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"date", "narration", "debit", "credit", "balance"}


def parse_statement(path: Path) -> tuple[list[Transaction], int]:
    """Return (good transactions, number of skipped rows).

    Raises FileNotFoundError if the file is missing and ValueError if
    the header is wrong - those are problems we cannot skip past.
    """
    transactions: list[Transaction] = []
    skipped = 0
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        # start=2 because line 1 of the file is the header
        for line_no, row in enumerate(reader, start=2):
            try:
                transactions.append(Transaction.from_row(row))
            except InvalidTransactionError as err:
                skipped += 1
                logger.warning("Line %d skipped: %s", line_no, err)
    logger.info("Parsed %d transactions, skipped %d rows", len(transactions), skipped)
    return transactions, skipped


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    txns, n_skipped = parse_statement(Path(__file__).parent / "data" / "statement.csv")
    for t in txns[:3]:
        print(t)
```

Notes:

- `REQUIRED_COLUMNS - set(...)` is **set difference**: the required names that are not in the header.
- `logger.warning("Line %d skipped: %s", line_no, err)` passes values separately instead of using an f-string. This is the logging convention: the text is only built if the message is actually shown.
- `logging.basicConfig(...)` is only in the `__main__` block. Library modules should never configure logging themselves; the program that runs them decides.

**Run it:**

```bat
python parser.py
```

**You should see:**

```text
WARNING __main__: Line 15 skipped: need exactly one of debit or credit above 0
WARNING __main__: Line 23 skipped: bad date: '31-02-2024'
WARNING __main__: Line 36 skipped: amounts cannot be negative
WARNING __main__: Line 42 skipped: debit is not a number: 'abc'
INFO __main__: Parsed 40 transactions, skipped 4 rows
Transaction(2024-04-03, CR, 65000.00, 'NEFT/ACME ANALYTICS PVT LTD/salary')
Transaction(2024-04-03, DR, -442.56, 'UPI/ZOMATO/food order')
Transaction(2024-04-03, DR, -4883.23, 'ATM/CASH WITHDRAWAL')
```

The logger name shows `__main__` because you ran `parser.py` directly. When `main.py` imports it in the next step, it will show `parser`.

**Quick check.** Open `data\statement.csv`, go to line 23 (Ctrl+G in VS Code) and confirm it is the `31-02-2024` row. The line numbers in the log must point at the right rows; that is what makes the log useful to a human.

---

## Step 4 — Write a summary: total debits, credits, opening and closing balance check

**What and why.** This is the reconciliation step. The statement's first row shows the balance *after* its own transaction, so the opening balance is `first.balance − first.credit + first.debit`. Then:

```text
expected closing = opening + total credits − total debits
```

If that equals the last row's balance, the statement is internally consistent. You also do a **row-by-row** check: each row's balance should equal the previous balance plus its credit minus its debit. A break pinpoints exactly where a line is missing or wrong, which is much more useful than "totals do not match".

Note `sum((t.debit for t in transactions), Decimal("0"))`: the second argument is the starting value. Without it, `sum` starts from the integer `0`. That still works with `Decimal`, but passing `Decimal("0")` makes the type clear.

Create `main.py`:

```python
"""Bank statement parser - week 2 mini project (Step 4 version)."""
import logging
from decimal import Decimal
from pathlib import Path

from models import Transaction
from parser import parse_statement

PROJECT_DIR = Path(__file__).parent
DEFAULT_FILE = PROJECT_DIR / "data" / "statement.csv"


def summarise(transactions: list[Transaction]) -> dict:
    """Totals plus an opening/closing balance check."""
    total_debits = sum((t.debit for t in transactions), Decimal("0"))
    total_credits = sum((t.credit for t in transactions), Decimal("0"))
    first, last = transactions[0], transactions[-1]
    # The first row's balance is AFTER its own transaction, so undo it.
    opening = first.balance - first.credit + first.debit
    expected_closing = opening + total_credits - total_debits
    closing = last.balance

    # Row-by-row check: previous balance + credit - debit must equal this balance.
    breaks = []
    running = opening
    for t in transactions:
        running = running + t.credit - t.debit
        if running != t.balance:
            breaks.append(t)
            running = t.balance  # re-sync so one break is reported once

    return {
        "count": len(transactions),
        "from": first.date,
        "to": last.date,
        "total_debits": total_debits,
        "total_credits": total_credits,
        "opening": opening,
        "closing": closing,
        "expected_closing": expected_closing,
        "balanced": expected_closing == closing and not breaks,
        "breaks": breaks,
    }


def print_summary(s: dict, skipped: int) -> None:
    print("\n=== Statement summary ===")
    print(f"Period           : {s['from']:%d %b %Y} to {s['to']:%d %b %Y}")
    print(f"Transactions     : {s['count']}  (skipped rows: {skipped})")
    print(f"Opening balance  : {s['opening']:>12,.2f}")
    print(f"Total credits    : {s['total_credits']:>12,.2f}")
    print(f"Total debits     : {s['total_debits']:>12,.2f}")
    print(f"Expected closing : {s['expected_closing']:>12,.2f}")
    print(f"Closing balance  : {s['closing']:>12,.2f}")
    if s["balanced"]:
        print("Balance check    : OK - opening + credits - debits = closing")
    else:
        diff = s["closing"] - s["expected_closing"]
        print(f"Balance check    : MISMATCH of {diff:,.2f}")
        for t in s["breaks"]:
            print(f"  break at {t}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    transactions, skipped = parse_statement(DEFAULT_FILE)
    print_summary(summarise(transactions), skipped)
```

`{s['from']:%d %b %Y}` works because `date` objects accept `strftime` codes inside f-strings: `%d` day, `%b` short month name, `%Y` four-digit year.

**Run it:**

```bat
python main.py
```

**You should see:**

```text
WARNING parser: Line 15 skipped: need exactly one of debit or credit above 0
WARNING parser: Line 23 skipped: bad date: '31-02-2024'
WARNING parser: Line 36 skipped: amounts cannot be negative
WARNING parser: Line 42 skipped: debit is not a number: 'abc'
INFO parser: Parsed 40 transactions, skipped 4 rows

=== Statement summary ===
Period           : 03 Apr 2024 to 15 May 2024
Transactions     : 40  (skipped rows: 4)
Opening balance  :    25,000.00
Total credits    :    69,292.89
Total debits     :    89,096.94
Expected closing :     5,195.95
Closing balance  :     5,195.95
Balance check    : OK - opening + credits - debits = closing
```

**Quick check: prove the check works.** Open `data\statement.csv`, change one good debit (say `442.56` on line 3) to `442.00`, save, and run `python main.py` again. You should now see `Balance check    : MISMATCH of ...` and a `break at Transaction(...)` line. Then regenerate a clean file with `python make_fake_statement.py`.

---

## Step 5 — Split into modules (models.py, parser.py, main.py) and push

**What and why.** You have already built the project as three modules, one job each:

| Module | Job | Imports |
| --- | --- | --- |
| `models.py` | What a valid transaction *is* | only the standard library |
| `parser.py` | How to *read* transactions from a file | `models` |
| `main.py` | The *program*: settings, logging, summary, exit code | `models`, `parser` |

Imports flow one way (`main` → `parser` → `models`), never in a circle. That is what makes each file testable on its own, and it is the same layout you will use for ML projects later (`data.py`, `features.py`, `train.py`, `app.py`).

**`if __name__ == "__main__"`.** When Python runs a file directly, it sets that file's `__name__` to `"__main__"`. When the file is imported, `__name__` is the module name (`"models"`). So the block under the `if` runs only for direct runs. That is why `python models.py` runs the self-test but `from models import Transaction` does not.

Now finish `main.py` so it behaves like a real tool:

1. Logs to the console **and** to `parser.log`, so you keep a record of what was skipped.
2. Accepts an optional file path: `python main.py other.csv`.
3. Handles file-level errors with a clear message and returns an **exit code** (0 = success, 1 = failure). Schedulers and CI pipelines read exit codes to know whether a job worked.

Replace `main.py` with the **final version**:

```python
"""Bank statement parser - week 2 mini project.

Usage (from this folder):
    python main.py                      # uses data/statement.csv
    python main.py path\\to\\other.csv
"""
import logging
import sys
from decimal import Decimal
from pathlib import Path

from models import Transaction
from parser import parse_statement

PROJECT_DIR = Path(__file__).parent
DEFAULT_FILE = PROJECT_DIR / "data" / "statement.csv"
LOG_FILE = PROJECT_DIR / "parser.log"

logger = logging.getLogger("statement")


def setup_logging() -> None:
    """INFO and above to the console, everything to parser.log."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        ],
    )


def summarise(transactions: list[Transaction]) -> dict:
    """Totals plus an opening/closing balance check."""
    total_debits = sum((t.debit for t in transactions), Decimal("0"))
    total_credits = sum((t.credit for t in transactions), Decimal("0"))
    first, last = transactions[0], transactions[-1]
    # The first row's balance is AFTER its own transaction, so undo it.
    opening = first.balance - first.credit + first.debit
    expected_closing = opening + total_credits - total_debits
    closing = last.balance

    # Row-by-row check: previous balance + credit - debit must equal this balance.
    breaks = []
    running = opening
    for t in transactions:
        running = running + t.credit - t.debit
        if running != t.balance:
            breaks.append(t)
            running = t.balance  # re-sync so one break is reported once

    return {
        "count": len(transactions),
        "from": first.date,
        "to": last.date,
        "total_debits": total_debits,
        "total_credits": total_credits,
        "opening": opening,
        "closing": closing,
        "expected_closing": expected_closing,
        "balanced": expected_closing == closing and not breaks,
        "breaks": breaks,
    }


def print_summary(s: dict, skipped: int) -> None:
    print("\n=== Statement summary ===")
    print(f"Period           : {s['from']:%d %b %Y} to {s['to']:%d %b %Y}")
    print(f"Transactions     : {s['count']}  (skipped rows: {skipped})")
    print(f"Opening balance  : {s['opening']:>12,.2f}")
    print(f"Total credits    : {s['total_credits']:>12,.2f}")
    print(f"Total debits     : {s['total_debits']:>12,.2f}")
    print(f"Expected closing : {s['expected_closing']:>12,.2f}")
    print(f"Closing balance  : {s['closing']:>12,.2f}")
    if s["balanced"]:
        print("Balance check    : OK - opening + credits - debits = closing")
    else:
        diff = s["closing"] - s["expected_closing"]
        print(f"Balance check    : MISMATCH of {diff:,.2f}")
        for t in s["breaks"]:
            print(f"  break at {t}")


def main() -> int:
    setup_logging()
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    logger.info("Reading %s", path)
    try:
        transactions, skipped = parse_statement(path)
    except FileNotFoundError:
        logger.error("File not found: %s (run make_fake_statement.py first)", path)
        return 1
    except ValueError as err:
        logger.error("Cannot read statement: %s", err)
        return 1
    if not transactions:
        logger.error("No valid transactions in %s", path)
        return 1
    print_summary(summarise(transactions), skipped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

`sys.argv` is the list of words typed on the command line: `sys.argv[0]` is the script name, `sys.argv[1]` the first argument.

Add two small files.

`requirements.txt` (this project needs nothing outside the standard library, and saying so is useful information):

```text
# Standard library only - no third-party packages needed.
# Python 3.12
```

`.gitignore` (the log is generated output, so keep it out of git):

```text
*.log
```

**Run it, including the failure paths:**

```bat
python main.py
python main.py nope.csv
echo %ERRORLEVEL%
```

**You should see something like:**

```text
21:45:58 INFO    statement: Reading D:\Data Science\01-python\practice\w02-bank-statement-parser\data\statement.csv
21:45:58 WARNING parser: Line 15 skipped: need exactly one of debit or credit above 0
...
Balance check    : OK - opening + credits - debits = closing

21:46:10 INFO    statement: Reading nope.csv
21:46:10 ERROR   statement: File not found: nope.csv (run make_fake_statement.py first)
1
```

`%ERRORLEVEL%` is cmd's name for the last exit code: `1` after the failed run.

**Quick check.** Open `parser.log`: it holds the same log lines as the console. Run `python -c "import models; print('imported fine')"`: you should see only `imported fine` and **not** the self-test output, which proves the `__main__` guard works.

---

## Run the whole thing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
cd 01-python\practice\w02-bank-statement-parser
python make_fake_statement.py
python main.py
```

Final folder tree:

```text
01-python/practice/w02-bank-statement-parser/
├── .gitignore
├── README.md
├── main.py
├── make_fake_statement.py
├── models.py
├── parser.py
├── requirements.txt
├── parser.log           <- local only
├── __pycache__/         <- created by Python, git-ignored
└── data/
    └── statement.csv    <- local only, git-ignored
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 01-python/practice/w02-bank-statement-parser
git commit -m "Week 2: bank statement parser with validation, logging and balance check"
git push
```

Check on github.com that `data/`, `parser.log` and `__pycache__/` are **not** there. If someone clones your repo, they recreate the data with `python make_fake_statement.py`.

---

## Common errors and fixes

| Error or symptom | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'models'` | The file is misspelled (`model.py`), saved in another folder, or you ran the code in a way that does not put the project folder on Python's path (for example an interactive prompt opened elsewhere) | Check the file is `models.py` next to `main.py`; run `python main.py` from the project folder |
| `ImportError: cannot import name 'Transaction' from 'models'` | Typo in the class name, or a different `models.py` is earlier on the path | Check spelling and capital T; make sure there is no other `models.py` in the same folder |
| `FileNotFoundError: ... data\statement.csv` | You did not generate the fake data | `python make_fake_statement.py` |
| Blank line between every row in the CSV | File opened without `newline=""` on Windows | Use `open("w", newline="", encoding="utf-8")` as in the code |
| Dates look like `4/3/2024` after opening in Excel and saving | Excel rewrote the dates | Never save the CSV from Excel; regenerate it |
| `decimal.InvalidOperation` traceback | `Decimal("abc")` outside `to_money` | Always convert amounts through `to_money` |
| `TypeError: unsupported operand type(s) for +: 'decimal.Decimal' and 'float'` | Mixed a float into Decimal maths | Use `Decimal("0.5")` (from a string), never `Decimal(0.5)` or plain floats |
| No log lines appear | `basicConfig` was called after something else configured logging, or level too high | Call `setup_logging()` first in `main()`; level `INFO` |
| `PermissionError` on `parser.log` | The log file is open in another program | Close it in the other program and re-run |
| `UnicodeDecodeError` reading the CSV | File saved in a Windows code page | Open with `encoding="utf-8"`; regenerate the file |

---

## Stretch goals

1. **Unit tests.** Install `pytest` (`pip install pytest`) and write `test_models.py` with tests for each validation rule, plus one for `summarise` using a hand-made list of transactions. Run `pytest`.
2. **Detect a missing line.** In `make_fake_statement.py`, add an option to delete one *good* row. Confirm `main.py` reports exactly one break and the right amount.
3. **Category report.** Map narration prefixes (`UPI/SWIGGY` → food, `NEFT/LANDLORD` → rent) and print spend per category, reusing your Week 1 dict comprehension.
4. **Export skipped rows.** Write every skipped row plus its reason to `data/rejected.csv` so an operations team can fix them.
5. **Dataclass version.** Rewrite `Transaction` with `@dataclass(frozen=True)` and a `__post_init__` for validation. Compare how much code you save.

---

## What to write in the project README / resume

- Built a modular Python bank-statement parser (models / parser / main) that validates each transaction, logs and skips malformed rows, and reconciles opening + credits − debits against the closing balance.
- Used `Decimal` for exact money arithmetic, custom exceptions for clear error handling, and the `logging` module with console and file output.
- Designed a row-by-row balance check that pinpoints missing or altered lines, applying bank reconciliation experience to clean, testable code.
