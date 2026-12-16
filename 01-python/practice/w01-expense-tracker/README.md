# Week 1 mini project — Expense tracker CLI

You will build a small command-line program (a CLI, meaning you use it by typing in a terminal, not by clicking) that records your daily expenses, saves them to a file, and prints a summary.

Why this project: it makes you use every Week 1 building block in one place: variables, strings and f-strings, lists, dictionaries, sets, `while` loops, `if`, functions, `lambda`, and comprehensions. You also meet your first file format, JSON.

**What the finished program looks like:**

```text
Loaded 0 saved expense(s) from expenses.json

Amount (or q to quit): 250
Category: Food
Note: lunch
  Added 250.00 to 'food'

Amount (or q to quit): abc
  Please type a number, e.g. 250 or 99.50
Amount (or q to quit): 1200
Category: Travel
Note: cab to airport
  Added 1200.00 to 'travel'

Amount (or q to quit): 80
Category: food
Note: tea
  Added 80.00 to 'food'

Amount (or q to quit): q
Saved 3 expense(s) to expenses.json

=== Summary ===
Expenses : 3
Total    : 1,530.00
By category:
  travel         1,200.00  (78.4%)
  food             330.00  (21.6%)
```

Run it again the next day and it remembers yesterday's expenses.

| | |
| --- | --- |
| Skills practised | `input()`, type conversion, `while` / `break` / `continue`, `try` / `except ValueError`, lists of dicts, sets, dict comprehension, `sum()` with a generator, `sorted()` with a `lambda` key, f-string formatting, `json`, `pathlib` |
| Time | About 3 hours (the Saturday slot), plus 30 minutes on Sunday to tidy and push |
| Libraries | Standard library only. Nothing to install. |

> The plan says "put the code in `01-python/practice/expense_tracker.py`". To keep each week's project tidy, this tutorial uses its own folder: `01-python/practice/w01-expense-tracker/expense_tracker.py`. Same file, one folder deeper.

---

## Setup

Open **Command Prompt** (press Windows key, type `cmd`, press Enter). In VS Code you can use the built-in terminal instead: menu **Terminal > New Terminal**, then pick **Command Prompt** from the drop-down arrow next to the `+`.

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
```

You should see `(venv)` at the start of the prompt. That means the project's own Python 3.12.3 is active.

Check it:

```bat
python --version
```

You should see `Python 3.12.3`.

Go into the project folder (it already exists, because this README lives in it):

```bat
cd 01-python\practice\w01-expense-tracker
code expense_tracker.py
```

`code expense_tracker.py` opens a new empty file in VS Code. If `code` is not recognised, create the file from VS Code's Explorer panel instead (right-click the folder > New File).

No `pip install` is needed: `json`, `pathlib` and `datetime` come with Python.

Folder structure at the end of the week:

```text
01-python/practice/w01-expense-tracker/
├── README.md            <- this tutorial
├── expense_tracker.py   <- your program
└── expenses.json        <- created automatically the first time you save
```

There is no dataset to download. You create the data yourself by typing expenses.

---

## Step 1 — Ask for amount, category and note in a loop until the user types q

**What and why.** Every interactive program starts with a loop: ask, read, react, repeat. A `while True:` loop runs forever until something inside it calls `break`. You will read text with `input()`. `input()` always returns a **string** (text), so `"250"` is not the number `250` yet. You convert it with `float()`, which raises a `ValueError` if the text is not a number. Catching that error stops your program from crashing when someone types `abc`.

Type this into `expense_tracker.py` (yes, type it, do not paste; typing is how the syntax sticks):

```python
# expense_tracker.py - version 1: just the input loop

while True:
    text = input("Amount (or q to quit): ").strip()   # .strip() removes spaces and the Enter
    if text.lower() == "q":                            # accept q or Q
        break                                          # leave the loop

    try:
        amount = float(text)                           # "250" -> 250.0
    except ValueError:
        print("  Please type a number, e.g. 250 or 99.50")
        continue                                       # skip the rest, ask again

    if amount <= 0:
        print("  Amount must be more than 0")
        continue

    category = input("Category: ").strip().lower() or "other"
    note = input("Note: ").strip()
    print(f"  Got {amount:.2f} for '{category}' ({note})\n")

print("Bye!")
```

Two details worth understanding:

- `.strip().lower() or "other"` — an empty string counts as "false" in Python, so if the user just presses Enter, `or` picks `"other"`.
- `f"{amount:.2f}"` — inside an f-string, `:.2f` means "show as a decimal number with 2 digits after the point".

**Run it:**

```bat
python expense_tracker.py
```

**You should see something like:**

```text
Amount (or q to quit): 250
Category: Food
Note: lunch
  Got 250.00 for 'food' (lunch)

Amount (or q to quit): hello
  Please type a number, e.g. 250 or 99.50
Amount (or q to quit): -10
  Amount must be more than 0
Amount (or q to quit): q
Bye!
```

**Quick check.** Type `abc`, `-5`, `0`, and an empty line as the amount. None of them should crash the program. Then type `Q` (capital) and confirm it still quits.

---

## Step 2 — Store each expense as a dict inside a list

**What and why.** Right now each expense is forgotten as soon as the loop goes round again. You need a container that holds many expenses. A **list** keeps items in order. Each expense has several named parts (amount, category, note, date), and a **dictionary** (`dict`) is exactly that: named keys pointing to values. So the natural shape is a *list of dicts*, which is also exactly the shape of a table row in pandas later (Week 3) and of a JSON file (Step 4).

You will also move the code into **functions**. A function is a named, reusable block of code. It makes each part easy to test and to read.

Replace the whole file with:

```python
# expense_tracker.py - version 2: keep expenses in a list of dicts
from datetime import date


def ask_amount() -> float | None:
    """Ask until the user types a positive number or q. Return None for q."""
    while True:
        text = input("Amount (or q to quit): ").strip()
        if text.lower() == "q":
            return None
        try:
            amount = float(text)
        except ValueError:
            print("  Please type a number, e.g. 250 or 99.50")
            continue
        if amount <= 0:
            print("  Amount must be more than 0")
            continue
        return amount


def add_expenses(expenses: list[dict]) -> None:
    """Loop: ask for amount, category and note until the user types q."""
    while True:
        amount = ask_amount()
        if amount is None:
            break
        category = input("Category: ").strip().lower() or "other"
        note = input("Note: ").strip()
        expense = {
            "date": date.today().isoformat(),   # e.g. "2026-12-19"
            "amount": amount,
            "category": category,
            "note": note,
        }
        expenses.append(expense)
        print(f"  Added {amount:.2f} to '{category}'\n")


expenses = []
add_expenses(expenses)
print(expenses)
```

New ideas here:

- `-> float | None` and `list[dict]` are **type hints**. Python does not enforce them; they document what goes in and comes out, and VS Code uses them to warn you about mistakes.
- `return None` is how `ask_amount` tells its caller "the user wants to stop".
- `expenses.append(expense)` changes the list in place. Because lists are passed by reference, `add_expenses` fills the same list you created outside it.
- `date.today().isoformat()` gives `YYYY-MM-DD` text, which sorts correctly and is easy to save.

**Run it:** `python expense_tracker.py`

**You should see something like:**

```text
Amount (or q to quit): 250
Category: food
Note: lunch
  Added 250.00 to 'food'

Amount (or q to quit): 1200
Category: travel
Note: cab
  Added 1200.00 to 'travel'

Amount (or q to quit): q
[{'date': '2026-12-19', 'amount': 250.0, 'category': 'food', 'note': 'lunch'}, {'date': '2026-12-19', 'amount': 1200.0, 'category': 'travel', 'note': 'cab'}]
```

**Quick check.** `len(expenses)` should equal the number of expenses you typed. Try adding `print(expenses[0]["amount"])` at the bottom: it should print the first amount.

---

## Step 3 — Print total spend and spend per category with a dict comprehension

**What and why.** A summary turns raw rows into an answer. You need two numbers:

1. **Total**: add up every `amount`. `sum(e["amount"] for e in expenses)` uses a *generator expression*: a compact loop inside `sum()`.
2. **Per category**: a dictionary like `{"food": 330.0, "travel": 1200.0}`. A **dict comprehension** builds a dict in one line: `{key: value for item in something}`.

To loop over categories without repeats you use a **set**: `{e["category"] for e in expenses}`. A set keeps only unique values.

Finally `sorted(..., key=lambda kv: kv[1], reverse=True)` sorts the `(category, amount)` pairs by amount, largest first. A `lambda` is a tiny unnamed function; `lambda kv: kv[1]` means "given a pair, return its second item".

Add this function **above** the last three lines of the file:

```python
def print_summary(expenses: list[dict]) -> None:
    """Print total spend and spend per category."""
    if not expenses:
        print("No expenses yet.")
        return
    total = sum(e["amount"] for e in expenses)
    categories = {e["category"] for e in expenses}          # set: unique categories
    per_category = {                                         # dict comprehension
        cat: sum(e["amount"] for e in expenses if e["category"] == cat)
        for cat in sorted(categories)
    }
    print("\n=== Summary ===")
    print(f"Expenses : {len(expenses)}")
    print(f"Total    : {total:,.2f}")
    print("By category:")
    for cat, amount in sorted(per_category.items(), key=lambda kv: kv[1], reverse=True):
        share = amount / total * 100
        print(f"  {cat:<12} {amount:>10,.2f}  ({share:4.1f}%)")
```

And change the last three lines to:

```python
expenses = []
add_expenses(expenses)
print_summary(expenses)
```

The format codes: `:,.2f` adds a thousands comma; `:<12` pads text to 12 characters, left-aligned; `:>10` right-aligns in 10 characters. That is how the columns line up.

**Run it:** `python expense_tracker.py`

**You should see something like:**

```text
Amount (or q to quit): 250
Category: food
Note: lunch
  Added 250.00 to 'food'

Amount (or q to quit): 1200
Category: travel
Note: cab to airport
  Added 1200.00 to 'travel'

Amount (or q to quit): 80
Category: food
Note: tea
  Added 80.00 to 'food'

Amount (or q to quit): q

=== Summary ===
Expenses : 3
Total    : 1,530.00
By category:
  travel         1,200.00  (78.4%)
  food             330.00  (21.6%)
```

**Quick check.** Add the per-category amounts in your head. They must equal the total. The percentages must add up to 100 (give or take 0.1 from rounding). Type `q` straight away: you should see `No expenses yet.`, not a crash (dividing by a total of 0 would crash, which is why the `if not expenses` guard exists).

---

## Step 4 — Save to and load from expenses.json with the json module

**What and why.** When the program ends, the list disappears from memory. To keep data between runs you write it to a file. **JSON** (JavaScript Object Notation) is a text format that looks almost exactly like Python lists and dicts, so the `json` module can turn your list into text (`json.dump`) and back (`json.load`). Almost every web API speaks JSON, so you will use it again for LLM APIs in later weeks.

You will use `pathlib.Path` for the file location. `Path(__file__).parent` means "the folder this script is in", so the JSON file always lands next to the script, no matter which folder you run it from.

`with path.open(...) as f:` opens the file and guarantees it is closed again, even if an error happens. `encoding="utf-8"` avoids Windows encoding surprises with characters like the rupee sign.

This is the **complete final file**. Replace everything in `expense_tracker.py` with it:

```python
"""Expense tracker CLI - week 1 mini project.

Type expenses one at a time. Type q to finish.
Expenses are saved to expenses.json next to this file.
"""
import json
from datetime import date
from pathlib import Path

DATA_FILE = Path(__file__).parent / "expenses.json"


def load_expenses(path: Path) -> list[dict]:
    """Return the saved expenses, or an empty list if there is no file yet."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_expenses(expenses: list[dict], path: Path) -> None:
    """Write all expenses to a JSON file (overwrites the old file)."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(expenses, f, indent=2)


def ask_amount() -> float | None:
    """Ask until the user types a positive number or q. Return None for q."""
    while True:
        text = input("Amount (or q to quit): ").strip()
        if text.lower() == "q":
            return None
        try:
            amount = float(text)
        except ValueError:
            print("  Please type a number, e.g. 250 or 99.50")
            continue
        if amount <= 0:
            print("  Amount must be more than 0")
            continue
        return amount


def add_expenses(expenses: list[dict]) -> None:
    """Loop: ask for amount, category and note until the user types q."""
    while True:
        amount = ask_amount()
        if amount is None:
            break
        category = input("Category: ").strip().lower() or "other"
        note = input("Note: ").strip()
        expense = {
            "date": date.today().isoformat(),
            "amount": amount,
            "category": category,
            "note": note,
        }
        expenses.append(expense)
        print(f"  Added {amount:.2f} to '{category}'\n")


def print_summary(expenses: list[dict]) -> None:
    """Print total spend and spend per category."""
    if not expenses:
        print("No expenses yet.")
        return
    total = sum(e["amount"] for e in expenses)
    categories = {e["category"] for e in expenses}
    per_category = {
        cat: sum(e["amount"] for e in expenses if e["category"] == cat)
        for cat in sorted(categories)
    }
    print("\n=== Summary ===")
    print(f"Expenses : {len(expenses)}")
    print(f"Total    : {total:,.2f}")
    print("By category:")
    for cat, amount in sorted(per_category.items(), key=lambda kv: kv[1], reverse=True):
        share = amount / total * 100
        print(f"  {cat:<12} {amount:>10,.2f}  ({share:4.1f}%)")


def main() -> None:
    expenses = load_expenses(DATA_FILE)
    print(f"Loaded {len(expenses)} saved expense(s) from {DATA_FILE.name}\n")
    add_expenses(expenses)
    save_expenses(expenses, DATA_FILE)
    print(f"Saved {len(expenses)} expense(s) to {DATA_FILE.name}")
    print_summary(expenses)


if __name__ == "__main__":
    main()
```

What changed besides saving and loading:

- All the "do it now" code moved into `main()`.
- `if __name__ == "__main__":` means "only run `main()` when this file is run directly, not when another file imports it". You will learn this properly in Week 2; for now, just know it is the standard way to end a script.

**Run it twice:**

```bat
python expense_tracker.py
```

First run: add two or three expenses, then `q`. Second run: add one more, then `q`.

**You should see something like** (second run):

```text
Loaded 3 saved expense(s) from expenses.json

Amount (or q to quit): 500
Category: bills
Note: phone
  Added 500.00 to 'bills'

Amount (or q to quit): q
Saved 4 expense(s) to expenses.json

=== Summary ===
Expenses : 4
Total    : 2,030.00
By category:
  travel         1,200.00  (59.1%)
  bills            500.00  (24.6%)
  food             330.00  (16.3%)
```

Open `expenses.json` in VS Code. It should look like:

```json
[
  {
    "date": "2026-12-19",
    "amount": 250.0,
    "category": "food",
    "note": "lunch"
  },
  {
    "date": "2026-12-19",
    "amount": 1200.0,
    "category": "travel",
    "note": "cab to airport"
  }
]
```

**Quick check.** Run the program from a *different* folder, for example `cd ..` then `python w01-expense-tracker\expense_tracker.py`. It should still find the same `expenses.json`, because of `Path(__file__).parent`. Then `cd w01-expense-tracker` to go back.

---

## Step 5 — Put the code in 01-python/practice and push

**What and why.** Code that only lives on your laptop does not count for a portfolio. Pushing to GitHub gives you a backup, a history of your progress, and something to show. Before pushing, do a short tidy-up review.

Tidy-up checklist:

1. Every function has a one-line docstring (the `"""..."""` under `def`).
2. No leftover test `print(...)` lines from Steps 1–3.
3. The file runs from start to finish with no errors.
4. Decide whether to commit `expenses.json`. It is your personal spending, so the safer choice is **not** to commit it. Create a file named `.gitignore` in this project folder containing one line:

   ```text
   expenses.json
   ```

   (The repo-wide `.gitignore` does not cover `.json` files, so this small local one does the job.)

Optional: format check. If you later install `ruff` (`pip install ruff`), `ruff check expense_tracker.py` points out style problems. Not required this week.

**Run it one last time:** `python expense_tracker.py` and confirm the summary prints.

**Quick check.** `git status` (see the push section below) should list `README.md`, `expense_tracker.py` and `.gitignore`, but **not** `expenses.json`.

---

## Run the whole thing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
python 01-python\practice\w01-expense-tracker\expense_tracker.py
```

Final folder tree:

```text
01-python/practice/w01-expense-tracker/
├── .gitignore           <- contains: expenses.json
├── README.md
├── expense_tracker.py
└── expenses.json        <- local only, not pushed
```

---

## Push to GitHub

From the repo root:

```bat
cd /d "D:\Data Science"
git status
git add 01-python/practice/w01-expense-tracker
git commit -m "Week 1: expense tracker CLI with JSON save/load"
git push
```

`git status` before `git add` is a habit worth building: it shows exactly what is about to be included. If you prefer GitHub Desktop: open it, tick only the files in `w01-expense-tracker`, write the same summary message, click **Commit to main**, then **Push origin**.

Then open your repo on github.com and check the files are there.

---

## Common errors and fixes

| Error or symptom | Cause | Fix |
| --- | --- | --- |
| `'python' is not recognized as an internal or external command` | The venv is not active, or Python is not on PATH | Run `venv\Scripts\activate` from `D:\Data Science` first |
| `python` opens the Microsoft Store | Windows' "app execution alias" for Python | Activate the venv; or Settings > Apps > Advanced app settings > App execution aliases > turn off the two Python entries |
| `can't open file ... expense_tracker.py: No such file or directory` | You are in the wrong folder | `cd` into `01-python\practice\w01-expense-tracker`, or give the full path |
| `ValueError: could not convert string to float: 'abc'` | You removed the `try` / `except` | Put the `float(text)` call back inside `try:` |
| `TypeError: unsupported operand type(s) for +: 'int' and 'str'` | You added the amount as text, not a number | Convert with `float()` before storing |
| `KeyError: 'amount'` | A dict was built with a different key spelling (`"Amount"`) | Keys are case-sensitive; use the same spelling everywhere |
| `json.decoder.JSONDecodeError: Expecting value` | `expenses.json` is empty or was edited by hand and broken | Delete the file (you lose saved data) or fix the JSON; stretch goal 2 handles this in code |
| `IndentationError: unexpected indent` | Mixed tabs and spaces, or a line indented by mistake | In VS Code, bottom-right: set "Spaces: 4"; re-indent the block |
| `UnicodeDecodeError` when loading | File saved in another encoding (e.g. by Notepad) | Always open with `encoding="utf-8"` as in the code |
| Program never stops | `break` is missing or never reached | Make sure `q` makes `ask_amount()` return `None` and that `add_expenses` checks for it |

---

## Stretch goals

1. **Command-line options.** Add a `--summary` mode that only prints the summary without asking for new expenses. Look up `argparse` in the Python docs.
2. **Survive a broken file.** In `load_expenses`, catch `json.JSONDecodeError`, print a warning, rename the bad file to `expenses.bad.json`, and start with an empty list.
3. **Monthly view.** Add spend per month using the `date` field: `e["date"][:7]` gives `"2026-12"`.
4. **Budgets.** Store a budget per category in a dict (`{"food": 5000, ...}`) and print `OVER` next to categories that exceed it.
5. **Export to CSV.** Write the expenses to `expenses.csv` with `csv.DictWriter` so you can open them in Excel (CSV files are git-ignored, which is fine).

---

## What to write in the project README / resume

- Built a Python command-line expense tracker that validates user input, stores records as JSON, and reports spend by category using dictionary comprehensions.
- Handled bad input (non-numeric and negative amounts) with exception handling, so the program never crashes on user mistakes.
- Structured the script into small, documented functions with a `main()` entry point, ready to extend with budgets and CSV export.
