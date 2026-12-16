# Part 1 — Python foundations: study guide

Python is the working language of data science, machine learning and GenAI. Every later part of this plan (pandas, scikit-learn, PyTorch, LLM apps, APIs) assumes you can read and write plain Python comfortably.

Employers care because ML engineers and GenAI engineers are judged as software engineers first: can you write clear functions, handle errors, organise code into modules, and keep environments reproducible? This part builds exactly that.

---

## Where it fits

| Plan week | Title | Mini project |
| --- | --- | --- |
| Week 1 | Python basics | [Expense tracker CLI](practice/w01-expense-tracker/README.md) |
| Week 2 | Python for real code | [Bank statement parser](practice/w02-bank-statement-parser/README.md) |

Course: Krish Naik's *Complete Data Science, ML, DL, NLP Bootcamp*, **Part 1 — Python foundations**. Watch the course videos Monday to Thursday, use this guide to revise and practise, and write your own summary in [notes.md](notes.md).

How to run the examples below: activate the venv (`cd /d "D:\Data Science"` then `venv\Scripts\activate`), then either type `python` to open an interactive prompt and paste a snippet, or save it as `scratch.py` and run `python scratch.py`. The `# ->` comments show what each line prints.

---

## Concepts

### Week 1 at a glance

```mermaid
flowchart LR
    A["Values and types<br/>int, float, str, bool"] --> B["Containers<br/>list, tuple, set, dict"]
    B --> C["Control flow<br/>if, for, while"]
    C --> D["Functions<br/>def, args, lambda"]
    D --> E["Comprehensions<br/>one-line loops"]
    E --> F["Mini project:<br/>expense tracker"]
```

### 1. Variables, data types and type conversion

**Plain English.** A *variable* is a name that points to a value. Every value has a *type* that decides what you can do with it: you can add two numbers, but not a number and a piece of text. Python works out the type for you (*dynamic typing*), so you never declare it, but it still matters.

**Analogy.** A variable is a sticky label on a box. The type is what kind of thing is in the box. You can move the label to a different box at any time.

The core types:

| Type | Example | Used for |
| --- | --- | --- |
| `int` | `42` | whole numbers, counts |
| `float` | `3.14` | decimals, measurements |
| `str` | `"hello"` | text |
| `bool` | `True`, `False` | yes/no answers |
| `NoneType` | `None` | "no value yet" |

**Type conversion** (also called *casting*) turns one type into another: `int("42")`, `float("3.5")`, `str(10)`, `bool(0)`. Input from users, files and APIs always arrives as **text**, so you convert it constantly.

```python
age = 30
price = 99.5
name = "Asha"
is_member = True
print(type(age), type(price), type(name), type(is_member))
# -> <class 'int'> <class 'float'> <class 'str'> <class 'bool'>

text = "250"
print(text + text)                # -> 250250   (joining text)
print(int(text) + int(text))      # -> 500      (adding numbers)
print(float("3.5") * 2)           # -> 7.0
print(int(7.9))                   # -> 7        (int() cuts off, it does not round)
print(round(7.9))                 # -> 8
print(bool(0), bool(""), bool("0"))   # -> False False True
print(0.1 + 0.2)                  # -> 0.30000000000000004
```

The last line surprises everyone: floats are stored in binary and cannot represent `0.1` exactly. For money, use `decimal.Decimal` (Week 2 project) or work in whole paise.

**Common mistakes**
- Forgetting that `input()` returns a string: `input("Age: ") + 1` raises `TypeError`.
- `int("3.5")` raises `ValueError`. Use `int(float("3.5"))` if you really need it.
- Using `l`, `O` or `list` / `str` / `sum` as variable names. Shadowing a built-in breaks it for the rest of the program.
- Comparing floats with `==`. Use `math.isclose(a, b)` instead.

### 2. Strings and f-strings

**Plain English.** A *string* is a sequence of characters. Strings are **immutable**: methods like `.upper()` return a *new* string and leave the original alone. You can index (`s[0]`) and slice (`s[1:4]`) them like lists.

An **f-string** (`f"..."`) lets you put variables and expressions directly inside text with `{}`. After the variable you can add a format spec after a colon: `{x:.2f}` (2 decimals), `{x:,}` (thousands separator), `{name:<10}` (pad to 10, left-aligned), `{pct:.1%}` (as a percentage).

```python
narration = "  UPI/SWIGGY/food order  "
clean = narration.strip()
print(clean)                         # -> UPI/SWIGGY/food order
print(clean.lower())                 # -> upi/swiggy/food order
print(clean.split("/"))              # -> ['UPI', 'SWIGGY', 'food order']
print(clean.startswith("UPI"))       # -> True
print(clean.replace("UPI", "IMPS"))  # -> IMPS/SWIGGY/food order
print(clean[:3], clean[-5:])         # -> UPI order
print("-".join(["2024", "04", "01"]))  # -> 2024-04-01

amount = 1234567.891
share = 0.2468
name = "food"
print(f"{name:<8}|{amount:>15,.2f}|{share:.1%}")
# -> food    |   1,234,567.89|24.7%
print(f"{amount=:.0f}")              # -> amount=1234568   (handy for debugging)
```

**Common mistakes**
- Expecting `s.upper()` to change `s`. Write `s = s.upper()`.
- Building strings with `+` in a loop and mixing in numbers: `"Total: " + 5` fails. Use an f-string.
- Forgetting the `f` prefix: `"{amount}"` prints the braces literally.
- Off-by-one slicing: `s[a:b]` includes `a` but **excludes** `b`.

### 3. Lists, tuples, sets and dictionaries

**Plain English.** These are Python's four built-in *containers* (types that hold other values).

| Container | Looks like | Ordered | Changeable | Duplicates | Use it for |
| --- | --- | --- | --- | --- | --- |
| `list` | `[1, 2, 2]` | yes | yes | yes | a sequence you will add to or change |
| `tuple` | `(1, 2)` | yes | no | yes | a fixed record, e.g. `(lat, lon)`; dict keys |
| `set` | `{1, 2}` | no | yes | no | unique values, fast "is it in here?" checks |
| `dict` | `{"a": 1}` | yes (insertion order) | yes | keys unique | look up a value by a name (key) |

**Analogy.** A list is a queue of people; a tuple is a printed ticket (cannot be edited); a set is a guest list (each name once); a dict is a phone book (name to number).

```mermaid
flowchart TD
    Q1{"Do you look items up by a name or ID?"} -->|yes| D["dict"]
    Q1 -->|no| Q2{"Do you only care about unique values or membership?"}
    Q2 -->|yes| S["set"]
    Q2 -->|no| Q3{"Will the collection change after you create it?"}
    Q3 -->|yes| L["list"]
    Q3 -->|no| T["tuple"]
```

```python
expenses = [250, 1200, 80]
expenses.append(500)
print(expenses, len(expenses), sum(expenses))   # -> [250, 1200, 80, 500] 4 2030
print(sorted(expenses, reverse=True))           # -> [1200, 500, 250, 80]

point = (19.07, 72.87)          # tuple: latitude, longitude
lat, lon = point                # unpacking
print(lat)                      # -> 19.07

categories = {"food", "travel", "food", "bills"}
print(len(categories), "food" in categories)    # -> 3 True
print({"food", "rent"} - categories)            # -> {'rent'}   (set difference)

expense = {"amount": 250, "category": "food", "note": "lunch"}
print(expense["category"])                      # -> food
print(expense.get("date", "unknown"))           # -> unknown   (no KeyError)
expense["amount"] = 300
for key, value in expense.items():
    print(key, "=", value)
# -> amount = 300
# -> category = food
# -> note = lunch
```

**Common mistakes**
- `expense["date"]` on a missing key raises `KeyError`; use `.get()` when the key may be absent.
- `{}` is an empty **dict**, not an empty set. Use `set()`.
- Copying a list with `b = a` makes two names for the **same** list; changes show in both. Use `b = a.copy()` or `list(a)`.
- Using a mutable default argument: `def f(items=[])` shares one list across calls. Use `items=None` then `items = items or []`.

### 4. if / for / while, break and continue

**Plain English.** *Control flow* decides which lines run and how often.

- `if / elif / else` picks a branch.
- `for x in collection:` repeats once per item. Use it when you know what you are looping over.
- `while condition:` repeats until the condition is false. Use it when you do not know how many times (for example, "until the user types q").
- `break` leaves the loop immediately; `continue` skips to the next round.

Python uses **indentation** (4 spaces) to mark blocks. There are no braces.

```python
amount = 1800
if amount > 1000:
    level = "high"
elif amount > 100:
    level = "medium"
else:
    level = "low"
print(level)                          # -> high

for i, item in enumerate(["tea", "cab", "rent"], start=1):
    print(i, item)
# -> 1 tea
# -> 2 cab
# -> 3 rent

for n in range(1, 10):
    if n % 2 == 0:
        continue                      # skip even numbers
    if n > 7:
        break                         # stop completely
    print(n, end=" ")
print()                               # finish the line
# -> 1 3 5 7

balance = 1000
months = 0
while balance < 2000:
    balance *= 1.1                    # 10% growth
    months += 1
print(months, round(balance, 2))      # -> 8 2143.59
```

**Common mistakes**
- Using `=` (assignment) instead of `==` (comparison) in a condition: a `SyntaxError`.
- A `while` loop whose condition never becomes false: the program hangs. Press `Ctrl+C` to stop it.
- Changing a list while looping over it. Loop over a copy, or build a new list.
- Writing `for i in range(len(items)):` then `items[i]`. Prefer `for item in items:` or `enumerate`.

### 5. Functions, *args/**kwargs and lambda

**Plain English.** A *function* is a named, reusable block of code. It takes inputs (*parameters*), does work and `return`s a result. Functions are how you avoid copy-paste and how you make code testable.

- **Positional** arguments are matched by position; **keyword** arguments by name (`f(rate=0.1)`).
- **Default values** make a parameter optional: `def f(x, rate=0.18)`.
- `*args` collects any extra positional arguments into a tuple; `**kwargs` collects extra keyword arguments into a dict.
- A **lambda** is a one-line unnamed function, mostly used as a `key` for sorting.
- **Type hints** (`amount: float -> float`) document intent; Python does not enforce them.
- A **docstring** (the `"""..."""` first line) explains what the function does.

**Analogy.** A function is a recipe: ingredients in (parameters), steps, dish out (return value). `*args` is "and any other ingredients you have".

```python
def add_gst(amount: float, rate: float = 0.18) -> float:
    """Return the amount including GST."""
    return round(amount * (1 + rate), 2)

print(add_gst(100))              # -> 118.0
print(add_gst(100, rate=0.05))   # -> 105.0

def total(*amounts: float) -> float:
    return sum(amounts)

print(total(10, 20, 30.5))       # -> 60.5

def describe(**fields) -> str:
    return ", ".join(f"{k}={v}" for k, v in fields.items())

print(describe(amount=250, category="food"))   # -> amount=250, category=food

expenses = [("tea", 20), ("rent", 15000), ("cab", 300)]
print(sorted(expenses, key=lambda pair: pair[1]))
# -> [('tea', 20), ('cab', 300), ('rent', 15000)]
print(max(expenses, key=lambda pair: pair[1])[0])   # -> rent
```

**Scope.** Variables created inside a function are *local*: they disappear when it returns. Pass values in as parameters and return results, rather than changing global variables.

**Common mistakes**
- Forgetting `return`: the function then returns `None`.
- Calling without brackets: `print(add_gst)` prints the function object, not a result.
- Mutable default arguments (see section 3).
- Writing long lambdas. If it needs more than one simple expression, use `def`.

### 6. List and dict comprehensions

**Plain English.** A *comprehension* builds a new list, dict or set from a loop in one readable line: `[expression for item in iterable if condition]`. It replaces the common "make empty list, loop, append" pattern.

```python
amounts = [250, 1200, 80, 500]

with_gst = [round(a * 1.18, 2) for a in amounts]
print(with_gst)                      # -> [295.0, 1416.0, 94.4, 590.0]

big = [a for a in amounts if a >= 500]
print(big)                           # -> [1200, 500]

expenses = [
    {"amount": 250, "category": "food"},
    {"amount": 1200, "category": "travel"},
    {"amount": 80, "category": "food"},
]
per_category = {
    cat: sum(e["amount"] for e in expenses if e["category"] == cat)
    for cat in {e["category"] for e in expenses}
}
print(dict(sorted(per_category.items())))   # -> {'food': 330, 'travel': 1200}

squares = {n: n * n for n in range(1, 5)}
print(squares)                       # -> {1: 1, 2: 4, 3: 9, 4: 16}
```

The part `sum(e["amount"] for e in ...)` has no square brackets: that is a *generator expression*. It produces values one at a time without building a list, which saves memory.

**Common mistakes**
- Nesting three loops and two conditions in one comprehension. If it does not fit on one or two readable lines, use a normal loop.
- Using a comprehension only for side effects (`[print(x) for x in items]`). Use a `for` loop.
- Putting `if/else` in the wrong place: a filter goes at the end (`[x for x in xs if x > 0]`); a choice goes at the front (`[x if x > 0 else 0 for x in xs]`).

### Week 2 at a glance

```mermaid
flowchart LR
    A["Classes and objects"] --> B["Modules and packages"]
    B --> C["Files: csv, json, pathlib"]
    C --> D["Exceptions"]
    D --> E["logging"]
    E --> F["venv, pip, requirements.txt"]
    F --> G["Mini project:<br/>bank statement parser"]
```

### 7. Classes, objects, inheritance and dunder methods

**Plain English.** A *class* is a blueprint that bundles data (*attributes*) with behaviour (*methods*). An *object* (or *instance*) is one thing built from the blueprint. `__init__` is the *constructor*: it runs when you create an object and sets its attributes. `self` is the object itself.

**Inheritance** lets a new class reuse and extend an existing one: `class SavingsAccount(Account)` gets everything `Account` has, and can add or override methods. `super()` calls the parent's version.

**Dunder methods** ("double underscore", like `__init__`, `__repr__`, `__eq__`, `__len__`, `__lt__`) let your objects work with Python's built-in syntax: `print(obj)`, `a == b`, `len(obj)`, `sorted(objs)`.

**Analogy.** The class is the architect's drawing of a house; each object is a real house built from it, with its own paint colour (attribute values).

```python
class Account:
    """A simple bank account."""

    def __init__(self, owner: str, balance: float = 0.0):
        if balance < 0:
            raise ValueError("opening balance cannot be negative")
        self.owner = owner
        self.balance = balance

    def deposit(self, amount: float) -> None:
        if amount <= 0:
            raise ValueError("deposit must be positive")
        self.balance += amount

    def __repr__(self) -> str:
        return f"{type(self).__name__}(owner={self.owner!r}, balance={self.balance:.2f})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Account) and (self.owner, self.balance) == (other.owner, other.balance)


class SavingsAccount(Account):
    def __init__(self, owner: str, balance: float = 0.0, rate: float = 0.04):
        super().__init__(owner, balance)      # reuse the parent's checks
        self.rate = rate

    def add_interest(self) -> None:
        self.deposit(self.balance * self.rate)


acc = SavingsAccount("Asha", 1000)
acc.add_interest()
print(acc)                                    # -> SavingsAccount(owner='Asha', balance=1040.00)
print(isinstance(acc, Account))               # -> True
print(Account("Ravi", 5) == Account("Ravi", 5))   # -> True
```

Also worth knowing: `@property` (a method you read like an attribute), `@classmethod` (an alternative constructor such as `from_row`), and `@dataclass` (from the `dataclasses` module; writes `__init__`, `__repr__` and `__eq__` for you).

**Common mistakes**
- Forgetting `self` as the first parameter of a method: `TypeError: takes 0 positional arguments but 1 was given`.
- Setting attributes on the class instead of in `__init__`, so all objects share them.
- Forgetting `super().__init__(...)` in a child class: the parent's attributes never get set.
- Deep inheritance trees. Prefer small classes and composition (an object that *has* another object).

### 8. Modules, packages and `if __name__ == "__main__"`

**Plain English.** A *module* is any `.py` file. A *package* is a folder of modules (usually with an `__init__.py` file). `import` loads code from another module so you can reuse it. Splitting code into modules keeps each file small and focused: one for data models, one for reading files, one for the program's entry point.

When Python runs a file directly, it sets that file's special variable `__name__` to `"__main__"`. When the file is imported, `__name__` is the module's name instead. So code under `if __name__ == "__main__":` runs only when the file is run directly, not when imported.

```python
# file: money.py
def to_paise(rupees: float) -> int:
    return round(rupees * 100)

if __name__ == "__main__":
    print(to_paise(12.34))    # runs only for: python money.py  -> 1234
```

```python
# file: main.py (same folder)
from money import to_paise    # importing does NOT run the test above
import math                   # standard library module
from pathlib import Path      # import one name from a module

print(to_paise(1.5), math.sqrt(16), Path("data") / "file.csv")
# -> 150 4.0 data\file.csv      (on Windows; data/file.csv on Mac/Linux)
```

A typical project layout you will use for ML later:

```text
my_project/
├── src/my_project/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   └── train.py
├── tests/
├── requirements.txt
└── main.py
```

**Common mistakes**
- Naming your file after a library (`pandas.py`, `random.py`, `json.py`): your file gets imported instead of the real one.
- Circular imports (`a.py` imports `b.py`, which imports `a.py`). Move shared code into a third module.
- `from module import *`: it hides where names come from. Import what you use.
- Putting top-level code (loops, prints) in a module that others import, without the `__main__` guard.

### 9. Reading and writing files (csv, json, pathlib)

**Plain English.** Programs keep data between runs by writing files.

- `pathlib.Path` represents a file path as an object. Join parts with `/`, and it works on Windows and Linux alike. `Path(__file__).parent` is "the folder this script is in".
- `with open(...) as f:` opens a file and **always closes it**, even if an error happens. That is a *context manager*.
- Modes: `"r"` read, `"w"` write (overwrites), `"a"` append.
- Always pass `encoding="utf-8"` on Windows; for CSV also `newline=""`.
- `csv.DictReader` / `csv.DictWriter` read and write rows as dicts keyed by the header.
- `json.dump` / `json.load` write and read lists and dicts as JSON text.

```python
import csv
import json
from pathlib import Path

folder = Path("demo_files")
folder.mkdir(exist_ok=True)

rows = [{"date": "2024-04-01", "amount": "250"}, {"date": "2024-04-02", "amount": "80"}]
csv_path = folder / "expenses.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["date", "amount"])
    writer.writeheader()
    writer.writerows(rows)

with csv_path.open("r", newline="", encoding="utf-8") as f:
    total = sum(float(row["amount"]) for row in csv.DictReader(f))
print(total)                              # -> 330.0

json_path = folder / "settings.json"
json_path.write_text(json.dumps({"currency": "INR", "budget": 5000}, indent=2), encoding="utf-8")
settings = json.loads(json_path.read_text(encoding="utf-8"))
print(settings["budget"])                 # -> 5000

print(csv_path.name, csv_path.suffix, csv_path.exists())   # -> expenses.csv .csv True
print(sorted(p.name for p in folder.glob("*")))           # -> ['expenses.csv', 'settings.json']
```

**Common mistakes**
- Windows paths in normal strings: `"C:\new\test.csv"` contains `\n` (newline) and `\t` (tab). Use `Path(r"C:\new\test.csv")` or forward slashes.
- Opening with `"w"` when you meant `"a"`: the file is wiped.
- Blank lines between CSV rows on Windows: you forgot `newline=""`.
- Relative paths that depend on where you ran the script from. Build paths from `Path(__file__).parent`.

### 10. Exceptions: try / except / finally, custom errors

**Plain English.** An *exception* is Python's way of saying "something went wrong here". If nothing catches it, the program stops and prints a *traceback* (read it from the **bottom** up: the last line is the error, the lines above show where).

- `try:` runs code that might fail.
- `except SomeError as err:` handles that specific error.
- `else:` runs only if no error happened.
- `finally:` always runs (clean-up, such as closing a connection).
- `raise` throws an error yourself, for example when input breaks a rule.
- A **custom exception** is a class that inherits from `Exception` (or a more specific one such as `ValueError`), so callers can catch exactly your error.

```mermaid
flowchart TD
    T["try: run the risky code"] -->|no error| E["else: runs"]
    T -->|error matches an except| X["except: handle it"]
    T -->|error does not match| U["error travels up to the caller"]
    E --> F["finally: always runs"]
    X --> F
    U --> F
```

```python
class InvalidAmountError(ValueError):
    """Amount text could not be turned into a positive number."""


def parse_amount(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise InvalidAmountError(f"not a number: {text!r}") from None
    if value <= 0:
        raise InvalidAmountError(f"must be positive: {value}")
    return value


for raw in ["250", "abc", "-5"]:
    try:
        amount = parse_amount(raw)
    except InvalidAmountError as err:
        print("skipped:", err)
    else:
        print("ok:", amount)
    finally:
        print("  checked", repr(raw))
# -> ok: 250.0
# ->   checked '250'
# -> skipped: not a number: 'abc'
# ->   checked 'abc'
# -> skipped: must be positive: -5.0
# ->   checked '-5'
```

**Common mistakes**
- Bare `except:` or `except Exception: pass`. It hides real bugs (even typos). Catch the specific errors you expect.
- Wrapping a whole program in one `try`. Keep `try` blocks small, around the line that can fail.
- Catching an error and continuing silently. At least log it.
- Using exceptions for normal flow when a simple `if` would do (for example, `if key in d:`).

### 11. logging instead of print

**Plain English.** `print` is fine for quick checks, but real programs use the `logging` module. Each message has a **level**, so you can turn detail up or down without editing code, and it can include the time and source module and go to the console, a file, or both.

| Level | When to use it |
| --- | --- |
| `DEBUG` | detailed values while developing |
| `INFO` | normal progress: "Loaded 397,884 rows" |
| `WARNING` | something odd but the program continues: "Line 23 skipped" |
| `ERROR` | an operation failed |
| `CRITICAL` | the program cannot continue |

Pattern: in every module, `logger = logging.getLogger(__name__)`; configure logging **once**, in the entry point (`main.py`), with `logging.basicConfig(...)`.

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("demo")

rows_ok, rows_bad = 40, 4
logger.debug("not shown, because the level is INFO")
logger.info("Parsed %d rows", rows_ok)
logger.warning("Skipped %d bad rows", rows_bad)
# -> INFO demo: Parsed 40 rows
# -> WARNING demo: Skipped 4 bad rows
```

(Logging writes to *stderr*, so in some terminals the colours or order relative to `print` output may differ.)

To also write a file, pass `handlers=[logging.StreamHandler(), logging.FileHandler("app.log", encoding="utf-8")]` to `basicConfig`. Inside an `except` block, `logger.exception("message")` logs the error *and* its traceback.

**Common mistakes**
- Calling `basicConfig` in library modules, or after something has already logged (then it does nothing).
- Using f-strings in log calls. Prefer `logger.info("x=%s", x)`: the text is only built if the message is shown.
- Logging secrets such as API keys or passwords.

### 12. venv, pip and requirements.txt

**Plain English.** Different projects need different library versions. A **virtual environment** (*venv*) is a private Python installation for one project, so installing a package for one project cannot break another. **pip** is the installer. **requirements.txt** lists what a project needs, so anyone (including future you, on a new laptop) can recreate the same environment.

**Analogy.** A venv is a separate kitchen for each restaurant; requirements.txt is the shopping list to stock a new kitchen identically.

```mermaid
flowchart LR
    A["python -m venv venv"] --> B["venv\Scripts\activate"]
    B --> C["pip install pandas"]
    C --> D["pip freeze > requirements.txt"]
    D --> E["git commit requirements.txt"]
    E --> F["New laptop: pip install -r requirements.txt"]
```

Commands (Windows cmd, from `D:\Data Science`):

```bat
python -m venv venv                   :: create (already done for this repo)
venv\Scripts\activate                 :: activate: prompt shows (venv)
where python                          :: should show D:\Data Science\venv\Scripts\python.exe
python -m pip install --upgrade pip   :: update pip itself
pip install openpyxl                  :: install one package
pip install "pandas>=2.2"             :: install with a version rule
pip list                              :: what is installed
pip show pandas                       :: version and location of one package
pip freeze > requirements.txt         :: save exact versions
pip install -r requirements.txt       :: install everything from the list
deactivate                            :: leave the venv
```

Inside Python you can confirm which environment is running:

```python
import sys
print(sys.prefix)      # -> D:\Data Science\venv   (when the venv is active)
print(sys.version.split()[0])   # -> 3.12.3
```

Your repo's `.gitignore` already excludes `venv*/`. Never commit the venv folder itself; commit `requirements.txt` instead.

**Common mistakes**
- Installing while the venv is **not** active: the package goes to the system Python, and your code cannot find it. Always check for `(venv)` first.
- In PowerShell, `venv\Scripts\activate` may be blocked by the execution policy. Use cmd (as this plan does), or run `venv\Scripts\Activate.ps1` after adjusting the policy for your user.
- VS Code or Jupyter using a different interpreter. Choose `D:\Data Science\venv\Scripts\python.exe` via **Python: Select Interpreter** / **Select Kernel**.
- Committing a `pip freeze` that includes hundreds of unrelated packages. For portfolio projects, list only what the project imports, with versions.

---

## Cheat sheet

| Task | Code |
| --- | --- |
| Check a type | `type(x)`, `isinstance(x, int)` |
| Convert | `int("5")`, `float("2.5")`, `str(10)`, `bool(x)` |
| Format a number | `f"{x:,.2f}"`, `f"{p:.1%}"`, `f"{s:<10}"` |
| Clean text | `s.strip().lower()`, `s.replace(a, b)`, `s.split(",")`, `",".join(items)` |
| List basics | `xs.append(x)`, `xs.extend(ys)`, `xs.pop()`, `sorted(xs, key=..., reverse=True)` |
| Dict basics | `d[k]`, `d.get(k, default)`, `d.items()`, `d.keys()`, `d.values()`, `k in d` |
| Set operations | `a | b` union, `a & b` intersection, `a - b` difference |
| Loop with index | `for i, x in enumerate(xs, start=1):` |
| Loop two lists together | `for a, b in zip(xs, ys):` |
| List comprehension | `[f(x) for x in xs if cond(x)]` |
| Dict comprehension | `{k: v for k, v in pairs}` |
| Function with defaults | `def f(x, rate=0.18, *args, **kwargs):` |
| Sort by a field | `sorted(rows, key=lambda r: r["amount"])` |
| Class | `class A(Base): def __init__(self, x): super().__init__(); self.x = x` |
| Script entry point | `if __name__ == "__main__": main()` |
| Path next to the script | `Path(__file__).parent / "data" / "file.csv"` |
| Read / write text | `p.read_text(encoding="utf-8")`, `p.write_text(s, encoding="utf-8")` |
| CSV rows as dicts | `csv.DictReader(f)`, `csv.DictWriter(f, fieldnames=[...])` |
| JSON | `json.dump(obj, f, indent=2)`, `json.load(f)` |
| Handle an error | `try: ... except ValueError as err: ... finally: ...` |
| Raise | `raise ValueError("message")` |
| Logger | `logger = logging.getLogger(__name__)`, `logger.info("n=%d", n)` |
| venv | `python -m venv venv`, `venv\Scripts\activate`, `pip install -r requirements.txt` |

---

## Practice exercises

Graded from easy to hard. Try each for at least 15 minutes before opening the answer.

**1. Temperature converter (easy).** Ask the user for a temperature in Celsius and print it in Fahrenheit with one decimal place. Handle non-numeric input.
*Hint:* `F = C * 9 / 5 + 32`; wrap `float()` in `try`.

<details><summary>Answer</summary>

```python
text = input("Celsius: ")
try:
    c = float(text)
    print(f"{c:.1f} C = {c * 9 / 5 + 32:.1f} F")
except ValueError:
    print(f"{text!r} is not a number")
```
</details>

**2. Word counter (easy).** Given a sentence, print how many times each word appears, case-insensitive, most common first.
*Hint:* `.lower().split()`, a dict, then `sorted(..., key=lambda kv: kv[1], reverse=True)`.

<details><summary>Answer</summary>

```python
sentence = "the cat and the hat and the bat"
counts = {}
for word in sentence.lower().split():
    counts[word] = counts.get(word, 0) + 1
for word, n in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
    print(word, n)
# the 3 / and 2 / cat 1 / hat 1 / bat 1
# (collections.Counter(sentence.split()).most_common() does this in one line)
```
</details>

**3. FizzBuzz with a comprehension (easy).** Build a list for 1 to 15 where multiples of 3 are `"Fizz"`, of 5 `"Buzz"`, of both `"FizzBuzz"`, otherwise the number.
*Hint:* `"Fizz" * (n % 3 == 0)` is `"Fizz"` or `""`.

<details><summary>Answer</summary>

```python
out = [("Fizz" * (n % 3 == 0) + "Buzz" * (n % 5 == 0)) or n for n in range(1, 16)]
print(out)
```
</details>

**4. Unique customers (easy-medium).** You have two lists of customer IDs, January and February. Print who bought in both months, who only bought in January, and how many unique customers there are overall.
*Hint:* sets: `&`, `-`, `|`.

<details><summary>Answer</summary>

```python
jan = [101, 102, 103, 104, 101]
feb = [103, 104, 105]
a, b = set(jan), set(feb)
print("both:", sorted(a & b))      # [103, 104]   (sets have no order, so sort to print)
print("only Jan:", sorted(a - b))  # [101, 102]
print("unique:", len(a | b))   # 5
```
</details>

**5. Flexible average (medium).** Write `average(*numbers, ignore_zero=False)` that returns the mean of any number of arguments, optionally ignoring zeros, and returns `None` if nothing is left.
*Hint:* filter with a comprehension; check for an empty list before dividing.

<details><summary>Answer</summary>

```python
def average(*numbers, ignore_zero=False):
    values = [n for n in numbers if not (ignore_zero and n == 0)]
    return sum(values) / len(values) if values else None

print(average(2, 0, 4))                    # 2.0
print(average(2, 0, 4, ignore_zero=True))  # 3.0
print(average())                           # None
```
</details>

**6. Inventory class (medium).** Write a class `Inventory` with `add(item, qty)`, `remove(item, qty)` (raise a custom `OutOfStockError` if there is not enough), `__len__` (number of distinct items) and `__repr__`.
*Hint:* store a dict inside the object; inherit the error from `Exception`.

<details><summary>Answer</summary>

```python
class OutOfStockError(Exception):
    pass


class Inventory:
    def __init__(self):
        self.stock = {}

    def add(self, item, qty):
        self.stock[item] = self.stock.get(item, 0) + qty

    def remove(self, item, qty):
        have = self.stock.get(item, 0)
        if qty > have:
            raise OutOfStockError(f"only {have} {item} left")
        self.stock[item] = have - qty

    def __len__(self):
        return len(self.stock)

    def __repr__(self):
        return f"Inventory({self.stock})"


inv = Inventory()
inv.add("pen", 10)
inv.remove("pen", 3)
print(inv, len(inv))          # Inventory({'pen': 7}) 1
try:
    inv.remove("pen", 50)
except OutOfStockError as err:
    print("error:", err)      # error: only 7 pen left
```
</details>

**7. CSV to JSON (medium).** Read a CSV of `name,city,amount`, total the amount per city, and save the result as `totals.json`. Log a warning for any row whose amount is not a number.
*Hint:* `csv.DictReader`, `try/except ValueError`, `logging.warning`, `json.dump`.

<details><summary>Answer</summary>

```python
import csv, json, logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
totals = {}
with Path("sales.csv").open(newline="", encoding="utf-8") as f:
    for line_no, row in enumerate(csv.DictReader(f), start=2):
        try:
            amount = float(row["amount"])
        except ValueError:
            logging.warning("line %d: bad amount %r", line_no, row["amount"])
            continue
        totals[row["city"]] = totals.get(row["city"], 0) + amount
Path("totals.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
print(totals)
```
</details>

**8. Module and entry point (medium-hard).** Split exercise 7 into `reader.py` (a function `load_totals(path) -> dict`) and `main.py` (sets up logging, calls the function, writes the JSON, takes the CSV path from `sys.argv`). Confirm `import reader` prints nothing.
*Hint:* only `main.py` calls `logging.basicConfig`; use the `__main__` guard in both files.

<details><summary>Answer</summary>

`reader.py` contains the loop from exercise 7 inside `def load_totals(path: Path) -> dict:` with `logger = logging.getLogger(__name__)` at the top. `main.py`:

```python
import json, logging, sys
from pathlib import Path
from reader import load_totals

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sales.csv")
    totals = load_totals(path)
    Path("totals.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__":
    sys.exit(main())
```
</details>

**9. Retry decorator (hard).** Write a function `retry(func, attempts=3)` that calls `func()` and, if it raises, logs a warning and tries again, up to `attempts` times; after the last failure it re-raises the error. Test it with a function that fails twice then succeeds.
*Hint:* a `for` loop with `try/except`; keep the last error; `raise` it at the end. (A true decorator with `@` is a bonus.)

<details><summary>Answer</summary>

```python
import logging
logging.basicConfig(level=logging.INFO)

def retry(func, attempts=3):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as err:          # broad on purpose: we re-raise it
            last_error = err
            logging.warning("attempt %d failed: %s", attempt, err)
    raise last_error

calls = {"n": 0}
def flaky():
    calls["n"] += 1
    if calls["n"] < 3:
        raise ConnectionError("network blip")
    return "done"

print(retry(flaky))   # two warnings, then: done
```
</details>

---

## Interview questions

**1. What is the difference between a list and a tuple? When would you use each?**
<details><summary>Model answer</summary>
Both are ordered sequences. A list is mutable (you can add, remove, change items); a tuple is immutable. Use a list for a collection that changes; use a tuple for a fixed record such as coordinates or a database row, or when you need a hashable value as a dict key or set member. Tuples are also slightly smaller and faster.
</details>

**2. Why is `0.1 + 0.2 != 0.3` in Python, and how do you handle money?**
<details><summary>Model answer</summary>
Floats are stored in binary floating point, which cannot represent most decimal fractions exactly, so tiny rounding errors appear. Compare floats with `math.isclose`. For money use `decimal.Decimal` created from strings, or store amounts as integers in the smallest unit (paise or cents).
</details>

**3. What are `*args` and `**kwargs`?**
<details><summary>Model answer</summary>
`*args` collects extra positional arguments into a tuple; `**kwargs` collects extra keyword arguments into a dict. They let a function accept a variable number of arguments, and are common in wrappers and decorators that pass arguments through to another function. The same `*` and `**` unpack a list or dict when calling a function.
</details>

**4. What does `if __name__ == "__main__":` do?**
<details><summary>Model answer</summary>
Python sets `__name__` to `"__main__"` for the file being run directly, and to the module name when the file is imported. The guard makes the block run only on direct execution, so a module can be imported (for reuse or tests) without running its script code.
</details>

**5. What is the mutable default argument problem?**
<details><summary>Model answer</summary>
Default values are evaluated once, when the function is defined. With `def f(items=[])`, every call that uses the default shares the same list, so items pile up across calls. Use `items=None` and create a new list inside the function.
</details>

**6. Explain `try / except / else / finally`. Why avoid a bare `except:`?**
<details><summary>Model answer</summary>
`try` holds code that might fail; `except` handles specific errors; `else` runs only if no error occurred; `finally` always runs, for clean-up. A bare `except:` catches everything, including typos (`NameError`) and `KeyboardInterrupt`, hiding real bugs. Catch the specific exceptions you expect and log anything you handle.
</details>

**7. Why use `logging` instead of `print` in production code?**
<details><summary>Model answer</summary>
Logging gives levels (filter noise without editing code), timestamps and source names, multiple destinations (console, files, monitoring systems) and consistent formatting. Libraries can log without forcing output, and the application decides configuration in one place.
</details>

**8. What is a virtual environment and why does every project need one?**
<details><summary>Model answer</summary>
A venv is an isolated Python installation with its own packages. It prevents version conflicts between projects and makes setups reproducible: you record dependencies in `requirements.txt` and recreate the environment anywhere with `pip install -r requirements.txt`. In ML this matters a lot, because model behaviour can change with library versions.
</details>

**9. What is the difference between `==` and `is`?**
<details><summary>Model answer</summary>
`==` compares values (calls `__eq__`); `is` checks whether two names point to the exact same object in memory. Use `is` only for singletons such as `None` (`if x is None:`), and `==` for everything else.
</details>

**10. What are dunder methods? Give examples.**
<details><summary>Model answer</summary>
"Double underscore" methods that Python calls for built-in operations. `__init__` runs on object creation, `__repr__` / `__str__` control how an object prints, `__eq__` and `__lt__` define `==` and `<` (and so sorting), `__len__` powers `len()`, `__iter__` makes an object loopable. Implementing them makes custom classes behave like built-in types.
</details>

---

## Resources

### Watch
- **Krish Naik's course, Part 1 — Python foundations** (Udemy) — your main video path; Monday to Thursday.
- **Corey Schafer — Python beginner tutorials.** Search YouTube for *Corey Schafer Python tutorial for beginners*, or browse his channel: <https://www.youtube.com/@coreyms>. Use it when a course video moves too fast on strings, lists, dicts or loops (Week 1).
- **Corey Schafer — Python OOP tutorials.** Search YouTube for *Corey Schafer Python OOP tutorial*. Best short series on classes, inheritance and dunder methods (Week 2).
- **Krish Naik's YouTube channel**: <https://www.youtube.com/@krishnaik06> — extra explanations and interview prep from your course instructor.

### Read
- **Official Python tutorial**, chapters 3–5: <https://docs.python.org/3/tutorial/> — the authoritative, concise reference for types, control flow, functions and data structures. Read after the Week 1 videos.
- **Real Python — OOP in Python**: <https://realpython.com/python3-object-oriented-programming/> — clear walk-through of classes and inheritance; read before the Week 2 project.
- **Python docs — Errors and exceptions**: <https://docs.python.org/3/tutorial/errors.html> — how `try / except / else / finally` and custom exceptions really work.
- **Python docs home**: <https://docs.python.org/3/> — look up `pathlib`, `csv`, `json`, `logging`, `venv` here when you need details.

### Do
- **Kaggle Learn — Python** (free, with exercises): <https://www.kaggle.com/learn/python> — short browser exercises; do one lesson a day in Week 1.
- **Mini project, Week 1**: [Expense tracker CLI](practice/w01-expense-tracker/README.md).
- **Mini project, Week 2**: [Bank statement parser](practice/w02-bank-statement-parser/README.md).
- **Kaggle Learn (all courses)**: <https://www.kaggle.com/learn> — come back for Pandas and Intro to SQL in Weeks 3–4.

Log every doubt you hit, with its answer, in `D:\Data Science\MY_NOTES.md`.

---

## Self-check

Week 1

- [ ] I can name Python's core types and convert between them, and I know why `input()` needs converting.
- [ ] I can format numbers in f-strings with commas, decimals, padding and percentages.
- [ ] I can choose between a list, tuple, set and dict and explain why.
- [ ] I can write `if / elif / else`, `for` with `enumerate` and `zip`, and a `while` loop with `break` and `continue`.
- [ ] I can write functions with default arguments, `*args`, `**kwargs` and type hints, and sort with a `lambda` key.
- [ ] I can rewrite a loop-and-append as a list or dict comprehension, and know when not to.
- [ ] I finished and pushed the expense tracker.

Week 2

- [ ] I can write a class with `__init__`, methods, `__repr__` and `__eq__`, and a subclass that uses `super()`.
- [ ] I can split code into modules, import between them, and explain `if __name__ == "__main__"`.
- [ ] I can read and write CSV and JSON files with `pathlib` and `with`, on Windows, without blank-line or encoding problems.
- [ ] I can catch specific exceptions, raise my own custom exception, and explain `else` and `finally`.
- [ ] I can set up logging once in `main.py` and use module loggers with the right levels.
- [ ] I can create and activate a venv, install packages, and produce and use `requirements.txt`.
- [ ] I finished and pushed the bank statement parser.
