# Week 4 mini project — Mini warehouse in SQLite

You will load last week's cleaned retail data into a small database file (`retail.db`), answer business questions with SQL (including window functions such as `LAG` and `RANK`), and then prove your SQL is right by re-doing three queries in pandas and checking the numbers match.

You will also do all of it the way teams work: on a **branch**, then a **pull request (PR)** on GitHub, then a **merge**. Every data job interview tests SQL, and every engineering team uses branches and PRs, so this week covers two must-have skills at once.

**A taste of the final output:**

```text
=== 05_mom_growth_lag ===
  Month    revenue  prev_revenue  growth_pct
2010-12  572713.89           NaN         NaN
2011-01  569445.04     572713.89        -0.6
2011-02  447137.35     569445.04       -21.5
...
2011-11 1161817.38    1039318.79        11.8
2011-12  518192.79    1161817.38       -55.4

[MATCH]    monthly revenue: 13 rows identical
[MATCH]    top customers: 10 rows identical
[MATCH]    MoM growth (LAG vs shift): 13 rows identical

3 of 3 checks passed
```

| | |
| --- | --- |
| Skills practised | SQLite, `pandas.to_sql`, `pandas.read_sql`, `SELECT` / `WHERE` / `GROUP BY` / `HAVING` / `ORDER BY` / `LIMIT`, CTEs (`WITH`), subqueries, window functions (`LAG`, `RANK`, running `SUM`), pandas equivalents (`groupby`, `shift`), `pd.testing.assert_frame_equal`, git branches, pull requests, merge |
| Time | About 4 hours (Saturday 3 h + Sunday 1 h) |
| Libraries | `pandas` (already installed). `sqlite3` comes with Python. |
| Needs | `retail_clean.csv` from Week 3 |

**What is SQLite?** A complete SQL database stored in a single file. There is no server to install: Python's built-in `sqlite3` module can create and query it. It is perfect for learning and for small apps, and the SQL you write works almost unchanged on PostgreSQL, MySQL, BigQuery or Snowflake.

---

## Setup

### 1. Activate the venv

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
python -c "import sqlite3, pandas; print('SQLite', sqlite3.sqlite_version, '| pandas', pandas.__version__)"
```

You should see an SQLite version of 3.25 or newer (window functions need at least 3.25; Python 3.12 ships a much newer one). No `pip install` is needed.

### 2. Check the Week 3 file exists

```bat
dir "02-data-analysis\practice\w03-retail-sales-eda\data\retail_clean.csv"
```

If it is missing, finish Week 3 Steps 1–3 first (download `Online Retail.xlsx` from <https://archive.ics.uci.edu/dataset/352/online+retail> and run the notebook). This project reads that file directly from the Week 3 folder.

### 3. Start a branch before you write any code

A **branch** is a separate line of work. You make your changes on it, and `main` stays untouched until you merge. Step 5 explains the full workflow; for now, create the branch:

```bat
git status
git switch main
git pull
git switch -c w04-sqlite-warehouse
```

- `git status` must say "nothing to commit" (or only files you are happy to carry along). Commit or stash earlier work first.
- `git switch -c name` **c**reates a new branch and moves to it. (Older tutorials use `git checkout -b name`; it does the same.)
- Check with `git branch`: the current branch has a `*`.

### 4. Create the project files

```bat
cd 02-data-analysis\practice\w04-sqlite-mini-warehouse
```

Create a `.gitignore` in this folder with one line, so the database file stays local (it is roughly 40–60 MB, and binary database files do not belong in git):

```text
*.db
```

Folder structure you are building:

```text
02-data-analysis/practice/w04-sqlite-mini-warehouse/
├── README.md            <- this tutorial
├── .gitignore           <- *.db
├── load_db.py           <- Step 1: CSV -> retail.db (table: sales)
├── queries.py           <- Steps 2 and 3: all SQL in one dict
├── run_queries.py       <- Steps 2 and 3: runs and prints the queries
├── compare_pandas.py    <- Step 4: SQL vs pandas check
└── retail.db            <- created by load_db.py, git-ignored
```

Later weeks (Week 22 and portfolio project 6) reuse a **copy** of `retail.db`. If you ever delete it, re-run `python load_db.py`.

Optional but helpful: install the free **SQLite Viewer** extension in VS Code (Extensions panel, search "SQLite Viewer") to click through the table. Close it before re-running `load_db.py` so the file is not locked.

---

## Step 1 — Load the cleaned retail data into a SQLite file with pandas .to_sql

**What and why.** A data warehouse is a database designed for analysis. Yours has one table, `sales`, with one row per invoice line. `DataFrame.to_sql` creates the table and inserts every row for you, choosing SQL column types from the pandas dtypes.

Details that matter:

- `dtype={"InvoiceNo": str, "StockCode": str}` keeps codes as text. Stock codes like `85123A` would otherwise get mixed types.
- Dates are stored as text `YYYY-MM-DD HH:MM:SS`. SQLite has no real date type, but its date functions understand that format, and it sorts correctly.
- `if_exists="replace"` drops and recreates the table, so you can re-run the script safely. (`"append"` would add duplicates every run.)
- **Indexes** on `CustomerID` and `Month` make lookups and grouping on those columns faster, like the index at the back of a book.
- `with sqlite3.connect(...) as conn:` commits the changes when the block ends. (It does not close the connection; that happens when the script exits.)

Create `load_db.py`:

```python
"""Step 1: load the cleaned week 3 retail data into SQLite (retail.db)."""
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).parent
CSV_PATH = PROJECT_DIR.parent / "w03-retail-sales-eda" / "data" / "retail_clean.csv"
DB_PATH = PROJECT_DIR / "retail.db"


def load_clean_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - finish week 3 first (it saves retail_clean.csv)")
    df = pd.read_csv(
        path,
        dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": "int64"},
        parse_dates=["InvoiceDate"],
    )
    # Store dates as 'YYYY-MM-DD HH:MM:SS' text - the format SQLite date functions understand.
    df["InvoiceDate"] = df["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def main() -> None:
    df = load_clean_csv(CSV_PATH)
    print(f"Read {len(df):,} rows x {df.shape[1]} columns from {CSV_PATH.name}")
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("sales", conn, if_exists="replace", index=False, chunksize=10_000)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sales_customer ON sales(CustomerID)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sales_month ON sales(Month)")
        n_rows = conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
        columns = [row[1] for row in conn.execute("PRAGMA table_info(sales)")]
    print(f"Table 'sales' in {DB_PATH.name}: {n_rows:,} rows")
    print("Columns:", ", ".join(columns))


if __name__ == "__main__":
    main()
```

`PRAGMA table_info(sales)` is SQLite's way of listing a table's columns; `row[1]` is the column name.

**Run it:**

```bat
python load_db.py
```

**You should see something like** (takes 10–30 seconds):

```text
Read 397,884 rows x 10 columns from retail_clean.csv
Table 'sales' in retail.db: 397,884 rows
Columns: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country, Revenue, Month
```

**Quick check.** The row count must equal the number of rows in the CSV from Week 3. Run `dir retail.db` and see a file of tens of MB. Run `git status`: `retail.db` must **not** appear (your `.gitignore` is working).

---

## Step 2 — Write 10 queries: totals, top customers, monthly revenue, month-over-month growth with LAG

**What and why.** You will keep every query in one Python dictionary, `QUERIES`, keyed by a numbered name. One place for all SQL makes queries easy to find, reuse (Step 4 imports them) and review in a PR.

SQL reads in this logical order, which is worth memorising because it explains most errors:

```text
FROM -> WHERE -> GROUP BY -> HAVING -> SELECT -> window functions -> ORDER BY -> LIMIT
```

- `WHERE` filters **rows** before grouping. `HAVING` filters **groups** after grouping (so it can use `SUM`, `COUNT`).
- A **CTE** (`WITH name AS (...)`) is a named temporary result you can query like a table. It makes long queries readable top to bottom.
- A **subquery** is a query inside another query, in brackets.
- A **window function** (`... OVER (...)`) calculates across related rows *without* collapsing them into one row the way `GROUP BY` does. `LAG(x) OVER (ORDER BY Month)` means "the value of `x` in the previous month".

The ten business queries:

| # | Question | New SQL idea |
| --- | --- | --- |
| 01 | Overall totals | `COUNT(DISTINCT ...)`, `SUM`, `ROUND` |
| 02 | Revenue by country (top 10) | `GROUP BY`, `ORDER BY ... DESC`, `LIMIT` |
| 03 | Top 10 customers | grouping by two columns, tie-breaking |
| 04 | Monthly revenue and orders | grouping by month |
| 05 | Month-over-month growth | CTE + `LAG` window function |
| 06 | Top 10 products | units and revenue together |
| 07 | Average order value by country | CTE (orders first), `HAVING` |
| 08 | Repeat vs one-time customers | CTE + `CASE WHEN` |
| 09 | Customers above average spend | subquery inside `HAVING` |
| 10 | Running total of revenue | `SUM(...) OVER (ORDER BY ...)` |

Create `queries.py` (query 11 is for Step 3, included now so the file is complete):

```python
"""Step 2 and 3: the SQL questions, each with a short name."""

QUERIES = {
    "01_overall_totals": """
        SELECT COUNT(*)                   AS line_items,
               COUNT(DISTINCT InvoiceNo)  AS orders,
               COUNT(DISTINCT CustomerID) AS customers,
               ROUND(SUM(Revenue), 2)     AS total_revenue
        FROM sales;
    """,
    "02_revenue_by_country": """
        SELECT Country,
               ROUND(SUM(Revenue), 2) AS revenue,
               COUNT(DISTINCT CustomerID) AS customers
        FROM sales
        GROUP BY Country
        ORDER BY revenue DESC
        LIMIT 10;
    """,
    "03_top_customers": """
        SELECT CustomerID,
               Country,
               COUNT(DISTINCT InvoiceNo) AS orders,
               ROUND(SUM(Revenue), 2)    AS revenue
        FROM sales
        GROUP BY CustomerID, Country
        ORDER BY revenue DESC, CustomerID   -- CustomerID breaks ties
        LIMIT 10;
    """,
    "04_monthly_revenue": """
        SELECT Month,
               ROUND(SUM(Revenue), 2)    AS revenue,
               COUNT(DISTINCT InvoiceNo) AS orders
        FROM sales
        GROUP BY Month
        ORDER BY Month;
    """,
    "05_mom_growth_lag": """
        WITH monthly AS (
            SELECT Month, SUM(Revenue) AS revenue
            FROM sales
            GROUP BY Month
        )
        SELECT Month,
               ROUND(revenue, 2) AS revenue,
               ROUND(LAG(revenue) OVER (ORDER BY Month), 2) AS prev_revenue,
               ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY Month))
                     / LAG(revenue) OVER (ORDER BY Month), 1) AS growth_pct
        FROM monthly
        ORDER BY Month;
    """,
    "06_top_products": """
        SELECT StockCode,
               Description,
               SUM(Quantity)          AS units,
               ROUND(SUM(Revenue), 2) AS revenue
        FROM sales
        GROUP BY StockCode, Description
        ORDER BY revenue DESC
        LIMIT 10;
    """,
    "07_avg_order_value_by_country": """
        WITH orders AS (
            SELECT InvoiceNo, Country, SUM(Revenue) AS order_value
            FROM sales
            GROUP BY InvoiceNo, Country
        )
        SELECT Country,
               COUNT(*)                  AS orders,
               ROUND(AVG(order_value), 2) AS avg_order_value
        FROM orders
        GROUP BY Country
        HAVING COUNT(*) >= 50
        ORDER BY avg_order_value DESC
        LIMIT 10;
    """,
    "08_repeat_vs_one_time": """
        WITH per_customer AS (
            SELECT CustomerID,
                   COUNT(DISTINCT InvoiceNo) AS orders,
                   SUM(Revenue)              AS revenue
            FROM sales
            GROUP BY CustomerID
        )
        SELECT CASE WHEN orders > 1 THEN 'Repeat' ELSE 'One-time' END AS customer_type,
               COUNT(*)               AS customers,
               ROUND(SUM(revenue), 2) AS revenue
        FROM per_customer
        GROUP BY customer_type;
    """,
    "09_customers_above_average": """
        SELECT CustomerID, ROUND(SUM(Revenue), 2) AS revenue
        FROM sales
        GROUP BY CustomerID
        HAVING SUM(Revenue) > (
            SELECT AVG(customer_revenue)
            FROM (SELECT SUM(Revenue) AS customer_revenue
                  FROM sales
                  GROUP BY CustomerID)
        )
        ORDER BY revenue DESC
        LIMIT 10;
    """,
    "10_running_total_by_month": """
        WITH monthly AS (
            SELECT Month, SUM(Revenue) AS revenue
            FROM sales
            GROUP BY Month
        )
        SELECT Month,
               ROUND(revenue, 2) AS revenue,
               ROUND(SUM(revenue) OVER (ORDER BY Month
                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_total
        FROM monthly
        ORDER BY Month;
    """,
    "11_rank_products_within_country": """
        WITH product_sales AS (
            SELECT Country,
                   Description,
                   SUM(Revenue) AS revenue
            FROM sales
            GROUP BY Country, Description
        ),
        ranked AS (
            SELECT Country,
                   Description,
                   ROUND(revenue, 2) AS revenue,
                   RANK() OVER (PARTITION BY Country ORDER BY revenue DESC) AS rnk
            FROM product_sales
        )
        SELECT Country, rnk, Description, revenue
        FROM ranked
        WHERE rnk <= 3
          AND Country IN ('United Kingdom', 'Germany', 'France', 'EIRE')
        ORDER BY Country, rnk;
    """,
}
```

Two things to notice in query 05:

- `100.0 * ...` not `100 * ...`. In SQL, integer divided by integer is integer division in many databases; multiplying by `100.0` forces decimal maths.
- The first month's `prev_revenue` is `NULL` (shown as `NaN` in pandas) because there is no previous month. That is correct, not a bug.

Now create `run_queries.py`, a small runner that prints any or all queries:

```python
"""Run every query in queries.py against retail.db and print the results.

Usage:
    python run_queries.py            # run all queries
    python run_queries.py 05         # run only queries whose name contains '05'
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from queries import QUERIES

DB_PATH = Path(__file__).parent / "retail.db"
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 10)


def run_query(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
    return pd.read_sql(sql, conn)


def main() -> None:
    if not DB_PATH.exists():
        sys.exit(f"{DB_PATH.name} not found - run python load_db.py first")
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    with sqlite3.connect(DB_PATH) as conn:
        for name, sql in QUERIES.items():
            if wanted not in name:
                continue
            print(f"\n=== {name} ===")
            print(run_query(conn, sql).to_string(index=False))


if __name__ == "__main__":
    main()
```

`pd.read_sql(sql, conn)` runs the SQL and returns the result as a DataFrame: the bridge between SQL and pandas.

**Run it:**

```bat
python run_queries.py
python run_queries.py 05
```

**You should see something like** (first few queries):

```text
=== 01_overall_totals ===
 line_items  orders  customers  total_revenue
     397884   18532       4338     8911407.90

=== 02_revenue_by_country ===
       Country    revenue  customers
United Kingdom 7308391.55       3920
   Netherlands  285446.34          9
          EIRE  265545.90          3
       Germany  228867.14         94
        France  209024.05         87
...

=== 03_top_customers ===
 CustomerID        Country  orders   revenue
      14646    Netherlands      73 279489.02
      18102 United Kingdom      60 256438.49
      17450 United Kingdom      46 187482.17
...

=== 05_mom_growth_lag ===
  Month    revenue  prev_revenue  growth_pct
2010-12  572713.89           NaN         NaN
2011-01  569445.04     572713.89        -0.6
2011-02  447137.35     569445.04       -21.5
2011-03  595500.76     447137.35        33.2
...
2011-09  952838.38     645343.90        47.6
2011-10 1039318.79     952838.38         9.1
2011-11 1161817.38    1039318.79        11.8
2011-12  518192.79    1161817.38       -55.4
```

**Quick check.** The total revenue in query 01 must equal the Week 3 notebook's total (about 8.91 million). The last `running_total` in query 10 must equal the same number. The monthly figures in query 04 must match the Week 3 monthly table.

---

## Step 3 — Rank products within each country with RANK()

**What and why.** "Top 3 products *per country*" is a classic interview question, and `GROUP BY` alone cannot answer it. You need a window function with `PARTITION BY`:

```sql
RANK() OVER (PARTITION BY Country ORDER BY revenue DESC)
```

- `PARTITION BY Country` restarts the ranking for each country (like a separate league table per country).
- `ORDER BY revenue DESC` ranks the biggest first.
- You cannot filter a window function in `WHERE` in the same query (window functions run after `WHERE`), so you compute the rank in a CTE (`ranked`) and filter `rnk <= 3` outside it.

The three ranking functions differ only on ties:

| Revenue | `ROW_NUMBER()` | `RANK()` | `DENSE_RANK()` |
| --- | --- | --- | --- |
| 500 | 1 | 1 | 1 |
| 400 | 2 | 2 | 2 |
| 400 | 3 | 2 | 2 |
| 300 | 4 | 4 | 3 |

You already added query `11_rank_products_within_country` to `queries.py` in Step 2. Run just that query:

```bat
python run_queries.py 11
```

**You should see something like:**

```text
=== 11_rank_products_within_country ===
       Country  rnk                        Description   revenue
          EIRE    1           REGENCY CAKESTAND 3 TIER   ...
          EIRE    2                                ...   ...
          EIRE    3                                ...   ...
        France    1                            POSTAGE   ...
        France    2                                ...   ...
...
United Kingdom    1        PAPER CRAFT , LITTLE BIRDIE 168469.60
United Kingdom    2           REGENCY CAKESTAND 3 TIER   ...
United Kingdom    3 WHITE HANGING HEART T-LIGHT HOLDER   ...
```

(Your exact products will vary; `POSTAGE` showing up for export markets is real: it is a shipping charge line, which is why the Week 3 insights flagged it.)

**Quick check.** Each country shows ranks 1, 2, 3 (or a repeated number if there is a tie). Try changing `RANK()` to `ROW_NUMBER()` and `DENSE_RANK()`, re-run, and explain any difference to yourself. Then change it back.

---

## Step 4 — Re-do 3 of the queries in pandas and check the numbers match

**What and why.** Two independent methods giving the same answer is strong evidence both are right. This is also exactly the reconciliation habit from your current job. You will rebuild three queries in pandas:

| SQL query | pandas equivalent |
| --- | --- |
| `04_monthly_revenue` (`GROUP BY Month`) | `groupby("Month").agg(...)` |
| `03_top_customers` (`ORDER BY ... LIMIT 10`) | `sort_values(...).head(10)` |
| `05_mom_growth_lag` (`LAG`) | `shift(1)` |

`pd.testing.assert_frame_equal` compares two DataFrames value by value and raises an `AssertionError` with details if they differ. `check_dtype=False` ignores harmless type differences (SQLite may return `int64` where pandas gives `int32`), and `atol=0.01` allows a one-penny rounding difference.

Create `compare_pandas.py`:

```python
"""Step 4: redo three SQL queries in pandas and check the numbers match."""
import sqlite3
from pathlib import Path

import pandas as pd

from queries import QUERIES

DB_PATH = Path(__file__).parent / "retail.db"


def pandas_monthly(df: pd.DataFrame) -> pd.DataFrame:
    out = (df.groupby("Month", as_index=False)
             .agg(revenue=("Revenue", "sum"), orders=("InvoiceNo", "nunique"))
             .sort_values("Month"))
    out["revenue"] = out["revenue"].round(2)
    return out.reset_index(drop=True)


def pandas_top_customers(df: pd.DataFrame) -> pd.DataFrame:
    out = (df.groupby(["CustomerID", "Country"], as_index=False)
             .agg(orders=("InvoiceNo", "nunique"), revenue=("Revenue", "sum"))
             .sort_values(["revenue", "CustomerID"], ascending=[False, True])
             .head(10))
    out["revenue"] = out["revenue"].round(2)
    return out.reset_index(drop=True)


def pandas_mom_growth(df: pd.DataFrame) -> pd.DataFrame:
    monthly = df.groupby("Month", as_index=False)["Revenue"].sum().sort_values("Month")
    monthly["prev_revenue"] = monthly["Revenue"].shift(1)          # pandas version of LAG
    monthly["growth_pct"] = ((monthly["Revenue"] - monthly["prev_revenue"])
                             / monthly["prev_revenue"] * 100).round(1)
    monthly = monthly.rename(columns={"Revenue": "revenue"})
    monthly[["revenue", "prev_revenue"]] = monthly[["revenue", "prev_revenue"]].round(2)
    return monthly.reset_index(drop=True)


def check(name: str, sql_df: pd.DataFrame, pd_df: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(sql_df, pd_df, check_dtype=False, atol=0.01)
        print(f"[MATCH]    {name}: {len(sql_df)} rows identical")
        return True
    except AssertionError as err:
        print(f"[MISMATCH] {name}\n{err}")
        return False


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM sales", conn)
        results = [
            check("monthly revenue", pd.read_sql(QUERIES["04_monthly_revenue"], conn), pandas_monthly(df)),
            check("top customers", pd.read_sql(QUERIES["03_top_customers"], conn), pandas_top_customers(df)),
            check("MoM growth (LAG vs shift)", pd.read_sql(QUERIES["05_mom_growth_lag"], conn), pandas_mom_growth(df)),
        ]
    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    main()
```

Why the tie-breaker (`CustomerID`) in both versions: if two customers have the same revenue, SQL and pandas may list them in different orders, and the "top 10" cut could then pick different people. Sorting by a second column makes the order fully defined. This is a real bug source in production reports.

**Run it:**

```bat
python compare_pandas.py
```

**You should see:**

```text
[MATCH]    monthly revenue: 13 rows identical
[MATCH]    top customers: 10 rows identical
[MATCH]    MoM growth (LAG vs shift): 13 rows identical

3 of 3 checks passed
```

**Quick check: break it on purpose.** In `pandas_monthly`, change `"sum"` to `"mean"` and re-run. You should see `[MISMATCH] monthly revenue` with a description of which values differ. Change it back. A check you have never seen fail is a check you cannot trust.

---

## Step 5 — Do the work on a branch, open a PR on GitHub, merge it

**What and why.** On a team, nobody pushes straight to `main`. You work on a branch, push it, and open a **pull request**: a page on GitHub that shows your changes and asks "please pull these into `main`". Teammates review and comment; automated tests run; then someone clicks **Merge**. Even working alone, PRs give you a clean history and practice for the real workflow.

```mermaid
gitGraph
    commit id: "week 3 done"
    branch w04-sqlite-warehouse
    checkout w04-sqlite-warehouse
    commit id: "load_db.py"
    commit id: "queries + runner"
    commit id: "pandas checks"
    checkout main
    merge w04-sqlite-warehouse
```

You created the branch in Setup. Now:

**1. Commit in small steps.** Ideally you committed after each step. If not, do it now:

```bat
cd /d "D:\Data Science"
git status
git add 02-data-analysis/practice/w04-sqlite-mini-warehouse
git commit -m "Week 4: SQLite mini warehouse with 11 SQL queries and pandas cross-checks"
```

Check `git status` output first: `retail.db` must not be listed.

**2. Push the branch to GitHub:**

```bat
git push -u origin w04-sqlite-warehouse
```

`-u` (short for `--set-upstream`) links your local branch to the new remote branch, so later you can just type `git push`.

**3. Open the pull request** on github.com:

1. Go to your repository page. A yellow bar says **"w04-sqlite-warehouse had recent pushes"** with a **Compare & pull request** button. Click it. (If you do not see it: **Pull requests** tab > **New pull request** > set *base* to `main` and *compare* to `w04-sqlite-warehouse`.)
2. Title: `Week 4: SQLite mini warehouse`.
3. Description, for example:

   ```markdown
   ## What
   - Loads cleaned retail data (397,884 rows) into SQLite table `sales`
   - 11 SQL queries: totals, top customers, monthly revenue, MoM growth (LAG), product ranking (RANK)
   - Re-does 3 queries in pandas; all 3 match

   ## How to test
   python load_db.py
   python run_queries.py
   python compare_pandas.py
   ```

4. Click **Create pull request**.
5. Click the **Files changed** tab and review your own code like a reviewer would. Leave yourself one comment (click the `+` next to a line) as practice.

**4. Merge it.** Back on the **Conversation** tab, click **Merge pull request**, then **Confirm merge**. GitHub offers to **Delete branch** on the remote; click it.

**5. Update your laptop:**

```bat
git switch main
git pull
git branch -d w04-sqlite-warehouse
git log --oneline -5
```

`git pull` brings the merge into your local `main`. `git branch -d` deletes the local branch (safe: it refuses if the branch is not merged). `git log` should show the merge at the top.

Using GitHub Desktop instead: **Current Branch > New Branch** to create the branch; commit as usual; **Publish branch**; then **Branch > Create Pull Request** opens the same GitHub page.

**Quick check.** On github.com, the **Pull requests** tab > **Closed** shows your merged PR, and `main` contains the `w04-sqlite-mini-warehouse` folder.

---

## Run the whole thing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
cd 02-data-analysis\practice\w04-sqlite-mini-warehouse
python load_db.py
python run_queries.py
python compare_pandas.py
```

Final folder tree:

```text
02-data-analysis/practice/
├── w03-retail-sales-eda/
│   └── data/retail_clean.csv      <- input (local only)
└── w04-sqlite-mini-warehouse/
    ├── .gitignore                 <- *.db
    ├── README.md
    ├── compare_pandas.py
    ├── load_db.py
    ├── queries.py
    ├── run_queries.py
    ├── __pycache__/               <- git-ignored
    └── retail.db                  <- local only; Week 22 and project 6 use a copy
```

---

## Push to GitHub

You pushed through the PR in Step 5. For any later fix, repeat the same pattern:

```bat
git switch -c w04-fix-something
git add .
git commit -m "Week 4: describe the fix"
git push -u origin w04-fix-something
```

Then open a PR and merge it as in Step 5. (`git add .` adds everything in the current folder and below; always run `git status` first.)

---

## Common errors and fixes

| Error or symptom | Cause | Fix |
| --- | --- | --- |
| `FileNotFoundError: ...retail_clean.csv not found` | Week 3 not finished, or CSV saved elsewhere | Run the Week 3 notebook up to Step 3; the file must be in `w03-retail-sales-eda\data\` |
| `sqlite3.OperationalError: no such table: sales` | `load_db.py` not run, or run against a different `retail.db` | Run `python load_db.py` from this folder; the scripts use `Path(__file__).parent` so the location is fixed |
| `sqlite3.OperationalError: database is locked` | The DB is open in a viewer (VS Code extension, DB Browser) | Close the viewer tab, then re-run |
| `sqlite3.OperationalError: near "(": syntax error` on `OVER` | Very old SQLite (before 3.25) | Check `sqlite3.sqlite_version`; the venv's Python 3.12 is fine, an old system Python may not be |
| `misuse of window function` | Used a window function inside `WHERE` or `GROUP BY` | Compute it in a CTE, filter in the outer query |
| `no such column: revenue` in `HAVING` | Some databases do not allow aliases in `HAVING` | Repeat the expression: `HAVING SUM(Revenue) > ...` |
| `growth_pct` is all 0 or whole numbers | Integer division | Multiply by `100.0`, not `100` |
| `[MISMATCH] top customers` with different IDs | Ties ordered differently in SQL and pandas | Add the same tie-breaker column to both sorts |
| `ValueError: Integer column has NA values in column "CustomerID"` | CSV still has missing IDs | Re-run Week 3 cleaning (drop missing `CustomerID`) |
| `error: failed to push some refs` | Remote has commits you do not have | `git pull` on that branch, then push again |
| `fatal: The current branch has no upstream branch` | First push of a new branch | `git push -u origin <branch-name>` |
| `remote: error: File retail.db is 5x.xx MB; this exceeds ... recommended maximum` or push rejected for size | `retail.db` was committed before `.gitignore` existed | `git rm --cached retail.db`, commit, push; check `.gitignore` contains `*.db` |
| `error: The branch 'w04-...' is not fully merged` on `git branch -d` | PR not merged yet, or local `main` not pulled | Merge the PR, `git switch main`, `git pull`, then delete |

---

## Stretch goals

1. **Star schema.** Split `sales` into a `fact_sales` table and `dim_customer` / `dim_product` dimension tables, then rewrite three queries with `JOIN`s. This is how real warehouses are modelled.
2. **Customer first and last order.** Use `MIN` / `MAX` of `InvoiceDate` per customer and `julianday()` to compute days between them.
3. **Moving average.** Add a 3-month moving average of revenue with `AVG(revenue) OVER (ORDER BY Month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)`.
4. **Automated test.** Turn `compare_pandas.py` into a `pytest` test (`pip install pytest`) so the checks run with one command.
5. **SQL practice habit.** Do two LeetCode Top SQL 50 problems a day and save your answers in `02-data-analysis/practice/sql/`.

---

## What to write in the project README / resume

- Built a SQLite mini data warehouse from 398k cleaned retail transactions and wrote 11 analytical SQL queries using CTEs, subqueries and window functions (`LAG` for month-over-month growth, `RANK` for top products per country).
- Validated SQL results by independently re-implementing key metrics in pandas, with automated frame-equality checks (all matched).
- Followed a branch, pull-request and merge workflow on GitHub with documented PR descriptions and self-review.
