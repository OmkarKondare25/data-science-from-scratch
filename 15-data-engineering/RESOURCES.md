# Part 15 — Data engineering basics: study guide

**Data engineering** is the work of moving data from where it is created (apps, banks, files, APIs) to where it is analysed and modelled, reliably and on a schedule. It covers advanced SQL, ETL/ELT pipelines, data warehouses, orchestration tools such as Airflow and Prefect, big-data processing with Spark, and data quality checks.
Employers care because most ML projects fail on data, not models. A data scientist or ML engineer who can write solid SQL, build a small pipeline and check data quality is far more useful on day one.

---

## Where it fits

| Item | Detail |
|---|---|
| Plan weeks | **Week 4** (SQL and Git workflow — foundation), **week 24** (Portfolio and job prep: "SQL and Python interview drills", "Spark / PySpark basics") |
| Course part | Part 15 — Data engineering (listed with Part 16 career in week 24) |
| Builds on | `02-data-analysis/practice/w04-sqlite-mini-warehouse/retail.db` (table `sales`) |
| Used by | Week 22 SQL agent, portfolio project p6, every SQL interview round |
| Daily habit | 2 LeetCode SQL problems on Fridays (from the plan routine) |

This part is not a full data-engineering course. The goal: be the data scientist who understands pipelines, warehouses and Spark well enough to work with data engineers and pass SQL-heavy interviews.

---

## Concepts

### 0. Setup

```cmd
cd /d "D:\Data Science"
venv\Scripts\activate
pip install pandas duckdb prefect
```

- `sqlite3` comes with Python — all SQL examples below run with nothing extra.
- **Spark does not run well on plain Windows** (it needs Java and extra Hadoop files). Use **Google Colab** (`https://colab.research.google.com/`) for the PySpark section: free, Java is already installed, and `pip install pyspark` works in a cell. (Databricks also offers a free hosted notebook edition; search for it if you want a second option, but Colab is enough here.)
- **Airflow does not run natively on Windows.** You would need WSL2 or Docker. Learn the concepts here and run **Prefect** locally instead; it works on Windows.

Every SQL example uses this small table. Paste it once at the top of a script:

```python
import sqlite3
con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE orders (order_id INTEGER, customer TEXT, order_date TEXT, amount REAL);
INSERT INTO orders VALUES
 (1,'Asha','2024-01-05',120),(2,'Asha','2024-02-11',80),(3,'Ravi','2024-01-20',200),
 (4,'Ravi','2024-03-02',50),(5,'Meena','2024-02-14',300),(6,'Asha','2024-03-09',60);
""")
def show(sql):
    for row in con.execute(sql):
        print(row)
```

---

### 1. SQL deep-dive

You learned SELECT, JOIN, GROUP BY and basic window functions in week 4. Interviews and real pipelines need the next level.

#### 1a. Logical order of a query

SQL is written in one order but **executed** in another:

`FROM / JOIN → WHERE → GROUP BY → HAVING → SELECT (window functions run here) → DISTINCT → ORDER BY → LIMIT`

That is why you cannot use a SELECT alias in WHERE, and why you filter on a window function only in an outer query or CTE.

#### 1b. Window functions

**Plain English.** A window function computes a value *per row* using a group of related rows (the "window"), without collapsing rows like GROUP BY does.

**Analogy.** GROUP BY gives one total per class. A window function writes the class total (or your rank in class) next to every student's name.

```python
show("""
SELECT customer, order_date, amount,
       SUM(amount) OVER (PARTITION BY customer ORDER BY order_date) AS running_total,
       LAG(amount)  OVER (PARTITION BY customer ORDER BY order_date) AS prev_amount,
       RANK() OVER (ORDER BY amount DESC) AS amount_rank
FROM orders ORDER BY customer, order_date
""")
# ('Asha', '2024-01-05', 120.0, 120.0, None, 3)
# ('Asha', '2024-02-11', 80.0, 200.0, 120.0, 4)
# ('Asha', '2024-03-09', 60.0, 260.0, 80.0, 5)
# ('Meena', '2024-02-14', 300.0, 300.0, None, 1)
# ('Ravi', '2024-01-20', 200.0, 200.0, None, 2)
# ('Ravi', '2024-03-02', 50.0, 250.0, 200.0, 6)
```

`ROW_NUMBER` gives 1,2,3 with no ties; `RANK` gives 1,1,3 on ties; `DENSE_RANK` gives 1,1,2.

#### 1c. CTEs and month-over-month growth

A **CTE** (`WITH name AS (...)`) is a named temporary result. It makes long queries readable, step by step.

```python
show("""
WITH monthly AS (
  SELECT substr(order_date, 1, 7) AS month, SUM(amount) AS revenue
  FROM orders GROUP BY month)
SELECT month, revenue,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
             / LAG(revenue) OVER (ORDER BY month), 1) AS mom_pct
FROM monthly
""")
# ('2024-01', 320.0, None)
# ('2024-02', 380.0, 18.8)
# ('2024-03', 110.0, -71.1)
```

#### 1d. Deduplication: latest row per key

The most common pipeline query: keep only the newest record per customer.

```python
show("""
WITH ranked AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY customer ORDER BY order_date DESC) AS rn
  FROM orders)
SELECT customer, order_date, amount FROM ranked WHERE rn = 1
""")
# ('Asha', '2024-03-09', 60.0)
# ('Meena', '2024-02-14', 300.0)
# ('Ravi', '2024-03-02', 50.0)
```

#### 1e. NULLs

`COUNT(*)` counts rows; `COUNT(col)` skips NULLs; `AVG` ignores NULLs; `NULL = NULL` is not true (use `IS NULL`).

```python
con.execute("CREATE TABLE t (x INTEGER)")
con.executemany("INSERT INTO t VALUES (?)", [(1,), (None,), (3,)])
show("SELECT COUNT(*), COUNT(x), AVG(x), SUM(COALESCE(x, 0)) FROM t")
# (3, 2, 2.0, 4)
```

#### 1f. Indexes and query plans

An **index** is like a book's index: the database jumps to matching rows instead of reading the whole table (a "scan").

```python
show("EXPLAIN QUERY PLAN SELECT * FROM orders WHERE customer = 'Asha'")
# (2, 0, 0, 'SCAN orders')
con.execute("CREATE INDEX idx_orders_customer ON orders(customer)")
show("EXPLAIN QUERY PLAN SELECT * FROM orders WHERE customer = 'Asha'")
# (3, 0, 0, 'SEARCH orders USING INDEX idx_orders_customer (customer=?)')
```

#### 1g. Recursive CTE: build a date spine

Useful for filling missing days in a time series.

```python
show("""
WITH RECURSIVE d(day) AS (
  SELECT '2024-01-01'
  UNION ALL
  SELECT date(day, '+1 day') FROM d WHERE day < '2024-01-05')
SELECT day FROM d
""")
# ('2024-01-01',) ... ('2024-01-05',)   five rows
```

**Common mistakes (SQL)**
- Filtering a window function in WHERE (`WHERE rn = 1`) in the same query. Wrap it in a CTE first.
- `LEFT JOIN` then a WHERE on the right table, which silently turns it into an INNER JOIN. Put that condition in the `ON` clause.
- Integer division: `SUM(a)/COUNT(*)` can give 0 in some databases. Multiply by `1.0` first.
- Forgetting that GROUP BY with a JOIN can double-count when the join is one-to-many. Aggregate before joining.

---

### 2. ETL and ELT

**Plain English.**
- **ETL = Extract, Transform, Load.** Pull data from a source, clean it in Python (or a tool), then load the clean result into the warehouse.
- **ELT = Extract, Load, Transform.** Load raw data into the warehouse first, then transform it there with SQL (often with **dbt**). Modern cloud warehouses are fast enough that ELT is now the common choice.

**Analogy.** ETL: wash and chop vegetables at the market, carry home only what you need. ELT: carry the whole bag home, then wash and chop in your own kitchen whenever the recipe changes.

```mermaid
flowchart LR
    subgraph ETL
      S1["Source: CSV, API, app DB"] --> T1["Transform in Python"] --> W1[("Warehouse: clean tables")]
    end
    subgraph ELT
      S2["Source"] --> R2[("Warehouse: raw tables")] --> T2["Transform with SQL or dbt"] --> M2[("Warehouse: clean marts")]
    end
```

**Key terms**
- **Batch** — run on a schedule (daily at 2 am). **Streaming** — process events as they arrive (Kafka).
- **Full load** — reload everything. **Incremental load** — only new or changed rows since the last run (uses a watermark such as `max(updated_at)`).
- **Idempotent** — running the job twice gives the same result. Essential so reruns after a failure do not duplicate data.
- **Upsert** — insert new rows, update existing ones.

**A tiny idempotent ETL in pandas + SQLite:**

```python
import sqlite3
import pandas as pd
from pathlib import Path

def extract() -> pd.DataFrame:
    return pd.DataFrame({
        "txn_id": [1, 2, 2, 3],
        "amount": ["100", "250", "250", None],
        "txn_date": ["2024-05-01", "2024-05-01", "2024-05-01", "2024-05-02"],
    })

def transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("txn_id")
    df = df.dropna(subset=["amount"])
    df["amount"] = df["amount"].astype(float)
    df["txn_date"] = pd.to_datetime(df["txn_date"]).dt.date.astype(str)
    return df

def load(df: pd.DataFrame, db: Path) -> None:
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE IF NOT EXISTS txns (txn_id INTEGER PRIMARY KEY, amount REAL, txn_date TEXT)")
        con.executemany(
            "INSERT INTO txns VALUES (?, ?, ?) "
            "ON CONFLICT(txn_id) DO UPDATE SET amount = excluded.amount, txn_date = excluded.txn_date",
            df.itertuples(index=False, name=None),
        )

db = Path("etl_demo.db")
for _ in range(2):                                   # run twice: still 2 rows (idempotent)
    load(transform(extract()), db)
with sqlite3.connect(db) as con:
    print(con.execute("SELECT * FROM txns").fetchall())
# [(1, 100.0, '2024-05-01'), (2, 250.0, '2024-05-01')]
```

**Common mistakes**
- Appending with `to_sql(if_exists="append")` on every run, so reruns duplicate data.
- Transforming in place without keeping the raw data; you cannot re-process after a bug fix.
- No logging of row counts in and out of each step.

---

### 3. Data warehouses and modelling

**Plain English.** An **OLTP** database (the app's database) is built for many small writes: "insert this order". A **data warehouse** (**OLAP**) is built for big reads: "revenue by month by country for 3 years". Examples: Snowflake, BigQuery, Redshift, Databricks SQL, and locally **DuckDB**.

| | OLTP (app DB) | OLAP (warehouse) |
|---|---|---|
| Typical query | One row by id | Aggregate millions of rows |
| Storage | Row-based | Column-based (reads only needed columns) |
| Schema | Normalised (many small tables) | Star schema (facts + dimensions) |
| Example | PostgreSQL, MySQL | BigQuery, Snowflake, DuckDB |

**Star schema.** A central **fact table** holds events with numbers (sales lines: quantity, revenue) and foreign keys. **Dimension tables** describe things (customer, product, date).

```mermaid
erDiagram
    FACT_SALES }o--|| DIM_CUSTOMER : "customer_key"
    FACT_SALES }o--|| DIM_PRODUCT : "product_key"
    FACT_SALES }o--|| DIM_DATE : "date_key"
    FACT_SALES {
        int invoice_no
        int quantity
        float revenue
    }
    DIM_CUSTOMER {
        int customer_key
        string country
    }
    DIM_PRODUCT {
        int product_key
        string description
    }
    DIM_DATE {
        int date_key
        string month
    }
```

**Slowly changing dimensions (SCD).** When a customer moves city: **Type 1** overwrites the old value (no history); **Type 2** adds a new row with `valid_from` / `valid_to` so history is kept.

**Layers (medallion).** **Bronze** = raw as loaded, **silver** = cleaned and joined, **gold** = business-ready tables for dashboards and ML.

**DuckDB: a warehouse on your laptop.** It queries CSV/Parquet files directly with SQL and is very fast.

```python
import duckdb
import pandas as pd

df = pd.DataFrame({"country": ["UK", "UK", "France"], "revenue": [100.0, 50.0, 80.0]})
print(duckdb.sql("SELECT country, SUM(revenue) AS rev FROM df GROUP BY country ORDER BY rev DESC").df())
#   country    rev
# 0      UK  150.0
# 1  France   80.0
```

DuckDB can also read your week 3 file: `duckdb.sql("SELECT Country, SUM(Revenue) FROM 'retail_clean.csv' GROUP BY 1")`.

**Common mistakes**
- Running heavy analytics on the production app database.
- Mixing grains in one fact table (order-level and line-level rows together), so sums double-count.
- No date dimension, so "revenue by fiscal quarter" becomes painful.

---

### 4. Orchestration: Airflow and Prefect

**Plain English.** An **orchestrator** runs your pipeline steps in the right order, on a schedule, retries failures, and shows you what ran. The pipeline is described as a **DAG** (directed acyclic graph): tasks with arrows, no loops.

**Analogy.** A kitchen manager with a recipe board: start the rice, when it is done start the curry, if the gas fails try again twice, and tell me what happened.

```mermaid
flowchart LR
    A["extract_orders"] --> C["transform"]
    B["extract_customers"] --> C
    C --> D["quality_checks"]
    D --> E["load_to_warehouse"]
    E --> F["refresh_dashboard"]
```

| | Apache Airflow | Prefect |
|---|---|---|
| Popularity | Industry standard, in most DE job ads | Growing, simpler |
| Define a pipeline | `DAG` + operators / `@task` | `@flow` + `@task` Python decorators |
| Runs on Windows | No (use WSL2 or Docker) | Yes |
| Good for you now | Learn the vocabulary | Run real flows locally |

**Prefect example (runs on Windows):**

```python
# prefect_demo.py
from prefect import flow, task

@task(retries=2, retry_delay_seconds=5)
def extract() -> list[dict]:
    return [{"id": 1, "amount": 100}, {"id": 2, "amount": -5}]

@task
def transform(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["amount"] > 0]

@task
def load(rows: list[dict]) -> int:
    print(f"Loaded {len(rows)} rows")
    return len(rows)

@flow(log_prints=True)
def daily_pipeline():
    n = load(transform(extract()))
    return n

if __name__ == "__main__":
    daily_pipeline()
# Prefect prints log lines for each task run, including:
# ... | INFO | Task run 'load-...' - Loaded 1 rows
# ... | INFO | Flow run '...' - Finished in state Completed()
```

**Airflow equivalent (read, do not run on Windows):**

```python
from datetime import datetime
from airflow.decorators import dag, task

@dag(schedule="@daily", start_date=datetime(2024, 1, 1), catchup=False)
def daily_pipeline():
    @task
    def extract(): ...
    @task
    def transform(rows): ...
    @task
    def load(rows): ...
    load(transform(extract()))

daily_pipeline()
```

**Common mistakes**
- Putting heavy processing inside the orchestrator process; it should *trigger* work, not *be* the work.
- Non-idempotent tasks, so retries create duplicates.
- Passing huge DataFrames between tasks; pass file paths or table names instead.

---

### 5. Spark and PySpark basics

**Plain English.** **Apache Spark** processes data too big for one machine by splitting it into **partitions** spread across many machines (a **cluster**). **PySpark** is its Python API. Its DataFrame looks like pandas but is **lazy**: transformations (`filter`, `groupBy`) build a plan; nothing runs until an **action** (`show`, `count`, `write`).

**Analogy.** pandas is one cook. Spark is a head chef who writes the full plan first, then splits the vegetables across 50 cooks and combines their bowls at the end.

**When to use what**

| Data size | Tool |
|---|---|
| Fits in memory (< a few GB) | pandas or DuckDB |
| Tens of GB on one machine | DuckDB, Polars |
| Hundreds of GB to TB, shared cluster | Spark |

**Run in Google Colab** (New notebook → first cell `!pip install pyspark`):

```python
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("retail").getOrCreate()

rows = [("UK", "2011-01", 100.0), ("UK", "2011-02", 50.0), ("France", "2011-01", 80.0)]
df = spark.createDataFrame(rows, ["Country", "Month", "Revenue"])

result = (df.filter(F.col("Revenue") > 0)               # transformation (lazy)
            .groupBy("Country")
            .agg(F.sum("Revenue").alias("total"))
            .orderBy(F.desc("total")))
result.show()                                            # action: runs the job
# +-------+-----+
# |Country|total|
# +-------+-----+
# |     UK|150.0|
# | France| 80.0|
# +-------+-----+

df.createOrReplaceTempView("sales")                      # Spark SQL works too
spark.sql("SELECT Month, SUM(Revenue) AS rev FROM sales GROUP BY Month ORDER BY Month").show()
```

To use your retail data in Colab: upload `retail_clean.csv` with the folder icon on the left, then `spark.read.csv("retail_clean.csv", header=True, inferSchema=True)`.

**Words interviewers use**
- **Transformation vs action** — lazy plan vs trigger.
- **Narrow vs wide transformation** — `filter` stays inside a partition; `groupBy`/`join` needs a **shuffle** (data moves between machines, slow).
- **Partitioning** — how data is split; write output partitioned by date to speed up later reads.
- **Broadcast join** — send a small table to every machine to avoid shuffling the big one.
- **Parquet** — the columnar file format Spark prefers.

**Common mistakes**
- Calling `.collect()` or `.toPandas()` on a huge DataFrame; it pulls everything to one machine and crashes.
- Using Python UDFs for things built-in `F.` functions already do (much slower).
- Trying to install Spark natively on Windows and losing a weekend. Use Colab.

---

### 6. Data quality

**Plain English.** Data quality checks are automatic tests on data, the way unit tests check code. Run them inside the pipeline and stop (or alert) when they fail.

The six classic dimensions: **completeness** (no missing values where required), **uniqueness** (no duplicate keys), **validity** (values in allowed range/format), **consistency** (same fact agrees across tables), **timeliness** (data arrived on time), **accuracy** (matches reality).

```python
import pandas as pd

df = pd.DataFrame({
    "InvoiceNo": ["536365", "536366", "536366", "536367"],
    "Quantity": [6, 2, 2, -1],
    "UnitPrice": [2.55, 3.39, 3.39, None],
    "Country": ["United Kingdom", "France", "France", "Germany"],
})

def check_quality(df: pd.DataFrame) -> dict[str, bool]:
    return {
        "no_missing_price": df["UnitPrice"].notna().all(),
        "positive_quantity": (df["Quantity"] > 0).all(),
        "unique_rows": not df.duplicated().any(),
        "known_countries": df["Country"].isin(["United Kingdom", "France", "Germany", "EIRE"]).all(),
    }

results = check_quality(df)
for name, ok in results.items():
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
# FAIL  no_missing_price
# FAIL  positive_quantity
# FAIL  unique_rows
# PASS  known_countries
```

Libraries that do this at scale: **Great Expectations**, **pandera** (schemas for DataFrames), **dbt tests** (`unique`, `not_null` in SQL). Learn one later; the idea is the same.

**Common mistakes**
- Checking quality only once in a notebook instead of on every run.
- Silent fixes (dropping bad rows) without logging how many were dropped.
- No alert when a check fails, so bad data reaches the dashboard.

---

### 7. How a modern data stack fits together

```mermaid
flowchart LR
    A["Sources: app DB, APIs, files"] --> B["Ingestion: Python, Airbyte, Fivetran"]
    B --> C[("Raw / bronze layer")]
    C --> D["Transform: SQL, dbt, Spark"]
    D --> E[("Clean / gold tables")]
    E --> F["BI dashboards"]
    E --> G["ML training and features"]
    E --> H["LLM agents, e.g. your SQL agent"]
    O["Orchestrator: Airflow or Prefect"] -.-> B
    O -.-> D
    Q["Data quality checks"] -.-> C
    Q -.-> E
```

---

## Cheat sheet

| Need | Syntax |
|---|---|
| Running total | `SUM(x) OVER (PARTITION BY k ORDER BY d)` |
| Previous / next row | `LAG(x) OVER (...)`, `LEAD(x) OVER (...)` |
| Rank with ties | `RANK()`, `DENSE_RANK()`; no ties: `ROW_NUMBER()` |
| Latest row per key | `ROW_NUMBER() OVER (PARTITION BY k ORDER BY d DESC) = 1` in a CTE |
| 7-row moving average | `AVG(x) OVER (ORDER BY d ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` |
| Conditional sum | `SUM(CASE WHEN cond THEN x ELSE 0 END)` |
| Null default | `COALESCE(x, 0)` |
| Upsert (SQLite/Postgres) | `INSERT ... ON CONFLICT(id) DO UPDATE SET col = excluded.col` |
| Query plan | `EXPLAIN QUERY PLAN SELECT ...` (SQLite), `EXPLAIN ANALYZE` (Postgres) |
| pandas → SQLite | `df.to_sql("t", con, if_exists="replace", index=False)` |
| SQLite → pandas | `pd.read_sql("SELECT ...", con)` |
| DuckDB on a DataFrame | `duckdb.sql("SELECT ... FROM df").df()` |
| Prefect | `@task(retries=2)`, `@flow`, call the flow function |
| PySpark start | `SparkSession.builder.appName("x").getOrCreate()` |
| PySpark read | `spark.read.csv(path, header=True, inferSchema=True)` / `spark.read.parquet(path)` |
| PySpark aggregate | `df.groupBy("k").agg(F.sum("x").alias("total"))` |
| PySpark write | `df.write.mode("overwrite").partitionBy("Month").parquet("out/")` |

---

## Practice exercises

Use `retail.db` from week 4 (`sqlite3.connect(r"D:\Data Science\02-data-analysis\practice\w04-sqlite-mini-warehouse\retail.db")`, table `sales`).

1. **(Easy)** Count rows, distinct customers and distinct countries in `sales` in one query.
   *Hint:* `COUNT(DISTINCT ...)`.
2. **(Easy)** Top 5 countries by revenue, excluding the United Kingdom.
3. **(Medium)** Monthly revenue with month-over-month % change.
   *Hint:* CTE + `LAG`.
4. **(Medium)** For each customer, their first purchase month (their **cohort**).
   *Hint:* `MIN(Month)` grouped by `CustomerID`.
5. **(Medium)** Top 3 products by revenue *within each country*.
   *Hint:* `RANK() OVER (PARTITION BY Country ...)` then filter in an outer query.
6. **(Medium)** Write `check_quality()` for `retail_clean.csv`: no null `CustomerID`, `Quantity > 0`, `UnitPrice > 0`, `Revenue == Quantity * UnitPrice` (within 0.01).
7. **(Hard)** Make an incremental load: a script that loads only rows with `InvoiceDate` later than the max already in a target table.
8. **(Hard)** Wrap exercise 7 in a Prefect flow with extract / transform / quality / load tasks.
9. **(Hard, Colab)** Load `retail_clean.csv` in PySpark, compute revenue by country and month, write it as Parquet partitioned by `Month`.

<details>
<summary>Answers</summary>

1. `SELECT COUNT(*), COUNT(DISTINCT CustomerID), COUNT(DISTINCT Country) FROM sales;`
2. `SELECT Country, ROUND(SUM(Revenue),2) AS rev FROM sales WHERE Country <> 'United Kingdom' GROUP BY Country ORDER BY rev DESC LIMIT 5;`
3. ```sql
   WITH m AS (SELECT Month, SUM(Revenue) AS rev FROM sales GROUP BY Month)
   SELECT Month, rev,
          ROUND(100.0*(rev - LAG(rev) OVER (ORDER BY Month)) / LAG(rev) OVER (ORDER BY Month), 1) AS mom_pct
   FROM m ORDER BY Month;
   ```
4. `SELECT CustomerID, MIN(Month) AS cohort FROM sales GROUP BY CustomerID;`
5. ```sql
   WITH p AS (
     SELECT Country, Description, SUM(Revenue) AS rev,
            RANK() OVER (PARTITION BY Country ORDER BY SUM(Revenue) DESC) AS rnk
     FROM sales GROUP BY Country, Description)
   SELECT * FROM p WHERE rnk <= 3 ORDER BY Country, rnk;
   ```
6. ```python
   def check_quality(df):
       return {
           "customer_not_null": df["CustomerID"].notna().all(),
           "qty_positive": (df["Quantity"] > 0).all(),
           "price_positive": (df["UnitPrice"] > 0).all(),
           "revenue_ok": ((df["Quantity"] * df["UnitPrice"] - df["Revenue"]).abs() < 0.01).all(),
       }
   ```
7. Read `SELECT MAX(InvoiceDate) FROM target` (None on first run), filter the source DataFrame with `df[df["InvoiceDate"] > watermark]`, then insert. Run twice and confirm the second run loads 0 rows.
8. Decorate each function with `@task`, call them inside a `@flow` function; add `retries=2` to extract.
9. ```python
   df = spark.read.csv("retail_clean.csv", header=True, inferSchema=True)
   out = df.groupBy("Country", "Month").agg(F.sum("Revenue").alias("revenue"))
   out.write.mode("overwrite").partitionBy("Month").parquet("revenue_by_month")
   ```

</details>

---

## Interview questions

1. **What is the difference between ETL and ELT? Which is more common today and why?**
2. **Explain `ROW_NUMBER`, `RANK` and `DENSE_RANK`.**
3. **What is a star schema? What are facts and dimensions?**
4. **What does idempotent mean for a pipeline, and how do you achieve it?**
5. **OLTP vs OLAP — and why are warehouses columnar?**
6. **In Spark, what is lazy evaluation and what is a shuffle?**
7. **How would you find and remove duplicate rows, keeping the latest one?**
8. **What data quality checks would you add to a daily transactions pipeline?**
9. **Why use an orchestrator instead of cron?**

<details>
<summary>Model answers</summary>

1. ETL transforms before loading; ELT loads raw data then transforms inside the warehouse with SQL. ELT is more common now because cloud warehouses are cheap and fast, raw data is kept for re-processing, and analysts can own transformations (dbt).
2. All number rows within a window in order. `ROW_NUMBER` is always unique (1,2,3). `RANK` gives ties the same number and skips (1,1,3). `DENSE_RANK` gives ties the same number without gaps (1,1,2).
3. A design with a central fact table of measurable events (sales lines with quantity, revenue, foreign keys) surrounded by dimension tables describing context (customer, product, date). Simple joins, fast aggregates.
4. Running it twice gives the same result as once. Use upserts or merge on a key, delete-then-insert for a partition (e.g. one date), deterministic transforms, and avoid blind appends.
5. OLTP handles many small reads/writes for apps (row storage, normalised). OLAP handles large aggregate reads for analysis. Columnar storage reads only the columns a query needs and compresses well, so scans are much faster.
6. Transformations only build a plan; an action triggers execution, letting Spark optimise the whole plan. A shuffle moves data between partitions/machines (for `groupBy`, `join`), which is the main cost to minimise.
7. `ROW_NUMBER() OVER (PARTITION BY key ORDER BY updated_at DESC)` in a CTE, keep `rn = 1`. In pandas: sort by date, `drop_duplicates(subset=key, keep="last")`.
8. Row count within an expected range vs yesterday, no null ids/amounts, unique transaction ids, amounts within plausible bounds, valid dates (not in the future), referential integrity with the accounts table, and freshness (latest timestamp is today).
9. Dependencies between tasks, retries, backfills, logging and a UI showing what failed, alerts, and parameterised runs. Cron only starts commands at a time.

</details>

---

## Resources

**Watch**
- Krish Naik — `https://www.youtube.com/@krishnaik06` — search his channel for SQL and PySpark videos when a concept here is unclear.
- YouTube search: "SQL window functions explained" (from week 4) — rewatch before SQL interview drills.

**Read**
- PySpark getting started — `https://spark.apache.org/docs/latest/api/python/getting_started/index.html` — the official quickstart; follow it in Colab in week 24.
- Python for Data Analysis (Wes McKinney) — `https://wesmckinney.com/book/` — pandas side of ETL.
- Designing Machine Learning Systems (Chip Huyen) — `https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/` — chapters on data engineering for ML.
- Official homepages for tools in this guide: Apache Airflow `https://airflow.apache.org/`, Prefect docs `https://docs.prefect.io/`, DuckDB `https://duckdb.org/`, dbt docs `https://docs.getdbt.com/`, SQLite `https://www.sqlite.org/`.

**Do**
- LeetCode — Top SQL 50 — `https://leetcode.com/studyplan/top-sql-50/` — 2 problems every Friday from week 4 onwards.
- SQLBolt — `https://sqlbolt.com/` — quick refresher if basics feel rusty.
- Kaggle Learn — Intro to SQL and Advanced SQL — `https://www.kaggle.com/learn/intro-to-sql` — BigQuery-flavoured practice.
- DataTalksClub Data Engineering Zoomcamp (free) — `https://github.com/DataTalksClub/data-engineering-zoomcamp` — the full free course if you want to go deeper after the plan.
- Google Colab — `https://colab.research.google.com/` — where you run PySpark.

---

## Self-check

- [ ] I can explain the logical execution order of a SQL query.
- [ ] I can write running totals, LAG/LEAD, RANK and "latest row per key" queries without looking.
- [ ] I can explain ETL vs ELT and batch vs streaming.
- [ ] I can write an idempotent load with an upsert.
- [ ] I can draw a star schema for the retail data and explain SCD type 1 vs 2.
- [ ] I can say what an orchestrator does and write a small Prefect flow.
- [ ] I can run PySpark in Colab, and explain lazy evaluation, actions and shuffles.
- [ ] I know when to choose pandas, DuckDB or Spark.
- [ ] I can write data quality checks for completeness, uniqueness and validity.
- [ ] I solve 2 LeetCode SQL problems a week.
