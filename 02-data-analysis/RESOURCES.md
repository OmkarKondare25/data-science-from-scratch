# Part 2 — Python for data: study guide

This part turns Python into a data tool. You will use **NumPy** for fast numeric arrays, **pandas** for tables, **Matplotlib** and **Seaborn** for charts, **SQL** to query databases, and **Git** branches and pull requests to work like a team.

Employers care because roughly 80% of real data science and ML engineering work is getting, cleaning, joining and checking data. Every DS/ML interview includes a pandas or SQL exercise, and every team expects you to work through pull requests.

---

## Where it fits

| Plan week | Title | Mini project |
| --- | --- | --- |
| Week 3 | NumPy, pandas and charts | [Retail sales EDA notebook](practice/w03-retail-sales-eda/README.md) |
| Week 4 | SQL and Git workflow | [Mini warehouse in SQLite](practice/w04-sqlite-mini-warehouse/README.md) |

Course: Krish Naik's *Complete Data Science, ML, DL, NLP Bootcamp*, **Part 2 — Python for data** (Week 3). Week 4 is a market skill outside the course: every DS/ML interview tests SQL. Write your own summary in [notes.md](notes.md).

How to run the examples: activate the venv (`cd /d "D:\Data Science"` then `venv\Scripts\activate`) and paste them into a Jupyter notebook cell or a `.py` file. `numpy`, `pandas`, `matplotlib` and `seaborn` are already installed. The `# ->` comments show the output. Your venv has pandas 3.x; where pandas 2.x prints something slightly different (for example `object` instead of `str` for text columns) the note says so.

```mermaid
flowchart LR
    A["Raw data<br/>CSV, Excel, database"] --> B["Load<br/>pd.read_csv, read_excel, read_sql"]
    B --> C["Inspect<br/>shape, dtypes, isna"]
    C --> D["Clean<br/>filter, fix types, fill or drop"]
    D --> E["Transform<br/>new columns, groupby, merge, pivot"]
    E --> F["Visualise<br/>Matplotlib, Seaborn"]
    F --> G["Insights<br/>written conclusions"]
    D --> H["Save<br/>to_csv, to_sql"]
```

---

## Concepts

### 1. NumPy arrays, shapes, broadcasting and vectorised maths

**Plain English.** A NumPy **array** (`ndarray`) is a grid of numbers that all have the same type. Its **shape** says how many items along each dimension: `(5,)` is a row of 5, `(3, 4)` is 3 rows by 4 columns. Maths on arrays runs in fast compiled code over every element at once. That is **vectorisation**: no Python `for` loop, often 10–100 times faster. pandas, scikit-learn and PyTorch are all built on this idea.

**Broadcasting** is how NumPy combines arrays of different shapes: a single number, or a row, is "stretched" to match the bigger array without copying data.

**Analogy.** A Python loop is a cashier scanning items one by one; a vectorised operation is a scanner that reads the whole trolley at once.

```python
import numpy as np

prices = np.array([120.0, 80.0, 250.0, 40.0])
qty = np.array([2, 5, 1, 10])

print(prices.shape, prices.dtype)        # -> (4,) float64
print(prices * qty)                      # -> [240. 400. 250. 400.]
print((prices * qty).sum())              # -> 1290.0
print(prices * 1.18)                     # -> [141.6  94.4 295.   47.2]   (broadcast a scalar)
print(prices[prices > 100])              # -> [120. 250.]                 (boolean mask)
print(np.where(qty >= 5, "bulk", "single"))   # -> ['single' 'bulk' 'single' 'bulk']

sales = np.arange(12).reshape(3, 4)      # 3 stores x 4 quarters
print(sales)
# -> [[ 0  1  2  3]
# ->  [ 4  5  6  7]
# ->  [ 8  9 10 11]]
print(sales.shape, sales.sum(axis=0), sales.sum(axis=1))
# -> (3, 4) [12 15 18 21] [ 6 22 38]
print(sales[1, 2], sales[:, 0])          # -> 6 [0 4 8]

growth = np.array([1.0, 1.1, 1.2, 1.3])  # one factor per quarter, shape (4,)
print((sales * growth).round(1))         # broadcast (3, 4) * (4,)
# -> [[ 0.   1.1  2.4  3.9]
# ->  [ 4.   5.5  7.2  9.1]
# ->  [ 8.   9.9 12.  14.3]]

rng = np.random.default_rng(42)          # modern, reproducible random numbers
print(rng.normal(loc=0, scale=1, size=3).round(3))   # -> [ 0.305 -1.04   0.75 ]
```

`axis=0` means "down the rows" (one result per column); `axis=1` means "across the columns" (one result per row).

**Common mistakes**
- Using Python loops over arrays. If you write `for x in arr:`, look for a vectorised version.
- Shape mismatch: `(3, 4) * (3,)` fails. Reshape to `(3, 1)` with `arr[:, None]` to broadcast down columns.
- Integer arrays silently truncating: `np.array([1, 2]) / 2` is fine, but assigning `0.5` into an int array stores `0`.
- Using the old `np.random.seed` / `np.random.rand`. Prefer `rng = np.random.default_rng(seed)`.

### 2. pandas Series and DataFrame: select, filter, sort

**Plain English.** A **Series** is one labelled column. A **DataFrame** is a table: columns (each a Series) sharing a row **index** (the row labels). pandas adds names, mixed types, missing-value handling, dates, and file reading on top of NumPy.

Selecting:

| You want | Write |
| --- | --- |
| One column (Series) | `df["Country"]` |
| Several columns (DataFrame) | `df[["Country", "Revenue"]]` |
| Rows by label | `df.loc[row_labels, column_labels]` |
| Rows by position | `df.iloc[0:5, 0:3]` |
| Rows matching a condition | `df[df["Revenue"] > 100]` |
| Multiple conditions | `df[(a > 1) & (b == "UK")]` (brackets required; `&` and, `|` or, `~` not) |

**Analogy.** A DataFrame is an Excel sheet where every column has one data type and every row has a name.

```python
import pandas as pd

df = pd.DataFrame({
    "order_id": [1, 2, 3, 4, 5],
    "country": ["UK", "France", "UK", "Germany", "UK"],
    "qty": [3, 10, 1, 4, 6],
    "price": [2.5, 1.0, 12.0, 3.5, 2.0],
})
df["revenue"] = df["qty"] * df["price"]          # vectorised new column

print(df.shape)                                   # -> (5, 5)
print(df.head(2))
# ->    order_id country  qty  price  revenue
# -> 0         1      UK    3    2.5      7.5
# -> 1         2  France   10    1.0     10.0

uk_big = df[(df["country"] == "UK") & (df["revenue"] > 10)]
print(uk_big[["order_id", "revenue"]])
# ->    order_id  revenue
# -> 2         3     12.0
# -> 4         5     12.0

print(df.sort_values(["revenue", "order_id"], ascending=[False, True])["order_id"].tolist())
# -> [4, 3, 5, 2, 1]
print(df.loc[df["qty"] >= 4, "country"].unique().tolist())   # -> ['France', 'Germany', 'UK']
print(df["country"].value_counts().to_dict())       # -> {'UK': 3, 'France': 1, 'Germany': 1}
print(df.query("price < 3 and qty > 2")["order_id"].tolist())   # -> [1, 2, 5]
```

**Common mistakes**
- `df[df["a"] > 1 and df["b"] < 5]` raises "truth value of a Series is ambiguous". Use `&` and wrap each condition in brackets.
- Chained assignment: `df[df["qty"] > 5]["price"] = 0` does nothing (pandas 3 *Copy-on-Write*). Use `df.loc[df["qty"] > 5, "price"] = 0`.
- Forgetting that filtering returns a new DataFrame. Assign it: `df = df[mask]`.
- Confusing `.loc` (labels, end **included**) with `.iloc` (positions, end **excluded**).

### 3. groupby, merge/join, pivot_table

**Plain English.**

- **groupby** = *split-apply-combine*: split rows into groups, apply a calculation to each, combine the results. It is SQL's `GROUP BY`.
- **merge** joins two tables on a key column, like SQL `JOIN` or Excel `VLOOKUP`. `how="inner"` keeps only matches; `how="left"` keeps every row of the left table.
- **pivot_table** reshapes into a grid (rows × columns) with an aggregate in each cell: Excel's pivot table.

```mermaid
flowchart LR
    A["All rows"] -->|split by country| B1["UK rows"]
    A --> B2["France rows"]
    A --> B3["Germany rows"]
    B1 -->|apply sum| C1["UK: 31.5"]
    B2 -->|apply sum| C2["France: 10.0"]
    B3 -->|apply sum| C3["Germany: 14.0"]
    C1 --> D["combine into one table"]
    C2 --> D
    C3 --> D
```

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": [1, 2, 3, 4, 5],
    "customer_id": [10, 11, 10, 12, 13],
    "month": ["2024-01", "2024-01", "2024-02", "2024-02", "2024-02"],
    "revenue": [7.5, 10.0, 12.0, 14.0, 12.0],
})
customers = pd.DataFrame({
    "customer_id": [10, 11, 12],
    "country": ["UK", "France", "Germany"],
})

# groupby with named aggregation
summary = orders.groupby("customer_id").agg(
    orders=("order_id", "count"),
    revenue=("revenue", "sum"),
)
print(summary)
# ->              orders  revenue
# -> customer_id
# -> 10                2     19.5
# -> 11                1     10.0
# -> 12                1     14.0
# -> 13                1     12.0

inner = orders.merge(customers, on="customer_id", how="inner")
left = orders.merge(customers, on="customer_id", how="left")
print(len(inner), len(left))                       # -> 4 5
print(left.loc[left["country"].isna(), "customer_id"].tolist())   # -> [13]  (no match)

pivot = left.pivot_table(index="country", columns="month", values="revenue",
                         aggfunc="sum", fill_value=0)
print(pivot)
# -> month    2024-01  2024-02
# -> country
# -> France      10.0      0.0
# -> Germany      0.0     14.0
# -> UK           7.5     12.0
```

`merge(..., validate="many_to_one")` makes pandas raise an error if the right table unexpectedly has duplicate keys, which would silently multiply your rows. Use it.

**Common mistakes**
- Duplicate keys in the lookup table: a merge returns *more* rows than you started with. Always compare `len()` before and after.
- Forgetting `as_index=False` (or `.reset_index()`) after `groupby` when you want a normal table back.
- Counting with `"count"` (non-missing values) when you meant `"nunique"` (distinct values), or vice versa.
- Key columns with different types (`int` in one table, `str` in the other): the merge finds no matches.

### 4. Handling missing values and dtypes (dates!)

**Plain English.** Real data has gaps (`NaN` for numbers, `NaT` for dates, `None` / `<NA>`) and wrong types (numbers stored as text, dates as strings). Find them before analysing, then decide per column: **drop** the rows, **fill** with a sensible value, or **keep** and flag them. The right choice depends on why the data is missing.

Dates deserve special attention: convert with `pd.to_datetime`, then use the `.dt` accessor for parts (`.dt.year`, `.dt.month`, `.dt.day_name()`, `.dt.to_period("M")`).

```python
import numpy as np
import pandas as pd

raw = pd.DataFrame({
    "invoice": ["A1", "A2", "A3", "A4"],
    "date": ["2011-01-05", "2011-01-20", "not a date", "2011-02-03"],
    "amount": ["10.5", "7", "n/a", "12"],
    "customer_id": [101.0, np.nan, 103.0, 104.0],
})
print(raw.isna().sum().to_dict())
# -> {'invoice': 0, 'date': 0, 'amount': 0, 'customer_id': 1}

df = raw.copy()
df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")   # bad -> NaT
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")                   # bad -> NaN
print(df.isna().sum().to_dict())
# -> {'invoice': 0, 'date': 1, 'amount': 1, 'customer_id': 1}

df = df.dropna(subset=["customer_id"])                 # cannot use rows without a customer
df["customer_id"] = df["customer_id"].astype(int)      # safe now: no NaN left
df["amount"] = df["amount"].fillna(0)                  # business rule: missing amount = 0
df["month"] = df["date"].dt.to_period("M").astype(str)
print(df[["invoice", "amount", "customer_id", "month"]])
# ->   invoice  amount  customer_id    month
# -> 0      A1    10.5          101  2011-01
# -> 2      A3     0.0          103      NaN   (pandas 2.x prints NaT)
# -> 3      A4    12.0          104  2011-02
print(df["date"].dt.day_name().tolist())   # -> ['Wednesday', nan, 'Thursday']
```

Useful checks: `df.info()` (types and non-null counts), `df.describe()` (numeric summary), `df.dtypes`, `df.duplicated().sum()`.

**Common mistakes**
- Converting a column with `NaN` to `int`: `IntCastingNaNError`. Drop or fill first (or use the nullable `"Int64"` type).
- Ambiguous dates: `"03/04/2024"` could be 3 April or 4 March. Always pass `format=` (or `dayfirst=True` for Indian/UK formats).
- `fillna(0)` everywhere without thinking: a missing price is not a zero price.
- `df["col"].fillna(0, inplace=True)` no longer changes `df` in pandas 3. Write `df["col"] = df["col"].fillna(0)`.
- Monthly date ranges: use `freq="MS"` or `"ME"`; the old `"M"` alias for `date_range` is deprecated (it is still correct for `to_period("M")`).

### 5. Matplotlib basics: line, bar, histogram, scatter

**Plain English.** Matplotlib is Python's base plotting library. Use the object-oriented style: `fig, ax = plt.subplots()` creates a **figure** (the whole image) and **axes** (one plot area); you then call methods on `ax`.

Which chart when:

```mermaid
flowchart TD
    Q{"What do you want to show?"} -->|"change over time"| L["Line chart<br/>ax.plot"]
    Q -->|"compare categories"| B["Bar chart, sorted<br/>ax.bar / ax.barh"]
    Q -->|"spread of one number"| H["Histogram or box plot<br/>ax.hist / sns.boxplot"]
    Q -->|"relationship of two numbers"| S["Scatter plot<br/>ax.scatter"]
    Q -->|"a grid of values"| M["Heatmap<br/>sns.heatmap"]
```

```python
import matplotlib.pyplot as plt
import numpy as np

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
revenue = [120, 135, 128, 160, 172, 190]           # thousand GBP
rng = np.random.default_rng(0)
order_values = rng.gamma(shape=2.0, scale=150, size=500)
price = rng.uniform(1, 20, 100)
units = 200 - 8 * price + rng.normal(0, 15, 100)

fig, axes = plt.subplots(2, 2, figsize=(11, 7))

axes[0, 0].plot(months, revenue, marker="o")
axes[0, 0].set(title="Monthly revenue", xlabel="Month", ylabel="Revenue (thousand GBP)")

countries = ["UK", "Germany", "France", "EIRE"]
country_rev = [820, 95, 80, 70]
axes[0, 1].barh(countries[::-1], country_rev[::-1])    # largest at the top
axes[0, 1].set(title="Revenue by country", xlabel="Revenue (thousand GBP)")

axes[1, 0].hist(order_values, bins=30, edgecolor="white")
axes[1, 0].set(title="Order value distribution", xlabel="Order value (GBP)", ylabel="Orders")

axes[1, 1].scatter(price, units, alpha=0.6)
axes[1, 1].set(title="Higher price, fewer units", xlabel="Unit price (GBP)", ylabel="Units sold")

fig.tight_layout()
fig.savefig("matplotlib_basics.png", dpi=120)
plt.show()
# -> a 2 x 2 grid of charts, also saved as matplotlib_basics.png
```

Every chart needs: a title that states the message, axis labels **with units**, readable tick labels, and sorted bars when the order has no natural meaning.

**Common mistakes**
- Mixing `plt.title(...)` (state-based style) and `ax.set_title(...)` in the same figure. Pick the `ax` style.
- Labels cut off when saving: call `fig.tight_layout()` before `savefig`.
- Pie charts with many slices, 3D charts, dual y-axes: hard to read. Use sorted bars.
- Huge outliers squashing a histogram. Cap at a percentile and say so in the title.

### 6. Seaborn: distributions, box plots, heatmaps

**Plain English.** Seaborn sits on top of Matplotlib and works directly with DataFrames: you pass `data=df` and column names. It gives good-looking statistical charts in one line, and draws on a Matplotlib `ax`, so you can still set titles and labels the usual way.

- `sns.histplot` / `sns.kdeplot`: distribution of one variable.
- `sns.boxplot`: median, quartiles and outliers, compared across groups. The box spans the middle 50% of values (the *interquartile range*, IQR); the line is the median; dots are outliers.
- `sns.heatmap`: colour a 2D grid, such as a pivot table or a correlation matrix.
- `sns.barplot`, `sns.lineplot`, `sns.scatterplot` with `hue=` to colour by a category.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
rng = np.random.default_rng(1)
df = pd.DataFrame({
    "country": rng.choice(["UK", "Germany", "France"], size=600, p=[0.6, 0.2, 0.2]),
    "basket_value": rng.gamma(2.0, 120, size=600).round(2),
    "items": rng.integers(1, 30, size=600),
})
df["avg_item_price"] = (df["basket_value"] / df["items"]).round(2)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

sns.histplot(data=df, x="basket_value", hue="country", bins=30, element="step", ax=axes[0])
axes[0].set(title="Basket value by country", xlabel="Basket value (GBP)", ylabel="Orders")

sns.boxplot(data=df, x="country", y="basket_value", ax=axes[1])
axes[1].set(title="Basket value spread", xlabel="", ylabel="Basket value (GBP)")

corr = df[["basket_value", "items", "avg_item_price"]].corr().round(2)
sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1, ax=axes[2])
axes[2].set_title("Correlation matrix")

fig.tight_layout()
plt.show()
print(corr.loc["basket_value", "avg_item_price"] > 0)   # -> True
```

**Common mistakes**
- Passing whole Series and column names inconsistently. Prefer `data=df, x="col"`.
- A heatmap of raw values with very different scales: normalise or show one measure at a time.
- Using a rainbow colour map for ordered values. Use a single-hue map (`"Blues"`) for magnitude, a diverging one (`"coolwarm"`) for values around zero (like correlations).
- Reading correlation as causation.

### 7. SQL: SELECT, WHERE, ORDER BY, LIMIT

**Plain English.** SQL (Structured Query Language) asks questions of database tables. A query says *what* you want, and the database works out *how*. The clauses are written in one order but run in another, which explains most beginner errors:

```mermaid
flowchart LR
    A["FROM / JOIN"] --> B["WHERE"] --> C["GROUP BY"] --> D["HAVING"] --> E["SELECT<br/>and window functions"] --> F["ORDER BY"] --> G["LIMIT"]
```

So `WHERE` cannot use an alias defined in `SELECT`, but `ORDER BY` can.

All SQL examples below run against this tiny database. Run this once in Python to create it (`shop.db` in the current folder), then run any query with `pd.read_sql(query, conn)`:

```python
import sqlite3
import pandas as pd

conn = sqlite3.connect("shop.db")
pd.DataFrame({
    "customer_id": [1, 2, 3, 4],
    "name": ["Asha", "Ben", "Chen", "Dina"],
    "country": ["UK", "UK", "France", "Germany"],
}).to_sql("customers", conn, if_exists="replace", index=False)
pd.DataFrame({
    "order_id": [101, 102, 103, 104, 105, 106],
    "customer_id": [1, 2, 1, 3, 1, 2],
    "month": ["2024-01", "2024-01", "2024-02", "2024-02", "2024-03", "2024-03"],
    "amount": [120.0, 80.0, 60.0, 200.0, 90.0, 150.0],
}).to_sql("orders", conn, if_exists="replace", index=False)

query = """
SELECT order_id, amount
FROM orders
WHERE amount >= 90
ORDER BY amount DESC
LIMIT 3;
"""
print(pd.read_sql(query, conn))
# ->    order_id  amount
# -> 0       104   200.0
# -> 1       106   150.0
# -> 2       101   120.0
```

**Common mistakes**
- Text in double quotes. In SQL, `'UK'` (single quotes) is text; `"UK"` means a column name in most databases.
- `WHERE country = NULL` never matches. Use `IS NULL` / `IS NOT NULL`.
- `SELECT *` in production queries. Name the columns you need.
- Forgetting `ORDER BY` before `LIMIT`: "top 3" without ordering is just any 3 rows.

### 8. JOINs (inner, left) and GROUP BY / HAVING

**Plain English.** A **JOIN** combines rows from two tables that share a key. `INNER JOIN` keeps only rows with a match in both tables; `LEFT JOIN` keeps every row from the left table and fills `NULL` where the right side has no match (perfect for "customers with no orders"). **GROUP BY** collapses rows into one per group; **HAVING** filters those groups using aggregates.

```python
# continue with conn from section 7
q_inner = """
SELECT c.name, c.country, COUNT(o.order_id) AS orders, SUM(o.amount) AS revenue
FROM customers AS c
INNER JOIN orders AS o ON o.customer_id = c.customer_id
GROUP BY c.customer_id, c.name, c.country
HAVING SUM(o.amount) > 100
ORDER BY revenue DESC;
"""
print(pd.read_sql(q_inner, conn))
# ->    name country  orders  revenue
# -> 0  Asha      UK       3    270.0
# -> 1   Ben      UK       2    230.0
# -> 2  Chen  France       1    200.0

q_left = """
SELECT c.name, COUNT(o.order_id) AS orders
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id
GROUP BY c.customer_id, c.name
HAVING COUNT(o.order_id) = 0;
"""
print(pd.read_sql(q_left, conn))
# ->    name  orders
# -> 0  Dina       0
```

`COUNT(o.order_id)` counts non-null values, so Dina gets 0; `COUNT(*)` would count her one joined row and give 1.

**Common mistakes**
- Selecting a column that is neither grouped nor aggregated. SQLite allows it and returns an arbitrary value; PostgreSQL raises an error. Group by everything you select that is not aggregated.
- Filtering the right table of a `LEFT JOIN` in `WHERE` (for example `WHERE o.amount > 100`): it silently turns it into an inner join. Put that condition in the `ON` clause instead.
- Using `WHERE` for aggregate conditions. `WHERE SUM(...)` is invalid; use `HAVING`.
- Joining on non-unique keys and double-counting revenue.

### 9. Subqueries and CTEs (WITH …)

**Plain English.** A **subquery** is a query inside brackets inside another query. A **CTE** (Common Table Expression) gives that inner query a name with `WITH name AS (...)`, so you can read the logic top to bottom like steps in a recipe. CTEs are preferred in interviews and production code because they are readable and easy to test step by step.

```python
# continue with conn from section 7
q_sub = """
SELECT order_id, amount
FROM orders
WHERE amount > (SELECT AVG(amount) FROM orders)
ORDER BY amount DESC;
"""
print(pd.read_sql(q_sub, conn))
# ->    order_id  amount
# -> 0       104   200.0
# -> 1       106   150.0
# -> 2       101   120.0     (the average is 116.67)

q_cte = """
WITH per_customer AS (
    SELECT customer_id, SUM(amount) AS revenue
    FROM orders
    GROUP BY customer_id
)
SELECT c.name, p.revenue,
       ROUND(100.0 * p.revenue / (SELECT SUM(revenue) FROM per_customer), 1) AS share_pct
FROM per_customer AS p
JOIN customers AS c ON c.customer_id = p.customer_id
ORDER BY p.revenue DESC;
"""
print(pd.read_sql(q_cte, conn))
# ->    name  revenue  share_pct
# -> 0  Asha    270.0       38.6
# -> 1   Ben    230.0       32.9
# -> 2  Chen    200.0       28.6
```

**Common mistakes**
- Integer division: `100 * 3 / 7` gives `42` in many databases. Write `100.0 *`.
- A subquery that returns several rows where one value is expected (`= (SELECT ...)`). Use `IN (SELECT ...)` or make sure it returns one value.
- Very deep nested subqueries. Rewrite as a chain of CTEs.

### 10. Window functions: ROW_NUMBER, RANK, LAG, running totals

**Plain English.** A **window function** calculates over a set of related rows (the *window*) but, unlike `GROUP BY`, keeps every row. Syntax: `FUNCTION() OVER (PARTITION BY ... ORDER BY ...)`.

- `PARTITION BY` splits rows into groups (each group gets its own calculation); leave it out to use all rows.
- `ORDER BY` inside `OVER` sets the order for ranking, `LAG` and running totals.
- `ROW_NUMBER()` 1, 2, 3, 4 (no ties); `RANK()` 1, 2, 2, 4 (ties share, then a gap); `DENSE_RANK()` 1, 2, 2, 3 (no gap).
- `LAG(x)` is the previous row's value; `LEAD(x)` the next one.
- `SUM(x) OVER (ORDER BY ...)` is a running total.

**Analogy.** `GROUP BY` writes a summary report and throws the details away; a window function writes the summary in the margin next to each detail row.

```python
# continue with conn from section 7
q_win = """
WITH monthly AS (
    SELECT month, SUM(amount) AS revenue
    FROM orders
    GROUP BY month
)
SELECT month,
       revenue,
       LAG(revenue) OVER (ORDER BY month)                    AS prev_revenue,
       revenue - LAG(revenue) OVER (ORDER BY month)          AS change,
       SUM(revenue) OVER (ORDER BY month)                    AS running_total
FROM monthly
ORDER BY month;
"""
print(pd.read_sql(q_win, conn))
# ->      month  revenue  prev_revenue  change  running_total
# -> 0  2024-01    200.0           NaN     NaN          200.0
# -> 1  2024-02    260.0         200.0    60.0          460.0
# -> 2  2024-03    240.0         260.0   -20.0          700.0

q_rank = """
SELECT customer_id, order_id, amount,
       ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC) AS rn
FROM orders
ORDER BY customer_id, rn;
"""
print(pd.read_sql(q_rank, conn))
# ->    customer_id  order_id  amount  rn
# -> 0            1       101   120.0   1
# -> 1            1       105    90.0   2
# -> 2            1       103    60.0   3
# -> 3            2       106   150.0   1
# -> 4            2       102    80.0   2
# -> 5            3       104   200.0   1
```

"Top N per group" pattern: compute `ROW_NUMBER()` or `RANK()` in a CTE, then `WHERE rn <= N` in the outer query. You cannot filter on a window function in the same query's `WHERE`, because `WHERE` runs first.

pandas equivalents: `groupby(...).rank(method="min", ascending=False)` for `RANK`, `.shift(1)` for `LAG`, `.cumsum()` for running totals.

**Common mistakes**
- Filtering a window result in the same `WHERE`. Use a CTE.
- Forgetting `ORDER BY` inside `OVER` for `LAG` or running totals: the order is undefined.
- Using `ROW_NUMBER` when ties should share a rank (use `RANK` or `DENSE_RANK`).
- Window functions need SQLite 3.25 or newer. The SQLite inside Python 3.12 is fine.

### 11. SQLite from Python (sqlite3, pandas.read_sql)

**Plain English.** SQLite is a full SQL database stored in one file, with no server to install. Python's built-in `sqlite3` module talks to it. pandas bridges the two worlds: `df.to_sql("table", conn)` writes a DataFrame into a table, and `pd.read_sql(query, conn)` returns a query result as a DataFrame.

Use **parameters** (`?` placeholders) whenever a value comes from outside your code. Never paste user input into SQL with f-strings: that allows *SQL injection* (an attacker turning your query into theirs).

```python
import sqlite3
import pandas as pd

with sqlite3.connect("shop.db") as conn:        # same file as section 7
    rows = conn.execute(
        "SELECT name FROM customers WHERE country = ? ORDER BY name", ("UK",)
    ).fetchall()
    print(rows)                                   # -> [('Asha',), ('Ben',)]

    big = pd.read_sql("SELECT * FROM orders WHERE amount > ?", conn, params=(100,))
    print(big["order_id"].tolist())               # -> [101, 104, 106]

    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type = 'table'", conn)
    print(sorted(tables["name"]))                 # -> ['customers', 'orders']
```

`with sqlite3.connect(...)` commits changes at the end of the block (or rolls back on error). It does not close the connection; call `conn.close()` if the script keeps running.

**Common mistakes**
- `to_sql(..., if_exists="append")` in a script you re-run: duplicate rows every time. Use `"replace"` for full reloads.
- `database is locked`: another program (a DB viewer) has the file open.
- Building SQL with f-strings from user input. Use `?` parameters.
- Committing `.db` files to git. They are binary and can be large; add `*.db` to `.gitignore`.

### 12. Git branches, merge and pull requests

**Plain English.** Git records snapshots (*commits*) of your project. A **branch** is a movable pointer to a line of commits: you create one to work on a change without touching `main`. When the work is ready, you **merge** it back. On GitHub, a **pull request (PR)** is a page that proposes merging your branch, shows the diff (what changed), and lets others review, comment and run automated checks before anyone clicks **Merge**.

**Analogy.** `main` is the published book. A branch is your draft chapter. A pull request is handing the draft to an editor; merging is printing it in the next edition.

```mermaid
gitGraph
    commit id: "initial"
    commit id: "week 3"
    branch feature-sql
    checkout feature-sql
    commit id: "add queries"
    commit id: "add checks"
    checkout main
    merge feature-sql
    commit id: "week 5"
```

The everyday workflow (Windows cmd, inside `D:\Data Science`):

```bat
git switch main                 :: start from main
git pull                        :: get the latest main from GitHub
git switch -c feature-sql       :: create a branch and move to it
:: ... edit files ...
git status                      :: what changed?
git diff                        :: the exact line changes
git add path\to\files           :: stage
git commit -m "Add SQL queries" :: snapshot
git push -u origin feature-sql  :: publish the branch
:: on github.com: Compare & pull request -> review -> Merge pull request
git switch main
git pull                        :: bring the merge down
git branch -d feature-sql       :: delete the finished branch
```

Merge types you will meet: a **fast-forward** (main had no new commits, so its pointer simply moves forward), a **merge commit** (both sides moved; Git records a commit with two parents), and **squash merge** (GitHub option: all branch commits become one commit on main). A **merge conflict** happens when both sides changed the same lines; Git marks them with `<<<<<<<`, `=======`, `>>>>>>>` and you edit the file to keep the right version, then `git add` and `git commit`.

**Common mistakes**
- Working directly on `main`. Create a branch first; if you forgot, `git switch -c new-branch` moves your uncommitted changes onto a new branch.
- Huge PRs mixing many changes. One topic per branch keeps reviews easy.
- Committing data, `.env` files or model files. Check `git status` before every commit; the repo `.gitignore` already covers most of them.
- Deleting a branch before its PR is merged. `git branch -d` protects you; `-D` does not.
- Commit messages like "update". Say what and why: "Add LAG-based month-over-month growth query".

---

## Cheat sheet

| Task | Code |
| --- | --- |
| Create arrays | `np.array([...])`, `np.arange(n)`, `np.zeros((r, c))`, `rng = np.random.default_rng(42)` |
| Shape and reshape | `a.shape`, `a.reshape(3, 4)`, `a[:, None]` |
| Aggregate on an axis | `a.sum(axis=0)` (per column), `a.mean(axis=1)` (per row) |
| Vectorised if/else | `np.where(cond, a, b)` |
| Read data | `pd.read_csv(p, dtype={...}, parse_dates=[...])`, `pd.read_excel(p)`, `pd.read_sql(q, conn)` |
| Inspect | `df.shape`, `df.info()`, `df.describe()`, `df.head()`, `df.isna().sum()`, `df.duplicated().sum()` |
| Select | `df["c"]`, `df[["a", "b"]]`, `df.loc[mask, "c"]`, `df.iloc[:5, :3]` |
| Filter | `df[(df["a"] > 1) & (df["b"] == "x")]`, `df.query("a > 1")`, `df[df["c"].isin([...])]` |
| Sort | `df.sort_values(["a", "b"], ascending=[False, True])` |
| New column | `df["r"] = df["q"] * df["p"]`, `df.assign(r=...)` |
| Types | `astype(int)`, `pd.to_numeric(s, errors="coerce")`, `pd.to_datetime(s, format=...)` |
| Dates | `s.dt.year`, `s.dt.month`, `s.dt.day_name()`, `s.dt.to_period("M")` |
| Missing | `dropna(subset=[...])`, `s.fillna(v)`, `s.isna()` |
| Group | `df.groupby("k").agg(total=("v", "sum"), n=("id", "nunique"))` |
| Join | `a.merge(b, on="k", how="left", validate="many_to_one")` |
| Pivot | `df.pivot_table(index=, columns=, values=, aggfunc="sum", fill_value=0)` |
| Count values | `s.value_counts()`, `s.nunique()` |
| Save | `df.to_csv(p, index=False)`, `df.to_sql("t", conn, if_exists="replace", index=False)` |
| Matplotlib | `fig, ax = plt.subplots(figsize=(w, h))`, `ax.plot/bar/barh/hist/scatter`, `ax.set(title=, xlabel=, ylabel=)`, `fig.savefig(p)` |
| Seaborn | `sns.histplot`, `sns.boxplot`, `sns.heatmap(annot=True)`, `sns.barplot`, `hue=` |
| SQL skeleton | `SELECT ... FROM ... JOIN ... ON ... WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT n` |
| SQL CTE | `WITH t AS (SELECT ...) SELECT ... FROM t` |
| SQL window | `RANK() OVER (PARTITION BY g ORDER BY v DESC)`, `LAG(v) OVER (ORDER BY d)`, `SUM(v) OVER (ORDER BY d)` |
| sqlite3 | `conn = sqlite3.connect("x.db")`, `conn.execute(sql, params).fetchall()` |
| Git branch | `git switch -c name`, `git push -u origin name`, `git switch main`, `git pull`, `git branch -d name` |

---

## Practice exercises

Graded from easy to hard. For pandas exercises, use the small `df` / `orders` frames from the concept sections, or the Week 3 retail data.

**1. Array basics (easy).** Create an array of the numbers 1 to 12, reshape it to 3 × 4, and print the sum of each row and the mean of each column.
*Hint:* `np.arange(1, 13).reshape(3, 4)`, then `axis=1` and `axis=0`.

<details><summary>Answer</summary>

```python
import numpy as np
a = np.arange(1, 13).reshape(3, 4)
print(a.sum(axis=1))    # [10 26 42]
print(a.mean(axis=0))   # [5. 6. 7. 8.]
```
</details>

**2. Normalise without a loop (easy).** Given `x = np.array([10, 20, 30, 40])`, scale it to the range 0–1 (min-max scaling) using broadcasting.
*Hint:* `(x - min) / (max - min)`.

<details><summary>Answer</summary>

```python
import numpy as np
x = np.array([10, 20, 30, 40])
print((x - x.min()) / (x.max() - x.min()))   # [0.  0.333 0.667 1. ] (approximately)
```
</details>

**3. Filter and sort (easy).** From the retail data, list the 5 most expensive distinct products (`Description`, `UnitPrice`) sold in Germany.
*Hint:* filter on `Country`, `drop_duplicates("Description")`, `sort_values`.

<details><summary>Answer</summary>

```python
top = (df[df["Country"] == "Germany"][["Description", "UnitPrice"]]
         .sort_values("UnitPrice", ascending=False)
         .drop_duplicates("Description")
         .head(5))
print(top)
```
</details>

**4. Clean a messy column (easy-medium).** `s = pd.Series(["1,200", "350", "n/a", " 75 ", None])`. Turn it into floats, with invalid values as `NaN`, then report how many are missing and the total of the rest.
*Hint:* `.str.replace(",", "")`, `.str.strip()`, `pd.to_numeric(..., errors="coerce")`.

<details><summary>Answer</summary>

```python
import pandas as pd
s = pd.Series(["1,200", "350", "n/a", " 75 ", None])
clean = pd.to_numeric(s.str.replace(",", "").str.strip(), errors="coerce")
print(clean.isna().sum(), clean.sum())   # 2 1625.0
```
</details>

**5. groupby + merge (medium).** Using `orders` and `customers` from section 3, compute revenue per country, keeping customers with unknown country as `"Unknown"`.
*Hint:* left merge, `fillna("Unknown")`, then `groupby`.

<details><summary>Answer</summary>

```python
out = (orders.merge(customers, on="customer_id", how="left")
             .assign(country=lambda d: d["country"].fillna("Unknown"))
             .groupby("country", as_index=False)["revenue"].sum()
             .sort_values("revenue", ascending=False))
print(out)   # UK 19.5, Germany 14.0, Unknown 12.0, France 10.0
```
</details>

**6. Pivot and heatmap (medium).** From the retail data, build a pivot of revenue with countries as rows (top 5 by revenue only) and month as columns, then draw it as a Seaborn heatmap with a title and colour-bar label.
*Hint:* find the top 5 countries first, filter with `.isin()`, then `pivot_table`.

<details><summary>Answer</summary>

```python
import seaborn as sns, matplotlib.pyplot as plt
top5 = df.groupby("Country")["Revenue"].sum().nlargest(5).index
grid = (df[df["Country"].isin(top5)]
          .pivot_table(index="Country", columns="Month", values="Revenue",
                       aggfunc="sum", fill_value=0))
fig, ax = plt.subplots(figsize=(12, 4))
sns.heatmap(grid / 1000, cmap="Blues", ax=ax, cbar_kws={"label": "Revenue (thousand GBP)"})
ax.set(title="Monthly revenue, top 5 countries", xlabel="Month", ylabel="")
plt.show()
```
</details>

**7. SQL: second-highest (medium).** Using `shop.db`, return the second-highest order amount. Write it twice: once with a subquery, once with a window function.
*Hint:* `MAX(amount) WHERE amount < (SELECT MAX(...))`; or `DENSE_RANK() ... = 2`.

<details><summary>Answer</summary>

```sql
SELECT MAX(amount) AS second_highest
FROM orders
WHERE amount < (SELECT MAX(amount) FROM orders);

WITH ranked AS (
    SELECT amount, DENSE_RANK() OVER (ORDER BY amount DESC) AS r
    FROM orders
)
SELECT DISTINCT amount AS second_highest FROM ranked WHERE r = 2;
-- both return 150.0
```
</details>

**8. SQL: first order per customer (medium-hard).** Return each customer's name and their first order's month and amount.
*Hint:* `ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY month, order_id)` in a CTE, keep `rn = 1`, join customers.

<details><summary>Answer</summary>

```sql
WITH ordered AS (
    SELECT o.*, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY month, order_id) AS rn
    FROM orders AS o
)
SELECT c.name, x.month, x.amount
FROM ordered AS x
JOIN customers AS c ON c.customer_id = x.customer_id
WHERE x.rn = 1
ORDER BY c.name;
-- Asha 2024-01 120.0 / Ben 2024-01 80.0 / Chen 2024-02 200.0
```
</details>

**9. SQL and pandas agree (hard).** Compute month-over-month growth % per country in SQL with `LAG ... OVER (PARTITION BY country ORDER BY month)` on the Week 4 `retail.db`, then reproduce it in pandas with `groupby("Country")["revenue"].shift(1)` and assert the two frames are equal.
*Hint:* aggregate to country-month first (CTE in SQL, `groupby` in pandas); sort both the same way before comparing with `pd.testing.assert_frame_equal(..., check_dtype=False, atol=0.01)`.

<details><summary>Answer</summary>

```python
sql = """
WITH cm AS (
    SELECT Country, Month, SUM(Revenue) AS revenue
    FROM sales GROUP BY Country, Month
)
SELECT Country, Month, ROUND(revenue, 2) AS revenue,
       ROUND(100.0 * (revenue - LAG(revenue) OVER w) / LAG(revenue) OVER w, 1) AS growth_pct
FROM cm
WINDOW w AS (PARTITION BY Country ORDER BY Month)
ORDER BY Country, Month;
"""
a = pd.read_sql(sql, conn)
cm = (df.groupby(["Country", "Month"], as_index=False)["Revenue"].sum()
        .rename(columns={"Revenue": "revenue"}).sort_values(["Country", "Month"]))
prev = cm.groupby("Country")["revenue"].shift(1)
cm["growth_pct"] = ((cm["revenue"] - prev) / prev * 100).round(1)
cm["revenue"] = cm["revenue"].round(2)
pd.testing.assert_frame_equal(a, cm.reset_index(drop=True), check_dtype=False, atol=0.01)
print("match")
```
(The named `WINDOW w AS (...)` clause works in SQLite 3.28+; otherwise repeat the `OVER (...)` text.)
</details>

**10. Git conflict drill (hard).** In a scratch folder: `git init`, commit a file `notes.txt` with one line, create branch `a` and change the line, switch back to `main` and change the same line differently, commit, then `git merge a`. Resolve the conflict.
*Hint:* open the file, keep the text you want, delete the `<<<<<<<`, `=======`, `>>>>>>>` markers, then `git add notes.txt` and `git commit`.

<details><summary>Answer</summary>

```bat
mkdir C:\temp\gitdrill && cd /d C:\temp\gitdrill
git init
echo version one> notes.txt
git add notes.txt && git commit -m "first"
git switch -c a
echo version from branch a> notes.txt
git commit -am "change on a"
git switch main
echo version from main> notes.txt
git commit -am "change on main"
git merge a
:: CONFLICT (content): Merge conflict in notes.txt
:: edit notes.txt to the final text, remove the markers, then:
git add notes.txt
git commit -m "Merge branch a, keep combined wording"
git log --oneline --graph
```
(If your default branch is called `master`, use that instead of `main`.)
</details>

---

## Interview questions

**1. Why is NumPy faster than Python lists for maths?**
<details><summary>Model answer</summary>
NumPy arrays store one data type in a contiguous block of memory, and operations run as compiled C loops over the whole array (vectorisation). Python lists hold pointers to separate objects of any type, and a Python loop pays interpreter overhead on every element. Broadcasting also avoids making temporary copies.
</details>

**2. What is the difference between `loc` and `iloc`?**
<details><summary>Model answer</summary>
`loc` selects by labels (index labels and column names) and includes the end of a slice; it also accepts boolean masks. `iloc` selects by integer position and excludes the end of a slice, like Python lists. Use `loc` for conditional selection and assignment: `df.loc[mask, "col"] = value`.
</details>

**3. How do you handle missing values?**
<details><summary>Model answer</summary>
First measure them (`isna().sum()`) and ask why they are missing. Then per column: drop rows if the field is essential and few are missing; fill with a domain value, median or mode if reasonable; add an "is_missing" flag when missingness itself is informative; or use models that handle NaN. Never fill blindly, and fit any imputation on training data only to avoid leakage.
</details>

**4. Explain `merge` types and a common bug.**
<details><summary>Model answer</summary>
Inner keeps matching keys only; left keeps all left rows (NaN where no match); right is the mirror; outer keeps everything. The classic bug is duplicate keys in the lookup table, which multiplies rows and inflates sums. Check row counts before and after, and use `validate="many_to_one"`.
</details>

**5. `WHERE` vs `HAVING`?**
<details><summary>Model answer</summary>
`WHERE` filters individual rows before grouping and cannot use aggregates. `HAVING` filters groups after `GROUP BY` and can use aggregates such as `SUM` or `COUNT`. Filter as much as possible in `WHERE` for performance.
</details>

**6. `ROW_NUMBER`, `RANK` and `DENSE_RANK`: what is the difference?**
<details><summary>Model answer</summary>
All number rows within a window order. `ROW_NUMBER` gives unique consecutive numbers even for ties (1, 2, 3, 4). `RANK` gives ties the same rank and then skips (1, 2, 2, 4). `DENSE_RANK` gives ties the same rank without gaps (1, 2, 2, 3). Use `ROW_NUMBER` for "exactly one row per group" and `RANK` / `DENSE_RANK` when ties should be treated equally.
</details>

**7. How would you compute month-over-month growth in SQL and in pandas?**
<details><summary>Model answer</summary>
Aggregate to one row per month first. In SQL: `100.0 * (revenue - LAG(revenue) OVER (ORDER BY month)) / LAG(revenue) OVER (ORDER BY month)`, adding `PARTITION BY` for per-group growth. In pandas: sort by month, then `s.pct_change() * 100` or `(s - s.shift(1)) / s.shift(1) * 100`, with `groupby(...).shift` for groups. The first period is null by definition.
</details>

**8. What is a CTE and why use it?**
<details><summary>Model answer</summary>
A Common Table Expression (`WITH name AS (...)`) is a named temporary result used within one query. It makes complex queries readable as a series of steps, lets you reference the same intermediate result more than once, and is needed for patterns like filtering on window function results. Some databases also support recursive CTEs for hierarchies.
</details>

**9. What chart would you use for a distribution, a comparison across categories, a trend and a relationship?**
<details><summary>Model answer</summary>
Distribution: histogram or box plot. Category comparison: sorted bar chart (horizontal if labels are long). Trend over time: line chart. Relationship between two numeric variables: scatter plot, maybe with a trend line. Grid of values or correlations: heatmap. Always title the message and label axes with units.
</details>

**10. Describe your Git workflow for a new feature.**
<details><summary>Model answer</summary>
Update `main` (`git pull`), create a branch (`git switch -c feature-x`), make small focused commits with clear messages, push with `git push -u origin feature-x`, open a pull request describing what changed and how to test it, address review comments and CI failures, then merge (often squash) and delete the branch. Pull `main` again before starting the next piece of work. Never commit secrets or data.
</details>

---

## Resources

### Watch
- **Krish Naik's course, Part 2 — Python for data** (Udemy) — main video path for Week 3.
- **Corey Schafer — pandas series.** Search YouTube for *Corey Schafer pandas tutorial*, or open his channel: <https://www.youtube.com/@coreyms>. Use it alongside the Week 3 videos for loading, filtering, grouping and dates.
- **SQL window functions explained.** Search YouTube for *SQL window functions explained* and pick a recent, well-rated video (around 15–30 minutes). Watch before Week 4 Step 2.
- **Krish Naik's YouTube channel**: <https://www.youtube.com/@krishnaik06> — extra EDA project walkthroughs.

### Read
- **NumPy quickstart**: <https://numpy.org/doc/stable/user/quickstart.html> — arrays, shapes, indexing and broadcasting from the source. Read at the start of Week 3.
- **pandas — 10 minutes to pandas**: <https://pandas.pydata.org/docs/user_guide/10min.html> — a fast tour of every core operation; keep it open while doing the EDA project.
- **Free book: Python for Data Analysis (Wes McKinney)**: <https://wesmckinney.com/book/> — pandas explained by its creator. Use chapters on data cleaning, `groupby` and time series as a reference.
- **pandas user guide** (docs home): <https://pandas.pydata.org/docs/> — look up any function and its parameters.
- **Matplotlib** docs: <https://matplotlib.org/> and **Seaborn** docs: <https://seaborn.pydata.org/> — galleries of example charts with code.
- **SQLite** docs: <https://www.sqlite.org/docs.html> — SQL syntax and window functions as SQLite implements them.

### Do
- **Kaggle Learn — Pandas**: <https://www.kaggle.com/learn/pandas> — short exercises; finish it in Week 3.
- **Kaggle Learn — Data visualization**: <https://www.kaggle.com/learn/data-visualization> — Seaborn practice with feedback.
- **SQLBolt — interactive SQL lessons**: <https://sqlbolt.com/> — start of Week 4; covers `SELECT` to `GROUP BY` in the browser.
- **Kaggle Learn — Intro to SQL and Advanced SQL**: <https://www.kaggle.com/learn/intro-to-sql> — then continue to Advanced SQL for joins and window functions.
- **LeetCode — Top SQL 50**: <https://leetcode.com/studyplan/top-sql-50/> — do 2 problems a day from Week 4 onwards; it is the closest thing to interview SQL rounds.
- **Learn Git Branching (visual)**: <https://learngitbranching.js.org/> — interactive branching and merging; do the "Introduction Sequence" before Week 4 Step 5.
- **Mini project, Week 3**: [Retail sales EDA notebook](practice/w03-retail-sales-eda/README.md).
- **Mini project, Week 4**: [Mini warehouse in SQLite](practice/w04-sqlite-mini-warehouse/README.md).

Log every doubt you hit, with its answer, in `D:\Data Science\MY_NOTES.md`.

---

## Self-check

Week 3

- [ ] I can create NumPy arrays, explain shape and `axis`, and replace a loop with vectorised maths and broadcasting.
- [ ] I can load CSV and Excel files into pandas with the right dtypes and dates.
- [ ] I can select with `[]`, `loc` and `iloc`, filter with combined conditions, and sort by several columns.
- [ ] I can use `groupby` with named aggregation, `merge` (inner and left) and `pivot_table`, and check row counts after a merge.
- [ ] I can find and handle missing values and convert text to numbers and dates with `errors="coerce"`.
- [ ] I can make line, bar, histogram and scatter charts with Matplotlib, with titles and labelled axes.
- [ ] I can make Seaborn histograms, box plots and heatmaps, and explain what a box plot shows.
- [ ] I finished the retail EDA notebook, saved `retail_clean.csv`, and wrote 5 insights.

Week 4

- [ ] I can write `SELECT ... WHERE ... ORDER BY ... LIMIT` queries and explain SQL's logical execution order.
- [ ] I can use inner and left joins, `GROUP BY` and `HAVING`, and find rows with no match.
- [ ] I can write subqueries and CTEs.
- [ ] I can use `ROW_NUMBER`, `RANK`, `LAG` and running totals, and solve "top N per group".
- [ ] I can load a DataFrame into SQLite with `to_sql`, query it with `read_sql`, and use `?` parameters.
- [ ] I can create a branch, push it, open a pull request, merge it, and resolve a simple merge conflict.
- [ ] I finished the SQLite mini warehouse, and my SQL and pandas numbers match.
