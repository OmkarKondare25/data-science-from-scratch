# Week 3 mini project — Retail sales EDA notebook

You will explore a real online retailer's transactions (about 540,000 rows, December 2010 to December 2011) in a Jupyter notebook. You will load it, clean it, add revenue, answer four business questions, draw five clear charts, and finish with five written insights.

**EDA** means *exploratory data analysis*: looking at data with summaries and charts to understand it before modelling. A clean, well-written EDA notebook is the most common first portfolio piece for analysts and data scientists, because it shows you can turn messy data into decisions.

This project also produces a file that later weeks depend on: `data/retail_clean.csv`. Week 4 loads it into SQLite, and later projects reuse that database. Keep the column names exactly as given here.

**A taste of the final output:**

```text
Revenue by month (GBP)
Month
2010-12     572,714
2011-01     569,445
...
2011-11   1,161,817   <- peak, run-up to Christmas
2011-12     518,193   <- only 9 days of data

Customers: 4,338   Repeat: 2,845 (65.6%)   One-time: 1,493 (34.4%)
```

plus five charts (monthly revenue line, top products, top countries, order value histogram, weekday-by-hour heatmap) and a markdown cell like:

> 1. Revenue roughly doubles from September to November: stock and staff should be planned for Q4.

| | |
| --- | --- |
| Skills practised | pandas: `read_excel`, `info`, `isna`, boolean filtering, `.str` methods, `astype`, `to_datetime` / `.dt`, `groupby` + `agg`, `pivot_table`, `nunique`, `to_csv`; NumPy `where`; Matplotlib and Seaborn charts; writing insights |
| Time | About 4 hours (Saturday 3 h + Sunday 1 h) |
| Tools | Jupyter notebook in VS Code, `pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl` |

---

## Setup

### 1. Activate the venv and install what is missing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install openpyxl
```

`pandas`, `numpy`, `matplotlib`, `seaborn`, `jupyter` and `ipykernel` are already in your venv (they are in the repo's `requirements.txt`). `openpyxl` is new: pandas needs it to read `.xlsx` files. If you want to record it, add `openpyxl` to `D:\Data Science\requirements.txt` (or run `pip freeze > requirements.txt` if you prefer exact versions).

### 2. Create the folders

```bat
cd 02-data-analysis\practice\w03-retail-sales-eda
mkdir data
mkdir charts
```

### 3. Download the dataset

1. Open <https://archive.ics.uci.edu/dataset/352/online+retail> in your browser.
2. Click the **DOWNLOAD** button near the top right of the page. You get a zip file (about 23 MB), named something like `online+retail.zip`.
3. Open the zip (double-click it in File Explorer) and copy **`Online Retail.xlsx`** into
   `D:\Data Science\02-data-analysis\practice\w03-retail-sales-eda\data\`.
4. Keep the file name exactly `Online Retail.xlsx` (with the space).

The repo's `.gitignore` ignores `data/`, `*.xlsx` and `*.csv`, so the dataset never goes to GitHub. If you move to another laptop, download it again from the same page.

What the columns mean (from the UCI page):

| Column | Meaning |
| --- | --- |
| `InvoiceNo` | Invoice number. Starts with `C` if the invoice was cancelled. |
| `StockCode` | Product code |
| `Description` | Product name |
| `Quantity` | Units on this line |
| `InvoiceDate` | Date and time of the invoice |
| `UnitPrice` | Price per unit in pounds sterling (GBP) |
| `CustomerID` | 5-digit customer number (sometimes missing) |
| `Country` | Customer's country |

### 4. Create the notebook

In VS Code: open the folder `D:\Data Science` (File > Open Folder), then press `Ctrl+Shift+P`, type **Create: New Jupyter Notebook**, press Enter. Save it (`Ctrl+S`) as
`02-data-analysis\practice\w03-retail-sales-eda\retail_sales_eda.ipynb`.

Click **Select Kernel** (top right of the notebook) > **Python Environments** > pick the one in `D:\Data Science\venv` (Python 3.12.3). If VS Code asks to install the Jupyter or Python extension, accept.

A notebook is made of **cells**. A *code cell* runs Python (`Shift+Enter` runs it and moves on). A *markdown cell* holds formatted text. Variables survive between cells, which makes notebooks good for exploring, but it also means running cells out of order can confuse you. When in doubt: **Restart** (top toolbar) and **Run All**.

Folder structure you are building:

```text
02-data-analysis/practice/w03-retail-sales-eda/
├── README.md                  <- this tutorial
├── retail_sales_eda.ipynb     <- your notebook
├── charts/                    <- PNGs saved by the notebook
└── data/                      <- git-ignored
    ├── Online Retail.xlsx     <- downloaded
    ├── online_retail_raw.pkl  <- fast cache (created in Step 1)
    └── retail_clean.csv       <- created in Step 3, used by Week 4
```

---

## Step 1 — Load the data and check shape, dtypes and missing values

**What and why.** Before any analysis, find out what you actually have: how many rows and columns (**shape**), what type each column is (**dtype**: integer, float, text, datetime), and how much is missing. Most wrong conclusions come from skipping this.

Add a **markdown cell** at the top:

```markdown
# Online Retail: exploratory data analysis
UK-based online gift retailer, Dec 2010 - Dec 2011. Source: UCI Machine Learning Repository.
Goal: understand revenue over time, best products and markets, and customer loyalty.
```

**Code cell 1: imports and paths**

```python
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path("data")
CHART_DIR = Path("charts")
RAW_XLSX = DATA_DIR / "Online Retail.xlsx"
RAW_CACHE = DATA_DIR / "online_retail_raw.pkl"
CLEAN_CSV = DATA_DIR / "retail_clean.csv"

pd.set_option("display.float_format", "{:,.2f}".format)
sns.set_theme(style="whitegrid")
print("pandas", pd.__version__)
```

`Path("data")` is relative to the notebook's folder, because VS Code starts the notebook there.

**Code cell 2: load (slow the first time, fast after)**

Reading a 540,000-row Excel file takes one to three minutes. So you read it once and save a **pickle** (Python's fast binary format) to load in seconds next time.

```python
if RAW_CACHE.exists():
    raw = pd.read_pickle(RAW_CACHE)
    print("Loaded cache")
else:
    raw = pd.read_excel(RAW_XLSX, engine="openpyxl")
    raw.to_pickle(RAW_CACHE)
    print("Read Excel and saved cache")

raw.head()
```

**Code cell 3: shape, dtypes, missing values**

```python
print("Shape:", raw.shape)
print()
raw.info()
print()
missing = raw.isna().sum()
print(pd.DataFrame({"missing": missing, "pct": (missing / len(raw) * 100).round(2)}))
```

**You should see something like:**

```text
Shape: (541909, 8)

<class 'pandas.DataFrame'>
RangeIndex: 541909 entries, 0 to 541908
Data columns (total 8 columns):
 #   Column       Non-Null Count   Dtype
---  ------       --------------   -----
 0   InvoiceNo    541909 non-null  object
 1   StockCode    541909 non-null  object
 2   Description  540455 non-null  object
 3   Quantity     541909 non-null  int64
 4   InvoiceDate  541909 non-null  datetime64[ns]
 5   UnitPrice    541909 non-null  float64
 6   CustomerID   406829 non-null  float64
 7   Country      541909 non-null  object
...
             missing   pct
InvoiceNo          0  0.00
StockCode          0  0.00
Description     1454  0.27
Quantity           0  0.00
InvoiceDate        0  0.00
UnitPrice          0  0.00
CustomerID    135080 24.93
Country            0  0.00
```

(Depending on your pandas version, text columns may show as `str` instead of `object`, and dates as `datetime64[us]` instead of `[ns]`. Both are fine.)

**Code cell 4: a few more sanity checks**

```python
print(raw.describe().T)          # .T flips rows and columns so it is easier to read
print("Date range:", raw["InvoiceDate"].min(), "to", raw["InvoiceDate"].max())
print("Countries:", raw["Country"].nunique())
```

**Quick check.** Notice: `Quantity` has a negative minimum, `UnitPrice` has a negative minimum, and a quarter of `CustomerID` is missing. `CustomerID` is a float only because missing values (`NaN`) force numbers to float. You will fix all of this next. Also note `InvoiceNo` is `object`: it mixes numbers (`536365`) and text (`C536379`).

---

## Step 2 — Clean it: drop cancelled invoices (InvoiceNo starts with C), negative quantities, missing CustomerID

**What and why.** You are answering questions about *sales to known customers*. So remove:

- **Cancelled invoices**: `InvoiceNo` starting with `C`. They are refunds, not sales.
- **Zero or negative quantities**: returns and stock adjustments.
- **Missing `CustomerID`**: you cannot analyse repeat customers without an ID.
- One extra, sensible rule: **`UnitPrice` of 0 or below** (free samples and bad-debt adjustments), since they add no revenue and distort averages.

Each filter is a **boolean mask**: a True/False Series the same length as the table; `df[mask]` keeps the True rows. Printing the row count after each step is good practice: you can explain exactly where every row went.

**Code cell 5**

```python
df = raw.copy()
print(f"Start:                 {len(df):>8,} rows")

# InvoiceNo and StockCode mix numbers and text; make them all text first.
df["InvoiceNo"] = df["InvoiceNo"].astype(str)
df["StockCode"] = df["StockCode"].astype(str)

is_cancelled = df["InvoiceNo"].str.startswith("C")
df = df[~is_cancelled]                       # ~ means NOT
print(f"After cancelled:       {len(df):>8,} rows  (removed {is_cancelled.sum():,})")

df = df[df["Quantity"] > 0]
print(f"After quantity > 0:    {len(df):>8,} rows")

df = df[df["UnitPrice"] > 0]
print(f"After price > 0:       {len(df):>8,} rows")

df = df.dropna(subset=["CustomerID"])
print(f"After CustomerID:      {len(df):>8,} rows")

# Now no IDs are missing, so store them as whole numbers.
df["CustomerID"] = df["CustomerID"].astype(int)
df["Description"] = df["Description"].fillna("UNKNOWN").str.strip()
df["Country"] = df["Country"].str.strip()
df = df.reset_index(drop=True)

print()
print(df.isna().sum().sum(), "missing values left")
```

**You should see something like:**

```text
Start:                   541,909 rows
After cancelled:         532,621 rows  (removed 9,288)
After quantity > 0:      531,285 rows
After price > 0:         530,104 rows
After CustomerID:        397,884 rows

0 missing values left
```

Why `df = df[...]` each time rather than modifying in place: it is clear, and pandas (from version 3, with *Copy-on-Write*) no longer lets you change a filtered slice and have it affect the original. Always assign the result back.

**Quick check.**

```python
assert not df["InvoiceNo"].str.startswith("C").any()
assert (df["Quantity"] > 0).all() and (df["UnitPrice"] > 0).all()
assert df["CustomerID"].notna().all()
print("Cleaning checks passed")
```

`assert` stops the notebook with an error if a condition is False. Cheap, automatic tests like this catch mistakes early.

Optional: `df.duplicated().sum()` shows about 5,000 fully duplicated lines. They might be genuine repeat scans or data errors; we keep them and mention it as a caveat.

---

## Step 3 — Add Revenue = Quantity × UnitPrice and a month column

**What and why.** Revenue is not in the data, so you derive it. Multiplying two columns works on all 400,000 rows at once (**vectorised** maths: no Python loop). A `Month` column like `2011-03` makes monthly grouping easy and sorts correctly as text.

`.dt` gives access to date parts; `.dt.to_period("M")` turns a timestamp into a calendar month.

**Code cell 6**

```python
df["Revenue"] = (df["Quantity"] * df["UnitPrice"]).round(2)
df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

CLEAN_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
                 "UnitPrice", "CustomerID", "Country", "Revenue", "Month"]
df = df[CLEAN_COLUMNS]

df.to_csv(CLEAN_CSV, index=False)
print(f"Saved {len(df):,} rows to {CLEAN_CSV}")
df[["Quantity", "UnitPrice", "Revenue", "Month"]].head()
```

**You should see something like:**

```text
Saved 397,884 rows to data\retail_clean.csv

   Quantity  UnitPrice  Revenue    Month
0         6       2.55    15.30  2010-12
1         6       3.39    20.34  2010-12
2         8       2.75    22.00  2010-12
3         6       3.39    20.34  2010-12
4         6       3.39    20.34  2010-12
```

**This file is a contract with Week 4.** It must be at `02-data-analysis/practice/w03-retail-sales-eda/data/retail_clean.csv` with exactly these ten columns: `InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country, Revenue, Month`.

**Quick check.** Read it back and confirm the columns and total:

```python
check = pd.read_csv(CLEAN_CSV, dtype={"InvoiceNo": str, "StockCode": str},
                    parse_dates=["InvoiceDate"])
print(check.shape)
print(list(check.columns))
print(f"Total revenue: {check['Revenue'].sum():,.2f}")
```

You should see `(397884, 10)`, the ten names above, and a total around **8.91 million**. `dtype={"InvoiceNo": str, ...}` matters: without it pandas would read `StockCode` values like `85123A` and `22423` as a mix of text and numbers.

---

## Step 4 — Answer: revenue by month, top 10 products, top 10 countries, repeat vs one-time customers

**What and why.** These are the questions any retail manager asks first. They all use the same pattern: **split** rows into groups, **apply** a calculation to each group, **combine** the results. In pandas that is `groupby`.

Add a markdown cell `## Business questions`, then:

**Code cell 7: revenue by month**

```python
monthly = df.groupby("Month")["Revenue"].sum()
monthly
```

**You should see something like:**

```text
Month
2010-12     572,713.89
2011-01     569,445.04
2011-02     447,137.35
2011-03     595,500.76
2011-04     469,200.36
2011-05     678,594.56
2011-06     661,213.69
2011-07     600,091.01
2011-08     645,343.90
2011-09     952,838.38
2011-10   1,039,318.79
2011-11   1,161,817.38
2011-12     518,192.79
Name: Revenue, dtype: float64
```

December 2011 looks low, but the data stops on 9 December. Always check whether the last period is complete before calling it a drop.

**Code cell 8: top 10 products by revenue**

```python
top_products = (df.groupby("Description")["Revenue"].sum()
                  .sort_values(ascending=False)
                  .head(10))
top_products
```

**You should see something like:**

```text
Description
PAPER CRAFT , LITTLE BIRDIE          168,469.60
REGENCY CAKESTAND 3 TIER             142,592.95
WHITE HANGING HEART T-LIGHT HOLDER   100,448.15
JUMBO BAG RED RETROSPOT               85,220.78
MEDIUM CERAMIC TOP STORAGE JAR        81,416.73
POSTAGE                               77,803.96
...
```

Investigate the leader:

```python
df[df["Description"] == "PAPER CRAFT , LITTLE BIRDIE"][["InvoiceNo", "Quantity", "Revenue", "CustomerID"]]
```

It is **one order of 80,995 units**, and `raw` shows a cancellation (`C...`) for the same quantity the same day. Removing only the `C` rows left the original order in. The same happens with `MEDIUM CERAMIC TOP STORAGE JAR`. This is a real data-quality finding worth putting in your insights. (`POSTAGE` is a shipping charge, not a product; also worth a note.)

**Code cell 9: top 10 countries**

```python
top_countries = (df.groupby("Country")
                   .agg(revenue=("Revenue", "sum"),
                        customers=("CustomerID", "nunique"),
                        orders=("InvoiceNo", "nunique"))
                   .sort_values("revenue", ascending=False)
                   .head(10))
top_countries["revenue_share_%"] = (top_countries["revenue"] / df["Revenue"].sum() * 100).round(1)
top_countries
```

`.agg(name=(column, function))` is **named aggregation**: several summaries in one go, with clear output names.

**You should see something like:**

```text
                    revenue  customers  orders  revenue_share_%
Country
United Kingdom 7,308,391.55       3920   16646            82.00
Netherlands      285,446.34          9     94             3.20
EIRE             265,545.90          3    260             3.00
Germany          228,867.14         94    457             2.60
France           209,024.05         87    389             2.30
Australia        138,521.31          9     57             1.60
...
```

**Code cell 10: repeat vs one-time customers**

A *repeat* customer has more than one distinct invoice.

```python
per_customer = df.groupby("CustomerID").agg(
    orders=("InvoiceNo", "nunique"),
    revenue=("Revenue", "sum"),
)
per_customer["type"] = np.where(per_customer["orders"] > 1, "Repeat", "One-time")

loyalty = per_customer.groupby("type").agg(
    customers=("orders", "size"),
    revenue=("revenue", "sum"),
)
loyalty["customer_share_%"] = (loyalty["customers"] / loyalty["customers"].sum() * 100).round(1)
loyalty["revenue_share_%"] = (loyalty["revenue"] / loyalty["revenue"].sum() * 100).round(1)
loyalty
```

`np.where(condition, a, b)` is a vectorised if/else: `a` where True, `b` where False.

**You should see something like:**

```text
          customers       revenue  customer_share_%  revenue_share_%
type
One-time       1493    ~650,000.00              34.4             ~7
Repeat         2845  ~8,260,000.00              65.6            ~93
```

(Your exact revenue split will differ slightly; the point is that about two-thirds of customers are repeat buyers and they bring in the large majority of revenue.)

**Quick check.** The pieces must add up: `monthly.sum()`, `per_customer["revenue"].sum()` and `df["Revenue"].sum()` should all be the same number. `loyalty["customers"].sum()` should equal `df["CustomerID"].nunique()` (about 4,338).

---

## Step 5 — Make 5 clear charts with titles and labelled axes

**What and why.** A chart is for a reader who will spend five seconds on it. Rules: one message per chart, a title that says what to look at, labelled axes **with units**, readable numbers (thousands, not 1e6), and sorted bars. You will save each chart as a PNG in `charts/` so you can reuse them in a README or slides.

Matplotlib's pattern is `fig, ax = plt.subplots()`: a **figure** is the whole image, an **axes** is one plot inside it. You draw on `ax`, then set titles and labels on `ax`. Seaborn draws onto the same `ax` with nicer defaults.

Add a markdown cell `## Charts`, then one code cell per chart.

**Chart 1: monthly revenue (line)** — a trend over time.

```python
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(monthly.index, monthly.values / 1000, marker="o")
ax.set_title("Monthly revenue: strong Q4 peak (Dec 2011 is a partial month)")
ax.set_xlabel("Month")
ax.set_ylabel("Revenue (thousand GBP)")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(CHART_DIR / "01_monthly_revenue.png", dpi=120)
plt.show()
```

**Chart 2: top 10 products (horizontal bar)** — horizontal bars keep long product names readable.

```python
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=top_products.values / 1000, y=top_products.index, ax=ax, color="steelblue")
ax.set_title("Top 10 products by revenue")
ax.set_xlabel("Revenue (thousand GBP)")
ax.set_ylabel("")
fig.tight_layout()
fig.savefig(CHART_DIR / "02_top_products.png", dpi=120)
plt.show()
```

**Chart 3: top countries outside the UK** — the UK is 82% of revenue and would squash every other bar, so show it in the title and plot the rest.

```python
non_uk = top_countries.drop(index="United Kingdom")
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=non_uk["revenue"] / 1000, y=non_uk.index, ax=ax, color="seagreen")
ax.set_title("Top export markets (UK excluded: 82% of revenue)")
ax.set_xlabel("Revenue (thousand GBP)")
ax.set_ylabel("")
fig.tight_layout()
fig.savefig(CHART_DIR / "03_top_countries_ex_uk.png", dpi=120)
plt.show()
```

**Chart 4: distribution of order values (histogram)** — how big is a typical order? A histogram shows how values are spread. A few huge orders would stretch the x-axis, so cut at the 99th percentile and say so.

```python
order_values = df.groupby("InvoiceNo")["Revenue"].sum()
cap = order_values.quantile(0.99)
fig, ax = plt.subplots(figsize=(9, 4))
sns.histplot(order_values[order_values <= cap], bins=60, ax=ax)
ax.axvline(order_values.median(), color="red", linestyle="--",
           label=f"median = {order_values.median():,.0f} GBP")
ax.set_title("Order value distribution (top 1% of orders hidden)")
ax.set_xlabel("Order value (GBP)")
ax.set_ylabel("Number of orders")
ax.legend()
fig.tight_layout()
fig.savefig(CHART_DIR / "04_order_value_hist.png", dpi=120)
plt.show()
```

**Chart 5: when do people buy? (heatmap)** — a heatmap colours a grid of numbers, perfect for weekday × hour. `pivot_table` builds the grid.

```python
timing = df.assign(Weekday=df["InvoiceDate"].dt.day_name(),
                   Hour=df["InvoiceDate"].dt.hour)
heat = timing.pivot_table(index="Weekday", columns="Hour", values="Revenue",
                          aggfunc="sum", fill_value=0)
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
heat = heat.reindex([d for d in day_order if d in heat.index])   # no Saturdays in this data

fig, ax = plt.subplots(figsize=(11, 4))
sns.heatmap(heat / 1000, cmap="Blues", ax=ax, cbar_kws={"label": "Revenue (thousand GBP)"})
ax.set_title("Revenue by weekday and hour: weekday late mornings and lunchtimes are busiest")
ax.set_xlabel("Hour of day")
ax.set_ylabel("")
fig.tight_layout()
fig.savefig(CHART_DIR / "05_weekday_hour_heatmap.png", dpi=120)
plt.show()
```

`df.assign(...)` returns a copy with extra columns, so the contract columns of `df` stay untouched.

**You should see:** five charts in the notebook and five PNG files in `charts\`. The line chart rises steeply from September to November; the heatmap has no Saturday row (the shop did not trade on Saturdays) and is darkest around 10:00–15:00.

**Quick check.** For every chart, ask: could someone who has never seen the data say what it shows from the title alone? Are units on the axes? If not, fix the labels.

---

## Step 6 — Write 5 business insights in a markdown cell, then push to 02-data-analysis/notebooks

**What and why.** Charts are evidence; insights are the point. Each insight should be one sentence of finding plus one of "so what" (an action or a caveat), backed by a number from your notebook. This is what hiring managers read first.

Add a final **markdown cell**. Example (use your own numbers):

```markdown
## Key insights

1. **Strong seasonality.** Revenue rose from about 0.95m GBP in September 2011 to 1.16m in November,
   the best month. Plan stock, staff and marketing for Q4.
2. **The UK dominates.** About 82% of revenue comes from UK customers. The Netherlands, EIRE, Germany
   and France are the largest export markets and the natural targets for growth.
3. **Loyal customers carry the business.** About 66% of customers ordered more than once, and they
   generate the large majority of revenue. A retention or loyalty programme is likely worth more
   than acquisition spend.
4. **Orders are small but a few are huge.** The median order is a few hundred GBP, but a long tail
   of large (often wholesale) orders drives a big share of revenue. Consider a wholesale tier.
5. **Data quality caveat.** The top "product" (PAPER CRAFT, LITTLE BIRDIE) is one 80,995-unit order
   that was cancelled the same day. Matching cancellations to their original orders would give more
   accurate product rankings. POSTAGE also appears as a product and should be excluded from product
   analysis.
```

Then **Restart and Run All** to make sure the notebook runs top to bottom without errors. A notebook that only works when cells are run in a special order is broken.

**Put a copy in the part's notebooks folder** (the plan keeps finished notebooks in `02-data-analysis/notebooks`, while this project folder keeps the full project together):

```bat
cd /d "D:\Data Science"
copy "02-data-analysis\practice\w03-retail-sales-eda\retail_sales_eda.ipynb" "02-data-analysis\notebooks\w03_retail_sales_eda.ipynb"
```

If you edit the notebook later, edit the one in the project folder and copy it again.

**Quick check.** Open the notebook on GitHub after pushing (next section). GitHub renders notebooks, including charts, so it should read like a short report.

---

## Run the whole thing

In VS Code, open `retail_sales_eda.ipynb`, click **Restart**, then **Run All**. With the pickle cache in place it should finish in under a minute.

Final folder tree:

```text
02-data-analysis/
├── notebooks/
│   └── w03_retail_sales_eda.ipynb      <- copy for the notebooks folder
└── practice/w03-retail-sales-eda/
    ├── README.md
    ├── retail_sales_eda.ipynb
    ├── charts/
    │   ├── 01_monthly_revenue.png
    │   ├── 02_top_products.png
    │   ├── 03_top_countries_ex_uk.png
    │   ├── 04_order_value_hist.png
    │   └── 05_weekday_hour_heatmap.png
    └── data/                            <- local only (git-ignored)
        ├── Online Retail.xlsx
        ├── online_retail_raw.pkl
        └── retail_clean.csv             <- needed by Week 4
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 02-data-analysis/practice/w03-retail-sales-eda 02-data-analysis/notebooks/w03_retail_sales_eda.ipynb
git commit -m "Week 3: retail sales EDA notebook with cleaning, 5 charts and insights"
git push
```

`git status` must **not** list anything inside `data/`. The notebook and PNGs are small and safe to commit.

---

## Common errors and fixes

| Error or symptom | Cause | Fix |
| --- | --- | --- |
| `ImportError: Missing optional dependency 'openpyxl'` | openpyxl not installed in the venv the notebook uses | Activate the venv, `pip install openpyxl`, then restart the notebook kernel |
| `ModuleNotFoundError: No module named 'pandas'` in the notebook | Wrong kernel selected | Top right > Select Kernel > the Python in `D:\Data Science\venv` |
| `FileNotFoundError: data\Online Retail.xlsx` | File not in `data\`, renamed, or notebook opened from a different working folder | Check the exact name with the space; run `import os; os.getcwd()` and make sure it is the project folder |
| Reading the Excel file takes minutes | `.xlsx` is slow to parse | Normal the first time; the pickle cache makes later runs fast |
| `AttributeError: Can only use .str accessor with string values` | `InvoiceNo` still has mixed ints and strings | Run `df["InvoiceNo"] = df["InvoiceNo"].astype(str)` before `.str.startswith` |
| `SettingWithCopyWarning` or a change "does nothing" | Changing a filtered slice instead of the DataFrame | Assign back: `df = df[mask]`, and use `df["col"] = ...` on the full frame |
| `IntCastingNaNError: Cannot convert non-finite values (NA or inf) to integer` | `astype(int)` on `CustomerID` before dropping missing IDs | Drop missing `CustomerID` first, then convert |
| Month axis labels overlap | Too many labels | `ax.tick_params(axis="x", rotation=45)` and `fig.tight_layout()` |
| Charts do not appear | `plt.show()` missing, or a figure was closed | Keep `plt.show()` at the end of each chart cell |
| `PermissionError` writing `retail_clean.csv` | The CSV is open in Excel | Close Excel and re-run the cell |
| Week 4 says the CSV is missing | Saved to a different folder | It must be `02-data-analysis\practice\w03-retail-sales-eda\data\retail_clean.csv` |

---

## Stretch goals

1. **Match cancellations to orders.** For each `C` invoice, find the original line with the same `CustomerID`, `StockCode` and quantity, and remove both. Re-run the top products and see how the ranking changes.
2. **RFM table.** For each customer compute Recency (days since last order), Frequency (number of invoices) and Monetary (total revenue). This is the input to Week 10's customer segmentation.
3. **Cohort retention.** Group customers by the month of their first order and plot what share came back in each later month as a heatmap.
4. **Basket size.** Box plot of items per order by country (top 6 countries) with `sns.boxplot`.
5. **Interactive version.** Rebuild the monthly and country charts with Plotly (`pip install plotly`) and compare.

---

## What to write in the project README / resume

- Cleaned and analysed 540k e-commerce transactions in pandas (removed cancellations, returns and anonymous orders; derived revenue and month), producing a reusable clean dataset.
- Found that repeat customers (about two-thirds of the base) drive the large majority of revenue and that Q4 revenue peaks at roughly double the early-year level; presented five findings with supporting charts.
- Identified a data-quality issue where cancelled bulk orders inflated product rankings, and proposed a cancellation-matching fix.
