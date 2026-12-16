# Week 11 mini project — RFM customer segmentation

Marketing teams love this project because the result is instantly useful: "these 400 customers are Champions, these 900 are At risk, here is what to do with each group". You will describe every customer of an online retailer with three numbers (**R**ecency, **F**requency, **M**onetary), group them with K-means, give each group a business name, draw them on a 2D map with PCA, and flag unusual customers with Isolation Forest.

You reuse the cleaned UCI Online Retail data you produced in week 3, so no new download is needed if that project is done.

**What you'll build**

- An RFM table: one row per customer.
- An elbow chart and silhouette scores for k = 2..10, and a justified choice of k.
- A segment profile table with names like Champions, Loyal, At risk, Lost.
- A PCA scatter plot of customers coloured by segment.
- A list of unusual customers found by Isolation Forest.

Sample of the final output (`python 03_name_segments.py`):

```text
         segment  customers  recency_days  frequency  monetary  share_of_revenue
       Champions        821            12      13.5    7,032.6             65.4%
Loyal / Potential       1,182            51       4.1    1,502.3             20.1%
         At risk        1,031           120       2.0      604.6              7.1%
            Lost        1,304           187       1.2      288.4              7.4%
```

**Skills practised:** feature engineering with `groupby`, log transforms, scaling, K-means, elbow method, silhouette score, cluster profiling, PCA, Isolation Forest, explaining results to a business audience.

**Time estimate:** 5–7 hours.

---

## Setup

### 1. Activate your environment

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib seaborn
```

All of these should already be installed. Optionally: `pip freeze > requirements.txt`.

### 2. Create the folders

```bat
cd /d "D:\Data Science\06-unsupervised-ml\practice"
mkdir w11-rfm-segmentation
cd w11-rfm-segmentation
mkdir data outputs
```

Target structure:

```text
w11-rfm-segmentation/
├── README.md
├── data/                      <- only used if you copy retail_clean.csv here
├── outputs/
├── rfm_prep.py                <- shared paths, loading and the scaling pipeline
├── 01_rfm.py
├── 02_choose_k.py
├── 03_name_segments.py
├── 04_pca_plot.py
└── 05_isolation_forest.py
```

### 3. Get the data

This project reads the file you saved in week 3:

```text
D:\Data Science\02-data-analysis\practice\w03-retail-sales-eda\data\retail_clean.csv
```

Columns: `InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country, Revenue, Month`. It already has cancelled invoices, negative quantities and missing `CustomerID` removed.

Check that it exists:

```bat
dir "D:\Data Science\02-data-analysis\practice\w03-retail-sales-eda\data\retail_clean.csv"
```

**If it is missing** (for example on a new laptop), either re-run your week 3 notebook, or rebuild it quickly:

1. Download `Online Retail.xlsx` from <https://archive.ics.uci.edu/dataset/352/online+retail> (click **Download**, unzip).
2. `pip install openpyxl`
3. Run this once from the `w11-rfm-segmentation` folder (save it as `rebuild_retail_clean.py`, after putting the xlsx in this project's `data\` folder):

```python
"""Rebuild retail_clean.csv from the raw UCI file (same rules as week 3)."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
raw = pd.read_excel(HERE / "data" / "Online Retail.xlsx")
raw["InvoiceNo"] = raw["InvoiceNo"].astype(str)
df = raw[~raw["InvoiceNo"].str.startswith("C")]
df = df[(df["Quantity"] > 0) & df["CustomerID"].notna()].copy()
df["Revenue"] = df["Quantity"] * df["UnitPrice"]
df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)
df.to_csv(HERE / "data" / "retail_clean.csv", index=False)
print(df.shape)
```

`rfm_prep.py` (below) looks in the week 3 folder first and falls back to this project's `data\retail_clean.csv`. Both are ignored by git (`*.csv`, `*.xlsx`).

---

## Shared code first

Create `rfm_prep.py`:

```python
"""Shared paths, loading and preprocessing for RFM segmentation."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                       # D:\Data Science
W03_CSV = REPO / "02-data-analysis" / "practice" / "w03-retail-sales-eda" / "data" / "retail_clean.csv"
LOCAL_CSV = HERE / "data" / "retail_clean.csv"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42
RFM_COLS = ["Recency", "Frequency", "Monetary"]


def load_transactions() -> pd.DataFrame:
    path = W03_CSV if W03_CSV.exists() else LOCAL_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"retail_clean.csv not found in\n  {W03_CSV}\nor\n  {LOCAL_CSV}\n"
            "Run week 3 or the rebuild script in this README."
        )
    print(f"Reading {path}")
    df = pd.read_csv(path, parse_dates=["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype(int)
    return df


def load_rfm() -> pd.DataFrame:
    return pd.read_csv(OUT / "rfm.csv", index_col="CustomerID")


def make_scaler() -> Pipeline:
    """log1p to tame skew, then standardise. Same pipeline everywhere."""
    return Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
```

`HERE.parents[2]` walks up three folders: `w11-rfm-segmentation` → `practice` → `06-unsupervised-ml` → `D:\Data Science`.

---

## Step 1 — Compute Recency, Frequency and Monetary per customer

**What and why.** Clustering needs one row per customer, not one row per product line. RFM is a classic, explainable summary:

- **Recency**: days since the customer's last purchase, measured from a **snapshot date** = the day after the last invoice in the data (not today, or every number would be in the thousands).
- **Frequency**: number of distinct invoices (orders), not number of rows.
- **Monetary**: total revenue.

Create `01_rfm.py`:

```python
"""Step 1: build the RFM table."""
import matplotlib.pyplot as plt
import pandas as pd

from rfm_prep import OUT, RFM_COLS, load_transactions

tx = load_transactions()
print(f"Transactions: {len(tx):,}  customers: {tx['CustomerID'].nunique():,}")
print(f"Date range: {tx['InvoiceDate'].min():%Y-%m-%d} to {tx['InvoiceDate'].max():%Y-%m-%d}")

snapshot = tx["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
print(f"Snapshot date: {snapshot:%Y-%m-%d}")

rfm = tx.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda d: (snapshot - d.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("Revenue", "sum"),
)
rfm = rfm[rfm["Monetary"] > 0]          # drop the odd zero-revenue customer

print("\nRFM summary:")
print(rfm.describe().round(1))
print("\nSkewness (0 = symmetric):")
print(rfm.skew().round(2))

rfm.to_csv(OUT / "rfm.csv")
print(f"\nSaved {len(rfm):,} customers to outputs/rfm.csv")

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, col in zip(axes, RFM_COLS):
    ax.hist(rfm[col], bins=50)
    ax.set_title(f"{col} (skew {rfm[col].skew():.1f})")
    ax.set_xlabel(col)
    ax.set_ylabel("Customers")
plt.tight_layout()
plt.savefig(OUT / "rfm_distributions.png", dpi=120)
```

Run it:

```bat
cd /d "D:\Data Science\06-unsupervised-ml\practice\w11-rfm-segmentation"
python 01_rfm.py
```

You should see something like:

```text
Reading D:\Data Science\02-data-analysis\practice\w03-retail-sales-eda\data\retail_clean.csv
Transactions: 397,924  customers: 4,339
Date range: 2010-12-01 to 2011-12-09
Snapshot date: 2011-12-10

RFM summary:
       Recency  Frequency  Monetary
count   4338.0     4338.0    4338.0
mean      92.5        4.3    2054.3
std      100.0        7.7    8989.2
min        1.0        1.0       3.8
25%       18.0        1.0     307.4
50%       51.0        2.0     674.5
75%      142.0        5.0    1661.6
max      374.0      210.0  280206.0

Skewness (0 = symmetric):
Recency       1.25
Frequency    12.07
Monetary     19.33

Saved 4,338 customers to outputs/rfm.csv
```

**Quick check.**
- About 4,300 customers. If you see 25,000+, you grouped by `InvoiceNo` instead of `CustomerID`.
- Minimum Recency is 1 (someone bought on the last day). Frequency and Monetary are hugely skewed (skew 12 and 19): a few wholesalers buy enormous amounts. That is why step 2 log-transforms.

---

## Step 2 — Log-transform and scale; run K-means for k = 2..10, pick k with elbow + silhouette

**What and why.** K-means measures distance, so two fixes come first:

1. **Log transform** (`log1p`): squashes the long tail so one wholesaler does not get a cluster to itself.
2. **Scale** (`StandardScaler`): puts days, counts and money on the same footing.

Then fit K-means for k = 2..10 and record **inertia** (for the elbow chart) and **silhouette** (how well separated the clusters are). On RFM data the silhouette often peaks at k = 2, which only says "good customers vs the rest" and is not useful to marketing. So we pick the k between 3 and 6 with the best silhouette, checked against the elbow. You can override it.

Create `02_choose_k.py`:

```python
"""Step 2: log + scale RFM, run K-means for k=2..10, choose k."""
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from rfm_prep import OUT, RANDOM_STATE, RFM_COLS, load_rfm, make_scaler

rfm = load_rfm()
X = make_scaler().fit_transform(rfm[RFM_COLS])

rows = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X)
    rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, labels)})
scores = pd.DataFrame(rows)
print(scores.to_string(index=False, float_format="%.3f"))

usable = scores[(scores["k"] >= 3) & (scores["k"] <= 6)]
chosen_k = int(usable.loc[usable["silhouette"].idxmax(), "k"])
# Override here after looking at the charts if you disagree, e.g. chosen_k = 4
print(f"\nChosen k = {chosen_k} (best silhouette among k=3..6)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(scores["k"], scores["inertia"], marker="o")
axes[0].set_title("Elbow method")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Inertia (within-cluster sum of squares)")
axes[1].plot(scores["k"], scores["silhouette"], marker="o", color="tab:green")
axes[1].set_title("Silhouette score (higher is better)")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Average silhouette")
for ax in axes:
    ax.axvline(chosen_k, color="red", linestyle="--")
plt.tight_layout()
plt.savefig(OUT / "choose_k.png", dpi=120)

# Fit the final model and save labels
km = KMeans(n_clusters=chosen_k, n_init=10, random_state=RANDOM_STATE).fit(X)
rfm["cluster"] = km.labels_
rfm.to_csv(OUT / "rfm_clusters.csv")
(OUT / "chosen_k.json").write_text(json.dumps({"k": chosen_k}))
print("Cluster sizes:")
print(rfm["cluster"].value_counts().sort_index())
```

Run it (about 30 seconds):

```bat
python 02_choose_k.py
```

You should see something like:

```text
 k     inertia  silhouette
 2    5814.210       0.433
 3    4316.774       0.338
 4    3389.540       0.337
 5    2898.017       0.313
 6    2532.648       0.315
 7    2280.122       0.304
 8    2049.883       0.297
 9    1867.360       0.287
10    1730.497       0.283

Chosen k = 3 (best silhouette among k=3..6)
Cluster sizes:
cluster
0    1530
1    1046
2    1762
```

**Quick check and decision.**
- Open `outputs/choose_k.png`. The elbow is gentle (real data rarely has a sharp one); the bend is around k = 3–4.
- When silhouettes are almost tied (0.338 vs 0.337 here), prefer the k that gives more **actionable** groups. Four segments (Champions, Loyal, At risk, Lost) is a classic marketing set, so set `chosen_k = 4` on the override line and re-run. The rest of this tutorial shows k = 4 output.
- Write your reasoning in your notes: "Silhouette is nearly flat from 3 to 4; I chose 4 because it separates At-risk customers, which marketing can act on."

---

## Step 3 — Name each segment (Champions, At risk, …) from its averages

**What and why.** Cluster numbers (0, 1, 2, 3) mean nothing to a marketing manager. You profile each cluster with its average (median for Recency) R, F and M in the original units, compare with the overall medians, and give it a name. A small rule-based function suggests names; you then read the profile table and adjust if a name does not fit.

Rules used (compared with all customers' medians):

| Recent? (low R) | Frequent and high spend? | Name |
|---|---|---|
| Yes | Yes, both well above | Champions |
| Yes or middling | Above median | Loyal / Potential |
| Yes | No | New / Promising |
| No (long ago) | Above median | At risk |
| No | No | Lost |

Create `03_name_segments.py`:

```python
"""Step 3: profile clusters and give them business names."""
import pandas as pd

from rfm_prep import OUT

rfm = pd.read_csv(OUT / "rfm_clusters.csv", index_col="CustomerID")
med = rfm[["Recency", "Frequency", "Monetary"]].median()

profile = rfm.groupby("cluster").agg(
    customers=("Recency", "size"),
    recency_days=("Recency", "median"),
    frequency=("Frequency", "mean"),
    monetary=("Monetary", "mean"),
    revenue=("Monetary", "sum"),
)
profile["share_of_revenue"] = profile["revenue"] / profile["revenue"].sum()


def suggest_name(row: pd.Series) -> str:
    recent = row["recency_days"] <= med["Recency"]
    valuable = row["frequency"] > med["Frequency"] and row["monetary"] > med["Monetary"]
    very_valuable = row["frequency"] > 3 * med["Frequency"] and row["monetary"] > 3 * med["Monetary"]
    if recent and very_valuable:
        return "Champions"
    if valuable and row["recency_days"] <= 2 * med["Recency"]:
        return "Loyal / Potential"
    if recent:
        return "New / Promising"
    if valuable:
        return "At risk"
    if row["recency_days"] > 2.5 * med["Recency"]:
        return "Lost"
    return "At risk"


profile["segment"] = profile.apply(suggest_name, axis=1)

# If two clusters get the same name, number them so they stay distinguishable
dupes = profile["segment"].duplicated(keep=False)
profile.loc[dupes, "segment"] += " (" + profile.index[dupes].astype(str) + ")"

# Manual override after reading the table, e.g. {2: "Hibernating"}
MANUAL_NAMES: dict[int, str] = {}
for cluster_id, name in MANUAL_NAMES.items():
    profile.loc[cluster_id, "segment"] = name

show = profile.sort_values("monetary", ascending=False)
print(f"Overall medians: R={med['Recency']:.0f} days, F={med['Frequency']:.0f}, M={med['Monetary']:.0f}\n")
print(show[["segment", "customers", "recency_days", "frequency", "monetary", "share_of_revenue"]]
      .to_string(index=False, formatters={
          "customers": "{:,}".format, "recency_days": "{:.0f}".format,
          "frequency": "{:.1f}".format, "monetary": "{:,.1f}".format,
          "share_of_revenue": "{:.1%}".format}))

rfm["segment"] = rfm["cluster"].map(profile["segment"])
rfm.to_csv(OUT / "rfm_segments.csv")
profile.to_csv(OUT / "segment_profile.csv")
print("\nSaved outputs/rfm_segments.csv and outputs/segment_profile.csv")
```

Run it:

```bat
python 03_name_segments.py
```

You should see something like:

```text
Overall medians: R=51 days, F=2, M=674

         segment  customers  recency_days  frequency  monetary  share_of_revenue
       Champions        821            12      13.5   7,032.6             65.4%
Loyal / Potential       1,182            51       4.1   1,502.3             20.1%
         At risk        1,031           120       2.0     604.6              7.1%
            Lost        1,304           187       1.2     288.4              7.4%
```

**Quick check.**
- Does each name match its numbers? In this example "At risk" has frequency 2.0 (equal to the median), so a stricter reader might call it "Hibernating". If you disagree with a name, put it in `MANUAL_NAMES` and re-run. Naming is a judgement call: that is normal.
- The Champions row usually holds a small share of customers but most of the revenue (the 80/20 rule). That is the headline for your README.
- Write one action per segment, for example: **Champions**: early access and loyalty rewards; **Loyal / Potential**: cross-sell bundles; **At risk**: personalised win-back discount; **Lost**: cheap email reminders only.

---

## Step 4 — Plot customers in 2D with PCA, coloured by segment

**What and why.** You clustered in 3 dimensions (log-scaled R, F, M). To *see* the segments, PCA projects the data onto the 2 directions that keep the most variance. With only 3 input features, 2 components usually keep 90%+ of the information, so the picture is honest. You also draw the original R, F, M directions as arrows so the axes are interpretable.

Create `04_pca_plot.py`:

```python
"""Step 4: 2D PCA map of customers coloured by segment."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from rfm_prep import OUT, RANDOM_STATE, RFM_COLS, make_scaler

rfm = pd.read_csv(OUT / "rfm_segments.csv", index_col="CustomerID")
X = make_scaler().fit_transform(rfm[RFM_COLS])

pca = PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca.fit_transform(X)
rfm["PC1"], rfm["PC2"] = coords[:, 0], coords[:, 1]
ratio = pca.explained_variance_ratio_
print(f"Explained variance: PC1 {ratio[0]:.1%}, PC2 {ratio[1]:.1%}, total {ratio.sum():.1%}")
print("Component weights (rows = PCs):")
print(pd.DataFrame(pca.components_, columns=RFM_COLS, index=["PC1", "PC2"]).round(2))

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=rfm, x="PC1", y="PC2", hue="segment", s=12, alpha=0.6, ax=ax)

# Arrows show which way each original feature increases
for i, col in enumerate(RFM_COLS):
    ax.arrow(0, 0, pca.components_[0, i] * 3, pca.components_[1, i] * 3,
             color="black", width=0.02, head_width=0.12)
    ax.text(pca.components_[0, i] * 3.4, pca.components_[1, i] * 3.4, col, fontsize=11)

ax.set_title(f"Customers in 2D (PCA keeps {ratio.sum():.0%} of variance)")
ax.set_xlabel(f"PC1 ({ratio[0]:.0%})")
ax.set_ylabel(f"PC2 ({ratio[1]:.0%})")
plt.tight_layout()
plt.savefig(OUT / "pca_segments.png", dpi=120)
print("Saved outputs/pca_segments.png")
```

Run it:

```bat
python 04_pca_plot.py
```

You should see something like:

```text
Explained variance: PC1 72.6%, PC2 19.8%, total 92.4%
Component weights (rows = PCs):
     Recency  Frequency  Monetary
PC1    -0.45       0.62      0.64
PC2     0.89       0.31      0.33
Saved outputs/pca_segments.png
```

**Quick check.**
- PC1 is roughly "customer value" (frequency and money up, recency down). Champions should sit at one end, Lost at the other.
- Segments should form bands next to each other, not a random mix. Some overlap at the borders is normal: customers form a continuum, and K-means cuts it into pieces.

---

## Step 5 — Flag unusual customers with Isolation Forest

**What and why.** Some customers do not fit any segment: a wholesaler with 200 orders, someone who spent 77,000 in a single order and never returned. Isolation Forest finds them by how quickly random splits can isolate them. These are not "bad" customers; they are worth a human look (key account? data error? reseller?). You set `contamination=0.02`, meaning "flag about the 2% most unusual".

Create `05_isolation_forest.py`:

```python
"""Step 5: flag unusual customers with Isolation Forest."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import IsolationForest

from rfm_prep import OUT, RANDOM_STATE, RFM_COLS, make_scaler

rfm = pd.read_csv(OUT / "rfm_segments.csv", index_col="CustomerID")
X = make_scaler().fit_transform(rfm[RFM_COLS])

iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=RANDOM_STATE)
rfm["anomaly"] = iso.fit_predict(X) == -1
rfm["anomaly_score"] = -iso.score_samples(X)        # higher = more unusual

n = rfm["anomaly"].sum()
print(f"Flagged {n} of {len(rfm):,} customers ({n / len(rfm):.1%})\n")
print("Flagged customers by segment:")
print(rfm.loc[rfm["anomaly"], "segment"].value_counts())

top = rfm.sort_values("anomaly_score", ascending=False).head(10)
print("\nTop 10 most unusual customers:")
print(top[RFM_COLS + ["segment", "anomaly_score"]].round(2).to_string())

rfm.to_csv(OUT / "rfm_final.csv")

fig, ax = plt.subplots(figsize=(7, 5))
normal = rfm[~rfm["anomaly"]]
odd = rfm[rfm["anomaly"]]
ax.scatter(normal["Frequency"], normal["Monetary"], s=8, alpha=0.4, label="normal")
ax.scatter(odd["Frequency"], odd["Monetary"], s=25, color="red", label="flagged")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Frequency (orders, log scale)")
ax.set_ylabel("Monetary (log scale)")
ax.set_title("Isolation Forest: unusual customers")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "anomalies.png", dpi=120)
print("\nSaved outputs/rfm_final.csv and outputs/anomalies.png")
```

Run it:

```bat
python 05_isolation_forest.py
```

You should see something like:

```text
Flagged 87 of 4,338 customers (2.0%)

Flagged customers by segment:
segment
Champions    61
Lost         19
At risk       7
Name: count, dtype: int64

Top 10 most unusual customers:
            Recency  Frequency   Monetary    segment  anomaly_score
CustomerID
14646             2         73  280206.02  Champions           0.79
18102             1         60  259657.30  Champions           0.78
17450             8         46  194550.79  Champions           0.76
12346           326          1   77183.60       Lost           0.75
14911             1        201  143825.06  Champions           0.75
...
```

**Quick check.**
- Customer 12346 (one order of 77,183, never returned) is a classic oddity: probably a bulk order. Customers 14646, 18102 and 14911 look like wholesalers or resellers.
- Write in your notes: "Isolation Forest flagged 2% of customers, mostly very large buyers. Recommend a key-account review for the top 20 instead of mass marketing."
- Remember the 2% came from `contamination`, which you chose. It is not a finding.

---

## Run the whole thing

```bat
cd /d "D:\Data Science\06-unsupervised-ml\practice\w11-rfm-segmentation"
python 01_rfm.py
python 02_choose_k.py
python 03_name_segments.py
python 04_pca_plot.py
python 05_isolation_forest.py
```

Final folder tree:

```text
w11-rfm-segmentation/
├── README.md
├── data/                        (empty unless you rebuilt retail_clean.csv here)
├── outputs/
│   ├── rfm.csv
│   ├── rfm_distributions.png
│   ├── choose_k.png
│   ├── chosen_k.json
│   ├── rfm_clusters.csv
│   ├── rfm_segments.csv
│   ├── segment_profile.csv
│   ├── pca_segments.png
│   ├── rfm_final.csv
│   └── anomalies.png
├── rfm_prep.py
├── 01_rfm.py
├── 02_choose_k.py
├── 03_name_segments.py
├── 04_pca_plot.py
└── 05_isolation_forest.py
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git add 06-unsupervised-ml/practice/w11-rfm-segmentation
git status
git commit -m "Week 11: RFM segmentation with K-means, PCA map and Isolation Forest"
git push
```

The CSVs stay local (ignored); the charts, JSON, code and README are pushed. Add a "My results" section at the bottom of this README with the segment table, the PCA chart (`![PCA](outputs/pca_segments.png)`) and one action per segment.

---

## Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `FileNotFoundError: retail_clean.csv not found` | Week 3 not done, or saved under a different name | Re-run week 3 or the rebuild script in Setup |
| `IntCastingNaNError: Cannot convert non-finite values (NA or inf) to integer` | Some CustomerID values are blank in your CSV | Week 3 should have dropped missing CustomerID; re-run that cleaning step (or the rebuild script) |
| `TypeError: unsupported operand type(s) for -: 'Timestamp' and 'str'` | `InvoiceDate` not parsed as a date | Keep `parse_dates=["InvoiceDate"]` in `load_transactions()` |
| `ImportError: Missing optional dependency 'openpyxl'` | Reading the xlsx in the rebuild script | `pip install openpyxl` |
| Recency values in the thousands | Used today's date as snapshot | Use the max invoice date + 1 day |
| One tiny cluster with 1–5 customers | Forgot the log transform; outliers got their own cluster | Use `make_scaler()` (log1p + StandardScaler) |
| Segment names change between runs | Different random seed | Keep `random_state=RANDOM_STATE` everywhere |
| `KeyError: 'segment'` in step 4 or 5 | Step 3 not run | Run scripts in order |
| `PermissionError` writing a CSV | File open in Excel | Close Excel and re-run |

---

## Stretch goals

1. Try `AgglomerativeClustering(linkage="ward")` on a 2,000-customer sample, draw the dendrogram, and compare its groups with K-means (`pd.crosstab`).
2. Add features: average order value, number of distinct products, months active. Does the segmentation get more useful?
3. Try DBSCAN on the scaled RFM. How many customers become noise (−1), and do they overlap with Isolation Forest's flags?
4. Classic **RFM scoring** without ML: give each customer a 1–5 quintile score on R, F, M (`pd.qcut`) and compare with your clusters.
5. Build a one-page Streamlit app (week 13 skill) where marketing picks a segment and downloads its customer list.

---

## What to write in the project README / resume

- Segmented 4,300+ online retail customers using RFM features, log scaling and K-means (k chosen with elbow and silhouette), and translated clusters into four named segments with a recommended marketing action for each.
- Found that the Champions segment (about 19% of customers) generated about 65% of revenue, and visualised segments in 2D with PCA (92% variance retained).
- Flagged the 2% most unusual customers with Isolation Forest, surfacing likely wholesale and one-off bulk buyers for key-account review.
