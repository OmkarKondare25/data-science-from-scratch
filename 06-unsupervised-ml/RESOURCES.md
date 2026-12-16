# Part 6 — Unsupervised ML: study guide

Unsupervised learning finds structure in data **without** a target column. Nobody tells the model "this customer is a Champion"; it discovers groups, compresses many columns into a few, or spots rows that look unlike the rest.

Employers use it every day: customer segmentation for marketing, anomaly detection for fraud and operations, and dimensionality reduction to visualise and speed up other models. It is also where many interviews test whether you can explain results to non-technical people.

---

## Where it fits

| Plan week | Title | Mini project | Folder |
|---|---|---|---|
| 11 | Unsupervised learning | RFM customer segmentation | `practice/w11-rfm-segmentation/` |

- Course: Krish Naik's bootcamp, **Part 6 — Unsupervised ML**.
- Builds on week 3 (the cleaned UCI Online Retail data in `02-data-analysis/practice/w03-retail-sales-eda/data/retail_clean.csv`) and week 7 (scaling).
- PCA and anomaly detection come back later: PCA is the idea behind embeddings compression, and Isolation Forest is a common first tool in fraud and reconciliation exception work.

---

## The big picture

```mermaid
flowchart TD
    A["Unlabelled data"] --> B{"What do you want?"}
    B --> C["Groups of similar rows (clustering)"]
    B --> D["Fewer columns (dimensionality reduction)"]
    B --> E["Odd rows (anomaly detection)"]
    C --> C1{"Cluster shape?"}
    C1 -- "Round, similar sizes, know roughly k" --> C2["K-means"]
    C1 -- "Want a hierarchy / small data" --> C3["Hierarchical (agglomerative)"]
    C1 -- "Odd shapes, noise points" --> C4["DBSCAN"]
    D --> D1["PCA (linear, fast)"]
    E --> E1{"Many rows, many columns?"}
    E1 -- "Yes" --> E2["Isolation Forest"]
    E1 -- "Local density matters" --> E3["Local Outlier Factor (LOF)"]
```

The general workflow:

```mermaid
flowchart LR
    A["Raw data"] --> B["Build features (e.g. RFM)"]
    B --> C["Transform skew (log)"]
    C --> D["Scale (StandardScaler)"]
    D --> E["Fit model for several settings"]
    E --> F["Score: elbow, silhouette"]
    F --> G["Profile clusters with averages"]
    G --> H["Name segments, act on them"]
```

Key words:

- **Clustering**: grouping rows so that rows in a group are similar and rows in different groups are not.
- **Distance**: how far apart two rows are. Usually Euclidean (straight-line) distance. This is why **scaling matters**: a column measured in thousands would dominate one measured in single digits.
- **Centroid**: the average point of a cluster.
- **Dimensionality**: the number of columns (features).

---

## Concepts

### 1. K-means and the elbow method

**What it is.** K-means splits data into **k** groups. It:

1. Places k centroids at random (scikit-learn uses a smart start called k-means++).
2. Assigns every row to its nearest centroid.
3. Moves each centroid to the average of its rows.
4. Repeats 2–3 until nothing changes.

It minimises **inertia**: the total squared distance from each row to its centroid. Inertia always goes down as k goes up (with k = number of rows it is zero), so you cannot just pick the lowest. The **elbow method** plots inertia against k and looks for the bend where adding more clusters stops helping much.

**Analogy.** Placing k ice-cream vans on a beach. Each person walks to the nearest van; each van then moves to the middle of its customers; repeat until the vans stop moving.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=500, centers=4, cluster_std=1.0, random_state=42)
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    print(k, round(km.inertia_))
# output (approx.):
# 2 8900
# 3 3700
# 4 950      <- big drop stops here: the elbow
# 5 860
# 6 780
```

To plot the elbow:

```python
import matplotlib.pyplot as plt

ks = range(2, 11)
inertias = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_ for k in ks]
plt.plot(ks, inertias, marker="o")
plt.xlabel("k (number of clusters)")
plt.ylabel("Inertia")
plt.title("Elbow method")
plt.show()
```

**Common mistakes**
- Not scaling. K-means uses distance, so unscaled Monetary (thousands) swamps Frequency (single digits).
- Running on very skewed data. A few huge customers pull centroids away; log-transform first.
- Forgetting `random_state`. Results change each run and your segment names stop matching.
- Expecting k-means to find long, curved or very unequal clusters. It prefers round blobs of similar size.
- Encoding categories as 0, 1, 2 and clustering them. Distances between category codes mean nothing.

### 2. Hierarchical clustering and dendrograms

**What it is.** **Agglomerative** hierarchical clustering starts with every row as its own cluster, then repeatedly merges the two closest clusters until one remains. The full merge history is drawn as a **dendrogram** (a tree). Cutting the tree at a height gives you clusters; a long vertical gap suggests a natural cut.

**Linkage** decides "how close are two clusters":
- `ward` (default in scikit-learn): merge the pair that increases total variance least. Usually the best choice for numeric data.
- `complete`: distance between the farthest points.
- `average`: average distance between all pairs.
- `single`: closest points (can create long chains).

**Analogy.** A family tree in reverse: individuals join into families, families into clans, clans into a nation. You choose which level to talk about.

```python
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

X, _ = make_blobs(n_samples=50, centers=3, random_state=0)
Z = linkage(X, method="ward")
dendrogram(Z)
plt.title("Dendrogram (ward)")
plt.ylabel("Merge distance")
plt.show()

labels = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X)
print(sorted(set(labels)))
# [0, 1, 2]
```

**Common mistakes**
- Running it on 100,000 rows: memory grows with rows squared. Sample a few thousand rows, or use k-means.
- Expecting a `.predict()` for new rows. `AgglomerativeClustering` has no predict; assign new rows to the nearest cluster average yourself.

### 3. DBSCAN for odd-shaped clusters

**What it is.** DBSCAN (Density-Based Spatial Clustering of Applications with Noise) grows clusters from dense areas. Two settings:

- `eps`: how close two points must be to count as neighbours.
- `min_samples`: how many neighbours a point needs to be a "core" point.

Points in dense areas join clusters; points in sparse areas become **noise** with label `-1`. You do not choose k, and clusters can be any shape.

**Analogy.** Crowds at a festival. A group forms wherever people stand close together; the lone person by the toilets is "noise".

```python
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons

X, _ = make_moons(n_samples=300, noise=0.06, random_state=0)
db = DBSCAN(eps=0.2, min_samples=5).fit(X)
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
print("DBSCAN clusters:", sorted(set(db.labels_)))
print("noise points:", (db.labels_ == -1).sum())
# output (approx.):
# DBSCAN clusters: [0, 1]       <- follows each moon
# noise points: 0
# (k-means cuts the moons in half with a straight line)
```

**How to choose `eps`.** Plot the sorted distance from each point to its `min_samples`-th neighbour (k-distance plot) and pick the value at the bend:

```python
import numpy as np
from sklearn.neighbors import NearestNeighbors

d, _ = NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)
plt.plot(np.sort(d[:, -1]))
plt.ylabel("distance to 5th neighbour")
plt.show()
```

**Common mistakes**
- Not scaling (again: distance).
- Clusters of very different density: one `eps` cannot fit all. Try HDBSCAN (`sklearn.cluster.HDBSCAN`, sklearn 1.3+).
- Everything becomes noise (`eps` too small) or one giant cluster (`eps` too big).

### 4. Silhouette score

**What it is.** For each row, the silhouette compares:
- `a` = average distance to rows in its own cluster,
- `b` = average distance to rows in the nearest other cluster,
- silhouette = `(b − a) / max(a, b)`.

It ranges from −1 to 1. Near 1: well inside its cluster. Near 0: on the border. Negative: probably in the wrong cluster. The **average silhouette** across rows scores a whole clustering; higher is better. Unlike inertia it does not automatically improve with more clusters, so it is a good partner for the elbow method.

**Analogy.** Asking every guest at a party "do you feel closer to your own table or to the next table over?"

```python
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

X, _ = make_blobs(n_samples=500, centers=4, random_state=42)
for k in range(2, 7):
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    print(k, round(silhouette_score(X, labels), 3))
# output (approx.):
# 2 0.59
# 3 0.75
# 4 0.79     <- highest: k = 4
# 5 0.68
# 6 0.58
```

**Common mistakes**
- Computing silhouette on unscaled data while clustering on scaled data. Use the same matrix.
- Slow on large data (it compares all pairs). Pass `sample_size=5000, random_state=0`.
- Treating the best silhouette as the business answer. Sometimes k = 5 with a slightly lower score gives segments marketing can actually use.
- With DBSCAN, drop the `-1` noise rows before scoring.

### 5. PCA for dimensionality reduction

**What it is.** Principal Component Analysis finds new axes (**principal components**) that capture as much of the data's spread (variance) as possible. PC1 is the direction of most variance, PC2 the next (at right angles to PC1), and so on. Keeping the first few components lets you:

- **Visualise** many-column data in 2D,
- **Compress** correlated columns into fewer,
- **Speed up** and sometimes regularise other models.

`explained_variance_ratio_` tells you how much information each component keeps.

**Analogy.** Photographing a 3D object. From the right angle a 2D photo shows almost everything important about its shape; PCA finds that best angle.

```python
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2).fit(X_scaled)
X_2d = pca.transform(X_scaled)
print(X_2d.shape)
print(pca.explained_variance_ratio_.round(3), round(pca.explained_variance_ratio_.sum(), 3))
# (150, 2)
# [0.73  0.229] 0.958     <- 2 components keep ~96% of the variance
```

To choose how many components to keep: `PCA(n_components=0.95)` keeps enough to explain 95% of variance.

**Common mistakes**
- Not scaling first: the column with the largest units becomes PC1.
- Trying to name components like original features. A component is a mix; look at `pca.components_` to see the weights.
- Using PCA for curved structure. It is linear. For visualisation of complex data, t-SNE or UMAP draw better pictures (but distances in those plots are not meaningful).
- Fitting PCA on train + test together. Fit on train only, like any transformer.

### 6. Anomaly detection: Isolation Forest, LOF

**What it is.** Anomalies (outliers) are rows that do not look like the rest: a customer who spends 100 times the average, a transaction at 3 a.m. from a new country.

- **Isolation Forest**: builds random trees that split the data at random values. Odd points get isolated in very few splits (short paths); normal points need many. Fast, works in many dimensions. `contamination` is your guess of the share of anomalies.
- **Local Outlier Factor (LOF)**: compares each point's local density with its neighbours' density. A point much sparser than its neighbours is an outlier. Good when "normal" density varies across the data.

Both return `-1` for anomaly and `1` for normal from `fit_predict`.

**Analogy.** Isolation Forest is a game of "guess who": the person with bright green hair is identified in one question. LOF is noticing the one house standing alone at the edge of a busy village.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

rng = np.random.default_rng(0)
normal = rng.normal(0, 1, size=(300, 2))
odd = np.array([[6, 6], [-7, 5], [8, -6]])
X = np.vstack([normal, odd])

iso = IsolationForest(contamination=0.01, random_state=0).fit(X)
print("IF flags rows:", np.where(iso.predict(X) == -1)[0])
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.01)
print("LOF flags rows:", np.where(lof.fit_predict(X) == -1)[0])
# output (approx.):
# IF flags rows: [300 301 302]
# LOF flags rows: [300 301 302]
```

Use `iso.score_samples(X)` or `iso.decision_function(X)` for a continuous score (lower = more abnormal) to rank customers instead of a hard yes/no.

**Common mistakes**
- Treating every flagged row as an error. Anomaly = unusual, not wrong. A business user must review them.
- Setting `contamination` by guesswork and then reporting "1% are anomalies" as a finding. That number is your input, not a result.
- LOF `predict` on new data needs `LocalOutlierFactor(novelty=True)`.

### 7. Feature engineering for segmentation: RFM

Not a separate plan topic, but essential for this week's project.

**RFM** describes each customer with three numbers:
- **Recency**: days since their last purchase (lower is better).
- **Frequency**: how many separate orders (invoices) they made.
- **Monetary**: how much they spent in total.

These are usually right-skewed (a few customers spend enormous amounts), so you **log-transform** (`np.log1p`) and then **scale** before clustering.

```python
import pandas as pd

tx = pd.DataFrame({
    "CustomerID": [1, 1, 2, 3, 3, 3],
    "InvoiceNo": ["A", "B", "C", "D", "E", "E"],
    "InvoiceDate": pd.to_datetime(["2011-11-01", "2011-12-01", "2011-06-01",
                                   "2011-12-05", "2011-12-08", "2011-12-08"]),
    "Revenue": [20.0, 30.0, 15.0, 100.0, 50.0, 25.0],
})
snapshot = tx["InvoiceDate"].max() + pd.Timedelta(days=1)
rfm = tx.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda d: (snapshot - d.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("Revenue", "sum"),
)
print(rfm)
#             Recency  Frequency  Monetary
# CustomerID
# 1                 8          2      50.0
# 2               191          1      15.0
# 3                 1          2     175.0
```

**Common mistakes**
- Counting rows instead of invoices for Frequency (`count` vs `nunique`).
- Using today's date as the snapshot. Use the day after the last date in the data, or every recency will be in the thousands.
- Including cancelled orders or negative quantities (week 3 cleaning should have removed them).

---

## Cheat sheet

| Task | Code | Notes |
|---|---|---|
| Scale | `StandardScaler().fit_transform(X)` | Always before distance-based methods |
| Skew fix | `np.log1p(X)` | Handles zeros; inverse is `np.expm1` |
| K-means | `KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)` | `.labels_`, `.cluster_centers_`, `.inertia_` |
| Elbow | loop k, collect `.inertia_`, plot | Look for the bend |
| Silhouette | `silhouette_score(X, labels)` | −1 to 1, higher is better |
| Per-row silhouette | `silhouette_samples(X, labels)` | Find badly assigned rows |
| Hierarchical | `AgglomerativeClustering(n_clusters=k, linkage="ward")` | No `.predict` |
| Dendrogram | `dendrogram(linkage(X, "ward"))` (scipy) | Sample if > 5,000 rows |
| DBSCAN | `DBSCAN(eps=0.5, min_samples=5).fit(X)` | Noise label is −1 |
| PCA | `PCA(n_components=2).fit_transform(X)` | Check `explained_variance_ratio_` |
| PCA by variance | `PCA(n_components=0.95)` | Keeps 95% of variance |
| Isolation Forest | `IsolationForest(contamination=0.02, random_state=0)` | −1 = anomaly |
| Anomaly score | `iso.score_samples(X)` | Lower = more unusual |
| LOF | `LocalOutlierFactor(n_neighbors=20).fit_predict(X)` | `novelty=True` to score new data |
| Profile clusters | `df.groupby("cluster")[cols].mean()` | Name segments from this |
| Cluster sizes | `df["cluster"].value_counts()` | Watch for tiny clusters |

| Method | Need to pick k? | Cluster shape | Handles noise | Scales to big data |
|---|---|---|---|---|
| K-means | Yes | Round | No | Yes |
| Hierarchical | Cut the tree | Depends on linkage | No | No (rows²) |
| DBSCAN | No (pick eps) | Any | Yes (−1) | Medium |

---

## Practice exercises

1. **(Easy)** Make blobs with 5 centers (`make_blobs`) and run k-means with k = 5. Plot the points coloured by cluster with centroids as black crosses.
   *Hint:* `km.cluster_centers_[:, 0]`, `marker="x"`.
2. **(Easy)** For the same data, plot inertia and silhouette for k = 2..10 side by side. Do they agree?
   *Hint:* `fig, axes = plt.subplots(1, 2)`.
3. **(Easy–medium)** Show why scaling matters: create two columns, one in 0–1 and one in 0–10,000, cluster with and without `StandardScaler`, and compare the clusters.
   *Hint:* without scaling, clusters will split only along the big column.
4. **(Medium)** Run k-means and DBSCAN on `make_moons(noise=0.06)`. Plot both. Then tune `eps` with a k-distance plot.
   *Hint:* see concept 3.
5. **(Medium)** Use PCA on the breast cancer dataset (30 columns). How many components keep 90% of variance? Plot PC1 vs PC2 coloured by the true label (even though PCA never saw it).
   *Hint:* `np.cumsum(pca.explained_variance_ratio_)`.
6. **(Medium)** Draw a dendrogram for 100 rows of the iris data with `ward` and `single` linkage. Which gives cleaner groups?
   *Hint:* `scipy.cluster.hierarchy.dendrogram(..., truncate_mode="level", p=5)` to keep it readable.
7. **(Medium–hard)** Add 10 extreme points to normal data. Compare which ones Isolation Forest and LOF flag, and rank all rows by `score_samples`.
   *Hint:* LOF's equivalent is `-lof.negative_outlier_factor_`.
8. **(Hard)** Build RFM from the week 3 `retail_clean.csv`, cluster with k = 4, and write one sentence of marketing advice per segment.
   *Hint:* this is the week 11 mini project; do it there.

<details>
<summary>Answers and solution sketches</summary>

1. Five clear colour groups with a cross in the middle of each.
2. Usually yes: the elbow is at 5 and silhouette peaks at 5. If they disagree, prefer silhouette plus business sense.
3. Unscaled: clusters are vertical or horizontal bands along the 0–10,000 column only. Scaled: both columns count.
4. K-means draws a straight boundary and cuts each moon; DBSCAN with `eps` around 0.15–0.25 follows each moon.
5. About 7 components reach 90%. PC1 vs PC2 already separates benign vs malignant fairly well.
6. Ward gives three balanced groups; single linkage tends to "chain" and give one big cluster plus stragglers.
7. Both should catch most of the 10 extreme points; LOF may also flag points on the sparse edge of the normal cloud.
8. Typical segments: Champions (recent, frequent, high spend), Loyal, At risk (used to buy a lot, not recently), Lost/Hibernating (old, rare, low spend). Advice: reward Champions, win back At risk with targeted offers, keep Lost on low-cost email only.

</details>

---

## Interview questions

<details>
<summary>1. How does k-means work, and what does it minimise?</summary>

It alternates two steps: assign each point to its nearest centroid, then move each centroid to the mean of its points, until assignments stop changing. It minimises within-cluster sum of squared distances (inertia). It needs k up front and converges to a local minimum, so we run several starts (`n_init`) with k-means++ initialisation.
</details>

<details>
<summary>2. How do you choose k?</summary>

Combine the elbow method (inertia vs k), the average silhouette score, and business usefulness (can each segment be described and acted on?). Also check cluster sizes and stability across random seeds.
</details>

<details>
<summary>3. When would you use DBSCAN instead of k-means?</summary>

When clusters have irregular shapes, when you do not know k, or when you want noise points marked explicitly. Its weakness is clusters with very different densities, and it needs tuning of `eps` and `min_samples`.
</details>

<details>
<summary>4. What does the silhouette score measure?</summary>

How much closer each point is to its own cluster than to the nearest other cluster: (b − a) / max(a, b). Average across points; near 1 is well separated, near 0 overlapping, negative suggests wrong assignments.
</details>

<details>
<summary>5. Explain PCA to a non-technical person.</summary>

It finds the few "directions" in the data that capture most of the differences between rows, like choosing the best camera angle for a photo of a 3D object. We keep those few directions, so we can plot or model the data with far fewer columns while losing little information.
</details>

<details>
<summary>6. Why scale data before k-means or PCA?</summary>

Both rely on distances or variance. A feature with large units (money) would dominate one with small units (counts), just because of its units. Scaling puts features on comparable footing.
</details>

<details>
<summary>7. How does Isolation Forest detect anomalies?</summary>

It builds random trees by picking a random feature and a random split value. Anomalies are few and different, so they get isolated in fewer splits; the average path length across trees becomes the anomaly score. It is fast and works in high dimensions.
</details>

<details>
<summary>8. How would you validate a clustering when there is no label?</summary>

Internal metrics (silhouette, Davies–Bouldin), stability (do clusters stay similar across seeds and bootstrap samples?), profiling (do segments differ meaningfully on key metrics?), and ideally a business test, such as an A/B test of a campaign per segment.
</details>

---

## Resources

### Watch
- **StatQuest — K-means, PCA, hierarchical clustering** — search YouTube for `StatQuest PCA clearly explained`: <https://www.youtube.com/results?search_query=StatQuest+PCA+clearly+explained>. Watch the PCA, K-means and hierarchical clustering videos before starting week 11.
- **StatQuest channel** — <https://www.youtube.com/@statquest>. Also has a DBSCAN video; search the channel.
- **Krish Naik channel** — <https://www.youtube.com/@krishnaik06>. Extra clustering walkthroughs alongside course Part 6.
- **3Blue1Brown** — <https://www.youtube.com/@3blue1brown>. The linear algebra series makes PCA's "new axes" intuitive.

### Read
- **scikit-learn — clustering** — <https://scikit-learn.org/stable/modules/clustering.html>. The comparison chart of all clustering methods on toy shapes is worth a look first.
- **scikit-learn — decomposition (PCA)** — <https://scikit-learn.org/stable/modules/decomposition.html>. Reference for PCA options.
- **scikit-learn — novelty and outlier detection** — <https://scikit-learn.org/stable/modules/outlier_detection.html>. Isolation Forest vs LOF in detail.
- **ISLP — Introduction to Statistical Learning (Python)** — <https://www.statlearning.com/>. Chapter 12 (unsupervised learning) for the theory.
- **Hands-On Machine Learning (Géron) code repo** — <https://github.com/ageron/handson-ml3>. Chapters 8 (dimensionality reduction) and 9 (unsupervised) notebooks.

### Do
- **UCI Online Retail dataset** — <https://archive.ics.uci.edu/dataset/352/online+retail>. Data for the week 11 project (you cleaned it in week 3).
- **Kaggle Learn** — <https://www.kaggle.com/learn>. The Feature Engineering course has short lessons on k-means features and PCA.

---

## Self-check

- [ ] I can explain the difference between supervised and unsupervised learning.
- [ ] I can describe the k-means loop and what inertia measures.
- [ ] I can draw an elbow plot and explain why inertia alone cannot choose k.
- [ ] I can compute and interpret a silhouette score.
- [ ] I can build and read a dendrogram and explain ward linkage.
- [ ] I can run DBSCAN, explain `eps` and `min_samples`, and find noise points.
- [ ] I can reduce data to 2D with PCA and read `explained_variance_ratio_`.
- [ ] I can flag anomalies with Isolation Forest and LOF, and rank rows by score.
- [ ] I know why scaling and log transforms matter before clustering.
- [ ] I can compute RFM from transaction data with pandas.
- [ ] I can turn cluster averages into named, actionable segments.
