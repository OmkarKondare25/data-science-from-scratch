# Part 4 — Feature engineering and EDA: study guide

**Exploratory data analysis (EDA)** is how you get to know a dataset: its shape, gaps, odd values and the patterns that relate to your target. **Feature engineering** turns those raw columns into numbers a model can learn from: filling gaps, encoding categories, scaling, handling outliers and imbalance.

Employers care because in real projects the data work decides most of a model's quality, and because a clean, leak-free **scikit-learn Pipeline** is exactly the thing you hand to MLOps later (weeks 13–15). "Walk me through how you prepared the data" is a standard interview question.

---

## Where it fits

| Plan week | Title | Mini project |
|---|---|---|
| Week 7 | Feature engineering and EDA | Titanic EDA and feature pipeline (`practice/w07-titanic-pipeline/`) |

- Course: Krish Naik's bootcamp, **Part 4 — Feature engineering & EDA**.
- Phase: **p2 — Statistics & EDA** (weeks 5–7). Builds on Part 3 (percentiles, IQR, z-scores, distributions).
- Feeds directly into week 9, where you save a full churn `Pipeline` to `models/churn_pipeline.joblib`.

Setup for the examples below (cmd):

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn
```

`TargetEncoder` needs scikit-learn 1.3 or newer; everything here assumes scikit-learn 1.5+ and pandas 2.x.

---

## The big picture

```mermaid
flowchart LR
    RAW["Raw data (CSV)"] --> EDA["EDA: shape, types, missing, distributions, target relationships"]
    EDA --> SPLIT["Train / test split"]
    SPLIT --> FE["Feature engineering: new columns from domain knowledge"]
    FE --> PRE["Preprocessing (fit on TRAIN only): impute, encode, scale"]
    PRE --> MODEL["Model"]
    MODEL --> CV["Cross-validation score"]
    CV -- "iterate" --> FE
```

The golden rule: anything that **learns from data** (a median, a mean, a category list, a scaling factor) must be learned from the training data only. A `Pipeline` enforces this for you.

---

## Concepts

### 0. EDA essentials

**What it is.** A first pass to answer: how many rows and columns? Which types? What is missing? How is each column distributed? How does each column relate to the target?

**Analogy.** A doctor's check-up before any treatment: measure first, then decide.

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    "age":    [22, 38, 26, 35, np.nan, 54, 2, 27],
    "sex":    ["male", "female", "female", "female", "male", "male", "male", "female"],
    "fare":   [7.25, 71.28, 7.92, 53.10, 8.46, 51.86, 21.08, 11.13],
    "target": [0, 1, 1, 1, 0, 0, 0, 1],
})
print(df.shape)                       # (8, 4)
print(df.isna().sum().to_dict())      # {'age': 1, 'sex': 0, 'fare': 0, 'target': 0}
print(df["target"].mean())            # 0.5   (share of positives)
print(df.groupby("sex")["target"].mean().to_dict())  # {'female': 1.0, 'male': 0.0}
```

Typical EDA checklist:

| Question | Code |
|---|---|
| Size and types | `df.shape`, `df.info()`, `df.dtypes` |
| Summary stats | `df.describe()`, `df.describe(include="object")` |
| Missing values | `df.isna().sum().sort_values(ascending=False)` |
| Category counts | `df["col"].value_counts(dropna=False)` |
| Distribution | `df["col"].hist(bins=30)` or `sns.histplot(df, x="col")` |
| Target by group | `df.groupby("col")["target"].mean()` |
| Numeric relationships | `df.corr(numeric_only=True)`, `sns.heatmap(...)` |

**Common mistakes**
- Doing EDA on the full dataset and then choosing features using the test rows (a subtle leak). Look at test data as little as possible.
- Skipping `value_counts(dropna=False)` and missing hidden "missing" codes like `"?"`, `"Unknown"`, `0` or `-1`.

### 1. Missing values: drop, mean/median, KNN imputation

**What it is.** Most models cannot accept `NaN`. Options:

| Option | When | Watch out |
|---|---|---|
| Drop rows (`dropna`) | Very few rows missing, missing at random | You lose data; can bias the sample |
| Drop column | Mostly empty (for example > 70% missing) and not informative | Missingness itself may be informative |
| Mean / median imputation | Numeric; median for skewed data | Shrinks variance |
| Most frequent / constant `"Missing"` | Categorical | — |
| KNN imputation | Values can be guessed from similar rows | Slower; needs scaled features |
| Missing indicator | "Was it missing?" might carry signal | Adds columns |

**Analogy.** A form with a blank "age" box: you can bin the form, write the typical age, or look at the most similar forms and copy their age (KNN).

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer

ages = pd.DataFrame({"age": [25, np.nan, 35, 40, np.nan]})
print(SimpleImputer(strategy="median").fit_transform(ages).ravel())
# [25. 35. 35. 40. 35.]
print(SimpleImputer(strategy="mean").fit_transform(ages).ravel().round(2))
# [25.   33.33 33.33 40.   33.33]

X = np.array([[1, 2], [3, 4], [np.nan, 6], [8, 8]])
print(KNNImputer(n_neighbors=2).fit_transform(X))
# [[1.  2. ]
#  [3.  4. ]
#  [5.5 6. ]     <- mean of the 2 nearest rows' first column (3 and 8)
#  [8.  8. ]]

imp = SimpleImputer(strategy="median", add_indicator=True)
print(imp.fit_transform(ages))
# [[25.  0.]
#  [35.  1.]
#  [35.  0.]
#  [40.  0.]
#  [35.  1.]]
```

**Common mistakes**
- `df["age"].fillna(df["age"].median())` **before** the train/test split: the test rows influenced the median (leakage). Use `SimpleImputer` inside a Pipeline.
- Mean-imputing a skewed column (income) — the mean is pulled by outliers; use the median.
- Using KNN imputation on unscaled data: the column with the largest units dominates the distance.

### 2. Encoding: one-hot, ordinal, target encoding

**What it is.** Models need numbers, so text categories must be encoded.

- **One-hot encoding** — one 0/1 column per category. Safe for **nominal** data (no order: colour, city).
- **Ordinal encoding** — map categories to 0, 1, 2 in a meaningful order. Only for **ordinal** data (S < M < L, low < medium < high). Tree models also cope well with arbitrary ordinal codes.
- **Target encoding** — replace each category with the mean target for that category. Good for **high-cardinality** columns (thousands of zip codes) where one-hot would explode. Must be done with cross-fitting to avoid leakage.

**Analogy.** One-hot is a row of light switches, one per category. Ordinal is a dimmer dial. Target encoding replaces "city name" with "how often people in that city bought".

```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

colors = pd.DataFrame({"color": ["red", "green", "red", "blue"]})
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
print(ohe.fit_transform(colors))
# [[0. 0. 1.]
#  [0. 1. 0.]
#  [0. 0. 1.]
#  [1. 0. 0.]]
print(ohe.get_feature_names_out())      # ['color_blue' 'color_green' 'color_red']
print(ohe.transform(pd.DataFrame({"color": ["purple"]})))   # [[0. 0. 0.]]  unseen -> all zeros

sizes = pd.DataFrame({"size": ["M", "S", "L", "M"]})
ord_enc = OrdinalEncoder(categories=[["S", "M", "L"]])
print(ord_enc.fit_transform(sizes).ravel())   # [1. 0. 2. 1.]

# Target encoding by hand (to understand it)
df = pd.DataFrame({"city": ["A", "A", "A", "B", "B"], "bought": [1, 0, 1, 0, 0]})
print(df.groupby("city")["bought"].mean().round(3).to_dict())   # {'A': 0.667, 'B': 0.0}

# The safe sklearn version: smoothing + internal cross-fitting in fit_transform
# cv=2 only because this toy data has 5 rows; on real data keep the default cv=5
te = TargetEncoder(target_type="binary", cv=2, random_state=0)
encoded = te.fit_transform(df[["city"]], df["bought"])
print(encoded.shape)    # (5, 1)  values are shrunk towards the overall mean, so not exactly 0.667 / 0.0
```

**Common mistakes**
- Using `pd.get_dummies` on train and test separately: they can end up with **different columns**. Use `OneHotEncoder(handle_unknown="ignore")` fitted on train.
- Using the old argument `sparse=False`. In scikit-learn 1.2+ it is `sparse_output=False`.
- Ordinal-encoding a nominal column for a linear model: it invents an order (blue < green < red) that does not exist.
- Hand-made target encoding computed on all data: the row's own target leaks into its feature. Use `TargetEncoder`, whose `fit_transform` uses cross-fitting.
- Dropping the first dummy "to avoid the dummy trap" is only needed for unregularised linear regression; with regularised models it is usually unnecessary (`drop="first"` if you need it).

### 3. Scaling: StandardScaler, MinMax, log transforms

**What it is.** Put numeric columns on comparable scales.

- **StandardScaler**: `z = (x - mean) / std` → mean 0, std 1 (the z-score from Part 3).
- **MinMaxScaler**: `x_scaled = (x - min) / (max - min)` → range 0 to 1.
- **Log transform**: `log(1 + x)` (`np.log1p`) squashes long right tails (prices, counts, incomes). Use it when the column is skewed and positive.
- (Also: `RobustScaler` uses median and IQR, so outliers affect it less.)

**Which models need scaling?** Distance- or gradient-based ones: linear/logistic regression with regularisation, SVM, KNN, k-means, PCA, neural networks. **Tree models** (decision tree, random forest, gradient boosting) don't need it.

**Analogy.** Comparing a salary in rupees with an age in years is like comparing kilometres with millimetres — scaling puts them in the same units.

```python
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, FunctionTransformer

x = np.array([[1], [2], [3], [4], [5]], dtype=float)
print(StandardScaler().fit_transform(x).ravel().round(3))   # [-1.414 -0.707  0.     0.707  1.414]
print(MinMaxScaler().fit_transform(x).ravel())              # [0.   0.25 0.5  0.75 1.  ]

fares = np.array([0, 9, 99, 999])
print(np.log1p(fares).round(3))                              # [0.    2.303 4.605 6.908]
log_tf = FunctionTransformer(np.log1p, feature_names_out="one-to-one")  # use inside a Pipeline
```

**Common mistakes**
- Calling `scaler.fit_transform(X_test)`. Fit on train, then only `transform` the test set.
- Using `np.log` on data containing 0 (gives `-inf`). Use `np.log1p`.
- Scaling the target `y` of a classifier. Only features get scaled.

### 4. Outliers: IQR, z-score, capping

**What it is.** Values far from the rest. They can be errors (age = 999) or real but rare (a big order). Decide which before acting.

- **IQR rule**: outlier if `x < Q1 - 1.5*IQR` or `x > Q3 + 1.5*IQR`, where `IQR = Q3 - Q1`. Robust; works on skewed data.
- **z-score rule**: outlier if `|z| > 3`. Assumes roughly normal data; the outlier itself inflates the std, which can hide it (**masking**).
- **Capping (winsorising)**: clip values to the bounds instead of deleting rows.

```python
import pandas as pd

s = pd.Series([10, 12, 12, 13, 12, 11, 14, 13, 15, 102])
q1, q3 = s.quantile([0.25, 0.75])
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(q1, q3, iqr, low, high)        # 12.0 13.75 1.75 9.375 16.375
print(s[(s < low) | (s > high)].tolist())   # [102]

z = (s - s.mean()) / s.std(ddof=0)
print(round(z.iloc[-1], 2))          # 3.0  -> borderline: 102 inflated the std (masking)

capped = s.clip(lower=low, upper=high)
print(capped.tolist()[-1])           # 16.375
```

Inside a Pipeline, compute the bounds in `fit` (on train) — see the custom transformer in exercise 9.

**Common mistakes**
- Deleting outliers from the **test** set. The model will meet outliers in production; the test set must reflect reality.
- Removing real, important extremes (fraud, big customers) because a rule flagged them.
- Using z-scores on skewed columns. Use IQR, or log-transform first.

### 5. Imbalanced data: class weights, SMOTE

**What it is.** One class is rare (fraud 1%, churn 15%). A model can get 99% accuracy by always predicting "not fraud" — useless. Fixes:

- **Better metrics**: precision, recall, F1, ROC-AUC, PR-AUC instead of accuracy (Part 5).
- **Stratified splits**: `train_test_split(..., stratify=y)`, `StratifiedKFold`, so each split keeps the class ratio.
- **Class weights**: make mistakes on the rare class cost more. `class_weight="balanced"` sets weight = `n_samples / (n_classes * count_of_class)`.
- **SMOTE** (Synthetic Minority Over-sampling Technique): creates new minority examples by interpolating between a minority point and one of its nearest minority neighbours. Lives in `imbalanced-learn`.

**Analogy.** Class weights are a teacher saying "questions on the rare topic are worth 9 marks". SMOTE is writing extra practice questions on the rare topic by blending existing ones.

```python
from collections import Counter
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.datasets import make_classification
from imblearn.over_sampling import SMOTE

y = np.array([0] * 90 + [1] * 10)
print(compute_class_weight("balanced", classes=np.array([0, 1]), y=y).round(3))   # [0.556 5.   ]

X, y = make_classification(n_samples=1000, weights=[0.9, 0.1], flip_y=0, random_state=42)
print(Counter(y))                                   # Counter({0: 900, 1: 100})
X_res, y_res = SMOTE(random_state=42).fit_resample(X, y)
print(Counter(y_res))                               # Counter({0: 900, 1: 900})
```

Use SMOTE **only on training folds**, via the imbalanced-learn Pipeline:

```python
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

pipe = ImbPipeline([("smote", SMOTE(random_state=42)),
                    ("model", LogisticRegression(max_iter=1000))])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(cross_val_score(pipe, X, y, cv=cv, scoring="f1").mean())   # a number between 0 and 1, e.g. ~0.6-0.8
```

**Common mistakes**
- Running SMOTE **before** the train/test split: synthetic points built from test rows leak into training and inflate scores.
- Putting SMOTE inside a normal `sklearn.pipeline.Pipeline` — it fails because SMOTE has `fit_resample`, not `transform`. Use `imblearn.pipeline.Pipeline`.
- Judging the result with accuracy.

### 6. sklearn Pipeline and ColumnTransformer

**What it is.**
- A **`ColumnTransformer`** applies different preprocessing to different columns (numbers: impute + scale; categories: impute + one-hot) and glues the results side by side.
- A **`Pipeline`** chains steps: preprocessing then model. Calling `pipe.fit(X_train, y_train)` fits every step on train only; `pipe.predict(X_test)` applies the *learned* steps to new data.

Why it matters:
1. **No leakage** — cross-validation re-fits the imputer/scaler inside each fold.
2. **One object to save** — `joblib.dump(pipe, "model.joblib")` stores preprocessing and model together, so the API in week 13 just calls `pipe.predict(raw_dataframe)`.
3. **Tunable** — grid search can tune preprocessing choices too (`preprocess__num__imputer__strategy`).

```mermaid
flowchart LR
    X["Raw X (DataFrame)"] --> CT["ColumnTransformer"]
    CT --> NUM["numeric columns: SimpleImputer(median) then StandardScaler"]
    CT --> CAT["categorical columns: SimpleImputer(most_frequent) then OneHotEncoder"]
    NUM --> CONCAT["concatenate"]
    CAT --> CONCAT
    CONCAT --> M["LogisticRegression"]
    M --> P["predictions"]
```

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.DataFrame({
    "age":  [22, 38, 26, 35, np.nan, 54, 2, 27],
    "fare": [7.25, 71.28, 7.92, 53.10, 8.46, 51.86, 21.08, 11.13],
    "sex":  ["male", "female", "female", "female", "male", "male", "male", "female"],
    "port": ["S", "C", "S", "S", np.nan, "S", "S", "S"],
})
y = np.array([0, 1, 1, 1, 0, 0, 0, 1])

num_cols = ["age", "fare"]
cat_cols = ["sex", "port"]

numeric = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
preprocess = ColumnTransformer([
    ("num", numeric, num_cols),
    ("cat", categorical, cat_cols),
])
pipe = Pipeline([("preprocess", preprocess), ("model", LogisticRegression(max_iter=1000))])

pipe.fit(df, y)
print(pipe.named_steps["preprocess"].get_feature_names_out())
# ['num__age' 'num__fare' 'cat__sex_female' 'cat__sex_male' 'cat__port_C' 'cat__port_S']
print(pipe.predict(df.head(3)))      # [0 1 1]
```

Shortcut: `from sklearn.compose import make_column_selector` lets you pick columns by dtype: `make_column_selector(dtype_include="number")`.

To see transformed data as a DataFrame: `preprocess.set_output(transform="pandas")` (scikit-learn 1.2+; needs `sparse_output=False` in the one-hot step).

**Common mistakes**
- Preprocessing with pandas first and only putting the model in the Pipeline — you lose the leakage protection.
- Listing a column in both `num_cols` and `cat_cols`, or forgetting one (unlisted columns are **dropped** by default; `remainder="passthrough"` keeps them).
- Including the target column in `X`.

---

## Which technique when

```mermaid
flowchart TD
    START["Look at one column"] --> TYPE{"What type is it?"}

    TYPE -- "Numeric" --> NMISS{"Missing values?"}
    NMISS -- "Few, random" --> NDROP["Drop rows or median impute"]
    NMISS -- "Many but predictable from other columns" --> NKNN["KNNImputer (scale first)"]
    NMISS -- "Missingness may mean something" --> NIND["Median impute + add_indicator=True"]
    NMISS -- "None" --> NSKEW
    NDROP --> NSKEW
    NKNN --> NSKEW
    NIND --> NSKEW
    NSKEW{"Long right tail and positive?"}
    NSKEW -- Yes --> NLOG["log1p transform"]
    NSKEW -- No --> NOUT
    NLOG --> NOUT{"Outliers?"}
    NOUT -- "Data errors" --> NFIX["Fix or set to NaN, then impute"]
    NOUT -- "Real but extreme" --> NCAP["Cap with IQR bounds or use RobustScaler"]
    NOUT -- "None" --> NMODEL
    NFIX --> NMODEL
    NCAP --> NMODEL
    NMODEL{"Model type?"}
    NMODEL -- "Linear, SVM, KNN, neural net" --> NSCALE["StandardScaler (MinMax for bounded inputs)"]
    NMODEL -- "Tree-based" --> NNONE["No scaling needed"]

    TYPE -- "Categorical" --> CMISS{"Missing values?"}
    CMISS -- Yes --> CIMP["Most frequent, or constant 'Missing'"]
    CMISS -- No --> CORD
    CIMP --> CORD{"Natural order (S < M < L)?"}
    CORD -- Yes --> CORDE["OrdinalEncoder with explicit order"]
    CORD -- No --> CCARD{"How many categories?"}
    CCARD -- "Few (under ~15)" --> COHE["OneHotEncoder(handle_unknown='ignore')"]
    CCARD -- "Many (hundreds+)" --> CTE["TargetEncoder, or group rare levels into 'Other'"]

    TYPE -- "Target (classification)" --> TIMB{"Minority class under ~20%?"}
    TIMB -- Yes --> TFIX["Stratified CV + class_weight='balanced' first; try SMOTE in an imblearn Pipeline"]
    TIMB -- No --> TOK["Stratified CV, standard metrics"]
```

---

## Cheat sheet

| Task | Code |
|---|---|
| Missing counts | `df.isna().sum().sort_values(ascending=False)` |
| Numeric / categorical columns | `df.select_dtypes("number").columns`, `df.select_dtypes(exclude="number").columns` |
| Median impute | `SimpleImputer(strategy="median")` |
| Category impute | `SimpleImputer(strategy="most_frequent")` or `strategy="constant", fill_value="Missing"` |
| KNN impute | `KNNImputer(n_neighbors=5)` |
| Missing flag | `SimpleImputer(..., add_indicator=True)` |
| One-hot | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |
| Ordinal | `OrdinalEncoder(categories=[["low", "mid", "high"]])` |
| Target encoding | `TargetEncoder(target_type="binary")` |
| Standardise | `StandardScaler()` — `(x - mean) / std` |
| Min-max | `MinMaxScaler()` — `(x - min) / (max - min)` |
| Robust scale | `RobustScaler()` — `(x - median) / IQR` |
| Log | `np.log1p(x)`, `FunctionTransformer(np.log1p, feature_names_out="one-to-one")` |
| Binning | `pd.cut(x, bins=[...])`, `pd.qcut(x, q=4)`, `KBinsDiscretizer` |
| IQR bounds | `Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`; `s.clip(lower, upper)` |
| Class weights | `LogisticRegression(class_weight="balanced")` |
| SMOTE | `imblearn.pipeline.Pipeline([("smote", SMOTE()), ("model", ...)])` |
| Combine column steps | `ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])` |
| Full pipeline | `Pipeline([("preprocess", ct), ("model", clf)])` |
| CV score | `cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))` |
| Feature names | `pipe.named_steps["preprocess"].get_feature_names_out()` |
| Save / load | `joblib.dump(pipe, path)`, `joblib.load(path)` |

---

## Practice exercises

1. **(Easy)** Load any CSV (for example Titanic `train.csv` from week 7) and print the top 5 columns by percentage missing.
   *Hint:* `df.isna().mean()`.
2. **(Easy)** One-hot encode `["cat", "dog", "cat", "fish"]` with `OneHotEncoder`, then transform `["bird"]`. What do you get and why?
   *Hint:* `handle_unknown`.
3. **(Easy)** Apply `StandardScaler` and `MinMaxScaler` to `[10, 20, 30, 1000]`. Which one is more affected by 1000? Try `RobustScaler`.
4. **(Medium)** Create a skewed column with `np.random.default_rng(0).lognormal(3, 1, 1000)`. Compare skew before and after `np.log1p` (`scipy.stats.skew`).
5. **(Medium)** Flag outliers in the same column with the IQR rule and with `|z| > 3`. Which flags more? Why?
6. **(Medium)** On `make_classification(weights=[0.95, 0.05])`, compare 5-fold F1 of `LogisticRegression()` vs `LogisticRegression(class_weight="balanced")`.
7. **(Medium)** Show leakage: scale the whole dataset with `StandardScaler` *before* `cross_val_score`, then do it properly inside a Pipeline. Compare (the difference may be small with scaling — explain why it is still wrong).
8. **(Hard)** Build a `ColumnTransformer` for Titanic with `make_column_selector`, wrap it in a Pipeline, and print `get_feature_names_out()`.
9. **(Hard)** Write a custom transformer `IQRCapper(BaseEstimator, TransformerMixin)` that learns bounds in `fit` and clips in `transform`, and use it in a Pipeline.

<details>
<summary>Answers</summary>

1. `df.isna().mean().sort_values(ascending=False).head(5) * 100`. For Titanic: Cabin about 77%, Age about 20%, Embarked about 0.2%.
2. `[[0. 0. 0.]]` with `handle_unknown="ignore"` — an unseen category becomes all zeros. With the default `"error"` it raises a `ValueError`.
3. MinMax squeezes 10, 20, 30 into about 0.00–0.02 because 1000 sets the max; StandardScaler is also pulled. RobustScaler uses median and IQR, so the first three values keep a sensible spread.
4. Skew drops from a large positive value (around 4–6) to close to 0, because the log of a log-normal variable is normal.
5. IQR flags more points on the right tail; z-scores assume normality and the big values inflate the std, so fewer exceed 3.
6. The balanced version usually has noticeably higher F1 (better recall on the rare class) at the cost of some precision.
7. Scaling before CV lets each validation fold's mean/std influence training. With scaling the effect is tiny because mean and std barely change between folds, but for imputation, target encoding or SMOTE the same mistake can inflate scores a lot. Pipelines make it impossible.
8.
```python
from sklearn.compose import ColumnTransformer, make_column_selector
ct = ColumnTransformer([
    ("num", numeric, make_column_selector(dtype_include="number")),
    ("cat", categorical, make_column_selector(dtype_exclude="number")),
])
```
(Drop `PassengerId`, `Name`, `Ticket`, `Cabin` and the target first.)
9.
```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
```
</details>

---

## Interview questions

1. **What is data leakage? Give two examples.**
<details><summary>Answer</summary>When information that would not be available at prediction time influences training, so validation scores are too optimistic. Examples: imputing or scaling with statistics from the whole dataset before splitting; a feature that is created after the outcome (for example "refund issued" when predicting fraud); SMOTE before the split.</details>

2. **How do you handle missing values?**
<details><summary>Answer</summary>First understand why they are missing. Then: drop if very few and random; median (numeric) or most-frequent/"Missing" (categorical) imputation; KNN or iterative imputation when other columns predict it; add a missing-indicator when missingness may be informative. Always fit the imputer on training data only, inside a Pipeline.</details>

3. **One-hot vs ordinal vs target encoding?**
<details><summary>Answer</summary>One-hot for nominal categories with few levels. Ordinal when there is a real order (or for tree models). Target encoding for high-cardinality columns, with smoothing and cross-fitting to avoid leaking the target.</details>

4. **Which models need feature scaling and why?**
<details><summary>Answer</summary>Models based on distances or gradient descent: KNN, SVM, k-means, PCA, regularised linear/logistic regression, neural networks — otherwise large-unit features dominate. Tree models split on thresholds per feature, so scaling does not change them.</details>

5. **StandardScaler vs MinMaxScaler?**
<details><summary>Answer</summary>StandardScaler gives mean 0 and std 1 and is the usual default. MinMaxScaler maps to [0, 1], useful when a bounded range is needed (image pixels, some neural nets) but very sensitive to outliers. RobustScaler is best when there are outliers.</details>

6. **How do you detect and treat outliers?**
<details><summary>Answer</summary>Visualise (box plot, histogram), then use the IQR rule (robust) or z-scores (roughly normal data). Decide whether they are errors (fix or remove) or real (keep, cap, log-transform, or use robust models). Never drop outliers from the test set.</details>

7. **Your dataset has 2% positives. What do you do?**
<details><summary>Answer</summary>Use stratified splits and metrics like PR-AUC, recall, F1; try class weights first; try SMOTE or undersampling inside an imblearn Pipeline applied only to training folds; tune the decision threshold for the business cost of false positives vs false negatives.</details>

8. **Why use a Pipeline and ColumnTransformer?**
<details><summary>Answer</summary>They apply different preprocessing per column type, prevent leakage by fitting all steps on training folds only during cross-validation, make the code reproducible, allow tuning preprocessing with grid search, and give one object to save and deploy.</details>

9. **What does `handle_unknown="ignore"` do and why does it matter in production?**
<details><summary>Answer</summary>A category not seen in training is encoded as all zeros instead of raising an error, so the deployed model does not crash when new categories appear.</details>

---

## Resources

### Watch
- [Krish Naik (your course instructor)](https://www.youtube.com/@krishnaik06) — feature engineering and EDA project walkthroughs alongside Part 4.
- [StatQuest with Josh Starmer](https://www.youtube.com/@statquest) — refresh distributions, z-scores and IQR when needed.
- [Corey Schafer](https://www.youtube.com/@coreyms) — pandas skills for EDA (groupby, filtering, plotting).

### Read
- [scikit-learn — preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html) — week 7, the reference for scalers and encoders.
- [imbalanced-learn docs](https://imbalanced-learn.org/stable/) — week 7, SMOTE and the imblearn Pipeline.
- [Python for Data Analysis — Wes McKinney](https://wesmckinney.com/book/) — data cleaning and missing-data chapters for EDA.
- [Hands-On Machine Learning (Géron) — code repo](https://github.com/ageron/handson-ml3) — chapter 2 notebook is a classic end-to-end preprocessing pipeline.

### Do
- [Kaggle Learn — Feature engineering](https://www.kaggle.com/learn/feature-engineering) — week 7, short exercises on creating and selecting features.
- [Kaggle Learn — Intermediate ML (pipelines, leakage)](https://www.kaggle.com/learn/intermediate-machine-learning) — week 7, do the missing values, categorical, pipelines and leakage lessons before the mini project.
- Your mini project: `practice/w07-titanic-pipeline/`.

---

## Self-check

- [ ] I can run a structured EDA (shape, types, missing, distributions, target by group) on a new CSV.
- [ ] I can choose between dropping, median imputation, KNN imputation and a missing indicator, and explain why.
- [ ] I can use one-hot, ordinal and target encoding correctly and know when each fits.
- [ ] I know which models need scaling and can pick StandardScaler, MinMaxScaler, RobustScaler or a log transform.
- [ ] I can find outliers with IQR and z-scores and cap them without leaking test data.
- [ ] I can handle an imbalanced target with stratified CV, class weights and SMOTE (in an imblearn Pipeline).
- [ ] I can build a `ColumnTransformer` + `Pipeline`, cross-validate it, and print feature names.
- [ ] I can explain data leakage with two concrete examples.
- [ ] I can save a fitted Pipeline with `joblib` and reload it to predict on raw data.
