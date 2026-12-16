# Part 5 — Supervised ML: study guide

Supervised learning means teaching a model from examples where you already know the answer (house price, churned yes/no, fraud yes/no). It is the bread and butter of industry ML: most data scientist and ML engineer interviews spend more time here than anywhere else, and most production models on tabular business data are supervised models.

This guide covers regression, classification, trees and ensembles, tuning, and the basics of time series.

---

## Where it fits

| Plan week | Title | Mini project | Folder |
|---|---|---|---|
| 8 | Regression | House price prediction | `practice/w08-house-prices/` |
| 9 | Classification | Customer churn classifier | `practice/w09-churn-classifier/` |
| 10 | Trees and ensembles | Credit card fraud detection | `practice/w10-fraud-detection/` |
| 12 | Tuning and time series | Kaggle: Spaceship Titanic | `practice/w12-spaceship-titanic/` |

- Course: Krish Naik's bootcamp, **Part 5 — Supervised ML** (week 12 adds time-series basics as a market skill).
- Week 11 (unsupervised) lives in `06-unsupervised-ml/`.
- Portfolio projects that build on this part: Big project 1 (churn system, from week 9) and Big project 3 (`projects/p3-demand-forecasting/`, weeks 12–15).
- It assumes Part 4 (week 7): `Pipeline`, `ColumnTransformer`, imputing, encoding and scaling.

---

## The big picture

Every supervised project follows the same loop. Learn this loop once and every week of this part is a variation of it.

```mermaid
flowchart LR
    A["Raw data"] --> B["Split: train / test"]
    B --> C["Preprocess (fit on train only)"]
    C --> D["Train model"]
    D --> E["Cross-validate and tune"]
    E --> F{"Good enough?"}
    F -- "No" --> G["New features or new model"]
    G --> C
    F -- "Yes" --> H["Final check on test set"]
    H --> I["Save pipeline with joblib"]
```

Words you will see everywhere:

- **Feature** (X): an input column, for example `GrLivArea` (living area).
- **Target** (y): the column you want to predict, for example `SalePrice`.
- **Regression**: the target is a number. **Classification**: the target is a category.
- **Training**: the model looks at X and y and adjusts its internal numbers (parameters) to make good predictions.
- **Hyperparameter**: a setting you choose before training (for example tree depth). The model does not learn it; you tune it.

---

## Which model when

Use this as a first guess, not a law. Always compare against a simple baseline.

```mermaid
flowchart TD
    S["What are you predicting?"] --> N["A number (regression)"]
    S --> C["A category (classification)"]
    S --> T["A number over time (forecast)"]
    N --> N1{"Need to explain each coefficient?"}
    N1 -- "Yes" --> N2["Linear regression, Ridge, Lasso"]
    N1 -- "No, want accuracy" --> N3["Gradient boosting: LightGBM / XGBoost"]
    C --> C1{"Small data or need simple explanation?"}
    C1 -- "Yes" --> C2["Logistic regression (baseline always)"]
    C1 -- "No" --> C3{"Mostly tabular columns?"}
    C3 -- "Yes" --> C4["Random forest, then boosted trees"]
    C3 -- "Text, images" --> C5["Deep learning (later parts)"]
    C --> C6{"Very imbalanced, e.g. fraud?"}
    C6 -- "Yes" --> C7["Boosted trees + class weights, judge by PR-AUC"]
    T --> T1["Naive baseline, then ARIMA / Prophet, then LightGBM with lag features"]
```

Quick rules of thumb:

| Situation | Try first | Then |
|---|---|---|
| Tabular data, any size | Logistic / linear regression as baseline | LightGBM or XGBoost |
| Many correlated features | Ridge | ElasticNet |
| Want automatic feature selection | Lasso | Tree feature importance + SHAP |
| Very small dataset (< 1,000 rows) | Logistic regression, SVM | Random forest |
| Text features (bag of words) | Naive Bayes, logistic regression | Transformers (Part 10) |
| Need probability for a decision | Logistic regression or boosted trees | Calibrate with `CalibratedClassifierCV` |

---

## Concepts

### Week 8 — Regression

#### 1. Linear regression and the cost function

**What it is.** Linear regression draws the best straight line (or flat plane, with many features) through your data: `prediction = w1*x1 + w2*x2 + ... + b`. The `w` values are **weights** (how much each feature matters) and `b` is the **intercept**.

"Best" is defined by a **cost function** (also called loss). For regression the usual one is **mean squared error (MSE)**: the average of (prediction − actual)². Squaring makes big mistakes count a lot more than small ones and keeps every error positive.

**Analogy.** You are adjusting a ruler on a scatter plot until the total "stretch" of rubber bands from each point to the ruler is as small as possible.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4]])   # one feature, 4 rows (2D!)
y = np.array([3, 5, 7, 9])           # y = 2x + 1
model = LinearRegression().fit(X, y)
print(model.coef_, model.intercept_)
print(model.predict([[5]]))
# [2.] 1.0
# [11.]
```

**Common mistakes**
- Passing a 1D array as X. scikit-learn wants 2D: use `df[["col"]]` (double brackets) or `x.reshape(-1, 1)`.
- Reading coefficients as importance when features are on different scales. Scale first, then compare.
- Assuming a linear model is useless on curvy data. Add transformed features (log, squares) and it often works.

#### 2. Gradient descent (write it once by hand)

**What it is.** Gradient descent is how many models find their weights. Start with random weights, measure the cost, work out which direction makes the cost go down (the **gradient** = slope of the cost), take a small step that way, repeat. The step size is the **learning rate**.

**Analogy.** Walking down a foggy hill: you cannot see the bottom, but you can feel which way the ground slopes under your feet. Small steps downhill, again and again.

```python
import numpy as np

x = np.array([1, 2, 3, 4], dtype=float)
y = np.array([3, 5, 7, 9], dtype=float)
w, b, lr = 0.0, 0.0, 0.05

for i in range(2000):
    pred = w * x + b
    error = pred - y
    loss = (error ** 2).mean()                 # MSE
    dw = 2 * (error * x).mean()               # d(loss)/dw
    db = 2 * error.mean()                      # d(loss)/db
    w -= lr * dw
    b -= lr * db
    if i in (0, 10, 100):
        print(i, round(loss, 4))
print(round(w, 2), round(b, 2))
# 0 41.0
# 10 0.0101
# 100 0.0007
# 2.0 1.0
```

**Common mistakes**
- Learning rate too big: the loss explodes to `inf` or `nan`. Too small: it barely moves. Try 0.1, 0.01, 0.001.
- Not scaling features. With one feature in thousands and another in fractions, gradient descent zig-zags and crawls.
- Forgetting the minus sign: `w -= lr * dw` (go downhill), not `+=`.

#### 3. Ridge, Lasso and ElasticNet

**What it is.** These are linear regression plus a **penalty** for large weights. This is called **regularisation** and it stops the model from over-trusting any one feature.

- **Ridge (L2)**: penalty = sum of squared weights. Shrinks all weights a bit; never exactly to zero. Good when many features are correlated.
- **Lasso (L1)**: penalty = sum of absolute weights. Pushes some weights to exactly zero, so it **selects features**.
- **ElasticNet**: a mix of both (`l1_ratio` controls the mix).
- `alpha` is the penalty strength. `alpha=0` is plain linear regression. Bigger alpha = simpler model.

**Analogy.** A budget. Ridge tells every department to cut spending a little. Lasso closes some departments entirely.

```python
import numpy as np
from sklearn.linear_model import Lasso, Ridge

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5))
y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.5, size=200)  # only 2 useful features

print(Ridge(alpha=1.0).fit(X, y).coef_.round(2))
print(Lasso(alpha=0.1).fit(X, y).coef_.round(2))
# output (approx.):
# [ 2.98 -1.99  0.02 -0.03  0.01]
# [ 2.88 -1.89  0.   -0.    0.  ]    <- Lasso zeroed the useless ones
```

**Common mistakes**
- Not scaling before Ridge/Lasso. The penalty treats all weights equally, so features must be on the same scale (`StandardScaler`).
- Picking alpha by eye. Use cross-validation (`RidgeCV`, `LassoCV`, or `GridSearchCV`).
- Lasso warning "did not converge": raise `max_iter` (for example 50,000) or scale the data.

#### 4. MAE, RMSE, R² and adjusted R²

- **MAE** (mean absolute error): average size of the error, in the target's units. Easy to explain: "we are off by 12,000 dollars on average".
- **RMSE** (root mean squared error): like MAE but punishes big errors more. Same units as the target.
- **R²**: share of the target's variation the model explains. 1.0 = perfect, 0 = no better than predicting the mean, negative = worse than the mean.
- **Adjusted R²**: R² with a penalty for each extra feature, so adding junk columns does not look like progress. Formula: `1 - (1 - R²) * (n - 1) / (n - p - 1)` where n = rows, p = features.

```python
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

y_true = [3, 5, 2, 7]
y_pred = [2.5, 5, 4, 8]
mae = mean_absolute_error(y_true, y_pred)
rmse = root_mean_squared_error(y_true, y_pred)   # sklearn 1.4+
r2 = r2_score(y_true, y_pred)
n, p = 4, 1
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print(round(mae, 3), round(rmse, 3), round(r2, 3), round(adj_r2, 3))
# 0.875 1.146 0.644 0.466
```

**Common mistakes**
- Using `mean_squared_error(..., squared=False)`: that argument is deprecated/removed. Use `root_mean_squared_error`.
- Comparing RMSE across different targets (log price vs price). Only compare on the same scale.
- Reporting training-set R². Always report test or cross-validated numbers.

#### 5. Train/test split and k-fold cross-validation

**What it is.** You must judge a model on data it has not seen. A **train/test split** holds back, say, 20% of rows. **k-fold cross-validation (CV)** splits the training data into k parts, trains k times, each time testing on a different part, and averages the k scores. That average is much more stable than one split.

**Analogy.** A student who only practises with the exam paper gets 100%. A fair teacher keeps the exam hidden (test set) and gives several mock tests (folds) along the way.

```python
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split

X, y = make_regression(n_samples=500, n_features=10, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(Ridge(), X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
print(len(scores), round(-scores.mean(), 2))
# 5 10.2   (approx.)
```

**Common mistakes**
- scikit-learn scorers are "higher is better", so error metrics come back negative (`neg_root_mean_squared_error`). Flip the sign when printing.
- Scaling or imputing on the full dataset before splitting. That leaks test information. Put preprocessing inside a `Pipeline` so CV refits it per fold.
- Using `KFold` for classification with rare classes. Use `StratifiedKFold` so each fold keeps the class ratio.

#### 6. Bias–variance trade-off, under- and overfitting

- **Underfitting (high bias)**: model too simple. Bad on train and test. Example: a straight line through a curve.
- **Overfitting (high variance)**: model memorises noise. Great on train, bad on test. Example: a very deep tree.
- The sweet spot is in the middle. Regularisation, more data, simpler models and early stopping fight overfitting; more features and more flexible models fight underfitting.

**Analogy.** Underfitting is a student who only learned "the answer is usually C". Overfitting is a student who memorised last year's paper word for word.

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

X, y = make_regression(n_samples=300, n_features=5, noise=20, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
for depth in [1, 4, None]:
    m = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X_tr, y_tr)
    print(depth, round(m.score(X_tr, y_tr), 2), round(m.score(X_te, y_te), 2))
# output (approx.):
# 1 0.33 0.27       <- underfit: both low
# 4 0.83 0.62
# None 1.0 0.55     <- overfit: perfect train, worse test
```

**Common mistakes**
- Looking only at the test score. The gap between train and test tells you which problem you have.
- Tuning against the test set until it looks good. Then the test set is no longer a fair exam. Tune with CV; touch the test set once.

### Week 9 — Classification

#### 7. Logistic regression and the sigmoid

**What it is.** Despite the name, logistic regression is a **classifier**. It computes a linear score like linear regression, then squashes it into a probability between 0 and 1 with the **sigmoid** function: `sigmoid(z) = 1 / (1 + e^-z)`. If the probability is above a **threshold** (0.5 by default) it predicts class 1.

**Analogy.** A dimmer switch rather than an on/off switch: it gives "how likely", then you decide where "on" starts.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

sigmoid = lambda z: 1 / (1 + np.exp(-z))
print(sigmoid(np.array([-2, 0, 2])).round(4))
# [0.1192 0.5    0.8808]

X = np.array([[1], [2], [3], [6], [7], [8]])
y = np.array([0, 0, 0, 1, 1, 1])
clf = LogisticRegression().fit(X, y)
print(clf.predict_proba([[4.5]])[:, 1].round(2))
# [0.5]   (exactly between the groups)
```

**Common mistakes**
- Using `predict()` when the business needs a ranking or custom threshold. Use `predict_proba()[:, 1]`.
- Forgetting to scale: the default L2 penalty (`C=1.0`) treats all features alike. Note `C` is the *inverse* of strength: smaller C = stronger regularisation.
- "ConvergenceWarning": scale features or raise `max_iter=1000`.

#### 8. KNN and Naive Bayes

- **K-nearest neighbours (KNN)**: to classify a new point, find the k most similar rows in the training data and take a vote. No real training; all work happens at prediction time. Needs scaled features because it uses distance.
- **Naive Bayes**: uses probability rules (Bayes' theorem) and "naively" assumes features are independent given the class. Very fast; great for text. `GaussianNB` for numbers, `MultinomialNB` for word counts.

**Analogy.** KNN: "Tell me who your neighbours are and I'll tell you who you are." Naive Bayes: a doctor who multiplies the odds of each symptom separately, even though symptoms are related.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
print(round(cross_val_score(knn, X, y, cv=5).mean(), 3))
print(round(cross_val_score(GaussianNB(), X, y, cv=5).mean(), 3))
# output (approx.):
# 0.96
# 0.953
```

**Common mistakes**
- KNN without scaling: the column with the biggest numbers dominates the distance.
- KNN on huge datasets: prediction becomes slow because it compares against every row.
- `GaussianNB` on sparse one-hot output: it needs a dense array (`OneHotEncoder(sparse_output=False)`).

#### 9. Support Vector Machines and kernels

**What it is.** An SVM finds the boundary that separates classes with the **widest margin** (the biggest gap to the nearest points, called support vectors). A **kernel** lets it draw curved boundaries by implicitly mapping data into a higher dimension. `kernel="rbf"` (default) handles most curvy problems; `kernel="linear"` is for many features like text.

**Analogy.** Laying the widest possible road between two villages. The houses right at the roadside (support vectors) decide where the road goes.

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

X, y = make_moons(n_samples=300, noise=0.2, random_state=0)
for k in ["linear", "rbf"]:
    print(k, round(cross_val_score(SVC(kernel=k), X, y, cv=5).mean(), 3))
# output (approx.):
# linear 0.86
# rbf 0.96      <- curved boundary fits the moons
```

**Common mistakes**
- No scaling. SVMs are very sensitive to feature scale.
- Asking for `predict_proba` without `SVC(probability=True)` (it is slower because it runs internal CV).
- Training SVC on 100,000+ rows: it scales badly. Use `LinearSVC` or a tree model instead.

#### 10. Confusion matrix, precision, recall, F1

The **confusion matrix** counts the four outcomes:

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | TN (true negative) | FP (false positive, false alarm) |
| **Actual 1** | FN (false negative, missed) | TP (true positive) |

- **Precision** = TP / (TP + FP): of the ones you flagged, how many were right?
- **Recall** = TP / (TP + FN): of the real positives, how many did you catch?
- **F1** = harmonic mean of precision and recall: one number that is high only if both are.
- **Accuracy** = (TP + TN) / all. Misleading when classes are imbalanced.

**Analogy.** A fishing net. Precision: how much of your catch is fish (not boots). Recall: how many of the fish in the lake you caught.

```python
from sklearn.metrics import classification_report, confusion_matrix

y_true = [1, 0, 1, 1, 0, 0, 1, 0]
y_pred = [1, 0, 0, 1, 0, 1, 1, 0]
print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, digits=2))
# [[3 1]
#  [1 3]]
#               precision    recall  f1-score   support
#            0       0.75      0.75      0.75         4
#            1       0.75      0.75      0.75         4
#     accuracy                           0.75         8
```

**Common mistakes**
- Reading the matrix the wrong way round. In scikit-learn, **rows are actual, columns are predicted**.
- Reporting only accuracy on imbalanced data. With 0.17% fraud, "never fraud" scores 99.83% accuracy and catches nothing.

#### 11. ROC-AUC vs PR-AUC

- **ROC curve**: plots recall (true positive rate) against false positive rate for every threshold. **ROC-AUC** is the area under it: the chance that a random positive gets a higher score than a random negative. 0.5 = coin flip, 1.0 = perfect.
- **PR curve**: precision against recall for every threshold. **PR-AUC** (in scikit-learn: `average_precision_score`) focuses on the positive class.
- When positives are rare (fraud, rare disease), ROC-AUC looks great too easily because there are so many true negatives. **Use PR-AUC for imbalanced problems.** The baseline PR-AUC equals the positive rate (for example 0.0017 for fraud), so 0.80 is excellent.

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=20000, weights=[0.99], random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
proba = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print("ROC-AUC", round(roc_auc_score(y_te, proba), 3))
print("PR-AUC ", round(average_precision_score(y_te, proba), 3))
# output (approx.):
# ROC-AUC 0.90     <- looks great
# PR-AUC  0.45     <- the honest picture for the rare class
```

**Common mistakes**
- Passing hard predictions (`predict`) into AUC functions. They need scores or probabilities.
- Comparing PR-AUC across datasets with different positive rates. The baseline differs.

#### 12. Choosing a threshold from business cost

**What it is.** The 0.5 threshold is arbitrary. If missing a churner costs 5 times more than a retention offer, you should flag more customers, even with more false alarms. Write down a cost per outcome, try every threshold, and pick the cheapest.

```python
import numpy as np

def best_threshold(y_true, proba, cost_fp=1, cost_fn=5):
    y_true = np.asarray(y_true)
    best = None
    for t in np.arange(0.05, 0.95, 0.01):
        pred = proba >= t
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        cost = fp * cost_fp + fn * cost_fn
        if best is None or cost < best[1]:
            best = (round(t, 2), cost)
    return best

y = np.array([0, 0, 0, 0, 1, 1, 0, 1])
p = np.array([0.1, 0.2, 0.35, 0.4, 0.3, 0.8, 0.6, 0.9])
print(best_threshold(y, p))
# (0.21, 3)   -> flag anyone at or above 0.21: 3 false alarms, no missed churners
```

**Common mistakes**
- Choosing the threshold on the test set. Choose it on validation data or out-of-fold predictions (`cross_val_predict`), then confirm on test.
- Forgetting to save the threshold with the model. The pipeline alone predicts at 0.5.

### Week 10 — Trees and ensembles

#### 13. Decision trees: Gini, entropy, pruning

**What it is.** A decision tree asks yes/no questions ("tenure < 12?") and splits the data until groups are pure. It picks each question to reduce **impurity**:

- **Gini** = 1 − Σ p². A 50/50 node has Gini 0.5; a 90/10 node has 0.18; a pure node has 0.
- **Entropy** = −Σ p·log2(p). 50/50 = 1.0; 90/10 ≈ 0.469; pure = 0.
- **Pruning** stops a tree growing too deep (overfitting): `max_depth`, `min_samples_leaf`, or cost-complexity pruning `ccp_alpha`.

**Analogy.** The game "20 questions": each question should split the remaining options as cleanly as possible.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
for d in [2, 4, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=0)
    print(d, round(cross_val_score(t, X, y, cv=5).mean(), 3))
print(export_text(DecisionTreeClassifier(max_depth=2).fit(X, y), feature_names=list(X.columns)))
# output (approx.):
# 2 0.92
# 4 0.93
# None 0.91
# |--- worst radius <= 16.80
# |   |--- worst concave points <= 0.14 ...
```

**Common mistakes**
- Leaving `max_depth=None` and trusting the training score.
- Thinking trees need scaling. They do not (splits are on order, not distance), but scaling does no harm.

#### 14. Random forest and bagging

**Bagging** (bootstrap aggregating): train many models on random resamples of the rows and average them. A **random forest** is bagging of decision trees where each split also only looks at a random subset of features. Many noisy, different trees average into a stable, accurate model.

**Analogy.** Asking 300 people to guess the weight of a cow. Individually they are off; the average is remarkably close ("wisdom of the crowd").

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

X, y = load_breast_cancer(return_X_y=True)
rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)
print(round(cross_val_score(rf, X, y, cv=5).mean(), 3))
# 0.96   (approx., better than a single tree)
```

**Common mistakes**
- For imbalanced data forgetting `class_weight="balanced"` (or `"balanced_subsample"`).
- Trusting `feature_importances_` blindly: it favours high-cardinality columns (many unique values). Cross-check with permutation importance or SHAP.

#### 15. Boosting: AdaBoost and gradient boosting

**Boosting** trains trees **one after another**, each new tree focusing on the mistakes of the previous ones.

- **AdaBoost**: gives misclassified rows more weight for the next tree.
- **Gradient boosting**: each new tree predicts the remaining errors (residuals) of the current model, and is added with a small **learning rate**.

**Analogy.** Bagging is a committee voting at once. Boosting is a relay of tutors, each one working on what the student still gets wrong.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

X, y = load_breast_cancer(return_X_y=True)
print(round(cross_val_score(AdaBoostClassifier(random_state=0), X, y, cv=5).mean(), 3))
print(round(cross_val_score(HistGradientBoostingClassifier(random_state=0), X, y, cv=5).mean(), 3))
# output (approx.):
# 0.96
# 0.97
```

**Common mistakes**
- Too many trees with a high learning rate: overfits. Lower `learning_rate` (0.05) and use early stopping.
- Using `GradientBoostingClassifier` on big data. `HistGradientBoostingClassifier` is far faster.

#### 16. XGBoost, LightGBM and CatBoost

Three popular, very fast gradient boosting libraries:

| Library | Strength | Install |
|---|---|---|
| XGBoost | Mature, robust, strong regularisation | `pip install xgboost` |
| LightGBM | Fastest on large data, leaf-wise growth | `pip install lightgbm` |
| CatBoost | Handles categorical columns natively, good defaults | `pip install catboost` |

All three follow the scikit-learn API (`fit`, `predict`, `predict_proba`), so they drop into a `Pipeline`. Key knobs: `n_estimators`, `learning_rate`, `max_depth` / `num_leaves`, `subsample`, `colsample_bytree`, and for imbalance `scale_pos_weight` (≈ negatives / positives).

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

X, y = load_breast_cancer(return_X_y=True)
xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, eval_metric="logloss")
lgb = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1)
print(round(cross_val_score(xgb, X, y, cv=5).mean(), 3))
print(round(cross_val_score(lgb, X, y, cv=5).mean(), 3))
# output (approx.):
# 0.97
# 0.97
```

**Common mistakes**
- LightGBM printing hundreds of "[Warning] No further splits" lines: pass `verbose=-1`.
- XGBoost wanting numeric labels: map `"Yes"/"No"` to `1/0` first.
- On Windows, LightGBM/XGBoost run multi-threaded; if your laptop freezes, set `n_jobs=4`.

#### 17. Feature importance vs SHAP values

- **Feature importance** (built in): how much each feature reduced impurity across all trees. Global only ("which features matter overall"), and biased toward high-cardinality features.
- **SHAP values**: for **one prediction**, how much each feature pushed the score up or down from the average. Additive: base value + sum of SHAP values = the model's output. Works globally (average absolute SHAP) and locally (explain one customer).

**Analogy.** Feature importance says "salary and age matter in loan decisions". SHAP says "for *this* applicant, the low salary cost 0.3 and the age added 0.1".

```python
import shap
from sklearn.datasets import load_breast_cancer
from xgboost import XGBClassifier

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
model = XGBClassifier(n_estimators=200, max_depth=3).fit(X, y)
explainer = shap.TreeExplainer(model)
sv = explainer(X)                 # an Explanation object
print(sv.values.shape)            # (569, 30): one value per row per feature
shap.plots.waterfall(sv[0])       # explain row 0
# (569, 30)
```

**Common mistakes**
- Treating SHAP as causation. It explains the *model*, not the real world.
- Running `KernelExplainer` on big data: very slow. Use `TreeExplainer` for tree models.
- For XGBoost binary models, SHAP values are in **log-odds**, not probability. Say so on your charts.

#### 18. Why boosted trees win on tabular data

On spreadsheets of mixed columns, gradient-boosted trees usually beat neural networks because:

- They handle different scales, skewed distributions, missing values and interactions without much preprocessing.
- They find sharp thresholds ("tenure < 3 months") that real business rules often follow.
- They train in seconds to minutes on a laptop and need less data than deep learning.
- Neural nets shine on images, audio and text, where raw inputs have spatial or sequential structure.

**Common mistakes**
- Skipping the simple baseline. If logistic regression is within 1% of XGBoost, the simpler model may be the better business choice (easier to explain, cheaper to run).

### Week 12 — Tuning and time series

#### 19. GridSearchCV and RandomizedSearchCV

- **GridSearchCV**: tries every combination in a grid with cross-validation. Thorough but slow (grid size multiplies).
- **RandomizedSearchCV**: samples `n_iter` random combinations. Usually finds a near-best setting much faster.
- Address pipeline steps with `stepname__param`, for example `model__alpha`.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])
grid = GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1, 10]}, cv=5, scoring="roc_auc")
grid.fit(X, y)
print(grid.best_params_, round(grid.best_score_, 4))
# {'model__C': 0.1} 0.995   (approx.)
```

**Common mistakes**
- Huge grids (5 params × 10 values = 100,000 fits). Start random, then narrow.
- Reporting `best_score_` as your final result. It is optimistically biased; confirm on a held-out test set.

#### 20. Optuna for smarter tuning

**Optuna** is a tuning library that learns from earlier trials which areas of the search space look promising (Bayesian-style search, default sampler TPE). You write an `objective(trial)` function that suggests parameters, trains, and returns a score.

```python
import optuna
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

X, y = load_breast_cancer(return_X_y=True)

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
    }
    model = RandomForestClassifier(**params, n_jobs=-1, random_state=0)
    return cross_val_score(model, X, y, cv=3, scoring="roc_auc").mean()

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)
print(study.best_params, round(study.best_value, 4))
# {'n_estimators': 412, 'max_depth': 9, 'min_samples_leaf': 2} 0.99   (yours will differ)
```

**Common mistakes**
- Forgetting `direction="maximize"` when returning accuracy or AUC (the default is minimise).
- Use `suggest_float(..., log=True)` for learning rates and regularisation (they span orders of magnitude).

#### 21. Data leakage and how to spot it

**Leakage** = information that would not be available at prediction time sneaks into training. The model looks brilliant in testing and fails in production.

Typical sources:
- **Target leakage**: a feature created after the outcome (for example `refund_issued` when predicting fraud).
- **Train–test contamination**: scaling, imputing or target-encoding on all data before splitting.
- **Time leakage**: random split on time-ordered data, so the model trains on the future.
- **Group leakage**: rows from the same customer or family appear in both train and test.

Warning signs: a score that is "too good" (AUC 0.999), one feature with enormous importance, a big drop between CV and the real leaderboard.

```python
from sklearn.model_selection import GroupKFold
import numpy as np

groups = np.array([1, 1, 2, 2, 3, 3, 4, 4])     # e.g. family id
X = np.arange(8).reshape(-1, 1)
for tr, te in GroupKFold(n_splits=2).split(X, groups=groups):
    print(sorted(set(groups[te])))
# [3, 4]    (or [1, 2]) - a group is never split across train and test
# [1, 2]
```

**Common mistakes**
- Calling `.fit_transform` on the whole dataset "just to try". Put every learned transform inside the `Pipeline`.
- Assuming leakage is only a beginner problem. Senior engineers check for it on every project.

#### 22. Saving and loading models (joblib)

Save the **whole Pipeline** (preprocessing + model) so whoever loads it can feed raw columns in. `joblib` is the standard tool for scikit-learn objects.

```python
from pathlib import Path
import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)

path = Path("models") / "iris_pipeline.joblib"
path.parent.mkdir(exist_ok=True)
joblib.dump(pipe, path)
loaded = joblib.load(path)
print(loaded.predict(X[:3]))
# [0 0 0]
```

**Common mistakes**
- Saving only the model, not the scaler/encoder. Predictions are then garbage.
- Loading with a different scikit-learn version. Record versions in `requirements.txt` (`pip freeze`).
- Pickling custom functions defined in a notebook (`__main__`). Put them in a `.py` module that the loading code can import.
- Only load joblib files you created yourself: loading runs code, so never load files from untrusted sources.

#### 23. Time series: trend, seasonality, lag features

- **Trend**: long-term up or down movement.
- **Seasonality**: a repeating pattern at a fixed period (weekly shopping peaks, December spikes).
- **Noise / residual**: what is left.
- **Lag feature**: the value k steps ago (`sales.shift(7)` = sales one week ago). **Rolling feature**: a summary over a past window (`shift(1).rolling(7).mean()`).
- Turning a time series into a table of lags and rolling stats lets ordinary models like LightGBM forecast.

```python
import pandas as pd

s = pd.Series([10, 12, 14, 11, 13, 15, 12],
              index=pd.date_range("2024-01-01", periods=7, freq="D"), name="sales")
df = s.to_frame()
df["lag_1"] = s.shift(1)
df["roll_3_mean"] = s.shift(1).rolling(3).mean()
df["dow"] = df.index.dayofweek
print(df)
#             sales  lag_1  roll_3_mean  dow
# 2024-01-01     10    NaN          NaN    0
# 2024-01-02     12   10.0          NaN    1
# 2024-01-03     14   12.0          NaN    2
# 2024-01-04     11   14.0    12.000000    3
# 2024-01-05     13   11.0    12.333333    4
# 2024-01-06     15   13.0    12.666667    5
# 2024-01-07     12   15.0    13.000000    6
```

**Common mistakes**
- `s.rolling(3).mean()` without `shift(1)`: today's value is in today's feature. That is leakage.
- Lags shorter than the forecast horizon. If you forecast 28 days ahead, you will not know yesterday's sales for day 28. Use lags of at least 28 (or forecast recursively).
- Missing dates (closed days). Reindex to a full calendar first (`asfreq("D")`).

#### 24. Time-based train/test split and backtesting

Never shuffle time series. Train on the past, test on the future. **Backtesting** (rolling-origin evaluation) repeats this several times: train up to date A, test the next h days; move A forward; repeat; average the errors. This mimics how the model will really be used.

```mermaid
flowchart LR
    subgraph "Fold 1"
    A1["Train: Jan-Jun"] --> B1["Test: Jul"]
    end
    subgraph "Fold 2"
    A2["Train: Jan-Jul"] --> B2["Test: Aug"]
    end
    subgraph "Fold 3"
    A3["Train: Jan-Aug"] --> B3["Test: Sep"]
    end
```

```python
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

X = np.arange(12).reshape(-1, 1)
for tr, te in TimeSeriesSplit(n_splits=3, test_size=2).split(X):
    print("train", tr.min(), "-", tr.max(), "| test", te.tolist())
# train 0 - 5 | test [6, 7]
# train 0 - 7 | test [8, 9]
# train 0 - 9 | test [10, 11]
```

**Common mistakes**
- `train_test_split(..., shuffle=True)` on time data (the default shuffles!).
- Comparing to no baseline. Always report a naive forecast ("same as last week") first; many fancy models do not beat it.
- MAPE with zero actual values: division by zero. Use WAPE or MAE, or drop zeros and say so.

---

## Cheat sheet

### Metrics

| Metric | Formula / idea | Use when | scikit-learn |
|---|---|---|---|
| MAE | mean(\|y − ŷ\|) | Errors in plain units | `mean_absolute_error` |
| RMSE | √mean((y − ŷ)²) | Big errors are extra bad | `root_mean_squared_error` |
| R² | 1 − SSres / SStot | Share of variance explained | `r2_score` |
| Adjusted R² | 1 − (1 − R²)(n − 1)/(n − p − 1) | Comparing models with different feature counts | compute by hand |
| MAPE | mean(\|y − ŷ\| / \|y\|) | Forecasts, no zero actuals | `mean_absolute_percentage_error` |
| WAPE | Σ\|y − ŷ\| / Σ\|y\| | Forecasts with zeros | compute by hand |
| Accuracy | (TP + TN) / all | Balanced classes only | `accuracy_score` |
| Precision | TP / (TP + FP) | False alarms are costly | `precision_score` |
| Recall | TP / (TP + FN) | Missing positives is costly | `recall_score` |
| F1 | 2PR / (P + R) | One number balancing P and R | `f1_score` |
| ROC-AUC | Area under TPR vs FPR | Ranking quality, roughly balanced classes | `roc_auc_score` |
| PR-AUC | Area under precision vs recall | Rare positive class | `average_precision_score` |

### Most-used code

| Task | Code |
|---|---|
| Split | `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)` |
| CV score | `cross_val_score(pipe, X, y, cv=5, scoring="roc_auc")` |
| Out-of-fold predictions | `cross_val_predict(pipe, X, y, cv=5, method="predict_proba")` |
| Stratified folds | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| Time folds | `TimeSeriesSplit(n_splits=5)` |
| Group folds | `GroupKFold(n_splits=5)` |
| Preprocess | `ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])` |
| One-hot | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |
| Grid search | `GridSearchCV(pipe, {"model__C": [0.1, 1, 10]}, cv=5)` |
| Random search | `RandomizedSearchCV(pipe, dist, n_iter=30, cv=5, random_state=0)` |
| Optuna | `optuna.create_study(direction="maximize").optimize(objective, n_trials=50)` |
| Save / load | `joblib.dump(pipe, path)` / `joblib.load(path)` |
| Feature names | `pipe.named_steps["prep"].get_feature_names_out()` |
| Class weights | `class_weight="balanced"` (sklearn), `scale_pos_weight=neg/pos` (XGBoost) |
| SHAP | `shap.TreeExplainer(model)(X)` then `shap.plots.waterfall(sv[i])` |
| Lag / rolling | `s.shift(7)`, `s.shift(1).rolling(7).mean()` |

### Key hyperparameters

| Model | Parameter | Effect of increasing |
|---|---|---|
| Ridge / Lasso | `alpha` | Stronger penalty, simpler model |
| LogisticRegression / SVC | `C` | *Weaker* penalty, more complex model |
| KNN | `n_neighbors` | Smoother, simpler boundary |
| SVC (rbf) | `gamma` | Wigglier boundary, risk of overfit |
| Trees | `max_depth` | More complex, risk of overfit |
| Trees | `min_samples_leaf` | Simpler, less overfit |
| Boosting | `learning_rate` | Faster learning, needs fewer trees, more overfit risk |
| Boosting | `n_estimators` | More trees; use early stopping |
| LightGBM | `num_leaves` | More complex trees |

---

## Practice exercises

1. **(Easy)** Load the California housing data (`sklearn.datasets.fetch_california_housing`), fit `LinearRegression`, and print MAE, RMSE and R² on a 20% test set.
   *Hint:* `fetch_california_housing(as_frame=True)` returns `.data` and `.target`.
2. **(Easy)** Compute precision, recall and F1 **by hand** from this matrix: TN=50, FP=10, FN=5, TP=35. Check with code.
   *Hint:* build `y_true` and `y_pred` lists with those counts.
3. **(Easy–medium)** Extend the gradient descent example to two features. Check that you recover `y = 2*x1 − 3*x2 + 5`.
   *Hint:* use a weight vector `w` and `X @ w + b`; gradient is `2 * X.T @ error / n`.
4. **(Medium)** On the breast cancer dataset compare logistic regression, KNN, Naive Bayes and SVM with 5-fold CV ROC-AUC in one DataFrame.
   *Hint:* loop over a dict of pipelines and collect results in a list of dicts.
5. **(Medium)** Plot train vs CV score as `max_depth` goes from 1 to 20 for a `DecisionTreeRegressor`. Mark where overfitting starts.
   *Hint:* `sklearn.model_selection.validation_curve`.
6. **(Medium)** Make an imbalanced dataset (`weights=[0.98]`) and show that accuracy looks great for a model that always predicts 0, while PR-AUC exposes it.
   *Hint:* `sklearn.dummy.DummyClassifier(strategy="most_frequent")`.
7. **(Medium–hard)** Tune an `XGBClassifier` with Optuna (30 trials) and compare with `RandomizedSearchCV` (30 iterations). Which found a better CV score? Which was faster?
   *Hint:* time each with `time.perf_counter()`.
8. **(Hard)** Create a deliberate leak: add a column equal to the target plus noise, train, and see the "too good" score. Then show how a `Pipeline` + `cross_val_score` prevents a *different* leak: scaling before the split.
   *Hint:* the first leak is target leakage (no pipeline fixes it); the second is contamination.
9. **(Hard)** Build a daily synthetic series with trend + weekly seasonality + noise. Compare a seasonal-naive forecast (value 7 days ago) with a LightGBM model using lags 7, 14 and 28, using `TimeSeriesSplit`.
   *Hint:* `np.sin(2 * np.pi * t / 7)` gives weekly seasonality.

<details>
<summary>Answers and solution sketches</summary>

1. Expect R² around 0.58 and RMSE around 0.73 (target is in 100,000s of dollars).
2. Precision = 35 / 45 = 0.778; recall = 35 / 40 = 0.875; F1 = 2·0.778·0.875 / (0.778 + 0.875) ≈ 0.824.
3. ```python
   import numpy as np
   rng = np.random.default_rng(0)
   X = rng.normal(size=(200, 2)); y = 2*X[:, 0] - 3*X[:, 1] + 5
   w = np.zeros(2); b = 0.0
   for _ in range(2000):
       err = X @ w + b - y
       w -= 0.05 * 2 * X.T @ err / len(y)
       b -= 0.05 * 2 * err.mean()
   print(w.round(2), round(b, 2))   # [ 2. -3.] 5.0
   ```
4. All four score above 0.97 ROC-AUC once scaled; logistic regression is usually top. The lesson: on clean, small data simple models win.
5. Train score rises to 1.0; CV score peaks around depth 5–8 then falls. That turning point is where overfitting starts.
6. Dummy accuracy ≈ 0.98; PR-AUC ≈ 0.02 (equals the positive rate). Any real model must beat 0.02.
7. Optuna typically matches or slightly beats random search with the same number of trials; time is similar per trial. The gain grows with more parameters.
8. The leaked column gives near-perfect scores. For contamination, compare `StandardScaler().fit_transform(X)` then CV, with a Pipeline: on simple scaling the difference is small, but with target encoding or feature selection it can be large. The habit matters more than this one result.
9. Seasonal naive is a strong baseline; LightGBM should beat it by 10–30% MAE if trend is present, because the naive method cannot follow trend.

</details>

---

## Interview questions

<details>
<summary>1. What is the difference between L1 and L2 regularisation?</summary>

L2 (Ridge) adds the sum of squared weights to the loss; it shrinks all weights smoothly and handles correlated features well. L1 (Lasso) adds the sum of absolute weights; it can set weights to exactly zero, so it performs feature selection. ElasticNet combines both.
</details>

<details>
<summary>2. Explain the bias–variance trade-off.</summary>

Bias is error from wrong simplifying assumptions (underfitting); variance is error from sensitivity to the particular training sample (overfitting). Making a model more flexible lowers bias but raises variance. We choose complexity, regularisation and data size to minimise total test error, judged by cross-validation.
</details>

<details>
<summary>3. Precision vs recall: which would you optimise for fraud detection, and why?</summary>

It depends on costs. Missing fraud costs the transaction amount; a false alarm costs review time and customer friction. Usually recall matters more, but with a floor on precision so the review team is not swamped. The best answer: pick the threshold that minimises expected cost, and report PR-AUC.
</details>

<details>
<summary>4. Why is ROC-AUC misleading on imbalanced data?</summary>

The false positive rate divides by the number of negatives. With millions of negatives, even thousands of false alarms give a tiny FPR, so the ROC curve looks great. PR-AUC uses precision, which directly shows how many flagged cases are false, so it reflects the rare-class performance honestly.
</details>

<details>
<summary>5. Random forest vs gradient boosting?</summary>

Random forest trains deep trees in parallel on bootstrap samples and averages them (reduces variance); it is hard to overfit and needs little tuning. Gradient boosting trains shallow trees sequentially, each fixing the previous errors (reduces bias); it usually reaches higher accuracy but needs tuning of learning rate, depth and number of trees, plus early stopping.
</details>

<details>
<summary>6. What is data leakage? Give two examples.</summary>

Using information at training time that will not exist at prediction time. Examples: fitting a scaler or target encoder on the whole dataset before the split; using a "days since account closed" feature to predict churn; random splitting of time series so the model sees the future.
</details>

<details>
<summary>7. How do you choose a classification threshold?</summary>

Get out-of-fold probabilities on training data, assign a cost to false positives and false negatives from the business, compute total cost at each threshold, pick the minimum, then confirm on the test set. Save the threshold with the model.
</details>

<details>
<summary>8. What do SHAP values tell you that feature importance does not?</summary>

SHAP gives a per-prediction, signed contribution of each feature, adding up to the model output. Feature importance is only global and unsigned, and impurity-based importance is biased toward high-cardinality features. SHAP explains why *this* customer was flagged.
</details>

<details>
<summary>9. How do you validate a time-series model?</summary>

With a time-ordered split, never shuffled. Use rolling-origin backtesting: several cutoffs, train on everything before each, forecast the next horizon, average the error. Compare against naive and seasonal-naive baselines, and make sure all features (lags, rolling stats) only use data available at forecast time.
</details>

<details>
<summary>10. GridSearch vs RandomizedSearch vs Optuna?</summary>

Grid tries every combination: exhaustive, expensive, fine for 1–2 parameters. Random samples combinations: much cheaper, surprisingly effective in high dimensions. Optuna uses past trials to propose promising settings (TPE), supports pruning of bad trials, and usually finds good settings in fewer trials.
</details>

---

## Resources

### Watch
- **StatQuest — linear regression, Ridge, Lasso** — search YouTube for `StatQuest linear regression ridge lasso`: <https://www.youtube.com/results?search_query=StatQuest+linear+regression+ridge+lasso>. Watch before week 8 for intuition.
- **StatQuest — logistic regression, ROC and AUC** — <https://www.youtube.com/results?search_query=StatQuest+logistic+regression+ROC+AUC>. Before week 9.
- **StatQuest — decision trees, random forests, XGBoost** — <https://www.youtube.com/results?search_query=StatQuest+XGBoost>. Before week 10; the XGBoost series is long, so watch parts 1–2 first.
- **Time series forecasting with Python** — <https://www.youtube.com/results?search_query=time+series+forecasting+python+lightgbm+lag+features>. Week 12, for lag features in practice.
- **StatQuest channel** — <https://www.youtube.com/@statquest>. Any time a concept feels fuzzy.
- **Krish Naik channel** — <https://www.youtube.com/@krishnaik06>. Extra end-to-end projects and interview prep alongside the course.

### Read
- **scikit-learn — linear models** — <https://scikit-learn.org/stable/modules/linear_model.html>. Reference for week 8.
- **scikit-learn — model evaluation** — <https://scikit-learn.org/stable/modules/model_evaluation.html>. Every metric and scorer name; keep it open in week 9.
- **XGBoost docs** — <https://xgboost.readthedocs.io/>. Parameter reference for week 10.
- **SHAP docs** — <https://shap.readthedocs.io/>. Plot types and explainer choice, week 10.
- **LightGBM docs** — <https://lightgbm.readthedocs.io/>. Parameters for weeks 12 and Big project 3.
- **Optuna docs** — <https://optuna.org/>. Week 12 tuning.
- **Forecasting: Principles and Practice (free book)** — <https://otexts.com/fpp3/>. Chapters on time series features, benchmarks and evaluation; week 12 and Big project 3.
- **ISLP — Introduction to Statistical Learning (Python)** — <https://www.statlearning.com/>. The theory book; chapters 3 (regression), 4 (classification), 5 (resampling), 8 (trees).
- **Hands-On Machine Learning (Géron) code repo** — <https://github.com/ageron/handson-ml3>. Notebooks for chapters 4–7 match this part closely.
- **ML Interviews Book (Chip Huyen)** — <https://huyenchip.com/ml-interviews-book/>. Interview practice once the part is done.

### Do
- **Google Machine Learning Crash Course** — <https://developers.google.com/machine-learning/crash-course>. Short lessons with exercises; good for week 8 and 9 refreshers.
- **Kaggle Learn** — <https://www.kaggle.com/learn>. The Intermediate ML course revisits pipelines and leakage.
- **Kaggle House Prices** — <https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques> (week 8).
- **Kaggle Telco Customer Churn** — <https://www.kaggle.com/datasets/blastchar/telco-customer-churn> (week 9).
- **Kaggle Credit Card Fraud** — <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> (week 10).
- **Kaggle Spaceship Titanic** — <https://www.kaggle.com/competitions/spaceship-titanic> (week 12).

---

## Self-check

- [ ] I can explain what a cost function is and write gradient descent for one feature from memory.
- [ ] I can say when to use Ridge, Lasso or ElasticNet, and why I must scale first.
- [ ] I can compute MAE, RMSE, R² and adjusted R² and explain each to a manager.
- [ ] I can set up k-fold, stratified k-fold, group k-fold and time-series CV.
- [ ] I can spot underfitting vs overfitting from train and test scores.
- [ ] I can explain logistic regression and the sigmoid, and use `predict_proba`.
- [ ] I can describe KNN, Naive Bayes and SVM, and which ones need scaling.
- [ ] I can read a confusion matrix and compute precision, recall and F1 by hand.
- [ ] I know when to prefer PR-AUC over ROC-AUC.
- [ ] I can choose a threshold from business costs and save it with the model.
- [ ] I can explain Gini, entropy and pruning in a decision tree.
- [ ] I can explain bagging vs boosting and train random forest, XGBoost and LightGBM.
- [ ] I can explain one prediction with a SHAP waterfall plot.
- [ ] I can tune a pipeline with GridSearchCV, RandomizedSearchCV and Optuna.
- [ ] I can name four kinds of data leakage and how to prevent each.
- [ ] I can save and load a full pipeline with joblib.
- [ ] I can build lag and rolling features without leaking the future.
- [ ] I can run a rolling-origin backtest and compare against a naive baseline.
