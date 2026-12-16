# Learning plan — data analyst to ML & GenAI engineer (24 weeks)

**Interactive tracker (ticks save to your account):** https://claude.ai/artifact/HJV5XjCiYMBsDUX2JP9RDh

Markdown copy of the plan. Tick items here by changing `[ ]` to `[x]`, or use the interactive tracker.
Course parts refer to Krish Naik's *Complete Data Science, ML, DL, NLP Bootcamp*. Doubts go in [MY_NOTES.md](MY_NOTES.md).

## Contents

- [Roadmap](#roadmap)
- [Phase 1 — Foundations (weeks 1–4)](#phase-1--foundations-weeks-14)
- [Phase 2 — Statistics & EDA (weeks 5–7)](#phase-2--statistics--eda-weeks-57)
- [Phase 3 — Classical ML (weeks 8–12)](#phase-3--classical-ml-weeks-812)
- [Phase 4 — MLOps (weeks 13–15)](#phase-4--mlops-weeks-1315)
- [Phase 5 — Deep learning & NLP (weeks 16–19)](#phase-5--deep-learning--nlp-weeks-1619)
- [Phase 6 — GenAI engineering (weeks 20–24)](#phase-6--genai-engineering-weeks-2024)
- [Portfolio projects](#portfolio-projects)
- [Resource library](#resource-library)
- [Weekly routine](#weekly-routine)

## Roadmap

```mermaid
flowchart LR
  P1["1. Foundations<br/>weeks 1–4"]
  P2["2. Statistics & EDA<br/>weeks 5–7"]
  P3["3. Classical ML<br/>weeks 8–12"]
  P4["4. MLOps<br/>weeks 13–15"]
  P5["5. Deep learning & NLP<br/>weeks 16–19"]
  P6["6. GenAI engineering<br/>weeks 20–24"]
  P1 --> P2 --> P3 --> P4 --> P5 --> P6
```

## Phase 1 — Foundations (weeks 1–4)

_Write clean Python, wrangle data with pandas, query with SQL, version everything with Git._

### Week 1 — Python basics

**Course:** Part 1 — Python foundations  
**Study guide:** [01-python/RESOURCES.md](01-python/RESOURCES.md)

**Learn**

- [ ] Variables, data types and type conversion
- [ ] Strings and f-strings
- [ ] Lists, tuples, sets and dictionaries
- [ ] if / for / while, break and continue
- [ ] Functions, *args/**kwargs and lambda
- [ ] List and dict comprehensions

**Watch, read, do**

- Watch: [Corey Schafer — Python beginner tutorials](https://www.youtube.com/results?search_query=Corey+Schafer+Python+tutorial+for+beginners)
- Read: [Official Python tutorial (chapters 3–5)](https://docs.python.org/3/tutorial/)
- Do: [Kaggle Learn — Python (free, with exercises)](https://www.kaggle.com/learn/python)

**Mini project — Expense tracker CLI.** Practise every data structure in one small program.

Full step-by-step tutorial: [01-python/practice/w01-expense-tracker/README.md](01-python/practice/w01-expense-tracker/README.md)

1. [ ] Ask for amount, category and note in a loop until the user types q
2. [ ] Store each expense as a dict inside a list
3. [ ] Print total spend and spend per category with a dict comprehension
4. [ ] Save to and load from expenses.json with the json module
5. [ ] Put the code in 01-python/practice/expense_tracker.py and push

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 2 — Python for real code

**Course:** Part 1 — Python foundations  
**Study guide:** [01-python/RESOURCES.md](01-python/RESOURCES.md)

**Learn**

- [ ] Classes, objects, inheritance and dunder methods
- [ ] Modules, packages and if __name__ == "__main__"
- [ ] Reading and writing files (csv, json, pathlib)
- [ ] Exceptions: try / except / finally, custom errors
- [ ] logging instead of print
- [ ] venv, pip and requirements.txt

**Watch, read, do**

- Watch: [Corey Schafer — Python OOP tutorials](https://www.youtube.com/results?search_query=Corey+Schafer+Python+OOP+tutorial)
- Read: [Real Python — OOP in Python](https://realpython.com/python3-object-oriented-programming/)
- Read: [Python docs — Errors and exceptions](https://docs.python.org/3/tutorial/errors.html)

**Mini project — Bank statement parser.** Uses your recon background; shows clean OOP and error handling.

Full step-by-step tutorial: [01-python/practice/w02-bank-statement-parser/README.md](01-python/practice/w02-bank-statement-parser/README.md)

1. [ ] Create a small fake statement CSV (date, narration, debit, credit, balance) — never use real bank data
2. [ ] Write a Transaction class with validation (amount > 0, valid date)
3. [ ] Parse the file; log and skip bad rows instead of crashing
4. [ ] Write a summary: total debits, credits, opening and closing balance check
5. [ ] Split into modules (models.py, parser.py, main.py) and push

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 3 — NumPy, pandas and charts

**Course:** Part 2 — Python for data  
**Study guide:** [02-data-analysis/RESOURCES.md](02-data-analysis/RESOURCES.md)

**Learn**

- [ ] NumPy arrays, shapes, broadcasting and vectorised maths
- [ ] pandas Series and DataFrame: select, filter, sort
- [ ] groupby, merge/join, pivot_table
- [ ] Handling missing values and dtypes (dates!)
- [ ] Matplotlib basics: line, bar, histogram, scatter
- [ ] Seaborn: distributions, box plots, heatmaps

**Watch, read, do**

- Read: [NumPy quickstart](https://numpy.org/doc/stable/user/quickstart.html)
- Read: [pandas — 10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html)
- Do: [Kaggle Learn — Pandas](https://www.kaggle.com/learn/pandas)
- Do: [Kaggle Learn — Data visualization](https://www.kaggle.com/learn/data-visualization)
- Watch: [Corey Schafer — pandas series](https://www.youtube.com/results?search_query=Corey+Schafer+pandas+tutorial)
- Read: [Free book: Python for Data Analysis (Wes McKinney)](https://wesmckinney.com/book/)

**Mini project — Retail sales EDA notebook.** Your first portfolio notebook; analysts get hired from these.

Full step-by-step tutorial: [02-data-analysis/practice/w03-retail-sales-eda/README.md](02-data-analysis/practice/w03-retail-sales-eda/README.md)

Dataset: [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail)

1. [ ] Load the data and check shape, dtypes and missing values
2. [ ] Clean it: drop cancelled invoices (InvoiceNo starts with C), negative quantities, missing CustomerID
3. [ ] Add Revenue = Quantity × UnitPrice and a month column
4. [ ] Answer: revenue by month, top 10 products, top 10 countries, repeat vs one-time customers
5. [ ] Make 5 clear charts with titles and labelled axes
6. [ ] Write 5 business insights in a markdown cell, then push to 02-data-analysis/notebooks

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 4 — SQL and Git workflow

**Course:** Market skill — every DS/ML interview tests SQL  
**Study guide:** [02-data-analysis/RESOURCES.md](02-data-analysis/RESOURCES.md)

**Learn**

- [ ] SELECT, WHERE, ORDER BY, LIMIT
- [ ] JOINs (inner, left) and GROUP BY / HAVING
- [ ] Subqueries and CTEs (WITH …)
- [ ] Window functions: ROW_NUMBER, RANK, LAG, running totals
- [ ] SQLite from Python (sqlite3, pandas.read_sql)
- [ ] Git branches, merge and pull requests

**Watch, read, do**

- Do: [SQLBolt — interactive SQL lessons](https://sqlbolt.com/)
- Do: [Kaggle Learn — Intro to SQL and Advanced SQL](https://www.kaggle.com/learn/intro-to-sql)
- Do: [LeetCode — Top SQL 50 (do 2 a day from now on)](https://leetcode.com/studyplan/top-sql-50/)
- Do: [Learn Git Branching (visual)](https://learngitbranching.js.org/)
- Watch: [SQL window functions explained](https://www.youtube.com/results?search_query=SQL+window+functions+explained)

**Mini project — Mini warehouse in SQLite.** Proves you can move between SQL and pandas.

Full step-by-step tutorial: [02-data-analysis/practice/w04-sqlite-mini-warehouse/README.md](02-data-analysis/practice/w04-sqlite-mini-warehouse/README.md)

Dataset: [UCI Online Retail dataset (from week 3)](https://archive.ics.uci.edu/dataset/352/online+retail)

1. [ ] Load the cleaned retail data into a SQLite file with pandas .to_sql
2. [ ] Write 10 queries: totals, top customers, monthly revenue, month-over-month growth with LAG
3. [ ] Rank products within each country with RANK()
4. [ ] Re-do 3 of the queries in pandas and check the numbers match
5. [ ] Do the work on a branch, open a PR on GitHub, merge it

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

## Phase 2 — Statistics & EDA (weeks 5–7)

_Describe data, test ideas with statistics, and turn raw columns into model-ready features._

### Week 5 — Statistics I — describing data

**Course:** Part 3 — Statistics  
**Study guide:** [03-statistics/RESOURCES.md](03-statistics/RESOURCES.md)

**Learn**

- [ ] Mean, median, mode, variance, standard deviation, percentiles
- [ ] Distributions: normal, binomial, Poisson, uniform, log-normal
- [ ] Sampling, sampling bias and the Central Limit Theorem
- [ ] z-scores and standardisation
- [ ] Covariance, Pearson and Spearman correlation
- [ ] Correlation vs causation

**Watch, read, do**

- Watch: [StatQuest — statistics fundamentals](https://www.youtube.com/results?search_query=StatQuest+statistics+fundamentals)
- Do: [Seeing Theory — visual probability and stats](https://seeing-theory.brown.edu/)
- Read: [Khan Academy — Statistics and probability](https://www.khanacademy.org/math/statistics-probability)

**Mini project — See the CLT happen.** One notebook that makes the most important idea in stats stick.

Full step-by-step tutorial: [03-statistics/practice/w05-clt-simulation/README.md](03-statistics/practice/w05-clt-simulation/README.md)

1. [ ] Draw 10,000 values from a skewed distribution (exponential) and plot the histogram
2. [ ] Take 1,000 samples of size 5, 30 and 100; plot the distribution of sample means
3. [ ] Overlay the normal curve and compare spread with σ/√n
4. [ ] Repeat with a uniform and a Poisson distribution
5. [ ] Explain the result in 5 plain sentences and push

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 6 — Statistics II — testing ideas

**Course:** Part 3 — Statistics  
**Study guide:** [03-statistics/RESOURCES.md](03-statistics/RESOURCES.md)

**Learn**

- [ ] Confidence intervals
- [ ] Hypothesis testing, p-values, Type I/II errors, power
- [ ] t-tests (one-sample, two-sample, paired)
- [ ] Chi-square test and ANOVA
- [ ] A/B testing end to end, sample size
- [ ] Bayes' theorem and conditional probability

**Watch, read, do**

- Watch: [StatQuest — hypothesis testing and p-values](https://www.youtube.com/results?search_query=StatQuest+p-values+hypothesis+testing)
- Read: [SciPy stats reference](https://docs.scipy.org/doc/scipy/reference/stats.html)
- Watch: [3Blue1Brown — Bayes theorem](https://www.youtube.com/results?search_query=3Blue1Brown+Bayes+theorem)

**Mini project — A/B test report.** A/B testing questions show up in nearly every data scientist interview.

Full step-by-step tutorial: [03-statistics/practice/w06-ab-test-report/README.md](03-statistics/practice/w06-ab-test-report/README.md)

1. [ ] Simulate two page versions: 10,000 users each, conversion 10% vs 11%
2. [ ] Compute conversion rates and a 95% confidence interval for the difference
3. [ ] Run a two-proportion z-test and a chi-square test; compare results
4. [ ] Compute the sample size needed for 80% power
5. [ ] Write a one-page recommendation: ship or not, and why

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 7 — Feature engineering and EDA

**Course:** Part 4 — Feature engineering & EDA  
**Study guide:** [04-feature-engineering/RESOURCES.md](04-feature-engineering/RESOURCES.md)

**Learn**

- [ ] Missing values: drop, mean/median, KNN imputation
- [ ] Encoding: one-hot, ordinal, target encoding
- [ ] Scaling: StandardScaler, MinMax, log transforms
- [ ] Outliers: IQR, z-score, capping
- [ ] Imbalanced data: class weights, SMOTE
- [ ] sklearn Pipeline and ColumnTransformer

**Watch, read, do**

- Do: [Kaggle Learn — Feature engineering](https://www.kaggle.com/learn/feature-engineering)
- Do: [Kaggle Learn — Intermediate ML (pipelines, leakage)](https://www.kaggle.com/learn/intermediate-machine-learning)
- Read: [scikit-learn — preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html)
- Read: [imbalanced-learn docs](https://imbalanced-learn.org/stable/)

**Mini project — Titanic EDA and feature pipeline.** Classic starter; shows a reusable preprocessing pipeline.

Full step-by-step tutorial: [04-feature-engineering/practice/w07-titanic-pipeline/README.md](04-feature-engineering/practice/w07-titanic-pipeline/README.md)

Dataset: [Kaggle Titanic](https://www.kaggle.com/competitions/titanic)

1. [ ] EDA: survival by sex, class, age bands, family size — with charts
2. [ ] Engineer features: Title from Name, FamilySize, IsAlone, fare bins
3. [ ] Build a ColumnTransformer: impute + scale numbers, impute + one-hot categories
4. [ ] Wrap it with a LogisticRegression in a Pipeline; 5-fold CV score
5. [ ] Submit to Kaggle and note your score in the README

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

## Phase 3 — Classical ML (weeks 8–12)

_Train, evaluate and tune regression, classification, ensemble and clustering models._

### Week 8 — Regression

**Course:** Part 5 — Supervised ML  
**Study guide:** [05-supervised-ml/RESOURCES.md](05-supervised-ml/RESOURCES.md)

**Learn**

- [ ] Linear regression and the cost function
- [ ] Gradient descent (write it once by hand)
- [ ] Ridge, Lasso and ElasticNet
- [ ] MAE, RMSE, R² and adjusted R²
- [ ] Train/test split and k-fold cross-validation
- [ ] Bias–variance trade-off, under- and overfitting

**Watch, read, do**

- Watch: [StatQuest — linear regression, Ridge, Lasso](https://www.youtube.com/results?search_query=StatQuest+linear+regression+ridge+lasso)
- Do: [Google — Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- Read: [scikit-learn — linear models](https://scikit-learn.org/stable/modules/linear_model.html)
- Read: [Free book: ISLP (Introduction to Statistical Learning, Python)](https://www.statlearning.com/)

**Mini project — House price prediction.** Your first Kaggle leaderboard entry.

Full step-by-step tutorial: [05-supervised-ml/practice/w08-house-prices/README.md](05-supervised-ml/practice/w08-house-prices/README.md)

Dataset: [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

1. [ ] Implement gradient descent for 1 feature in NumPy and plot the loss going down
2. [ ] Log-transform SalePrice; build a preprocessing pipeline
3. [ ] Compare LinearRegression, Ridge, Lasso with 5-fold CV RMSE
4. [ ] Tune alpha; look at which features Lasso keeps
5. [ ] Submit to Kaggle and write what worked

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 9 — Classification

**Course:** Part 5 — Supervised ML  
**Study guide:** [05-supervised-ml/RESOURCES.md](05-supervised-ml/RESOURCES.md)

**Learn**

- [ ] Logistic regression and the sigmoid
- [ ] KNN and Naive Bayes
- [ ] Support Vector Machines and kernels
- [ ] Confusion matrix, precision, recall, F1
- [ ] ROC-AUC vs PR-AUC
- [ ] Choosing a threshold from business cost

**Watch, read, do**

- Watch: [StatQuest — logistic regression, ROC and AUC](https://www.youtube.com/results?search_query=StatQuest+logistic+regression+ROC+AUC)
- Read: [scikit-learn — model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

**Mini project — Customer churn classifier.** Business-framed ML; becomes Big project 1.

Full step-by-step tutorial: [05-supervised-ml/practice/w09-churn-classifier/README.md](05-supervised-ml/practice/w09-churn-classifier/README.md)

Dataset: [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

1. [ ] EDA: churn rate by contract, tenure and charges
2. [ ] Pipeline + 4 models: logistic, KNN, Naive Bayes, SVM
3. [ ] Compare with precision, recall, F1 and ROC-AUC in one table
4. [ ] Pick a threshold assuming a lost customer costs 5× a retention offer
5. [ ] Save the best model with joblib and push

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 10 — Trees and ensembles

**Course:** Part 5 — Supervised ML  
**Study guide:** [05-supervised-ml/RESOURCES.md](05-supervised-ml/RESOURCES.md)

**Learn**

- [ ] Decision trees: Gini, entropy, pruning
- [ ] Random forest and bagging
- [ ] Boosting: AdaBoost and gradient boosting
- [ ] XGBoost, LightGBM and CatBoost
- [ ] Feature importance vs SHAP values
- [ ] Why boosted trees win on tabular data

**Watch, read, do**

- Watch: [StatQuest — decision trees, random forests, XGBoost](https://www.youtube.com/results?search_query=StatQuest+XGBoost)
- Read: [XGBoost docs](https://xgboost.readthedocs.io/)
- Read: [SHAP docs](https://shap.readthedocs.io/)

**Mini project — Credit card fraud detection.** Fintech-relevant and a strong imbalanced-data story.

Full step-by-step tutorial: [05-supervised-ml/practice/w10-fraud-detection/README.md](05-supervised-ml/practice/w10-fraud-detection/README.md)

Dataset: [Kaggle Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

1. [ ] Note the imbalance (0.17% fraud) and why accuracy is useless here
2. [ ] Baseline random forest with class_weight
3. [ ] XGBoost with scale_pos_weight; compare PR-AUC
4. [ ] Explain 3 flagged transactions with SHAP
5. [ ] Write the cost trade-off: missed fraud vs false alarms

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 11 — Unsupervised learning

**Course:** Part 6 — Unsupervised ML  
**Study guide:** [06-unsupervised-ml/RESOURCES.md](06-unsupervised-ml/RESOURCES.md)

**Learn**

- [ ] K-means and the elbow method
- [ ] Hierarchical clustering and dendrograms
- [ ] DBSCAN for odd-shaped clusters
- [ ] Silhouette score
- [ ] PCA for dimensionality reduction
- [ ] Anomaly detection: Isolation Forest, LOF

**Watch, read, do**

- Watch: [StatQuest — K-means, PCA, hierarchical clustering](https://www.youtube.com/results?search_query=StatQuest+PCA+clearly+explained)
- Read: [scikit-learn — clustering](https://scikit-learn.org/stable/modules/clustering.html)

**Mini project — RFM customer segmentation.** A project marketing and product teams understand instantly.

Full step-by-step tutorial: [06-unsupervised-ml/practice/w11-rfm-segmentation/README.md](06-unsupervised-ml/practice/w11-rfm-segmentation/README.md)

Dataset: [UCI Online Retail (from week 3)](https://archive.ics.uci.edu/dataset/352/online+retail)

1. [ ] Compute Recency, Frequency and Monetary per customer
2. [ ] Log-transform and scale; run K-means for k = 2..10, pick k with elbow + silhouette
3. [ ] Name each segment (Champions, At risk, …) from its averages
4. [ ] Plot customers in 2D with PCA, coloured by segment
5. [ ] Flag unusual customers with Isolation Forest

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 12 — Tuning and time series

**Course:** Part 5 + market skill  
**Study guide:** [05-supervised-ml/RESOURCES.md](05-supervised-ml/RESOURCES.md)

**Learn**

- [ ] GridSearchCV and RandomizedSearchCV
- [ ] Optuna for smarter tuning
- [ ] Data leakage and how to spot it
- [ ] Saving and loading models (joblib)
- [ ] Time series: trend, seasonality, lag features
- [ ] Time-based train/test split and backtesting

**Watch, read, do**

- Read: [Optuna docs](https://optuna.org/)
- Read: [Forecasting: Principles and Practice (free book)](https://otexts.com/fpp3/)
- Watch: [Time series forecasting with Python](https://www.youtube.com/results?search_query=time+series+forecasting+python+lightgbm+lag+features)

**Mini project — Kaggle: Spaceship Titanic.** Practise a full competition loop with tuning.

Full step-by-step tutorial: [05-supervised-ml/practice/w12-spaceship-titanic/README.md](05-supervised-ml/practice/w12-spaceship-titanic/README.md)

Dataset: [Kaggle Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic)

1. [ ] Reuse your week 7 pipeline pattern
2. [ ] Add LightGBM and tune it with Optuna (50 trials)
3. [ ] Check for leakage in your features
4. [ ] Submit and record the score
5. [ ] Start Big project 1 using your week 9 churn model

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

## Phase 4 — MLOps (weeks 13–15)

_Ship a model: API, Docker, experiment tracking, CI and cloud deployment with monitoring._

### Week 13 — Serve a model

**Course:** Part 7 — MLOps  
**Study guide:** [07-mlops/RESOURCES.md](07-mlops/RESOURCES.md)

**Learn**

- [ ] Project structure: src/, tests/, configs
- [ ] Modular pipeline code (ingest → transform → train → predict)
- [ ] FastAPI: endpoints, pydantic schemas
- [ ] Streamlit UI
- [ ] Docker: Dockerfile, image, container
- [ ] Environment variables and secrets

**Watch, read, do**

- Read: [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/)
- Read: [Docker — Get started](https://docs.docker.com/get-started/)
- Read: [Streamlit docs](https://docs.streamlit.io/)
- Watch: [Krish Naik — end-to-end ML project](https://www.youtube.com/results?search_query=Krish+Naik+end+to+end+machine+learning+project)

**Mini project — Churn model as a service.** Turns a notebook into software — the ML engineer leap.

Full step-by-step tutorial: [07-mlops/practice/w13-churn-api/README.md](07-mlops/practice/w13-churn-api/README.md)

1. [ ] Refactor the churn notebook into src/ modules
2. [ ] Add a FastAPI POST /predict with a pydantic input schema
3. [ ] Add a Streamlit form that calls the API
4. [ ] Write a Dockerfile and run the API in a container
5. [ ] README with run commands and a screenshot

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 14 — Track, version, automate

**Course:** Part 7 — MLOps  
**Study guide:** [07-mlops/RESOURCES.md](07-mlops/RESOURCES.md)

**Learn**

- [ ] MLflow experiment tracking
- [ ] MLflow model registry
- [ ] DVC for data versioning
- [ ] pytest for data and model tests
- [ ] GitHub Actions CI (lint + tests)
- [ ] Pre-commit, ruff and black

**Watch, read, do**

- Read: [MLflow docs](https://mlflow.org/docs/latest/index.html)
- Read: [DVC — Get started](https://dvc.org/doc/start)
- Read: [GitHub Actions docs](https://docs.github.com/en/actions)
- Do: [DataTalksClub MLOps Zoomcamp (free)](https://github.com/DataTalksClub/mlops-zoomcamp)

**Mini project — Experiments and CI for churn.** Shows you work like a team engineer, not a notebook user.

Full step-by-step tutorial: [07-mlops/practice/w14-mlflow-dvc-ci/README.md](07-mlops/practice/w14-mlflow-dvc-ci/README.md)

1. [ ] Log 5 churn experiments to MLflow (params, metrics, model)
2. [ ] Register the best model and load it by name in the API
3. [ ] Track the dataset with DVC
4. [ ] Write 5 pytest tests (schema, no nulls, prediction shape)
5. [ ] Add a GitHub Actions workflow running ruff + pytest on every push

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 15 — Deploy and monitor

**Course:** Part 7 — MLOps  
**Study guide:** [07-mlops/RESOURCES.md](07-mlops/RESOURCES.md)

**Learn**

- [ ] Cloud basics: AWS EC2, S3, ECR (or Azure/GCP equivalents)
- [ ] Free hosting: Render, Hugging Face Spaces
- [ ] CD: build and deploy from GitHub Actions
- [ ] Model monitoring and data drift
- [ ] Orchestration basics: Airflow or Prefect
- [ ] Cost and security basics

**Watch, read, do**

- Read: [Evidently — drift and monitoring](https://docs.evidentlyai.com/)
- Read: [Prefect docs](https://docs.prefect.io/)
- Read: [Hugging Face Spaces docs](https://huggingface.co/docs/hub/spaces)
- Watch: [Deploy FastAPI Docker app to AWS](https://www.youtube.com/results?search_query=deploy+fastapi+docker+aws+ec2+github+actions)

**Mini project — Ship Big project 1.** A live URL beats any certificate.

Full step-by-step tutorial: [07-mlops/practice/w15-deploy-monitor/README.md](07-mlops/practice/w15-deploy-monitor/README.md)

1. [ ] Deploy the churn API to Render or AWS
2. [ ] Auto-deploy on push to main
3. [ ] Generate an Evidently drift report on a shifted sample
4. [ ] Schedule a weekly retraining flow with Prefect
5. [ ] Record a 2-minute demo video and link it in the README

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

## Phase 5 — Deep learning & NLP (weeks 16–19)

_Build neural networks in PyTorch, then text models up to fine-tuned transformers._

### Week 16 — Neural networks in PyTorch

**Course:** Part 9 — Deep learning (course uses TensorFlow; also learn PyTorch)  
**Study guide:** [09-deep-learning/RESOURCES.md](09-deep-learning/RESOURCES.md)

**Learn**

- [ ] Perceptron, layers, weights and biases
- [ ] Forward pass and backpropagation
- [ ] Activations: ReLU, sigmoid, softmax
- [ ] Loss functions and optimizers (SGD, Adam)
- [ ] Overfitting fixes: dropout, batch norm, early stopping
- [ ] PyTorch tensors, autograd and the training loop

**Watch, read, do**

- Watch: [3Blue1Brown — Neural networks series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- Watch: [Andrej Karpathy — Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)
- Read: [PyTorch — Learn the basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
- Read: [Free book: Dive into Deep Learning](https://d2l.ai/)

**Mini project — MNIST from scratch.** Proves you understand the training loop, not just .fit().

Full step-by-step tutorial: [09-deep-learning/practice/w16-mnist-pytorch/README.md](09-deep-learning/practice/w16-mnist-pytorch/README.md)

1. [ ] Watch Karpathy's micrograd video and build micrograd alongside
2. [ ] Load MNIST with torchvision
3. [ ] Write an MLP and a manual training loop
4. [ ] Plot train vs validation loss; add dropout and compare
5. [ ] Reach 97%+ accuracy and push

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 17 — CNNs, RNNs and transfer learning

**Course:** Part 9 — Deep learning  
**Study guide:** [09-deep-learning/RESOURCES.md](09-deep-learning/RESOURCES.md)

**Learn**

- [ ] Convolutions, pooling, feature maps
- [ ] Classic CNNs: LeNet → ResNet
- [ ] Transfer learning and fine-tuning
- [ ] Data augmentation
- [ ] RNN, LSTM and GRU for sequences
- [ ] GPU basics: Colab, Kaggle notebooks

**Watch, read, do**

- Read: [Stanford CS231n notes](https://cs231n.github.io/)
- Do: [fast.ai — Practical Deep Learning (free)](https://course.fast.ai/)
- Watch: [StatQuest — LSTM clearly explained](https://www.youtube.com/results?search_query=StatQuest+LSTM+clearly+explained)

**Mini project — Image classifier app.** A deployed demo recruiters can click.

Full step-by-step tutorial: [09-deep-learning/practice/w17-image-classifier-app/README.md](09-deep-learning/practice/w17-image-classifier-app/README.md)

1. [ ] Pick 3–5 classes from an open image dataset (e.g. Food-101 subset via torchvision)
2. [ ] Fine-tune a pretrained ResNet-18 on Colab GPU
3. [ ] Add augmentation and compare accuracy
4. [ ] Build a Gradio demo
5. [ ] Deploy it to Hugging Face Spaces and link it in your README

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 18 — Classic NLP

**Course:** Part 8 — NLP  
**Study guide:** [08-nlp/RESOURCES.md](08-nlp/RESOURCES.md)

**Learn**

- [ ] Tokenisation, stop words, stemming and lemmatisation
- [ ] Bag of words and TF-IDF
- [ ] Word embeddings: word2vec, GloVe
- [ ] spaCy pipelines and named entity recognition
- [ ] Text classification with TF-IDF + linear models
- [ ] Sequence models for text (LSTM)

**Watch, read, do**

- Do: [spaCy free course](https://course.spacy.io/)
- Read: [NLTK book (free)](https://www.nltk.org/book/)
- Watch: [StatQuest — word embeddings and word2vec](https://www.youtube.com/results?search_query=StatQuest+word+embedding+word2vec)

**Mini project — Movie review sentiment.** Baseline you will beat next week with transformers.

Full step-by-step tutorial: [08-nlp/practice/w18-imdb-sentiment/README.md](08-nlp/practice/w18-imdb-sentiment/README.md)

Dataset: [IMDB reviews (Stanford)](https://ai.stanford.edu/~amaas/data/sentiment/)

1. [ ] Clean text with spaCy (lemmatise, remove stop words)
2. [ ] TF-IDF + logistic regression baseline; report F1
3. [ ] Train an LSTM with pretrained GloVe embeddings
4. [ ] Compare both and show 5 wrong predictions
5. [ ] Push, noting the score to beat

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 19 — Transformers

**Course:** Part 10 — Transformers  
**Study guide:** [10-transformers/RESOURCES.md](10-transformers/RESOURCES.md)

**Learn**

- [ ] Attention and self-attention
- [ ] Encoder vs decoder; BERT vs GPT
- [ ] Tokenisers (BPE, WordPiece)
- [ ] Hugging Face pipelines, datasets and Trainer
- [ ] Fine-tuning a pretrained model
- [ ] Positional encoding and multi-head attention

**Watch, read, do**

- Read: [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/)
- Do: [Hugging Face courses (LLM / NLP course)](https://huggingface.co/learn)
- Watch: [Karpathy — Let's build GPT from scratch](https://www.youtube.com/results?search_query=Karpathy+let%27s+build+GPT+from+scratch+in+code)
- Watch: [3Blue1Brown — Transformers explained visually](https://www.youtube.com/results?search_query=3Blue1Brown+transformers+explained+visually+attention)

**Mini project — Fine-tune DistilBERT.** Beats week 18 and gives you a model on the Hub.

Full step-by-step tutorial: [10-transformers/practice/w19-distilbert-finetune/README.md](10-transformers/practice/w19-distilbert-finetune/README.md)

Dataset: [dair-ai/emotion on Hugging Face](https://huggingface.co/datasets/dair-ai/emotion)

1. [ ] Load the dataset with the datasets library
2. [ ] Tokenise and fine-tune distilbert-base-uncased with Trainer on Colab
3. [ ] Evaluate F1 per class and a confusion matrix
4. [ ] Push the model to your Hugging Face Hub account
5. [ ] Compare with a TF-IDF baseline on the same data

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

## Phase 6 — GenAI engineering (weeks 20–24)

_Build LLM apps, RAG and agents, evaluate them, and package your portfolio for jobs._

### Week 20 — LLM apps

**Course:** Part 12 — GenAI & LLMs (beyond the course)  
**Study guide:** [12-genai-llms/RESOURCES.md](12-genai-llms/RESOURCES.md)

**Learn**

- [ ] How LLMs work: tokens, context window, temperature
- [ ] Prompting: roles, examples, chain of thought
- [ ] Structured output with JSON schema and pydantic
- [ ] Tool / function calling
- [ ] Costs, rate limits and caching
- [ ] Local models with Ollama

**Watch, read, do**

- Read: [Anthropic — Claude docs](https://docs.anthropic.com/)
- Do: [Anthropic — interactive prompt engineering tutorial](https://github.com/anthropics/prompt-eng-interactive-tutorial)
- Do: [DeepLearning.AI — free short courses](https://www.deeplearning.ai/short-courses/)
- Read: [Ollama — run models locally](https://ollama.com/)

**Mini project — Statement-to-JSON extractor.** Real document AI — exactly what fintechs build.

Full step-by-step tutorial: [12-genai-llms/practice/w20-statement-extractor/README.md](12-genai-llms/practice/w20-statement-extractor/README.md)

1. [ ] Write 10 fake statement snippets with messy narrations
2. [ ] Prompt an LLM to return transactions as JSON matching a pydantic schema
3. [ ] Validate output; retry on schema errors
4. [ ] Measure accuracy against hand-labelled answers
5. [ ] Wrap it in a Streamlit app and push

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 21 — RAG

**Course:** Part 13 — RAG (beyond the course)  
**Study guide:** [13-rag/RESOURCES.md](13-rag/RESOURCES.md)

**Learn**

- [ ] Embeddings and similarity search
- [ ] Chunking strategies
- [ ] Vector databases: Chroma, FAISS, pgvector
- [ ] Retrieval + generation with citations
- [ ] Hybrid search (BM25 + vectors) and reranking
- [ ] Common RAG failure modes

**Watch, read, do**

- Read: [Chroma docs](https://docs.trychroma.com/)
- Read: [LangChain docs (RAG tutorial)](https://python.langchain.com/)
- Read: [LlamaIndex docs](https://docs.llamaindex.ai/)
- Watch: [RAG from scratch](https://www.youtube.com/results?search_query=RAG+from+scratch+tutorial+python)

**Mini project — Chat with my notes.** Start of Big project 5.

Full step-by-step tutorial: [13-rag/practice/w21-chat-with-notes/README.md](13-rag/practice/w21-chat-with-notes/README.md)

1. [ ] Collect 10–20 PDFs or markdown files (your course notes work)
2. [ ] Chunk, embed and store them in Chroma
3. [ ] Answer questions with the top-k chunks and show sources
4. [ ] Add BM25 hybrid search and compare answers
5. [ ] Streamlit chat UI; push

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 22 — AI agents and MCP

**Course:** Part 14 — Agents (beyond the course)  
**Study guide:** [14-agents/RESOURCES.md](14-agents/RESOURCES.md)

**Learn**

- [ ] Agent loop: think → call tool → observe
- [ ] Tool design and error handling
- [ ] LangGraph state graphs
- [ ] Multi-agent patterns
- [ ] Model Context Protocol (MCP) servers
- [ ] Guardrails and human-in-the-loop

**Watch, read, do**

- Read: [LangGraph docs](https://langchain-ai.github.io/langgraph/)
- Read: [Model Context Protocol docs](https://modelcontextprotocol.io/)
- Do: [Anthropic courses (tool use and more)](https://github.com/anthropics/courses)
- Watch: [Building AI agents with tool calling](https://www.youtube.com/results?search_query=build+AI+agent+tool+calling+python+tutorial)

**Mini project — SQL data-analyst agent.** Start of Big project 6.

Full step-by-step tutorial: [14-agents/practice/w22-sql-agent/README.md](14-agents/practice/w22-sql-agent/README.md)

1. [ ] Give an LLM two tools: run_sql (read-only) and make_chart
2. [ ] Point it at your week 4 SQLite warehouse
3. [ ] Ask 10 business questions; log each tool call
4. [ ] Block non-SELECT queries as a guardrail
5. [ ] Expose run_sql as an MCP server and use it from Claude Desktop

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 23 — LLMOps and evaluation

**Course:** Part 7 + 12 — LLMOps  
**Study guide:** [13-rag/RESOURCES.md](13-rag/RESOURCES.md)

**Learn**

- [ ] Building an evaluation set
- [ ] RAG metrics: faithfulness, answer relevance, context recall
- [ ] LLM-as-judge and its limits
- [ ] Tracing and observability (Langfuse, LangSmith)
- [ ] Latency, cost and caching trade-offs
- [ ] Prompt and model versioning

**Watch, read, do**

- Read: [Ragas docs](https://docs.ragas.io/)
- Read: [Langfuse docs](https://langfuse.com/docs)
- Read: [Book: AI Engineering (Chip Huyen, 2025)](https://www.oreilly.com/library/view/ai-engineering/9781098166298/)

**Mini project — Evaluate and improve the RAG.** Most candidates skip evals — this sets you apart.

Full step-by-step tutorial: [13-rag/practice/w23-rag-evaluation/README.md](13-rag/practice/w23-rag-evaluation/README.md)

1. [ ] Write 30 question–answer pairs for your week 21 corpus
2. [ ] Score baseline with Ragas
3. [ ] Try 2 chunk sizes and reranking; re-score
4. [ ] Add tracing with Langfuse
5. [ ] Write a before/after table in the README

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

### Week 24 — Portfolio and job prep

**Course:** Part 15–16 — Data engineering & career  
**Study guide:** [16-career/RESOURCES.md](16-career/RESOURCES.md)

**Learn**

- [ ] Polish 3–4 best repos: README, diagram, demo link
- [ ] Resume bullets with numbers
- [ ] LinkedIn and GitHub profile
- [ ] ML system design interview practice
- [ ] SQL and Python interview drills
- [ ] Spark / PySpark basics

**Watch, read, do**

- Read: [Chip Huyen — ML interviews book (free)](https://huyenchip.com/ml-interviews-book/)
- Do: [LeetCode — Top SQL 50](https://leetcode.com/studyplan/top-sql-50/)
- Read: [PySpark getting started](https://spark.apache.org/docs/latest/api/python/getting_started/index.html)
- Do: [DataTalksClub Data Engineering Zoomcamp (free)](https://github.com/DataTalksClub/data-engineering-zoomcamp)

**Mini project — Job-ready checklist.** Package everything so recruiters can see it in 30 seconds.

Full step-by-step tutorial: [16-career/practice/w24-job-ready/README.md](16-career/practice/w24-job-ready/README.md)

1. [ ] Pin your 4 best repos on GitHub with clear READMEs
2. [ ] Write 3 resume bullets per project (what, how, result)
3. [ ] Do 3 mock ML system design answers out loud
4. [ ] Apply to 10 roles a week and track them
5. [ ] Write a LinkedIn post about one project

- [ ] Pushed to GitHub and added doubts to MY_NOTES.md

## Portfolio projects

Every project follows: Problem → Data → EDA → Model → Evaluate → Deploy → Monitor.

### Project 1 — Customer churn prediction system

**Weeks:** 9–15 · **Role:** ML engineer / data scientist

End-to-end: data → tuned model → API → Docker → CI → cloud → drift monitoring.

- **Stack:** pandas, scikit-learn, XGBoost, MLflow, FastAPI, Docker, GitHub Actions, Evidently
- **Data:** [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Full step-by-step tutorial:** [projects/p1-churn-system/README.md](projects/p1-churn-system/README.md)
- **Extra tutorial:** [Krish Naik — end-to-end ML project with deployment](https://www.youtube.com/results?search_query=Krish+Naik+end+to+end+ML+project+deployment)

1. [ ] Write the problem statement and success metric (recall at a cost-based threshold)
2. [ ] EDA notebook with 5 insights
3. [ ] Training pipeline in src/ with config file
4. [ ] Track experiments in MLflow; pick the best model
5. [ ] FastAPI /predict + Streamlit UI
6. [ ] Dockerise; tests + GitHub Actions CI
7. [ ] Deploy to Render or AWS with a live URL
8. [ ] Drift report with Evidently; README with architecture diagram

### Project 2 — Smart bank reconciliation matcher

**Weeks:** 10–15 · **Role:** Data scientist (fintech)

Match bank statement lines to ledger entries with fuzzy features and an ML ranker — your domain edge.

- **Stack:** pandas, rapidfuzz, LightGBM, FastAPI
- **Data:** [Synthetic data you generate with Faker — never employer data](https://faker.readthedocs.io/)
- **Full step-by-step tutorial:** [projects/p2-recon-matcher/README.md](projects/p2-recon-matcher/README.md)
- **Extra tutorial:** [Record linkage / entity resolution in Python](https://www.youtube.com/results?search_query=record+linkage+entity+resolution+python+tutorial)

1. [ ] Generate 5,000 synthetic ledger entries and matching statement lines with noise (typos, date shifts, split payments)
2. [ ] Rule-based baseline: exact amount + date window
3. [ ] Build candidate pairs and features: amount diff, date diff, narration similarity
4. [ ] Train a LightGBM classifier to score pairs; pick best match per line
5. [ ] Measure match rate and precision vs the rule baseline
6. [ ] Flag unmatched items with reasons; serve via FastAPI
7. [ ] README explaining the business value with numbers

### Project 3 — Sales demand forecasting

**Weeks:** 12–15 · **Role:** Data scientist

Forecast product demand with proper backtesting and a dashboard.

- **Stack:** pandas, statsmodels, LightGBM, Prophet, Streamlit
- **Data:** [Kaggle — Store Sales time series forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
- **Full step-by-step tutorial:** [projects/p3-demand-forecasting/README.md](projects/p3-demand-forecasting/README.md)
- **Extra tutorial:** [Forecasting: Principles and Practice](https://otexts.com/fpp3/)

1. [ ] EDA: trend, seasonality, holidays
2. [ ] Naive and seasonal-naive baselines
3. [ ] Prophet / ARIMA model
4. [ ] LightGBM with lag and rolling features
5. [ ] Rolling-origin backtest; compare MAPE
6. [ ] Streamlit dashboard with forecast and intervals

### Project 4 — Support ticket classifier and router

**Weeks:** 18–19 · **Role:** ML / NLP engineer

Fine-tuned transformer that tags and routes customer messages, with a baseline comparison.

- **Stack:** Hugging Face Transformers, datasets, Gradio, HF Spaces
- **Data:** [Bitext customer support dataset on Hugging Face](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- **Full step-by-step tutorial:** [projects/p4-ticket-classifier/README.md](projects/p4-ticket-classifier/README.md)
- **Extra tutorial:** [Hugging Face course — fine-tuning a pretrained model](https://huggingface.co/learn)

1. [ ] Explore intents and class balance
2. [ ] TF-IDF + logistic regression baseline
3. [ ] Fine-tune DistilBERT; compare F1 per class
4. [ ] Error analysis on 20 misclassified tickets
5. [ ] Gradio demo on HF Spaces; model on the Hub

### Project 5 — Production RAG assistant

**Weeks:** 21–23 · **Role:** GenAI engineer

Document Q&A with hybrid search, citations, evaluation scores and tracing — deployed.

- **Stack:** LLM API, Chroma or pgvector, LangChain/LlamaIndex, Ragas, Langfuse, FastAPI, Docker
- **Data:** [Public documents, e.g. RBI circulars or any open policy PDFs](https://www.rbi.org.in/)
- **Full step-by-step tutorial:** [projects/p5-rag-assistant/README.md](projects/p5-rag-assistant/README.md)
- **Extra tutorial:** [DeepLearning.AI short courses on RAG](https://www.deeplearning.ai/short-courses/)

1. [ ] Ingest PDFs; chunk with metadata
2. [ ] Embed and index in a vector DB
3. [ ] Hybrid retrieval + reranking
4. [ ] Answers with inline citations; refuse when unsure
5. [ ] 30-question eval set scored with Ragas
6. [ ] Tracing with Langfuse; cost per query
7. [ ] FastAPI + Docker deploy with a demo video

### Project 6 — AI data-analyst agent with MCP

**Weeks:** 22–24 · **Role:** GenAI / AI engineer

An agent that answers business questions by writing SQL, making charts and explaining results.

- **Stack:** LLM tool calling, LangGraph, MCP, SQLite/Postgres, Streamlit
- **Data:** [Your week 4 retail warehouse](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Full step-by-step tutorial:** [projects/p6-analyst-agent/README.md](projects/p6-analyst-agent/README.md)
- **Extra tutorial:** [Model Context Protocol — build a server](https://modelcontextprotocol.io/)

1. [ ] Define tools: list_tables, run_sql (read-only), make_chart
2. [ ] Agent loop in LangGraph with retries on SQL errors
3. [ ] Guardrails: SELECT-only, row limits, timeouts
4. [ ] Evaluation: 20 questions with known answers
5. [ ] Package the SQL tool as an MCP server
6. [ ] Streamlit chat UI showing the SQL and chart for every answer

## Resource library

### YouTube channels

- [Krish Naik (your course instructor)](https://www.youtube.com/@krishnaik06) — Extra end-to-end projects and interview prep
- [StatQuest with Josh Starmer](https://www.youtube.com/@statquest) — Best visual explanations of stats and ML
- [3Blue1Brown](https://www.youtube.com/@3blue1brown) — Linear algebra, calculus and neural networks visually
- [Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy) — Build neural nets and GPT from scratch
- [Corey Schafer](https://www.youtube.com/@coreyms) — Clear Python, pandas and tooling tutorials

### Free books

- [Python for Data Analysis — Wes McKinney](https://wesmckinney.com/book/) — pandas from its creator
- [ISLP — Introduction to Statistical Learning (Python)](https://www.statlearning.com/) — The ML theory book
- [Dive into Deep Learning](https://d2l.ai/) — Deep learning with runnable code
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/) — Time series
- [ML Interviews Book — Chip Huyen](https://huyenchip.com/ml-interviews-book/) — Interview prep

### Books worth buying

- [Hands-On Machine Learning (Géron) — code repo](https://github.com/ageron/handson-ml3) — The standard practical ML book
- [Build a Large Language Model from Scratch (Raschka) — code repo](https://github.com/rasbt/LLMs-from-scratch) — Understand LLM internals
- [Designing Machine Learning Systems (Chip Huyen)](https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/) — ML engineering and system design

### Practice and courses

- [Kaggle Learn](https://www.kaggle.com/learn) — Short free courses with exercises
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) — Concise ML fundamentals
- [fast.ai Practical Deep Learning](https://course.fast.ai/) — Top-down deep learning
- [Hugging Face Learn](https://huggingface.co/learn) — Transformers, LLMs, agents
- [DataTalksClub Zoomcamps](https://github.com/DataTalksClub) — Free MLOps and data engineering cohorts
- [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/) — 1–2 hour GenAI courses

### Your own material

- [Course guide (Parts 1–17 with diagrams)](https://claude.ai/artifact/FvZPmcwuutHQX9t5qoM9te) — Concept notes for every part
- MY_NOTES.md in D:\Data Science — Your doubts, commands and fixes

## Weekly routine

About 12 hours a week alongside work.

| Day | Time | What |
| --- | --- | --- |
| Mon–Thu | 1–1.5 h | Course videos for this week's topics; write notes in the part's notes.md |
| Fri | 1 h | Resources marked Read / Do; 2 SQL problems |
| Sat | 3 h | Mini project steps |
| Sun | 1.5 h | Finish the project, push to GitHub, tick the tracker, add doubts to MY_NOTES.md |
