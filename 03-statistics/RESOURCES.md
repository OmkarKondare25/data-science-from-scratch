# Part 3 — Statistics and probability: study guide

Statistics is how you describe data honestly and decide whether a pattern is real or just noise. Machine learning is built on it: loss functions, evaluation metrics, train/test splits and A/B tests are all statistics in disguise.

Employers care because every model decision ("is model B really better?", "did the new feature lift conversion?") is a statistical question. Interviewers for data science and ML roles almost always ask about p-values, confidence intervals and A/B tests.

---

## Where it fits

| Plan week | Title | Mini project |
|---|---|---|
| Week 5 | Statistics I — describing data | See the CLT happen (`practice/w05-clt-simulation/`) |
| Week 6 | Statistics II — testing ideas | A/B test report (`practice/w06-ab-test-report/`) |

- Course: Krish Naik's bootcamp, **Part 3 — Statistics**.
- Phase: **p2 — Statistics & EDA** (weeks 5–7). Week 7 (Part 4, feature engineering) uses z-scores, IQR and distributions from this part.

Setup for every code example below (run once in your venv, in cmd):

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas scipy statsmodels matplotlib
```

All examples use small, hand-picked lists so you can check the printed numbers yourself.

---

## Concepts

### 1. Mean, median, mode

**What it is.** Three ways to say "a typical value".

- **Mean** (average) = sum of values / number of values. Written plainly: `mean = (x1 + x2 + ... + xn) / n`.
- **Median** = the middle value after sorting (average of the two middle values if n is even).
- **Mode** = the most frequent value.

**Analogy.** If Bill Gates walks into a café, the *mean* income of the room explodes; the *median* barely moves. The median is robust to outliers; the mean is not.

```python
import numpy as np
from scipy import stats

data = np.array([2, 4, 4, 4, 5, 5, 7, 9])
print(np.mean(data))                 # 5.0
print(np.median(data))               # 4.5
print(stats.mode(data, keepdims=False).mode)  # 4
```

**Common mistakes**
- Reporting only the mean for skewed data (salaries, house prices, transaction amounts). Report the median too.
- Forgetting that the mode can be non-unique or meaningless for continuous values.

### 2. Variance, standard deviation, percentiles

**What it is.** How spread out the values are.

- **Variance** = average squared distance from the mean.
  - Population: `var = sum((x - mean)^2) / n`
  - Sample: `s^2 = sum((x - mean)^2) / (n - 1)` — dividing by `n - 1` (called **Bessel's correction**) fixes the fact that a sample underestimates spread.
- **Standard deviation (std)** = square root of variance. Same units as the data, so easier to read.
- **Percentile** p = the value below which p% of data falls. The 25th, 50th and 75th percentiles are the quartiles Q1, median, Q3. **IQR** = Q3 − Q1.

```python
import numpy as np
import pandas as pd

data = np.array([2, 4, 4, 4, 5, 5, 7, 9])
print(np.var(data), np.std(data))          # 4.0 2.0       (numpy default ddof=0, population)
print(np.var(data, ddof=1))                # 4.571428571428571  (sample)
print(pd.Series(data).std())               # 2.138089935299395  (pandas default ddof=1, sample)
print(np.percentile(data, [25, 50, 75]))   # [4.  4.5 5.5]
q1, q3 = np.percentile(data, [25, 75])
print(q3 - q1)                             # 1.5  (IQR)
```

**Common mistakes**
- numpy and pandas use **different defaults** (`ddof=0` vs `ddof=1`). Always pass `ddof` explicitly when it matters.
- Comparing standard deviations of variables with different units. Use the coefficient of variation (`std / mean`) or standardise first.

### 3. Distributions: normal, binomial, Poisson, uniform, log-normal

**What it is.** A distribution describes how likely each value is. Knowing the shape tells you which tools are safe to use.

| Distribution | Describes | Parameters | Everyday example |
|---|---|---|---|
| Normal (Gaussian) | Symmetric bell curve | mean `mu`, std `sigma` | Heights, measurement errors |
| Binomial | Number of successes in n yes/no trials | n, p | Clicks out of 100 page views |
| Poisson | Count of events in a fixed interval | rate `mu` (lambda) | Support tickets per hour |
| Uniform | Every value in [a, b] equally likely | a, b | A random number generator |
| Log-normal | Positive, right-skewed; log of it is normal | sigma, scale | Incomes, transaction amounts |

Key facts written plainly:
- Normal: about 68% of values lie within 1 std of the mean, 95% within 2 (1.96 exactly), 99.7% within 3.
- Binomial: mean = `n * p`, variance = `n * p * (1 - p)`.
- Poisson: mean = variance = `mu`.

**PMF vs PDF vs CDF.** For discrete distributions, `pmf(k)` = P(X = k). For continuous ones, `pdf(x)` is a density (not a probability). `cdf(x)` = P(X <= x) for both. `ppf(q)` is the inverse of the CDF (gives the value for a percentile). `sf(x)` = 1 − cdf(x).

```python
from scipy import stats

print(stats.norm.cdf(1.96))                    # 0.9750021048517796
print(stats.norm.ppf(0.975))                   # 1.959963984540054
print(stats.norm(loc=100, scale=15).cdf(130))  # 0.9772498680518208  (IQ below 130)
print(stats.binom.pmf(3, n=10, p=0.5))         # 0.1171875  (exactly 3 heads in 10 flips)
print(stats.poisson.pmf(2, mu=3))              # 0.22404180765538775
print(stats.poisson.sf(4, mu=3))               # 0.18473675547622792  (5 or more events)
print(stats.uniform(loc=0, scale=10).mean())   # 5.0

import numpy as np
rng = np.random.default_rng(42)
incomes = rng.lognormal(mean=10, sigma=0.8, size=10_000)
print(np.mean(incomes) > np.median(incomes))   # True  (right skew: mean pulled up)
```

**Common mistakes**
- Assuming everything is normal. Amounts, durations and counts are usually skewed. Plot a histogram first.
- Using `pdf` as a probability. For continuous data, P(X = exact value) is 0.
- In scipy, `uniform(loc, scale)` means the range `[loc, loc + scale]`, not `[a, b]`.

### 4. Sampling and sampling bias

**What it is.** A **population** is everyone you care about; a **sample** is the subset you measure. A **statistic** (sample mean) estimates a **parameter** (population mean).

**Sampling bias** happens when the sample is not representative, so no amount of data fixes the estimate. Types:
- **Selection bias** — only some people can end up in the sample (survey only app users).
- **Survivorship bias** — you only see the survivors (studying only successful startups).
- **Non-response bias** — the people who reply differ from those who don't.

**Analogy.** Tasting soup: one spoonful tells you about the whole pot *only if you stirred it*. Random sampling is stirring.

```python
import numpy as np
rng = np.random.default_rng(0)
population = rng.exponential(scale=50, size=1_000_000)   # e.g. order values
sample = rng.choice(population, size=500, replace=False)
print(round(population.mean(), 1), round(sample.mean(), 1))
# something like: 50.0 49.3   (close, but not identical)
```

**Common mistakes**
- Thinking a bigger sample fixes bias. It only shrinks random error; bias stays.
- Using `head(1000)` of a sorted file as a "sample". Use `df.sample(n, random_state=42)`.

### 5. The Central Limit Theorem (CLT)

**What it is.** Take many samples of size n from *any* distribution with a finite variance, compute each sample's mean, and the means will be approximately **normally distributed**, centred on the population mean, with spread

```
standard error (SE) = sigma / sqrt(n)
```

This is why so many tests (z-test, t-test, confidence intervals) work even when the raw data is not normal: they are about *means*, and means become normal.

**Analogy.** One dice roll is uniform (1 to 6 equally likely). The average of 30 dice rolls is almost always close to 3.5, and its histogram is a bell curve.

```python
import numpy as np
rng = np.random.default_rng(42)
pop = rng.exponential(scale=1.0, size=100_000)       # very skewed, sigma = 1
means = rng.choice(pop, size=(1000, 30)).mean(axis=1)  # 1000 samples of n=30
print(round(means.mean(), 3), round(means.std(), 3), round(1 / np.sqrt(30), 3))
# something like: 1.0 0.18 0.183   (std of means is close to sigma/sqrt(n))
```

You will see this with plots in the week 5 mini project.

**Common mistakes**
- Saying "the CLT makes the data normal". It makes the **distribution of sample means** normal, not the data.
- Using n = 5 with very skewed data. "n >= 30" is a rule of thumb; the more skewed the data, the larger n must be.

### 6. z-scores and standardisation

**What it is.** A z-score says how many standard deviations a value is from the mean:

```
z = (x - mean) / std
```

Standardising a column turns it into mean 0, std 1. It makes columns with different units comparable and helps many ML models (Part 4 uses `StandardScaler`, which does exactly this).

```python
import numpy as np
from scipy import stats

data = np.array([2, 4, 4, 4, 5, 5, 7, 9])
print(stats.zscore(data))   # [-1.5 -0.5 -0.5 -0.5  0.   0.   1.   2. ]   (uses ddof=0)
print((9 - data.mean()) / data.std())   # 2.0
```

Rule of thumb: |z| > 3 is often flagged as an outlier (for roughly normal data).

**Common mistakes**
- Flagging outliers with z-scores on skewed data. Use the IQR rule instead (Part 4).
- Computing mean and std on the full dataset before a train/test split (data leakage). Fit on train only.

### 7. Covariance, Pearson and Spearman correlation

**What it is.**
- **Covariance**: do two variables move together? `cov = sum((x - mean_x) * (y - mean_y)) / (n - 1)`. Its size depends on units, so it is hard to read.
- **Pearson correlation r**: covariance divided by both standard deviations, so it lies between −1 and +1. Measures **linear** relationship. `r = cov(x, y) / (std_x * std_y)`.
- **Spearman correlation rho**: Pearson computed on the **ranks**. Measures any **monotonic** relationship (always going up or always going down) and is robust to outliers.

```python
import numpy as np
from scipy import stats

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])
print(np.cov(x, y)[0, 1])        # 1.5
r, p = stats.pearsonr(x, y)
print(round(r, 4), round(p, 3))  # 0.7746 0.124
rho, p = stats.spearmanr(x, y)
print(round(rho, 4), round(p, 3))  # 0.7379 0.155

y3 = x ** 3                       # perfectly monotonic but curved
print(round(stats.pearsonr(x, y3)[0], 4), stats.spearmanr(x, y3)[0])  # 0.9431 1.0
```

In pandas: `df.corr()` (Pearson) or `df.corr(method="spearman")`.

**Common mistakes**
- r = 0 does not mean "no relationship". A U-shape has r close to 0 but a strong relationship. Always plot a scatter.
- A tiny sample (n = 5 above) gives a large r with a non-significant p-value. Look at both.

### 8. Correlation vs causation

**What it is.** Two variables can move together without one causing the other. Common reasons:
- **Confounder** — a third variable drives both (ice-cream sales and drownings both rise in summer heat).
- **Reverse causation** — Y causes X, not X causes Y.
- **Coincidence** — with many columns, some will correlate by chance.

The reliable way to show causation is a **randomised experiment** (an A/B test): random assignment breaks the link to confounders.

```mermaid
flowchart LR
    H["Hot weather (confounder)"] --> I["Ice-cream sales"]
    H --> D["Drownings"]
    I -. "correlated, not causal" .- D
```

**Common mistakes**
- Writing "feature X drives churn" from a correlation or a feature-importance chart. Say "is associated with".

### 9. Confidence intervals (CI)

**What it is.** A range that is likely to contain the true population value. For a mean:

```
CI = sample_mean ± t_critical * (s / sqrt(n))
```

`s / sqrt(n)` is the standard error; `t_critical` is about 1.96 for large n at 95% (from the t distribution with n − 1 degrees of freedom for small n).

**Correct meaning of "95%".** If you repeated the whole study many times, 95% of the intervals you built would contain the true value. It is *not* "95% probability the true value is in this one interval" (strictly speaking).

**Analogy.** Throwing a ring at a peg: 95% is the success rate of your throwing method, not of one throw that already landed.

```python
import numpy as np
from scipy import stats

data = np.array([2, 4, 4, 4, 5, 5, 7, 9])
mean, sem = data.mean(), stats.sem(data)        # sem uses ddof=1
low, high = stats.t.interval(0.95, df=len(data) - 1, loc=mean, scale=sem)
print(round(sem, 4), round(low, 2), round(high, 2))   # 0.7559 3.21 6.79
```

CI for a proportion (large n): `p_hat ± 1.96 * sqrt(p_hat * (1 - p_hat) / n)`.

**Common mistakes**
- Thinking a wider CI is "worse data". It honestly shows more uncertainty (small n or big spread).
- Concluding "no difference" because two CIs overlap. Overlapping CIs can still have a significant difference; test the difference directly.

### 10. Hypothesis testing, p-values, Type I/II errors, power

**What it is.** A formal way to ask "could this result be just chance?"

1. **Null hypothesis H0**: no effect (the two versions convert the same).
2. **Alternative H1**: there is an effect.
3. Choose **alpha** (significance level), usually 0.05, *before* looking at data.
4. Compute a **test statistic** and its **p-value**.
5. If p < alpha, reject H0. Otherwise "fail to reject" (not "prove H0").

**p-value** = the probability of seeing a result at least this extreme **if H0 were true**. It is not the probability that H0 is true.

| | H0 true | H0 false |
|---|---|---|
| Reject H0 | **Type I error** (false positive), rate = alpha | Correct (power) |
| Keep H0 | Correct | **Type II error** (false negative), rate = beta |

**Power** = 1 − beta = the chance of detecting an effect that really exists. Usual target: 0.80. Power rises with larger samples, larger effects and larger alpha.

**Analogy.** A court trial. H0 = "innocent". Type I = convicting an innocent person. Type II = letting a guilty person go. The p-value says how surprising the evidence would be if the person were innocent.

```mermaid
flowchart TD
    A["State H0 and H1"] --> B["Pick alpha (e.g. 0.05) and sample size"]
    B --> C["Collect data"]
    C --> D["Compute test statistic and p-value"]
    D --> E{"p < alpha?"}
    E -- Yes --> F["Reject H0: effect is statistically significant"]
    E -- No --> G["Fail to reject H0: not enough evidence"]
    F --> H["Check effect size and CI: is it practically important?"]
    G --> H
```

**Common mistakes**
- **p-hacking**: testing many metrics or peeking repeatedly until something hits p < 0.05.
- Confusing statistical significance with practical importance. With a million users, a 0.01% lift can be "significant" and worthless.
- Saying "we accept H0".

### 11. t-tests (one-sample, two-sample, paired)

**What it is.** Compare means when the population std is unknown (almost always). The **t distribution** looks like the normal but with fatter tails for small samples.

| Test | Question | scipy |
|---|---|---|
| One-sample | Is the mean different from a fixed value? | `stats.ttest_1samp(x, popmean)` |
| Two-sample (independent) | Do two separate groups have different means? | `stats.ttest_ind(a, b, equal_var=False)` (Welch) |
| Paired | Did the same subjects change (before vs after)? | `stats.ttest_rel(before, after)` |

Formulas written plainly:
- One-sample: `t = (mean - mu0) / (s / sqrt(n))`, df = n − 1.
- Welch two-sample: `t = (mean_a - mean_b) / sqrt(s_a^2/n_a + s_b^2/n_b)`.
- Paired: compute differences `d = before - after`, then a one-sample t-test of d against 0.

```python
from scipy import stats

data = [2, 4, 4, 4, 5, 5, 7, 9]
print(stats.ttest_1samp(data, popmean=4))
# TtestResult(statistic=1.3228756555322954, pvalue=0.2274528180597627, df=7)

a = [12, 14, 15, 13, 16, 14]     # e.g. delivery days, courier A
b = [15, 17, 16, 18, 17, 19]     # courier B
res = stats.ttest_ind(a, b, equal_var=False)
print(round(res.statistic, 3), round(res.pvalue, 4))   # -3.674 0.0043

before = [80, 75, 90, 68, 85, 77]   # weight before a programme
after  = [78, 72, 85, 66, 84, 73]
res = stats.ttest_rel(before, after)
print(round(res.statistic, 3), round(res.pvalue, 4))   # 4.715 0.0053
```

**Common mistakes**
- Using `ttest_ind` for before/after data on the same people. That wastes the pairing and loses power; use `ttest_rel`.
- Using the default `equal_var=True` when group spreads differ. Welch (`equal_var=False`) is the safer default.

### 12. Chi-square test and ANOVA

**Chi-square test of independence.** Are two **categorical** variables related? Compares observed counts with the counts you would expect if they were independent:

```
chi2 = sum((observed - expected)^2 / expected)
expected for a cell = row_total * column_total / grand_total
```

```python
from scipy import stats

#             converted  not converted
observed = [[100, 900],    # version A
            [130, 870]]    # version B
chi2, p, dof, expected = stats.chi2_contingency(observed)
print(round(chi2, 3), round(p, 4), dof)        # 4.132 0.0421 1   (Yates correction on by default for 2x2)
chi2, p, dof, _ = stats.chi2_contingency(observed, correction=False)
print(round(chi2, 3), round(p, 4))             # 4.422 0.0355
print(expected)                                # [[115. 885.] [115. 885.]]
```

Rule: every expected count should be at least 5; otherwise use `stats.fisher_exact` (2x2).

**ANOVA (one-way).** Do **three or more** group means differ? It compares the variance *between* groups with the variance *within* groups: `F = between-group variance / within-group variance`. A large F means the groups differ.

```python
from scipy import stats

store_a = [85, 90, 88, 92, 87]
store_b = [78, 82, 80, 79, 81]
store_c = [90, 94, 91, 93, 92]
res = stats.f_oneway(store_a, store_b, store_c)
print(round(res.statistic, 2), res.pvalue)    # 46.24 2.29...e-06
```

ANOVA only says "at least one group differs". To find *which*, run a post-hoc test such as Tukey's HSD: `stats.tukey_hsd(store_a, store_b, store_c)`.

**Common mistakes**
- Running many pairwise t-tests instead of ANOVA (inflates Type I error).
- Feeding percentages or proportions to `chi2_contingency`. It needs raw **counts**.

### 13. A/B testing end to end, and sample size

**What it is.** A randomised experiment: users are randomly split into A (control) and B (variant), and you compare a metric such as conversion rate.

```mermaid
flowchart TD
    Q["Business question and one primary metric"] --> MDE["Choose minimum detectable effect, alpha, power"]
    MDE --> N["Compute sample size per group"]
    N --> R["Randomly assign users to A and B"]
    R --> RUN["Run until planned sample size is reached (no peeking)"]
    RUN --> T["Test: two-proportion z-test or chi-square"]
    T --> CI["Report lift with a 95% CI"]
    CI --> DEC{"Significant AND big enough to matter?"}
    DEC -- Yes --> SHIP["Ship B"]
    DEC -- No --> KEEP["Keep A or run a bigger test"]
```

**Two-proportion z-test**, written plainly:

```
p_pool = (conversions_A + conversions_B) / (n_A + n_B)
SE     = sqrt(p_pool * (1 - p_pool) * (1/n_A + 1/n_B))
z      = (p_B - p_A) / SE
```

For a 2x2 table, the chi-square statistic (without Yates correction) equals z squared, so the two tests give the same p-value.

**Sample size** for comparing two proportions (per group):

```
n = (z_alpha/2 * sqrt(2 * p_bar * (1 - p_bar)) + z_beta * sqrt(p1*(1-p1) + p2*(1-p2)))^2 / (p2 - p1)^2
```

with z_alpha/2 = 1.96 (alpha 0.05 two-sided) and z_beta = 0.84 (power 0.80).

```python
from statsmodels.stats.proportion import proportions_ztest, proportion_effectsize
from statsmodels.stats.power import NormalIndPower

# 1000/10000 vs 1100/10000 conversions
z, p = proportions_ztest(count=[1100, 1000], nobs=[10000, 10000])
print(round(z, 3), round(p, 4))                     # 2.307 0.0211

h = proportion_effectsize(0.11, 0.10)               # Cohen's h
n = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.8, ratio=1.0)
print(round(h, 4), round(n))                        # 0.0326 14744   (users PER GROUP)

power_now = NormalIndPower().power(effect_size=h, nobs1=10000, alpha=0.05, ratio=1.0)
print(round(power_now, 2))                          # 0.64
```

`solve_power` returns the size of the **first group** (`nobs1`); with `ratio=1.0` the second group is the same size. The hand formula above gives about 14,751 — the tiny difference is because statsmodels uses Cohen's h (an arcsine transform) instead of raw proportions. You will do both in the week 6 project.

**Common mistakes**
- **Peeking**: stopping the test the first day p < 0.05. Decide sample size up front.
- Too small a test. 10,000 users per group is *not* enough to reliably detect 10% → 11% (power is only about 64%).
- Many metrics, one alpha. Pick one primary metric.
- Not checking that the A/B split is really 50/50 (sample ratio mismatch).

### 14. Bayes' theorem and conditional probability

**Conditional probability** P(A | B) = "probability of A given B is true" = `P(A and B) / P(B)`.

**Bayes' theorem** flips the condition:

```
P(A | B) = P(B | A) * P(A) / P(B)
P(B) = P(B | A) * P(A) + P(B | not A) * P(not A)
```

- P(A) = **prior** (belief before evidence)
- P(B | A) = **likelihood**
- P(A | B) = **posterior** (belief after evidence)

**Classic example.** A disease affects 1% of people. A test catches 95% of sick people (sensitivity) and wrongly flags 10% of healthy people (false positive rate). You test positive. Chance you are sick?

```python
prior = 0.01
sens = 0.95          # P(+ | sick)
fpr = 0.10           # P(+ | healthy)
p_pos = sens * prior + fpr * (1 - prior)
posterior = sens * prior / p_pos
print(round(posterior, 4))    # 0.0876  -> under 9%, not 95%
```

**Analogy.** Most positive results come from the huge healthy group, because 10% of 99% is much bigger than 95% of 1%. This is the same reason fraud alerts are mostly false alarms, and it connects directly to precision in Part 5 classification metrics.

**Common mistakes**
- **Base-rate neglect**: ignoring the prior.
- Confusing P(positive | sick) with P(sick | positive).

---

## Which test when

```mermaid
flowchart TD
    S["What are you comparing?"] --> M["Means of a numeric variable"]
    S --> P["Counts or proportions of categories"]
    S --> REL["Relationship between two numeric variables"]
    M --> G1{"How many groups?"}
    G1 -- "1 vs a fixed value" --> T1["One-sample t-test"]
    G1 -- "2" --> PAIR{"Same subjects measured twice?"}
    PAIR -- Yes --> TR["Paired t-test (ttest_rel)"]
    PAIR -- No --> TI["Welch t-test (ttest_ind, equal_var=False)"]
    G1 -- "3 or more" --> AN["One-way ANOVA (f_oneway) + Tukey HSD"]
    P --> PZ{"2 groups, yes/no outcome?"}
    PZ -- Yes --> Z["Two-proportion z-test or chi-square"]
    PZ -- No --> CH["Chi-square test of independence"]
    REL --> LIN{"Linear and few outliers?"}
    LIN -- Yes --> PE["Pearson r"]
    LIN -- No --> SP["Spearman rho"]
```

If your data is small and clearly non-normal, the non-parametric alternatives are: Mann-Whitney U (`stats.mannwhitneyu`) instead of the two-sample t-test, Wilcoxon (`stats.wilcoxon`) instead of the paired t-test, Kruskal-Wallis (`stats.kruskal`) instead of ANOVA.

---

## Cheat sheet

| Task | Formula (plain) | Code |
|---|---|---|
| Mean / median | sum / n; middle value | `np.mean(x)`, `np.median(x)` |
| Sample variance / std | sum((x-mean)^2)/(n-1) | `np.var(x, ddof=1)`, `np.std(x, ddof=1)`, `s.std()` |
| Percentiles, IQR | Q3 − Q1 | `np.percentile(x, [25, 75])`, `s.quantile([.25, .75])` |
| z-score | (x − mean) / std | `stats.zscore(x)` |
| Standard error | s / sqrt(n) | `stats.sem(x)` |
| Normal probability | P(X <= x) | `stats.norm.cdf(x, loc, scale)` |
| Critical value | value at percentile q | `stats.norm.ppf(0.975)` = 1.96 |
| Binomial / Poisson | P(X = k) | `stats.binom.pmf(k, n, p)`, `stats.poisson.pmf(k, mu)` |
| Pearson / Spearman | cov/(sx*sy); Pearson on ranks | `stats.pearsonr(x, y)`, `stats.spearmanr(x, y)` |
| CI for a mean | mean ± t * SE | `stats.t.interval(0.95, df=n-1, loc=m, scale=se)` |
| CI for a proportion | p ± 1.96*sqrt(p(1-p)/n) | `statsmodels.stats.proportion.proportion_confint(k, n)` |
| One-sample t | (mean − mu0)/SE | `stats.ttest_1samp(x, mu0)` |
| Welch t | diff / sqrt(sa²/na + sb²/nb) | `stats.ttest_ind(a, b, equal_var=False)` |
| Paired t | one-sample t on differences | `stats.ttest_rel(before, after)` |
| Chi-square | sum((O−E)²/E) | `stats.chi2_contingency(table)` |
| ANOVA | between var / within var | `stats.f_oneway(a, b, c)` |
| Two-proportion z | (pB − pA)/SE_pooled | `proportions_ztest([kB, kA], [nB, nA])` |
| Sample size | see section 13 | `NormalIndPower().solve_power(...)` |
| Bayes | P(B|A)P(A)/P(B) | plain Python |
| Reproducible randomness | — | `rng = np.random.default_rng(42)` |

---

## Practice exercises

1. **(Easy)** For `[3, 7, 7, 2, 9, 41]` compute mean, median and sample std. Which "typical value" would you report and why?
   *Hint:* one value is an outlier.
2. **(Easy)** Using scipy, find P(X <= 70) for X ~ Normal(mean 60, std 8).
   *Hint:* `stats.norm(loc=..., scale=...).cdf(...)`.
3. **(Easy)** A call centre gets 4 calls per minute on average. What is the probability of 0 calls in a minute?
   *Hint:* Poisson.
4. **(Medium)** Generate 10,000 log-normal values. Compare mean vs median, then take `np.log` and compare again.
   *Hint:* the log makes it symmetric.
5. **(Medium)** Make `x = np.linspace(-3, 3, 100)` and `y = x**2`. Compute Pearson r. Explain the result.
   *Hint:* plot it.
6. **(Medium)** Build a 95% CI for the mean of 20 numbers drawn from Normal(50, 10). Repeat 1,000 times and count how many intervals contain 50.
   *Hint:* you should get close to 950.
7. **(Medium)** Simulate a "no effect" A/B test 1,000 times (both groups 10% conversion, n = 2,000 each). What fraction of tests give p < 0.05?
   *Hint:* that fraction is your Type I error rate.
8. **(Hard)** For the disease example, how good would specificity need to be for P(sick | positive) to reach 50%?
   *Hint:* solve `sens*prior = fpr*(1-prior)`.
9. **(Hard)** Write your own `two_prop_ztest(k1, n1, k2, n2)` using only `math` and `statistics.NormalDist`, and check it against statsmodels.

<details>
<summary>Answers</summary>

1. Mean 11.5, median 7.0, sample std about 14.8. Report the median: 41 drags the mean far above every other value.
2. `stats.norm(60, 8).cdf(70)` = about 0.894.
3. `stats.poisson.pmf(0, mu=4)` = e^-4, about 0.0183.
4. Mean is clearly larger than median (right skew). After `np.log`, mean and median are almost equal.
5. r is about 0. The relationship is perfect but not linear (a U shape), so Pearson misses it. Spearman also misses it because it is not monotonic.
6. Use `stats.t.interval(0.95, df=19, loc=m, scale=stats.sem(s))` in a loop; the count is around 950 (random, for example 940–960).
7. About 5% (0.05), because when H0 is true, p-values are uniformly distributed.
8. Need `0.95 * 0.01 = fpr * 0.99`, so fpr is about 0.0096, i.e. specificity about 99.04%.
9.
```python
from math import sqrt
from statistics import NormalDist

def two_prop_ztest(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    pval = 2 * (1 - NormalDist().cdf(abs(z)))
    return z, pval

print(two_prop_ztest(1100, 10000, 1000, 10000))   # (2.3066..., 0.0210...)
```
</details>

---

## Interview questions

1. **What is a p-value?**
<details><summary>Answer</summary>The probability of seeing data at least as extreme as yours, assuming the null hypothesis is true. A small p-value means the data would be surprising under H0. It is not the probability that H0 is true, and it says nothing about effect size.</details>

2. **Explain the Central Limit Theorem and why it matters.**
<details><summary>Answer</summary>The distribution of sample means approaches a normal distribution as sample size grows, whatever the shape of the population (if variance is finite), with standard error sigma/sqrt(n). It justifies z-tests, t-tests and confidence intervals on non-normal data such as revenue.</details>

3. **Type I vs Type II error? Which is worse?**
<details><summary>Answer</summary>Type I = false positive (rejecting a true H0), controlled by alpha. Type II = false negative (missing a real effect), rate beta, and power = 1 − beta. Which is worse depends on cost: in fraud screening a miss (Type II) is often worse; when shipping an expensive change, a false positive is worse.</details>

4. **How do you decide the sample size for an A/B test?**
<details><summary>Answer</summary>Fix the baseline rate, the minimum detectable effect that matters to the business, alpha (0.05) and power (0.8), then use the two-proportion sample-size formula or statsmodels power tools. Smaller effects need far more users (n scales with 1 / effect squared).</details>

5. **What is wrong with stopping an A/B test as soon as it becomes significant?**
<details><summary>Answer</summary>Repeated peeking is multiple testing: the chance of a false positive rises well above 5%. Run to the pre-planned sample size, or use a sequential testing method designed for peeking.</details>

6. **Pearson vs Spearman?**
<details><summary>Answer</summary>Pearson measures linear association and is sensitive to outliers. Spearman is Pearson on ranks, measures monotonic association and is robust to outliers and skew.</details>

7. **When would you use a paired t-test?**
<details><summary>Answer</summary>When the two measurements come from the same units (same users before/after, same model on the same folds). Pairing removes between-subject variation, giving more power.</details>

8. **A test is 99% accurate and the condition affects 1 in 1,000 people. You test positive. Probability you have it?**
<details><summary>Answer</summary>Assuming 99% sensitivity and 1% false positive rate: 0.99*0.001 / (0.99*0.001 + 0.01*0.999) = about 9%. Base rates dominate.</details>

9. **Correlation does not imply causation — how would you establish causation?**
<details><summary>Answer</summary>Run a randomised controlled experiment (A/B test). If that is impossible, use observational methods that control for confounders (matching, difference-in-differences, instrumental variables) and state the assumptions.</details>

10. **What does a 95% confidence interval mean?**
<details><summary>Answer</summary>If we repeated the sampling and built an interval each time, 95% of those intervals would contain the true parameter. It reflects uncertainty from sampling only, not from bias.</details>

---

## Resources

### Watch
- [StatQuest — statistics fundamentals](https://www.youtube.com/results?search_query=StatQuest+statistics+fundamentals) — week 5, first pass on any concept before reading formulas.
- [StatQuest — hypothesis testing and p-values](https://www.youtube.com/results?search_query=StatQuest+p-values+hypothesis+testing) — week 6, before the A/B project.
- [3Blue1Brown — Bayes theorem](https://www.youtube.com/results?search_query=3Blue1Brown+Bayes+theorem) — week 6, the clearest visual intuition for Bayes.
- [StatQuest with Josh Starmer (channel)](https://www.youtube.com/@statquest) — whenever a stats term confuses you.
- [Krish Naik (your course instructor)](https://www.youtube.com/@krishnaik06) — extra interview-style stats questions.

### Read
- [Khan Academy — Statistics and probability](https://www.khanacademy.org/math/statistics-probability) — week 5, for worked exercises on any weak topic.
- [SciPy stats reference](https://docs.scipy.org/doc/scipy/reference/stats.html) — week 6, look up every test function and its arguments.
- [statsmodels documentation](https://www.statsmodels.org/stable/index.html) — proportions z-test and power analysis.
- [ISLP — Introduction to Statistical Learning (Python)](https://www.statlearning.com/) — bridges this part to ML (chapter on linear regression revisits inference).
- [ML Interviews Book — Chip Huyen](https://huyenchip.com/ml-interviews-book/) — probability and stats interview practice.

### Do
- [Seeing Theory — visual probability and stats](https://seeing-theory.brown.edu/) — week 5, play with the CLT and distributions interactively before the mini project.
- [Kaggle Learn](https://www.kaggle.com/learn) — short exercises once you move to Part 4.
- Your mini projects: `practice/w05-clt-simulation/` and `practice/w06-ab-test-report/`.

YouTube links above are search links (the plan names the channel and topic, not a single video), so pick the top StatQuest or 3Blue1Brown result.

---

## Self-check

- [ ] I can compute mean, median, mode, variance, std and percentiles, and I know numpy and pandas use different `ddof` defaults.
- [ ] I can name the normal, binomial, Poisson, uniform and log-normal distributions and give a real example of each.
- [ ] I can use `pdf/pmf`, `cdf`, `ppf` and `sf` in `scipy.stats`.
- [ ] I can explain sampling bias with an example and why more data does not fix it.
- [ ] I can explain the CLT in one sentence and show it in a simulation.
- [ ] I can compute and interpret a z-score.
- [ ] I can choose between Pearson and Spearman, and explain correlation vs causation.
- [ ] I can build and correctly interpret a 95% confidence interval.
- [ ] I can define p-value, alpha, Type I/II errors and power without notes.
- [ ] I can choose and run the right t-test, chi-square test or ANOVA.
- [ ] I can design an A/B test, compute its sample size and write a ship / don't-ship recommendation.
- [ ] I can solve a Bayes' theorem problem and explain base-rate neglect.
