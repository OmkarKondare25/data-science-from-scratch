# Week 6 mini project — A/B test report

A/B testing questions show up in nearly every data scientist interview. In this project you run a complete A/B test from start to finish on **simulated** data: simulate users, measure conversion, test whether the difference is real, check whether the test was big enough, and write a one-page ship / don't-ship recommendation.

**What you'll build**

```
w06-ab-test-report/
├── simulate.py         # creates data/ab_data.csv (20,000 simulated users)
├── analyze.py          # rates, 95% CI, z-test, chi-square
├── power_analysis.py   # sample size for 80% power
└── REPORT.md           # your one-page recommendation
```

A sample of the final output of `python analyze.py` (your numbers will differ slightly):

```
=== Conversion rates ===
group   users  conversions   rate
    A   10000         1003  0.1003
    B   10000         1098  0.1098
Absolute lift (B - A): 0.0095  (relative lift 9.5%)
95% CI for the difference: [0.0010, 0.0180]

=== Two-proportion z-test ===
z = 2.191, p-value = 0.0285
=== Chi-square test (no continuity correction) ===
chi2 = 4.800, p-value = 0.0285   (chi2 = z^2 -> 4.800)
```

**Skills practised:** simulating data with numpy, confidence intervals, two-proportion z-test (statsmodels), chi-square test (scipy), power analysis and sample size, writing a business recommendation.

**Time estimate:** 4–5 hours.

Background for every formula used here is in `03-statistics/RESOURCES.md` (sections 9–13).

---

## Setup

### 1. Activate your venv and install packages

Open **cmd**:

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas scipy statsmodels
```

Optional: `pip freeze > 03-statistics\practice\w06-ab-test-report\requirements.txt` to record exact versions.

### 2. Create the folder structure

```bat
mkdir "03-statistics\practice\w06-ab-test-report\data"
cd /d "D:\Data Science\03-statistics\practice\w06-ab-test-report"
code .
```

```
w06-ab-test-report/
├── README.md        (this file)
└── data/            (ignored by git; simulate.py fills it)
```

### 3. Dataset

No download. `simulate.py` generates the data. The `data/` folder and `*.csv` files are in the repo's `.gitignore`, so the CSV stays on your machine; anyone can recreate it by running `python simulate.py` (the seed makes it identical).

### Key terms used below

- **Conversion** — the user did the thing you want (bought, signed up). Stored as 1 or 0.
- **Control (A)** — the current page. **Variant (B)** — the new page.
- **Lift** — B's rate minus A's rate (absolute), or that divided by A's rate (relative).
- **alpha = 0.05** — the false-positive rate you accept. **Power = 0.80** — the chance you detect a real effect of the size you care about.

---

## Step 1 — Simulate two page versions: 10,000 users each, conversion 10% vs 11%

**What and why.** In a real company, users are randomly assigned to A or B and you log whether each converted. Here you play "nature": you *know* the true rates are 10% and 11%, so you can later check whether your statistics recover the truth. Each user's conversion is a coin flip with probability p — a **Bernoulli trial** — which `rng.binomial(1, p)` simulates.

**Code** — create `simulate.py`:

```python
"""Simulate an A/B test: each user converts with probability p_a (control) or p_b (variant)."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
DATA_PATH = DATA_DIR / "ab_data.csv"

N_PER_GROUP = 10_000
P_A = 0.10   # true conversion rate of the current page
P_B = 0.11   # true conversion rate of the new page
SEED = 42


def simulate_ab(n_per_group: int = N_PER_GROUP, p_a: float = P_A, p_b: float = P_B,
                seed: int = SEED) -> pd.DataFrame:
    """Return one row per user: user_id, group ('A'/'B'), converted (0/1)."""
    rng = np.random.default_rng(seed)
    groups = np.array(["A"] * n_per_group + ["B"] * n_per_group)
    rng.shuffle(groups)                                   # random assignment order
    probs = np.where(groups == "A", p_a, p_b)
    converted = rng.binomial(n=1, p=probs)                # one Bernoulli trial per user
    return pd.DataFrame({
        "user_id": np.arange(1, 2 * n_per_group + 1),
        "group": groups,
        "converted": converted,
    })


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    df = simulate_ab()
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df):,} rows to {DATA_PATH}")
    print(df.head())
    print(df["group"].value_counts().sort_index())
```

**Run it:**

```bat
python simulate.py
```

**You should see something like:**

```
Saved 20,000 rows to D:\Data Science\03-statistics\practice\w06-ab-test-report\data\ab_data.csv
   user_id group  converted
0        1     B          0
1        2     A          0
2        3     B          1
3        4     A          0
4        5     A          0
group
A    10000
B    10000
Name: count, dtype: int64
```

**Quick check.** Exactly 10,000 per group. Open the CSV in Excel: `converted` contains only 0 and 1, and roughly 1 in 10 rows is 1.

---

## Step 2 — Compute conversion rates and a 95% confidence interval for the difference

**What and why.** The observed rates will not be exactly 10% and 11% — that is sampling noise. A **confidence interval (CI)** for the difference shows the range of true lifts that are consistent with your data. If the whole interval is above 0, B is better; if it includes 0, you cannot rule out "no difference".

Formula, written plainly (unpooled standard error, because here we estimate the difference, not test "no difference"):

```
diff = p_B - p_A
SE   = sqrt(p_A*(1-p_A)/n_A + p_B*(1-p_B)/n_B)
95% CI = diff ± 1.96 * SE
```

**Code** — create `analyze.py`:

```python
"""Analyse the simulated A/B test: rates, CI, z-test and chi-square."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

DATA_PATH = Path(__file__).parent / "data" / "ab_data.csv"
ALPHA = 0.05


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python simulate.py")
    return pd.read_csv(path)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per group with users, conversions and rate."""
    out = (df.groupby("group")["converted"]
             .agg(users="count", conversions="sum")
             .reset_index())
    out["rate"] = out["conversions"] / out["users"]
    return out


def diff_ci(conv_a: int, n_a: int, conv_b: int, n_b: int, alpha: float = ALPHA) -> tuple[float, float, float]:
    """Difference p_B - p_A and its (1 - alpha) Wald confidence interval."""
    p_a, p_b = conv_a / n_a, conv_b / n_b
    diff = p_b - p_a
    se = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z_crit = stats.norm.ppf(1 - alpha / 2)          # 1.96 for alpha = 0.05
    return diff, diff - z_crit * se, diff + z_crit * se


def main() -> None:
    df = load_data()
    summary = summarise(df)
    a = summary.set_index("group").loc["A"]
    b = summary.set_index("group").loc["B"]
    conv_a, n_a = int(a["conversions"]), int(a["users"])
    conv_b, n_b = int(b["conversions"]), int(b["users"])

    print("=== Conversion rates ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    diff, low, high = diff_ci(conv_a, n_a, conv_b, n_b)
    print(f"Absolute lift (B - A): {diff:.4f}  (relative lift {diff / (conv_a / n_a):.1%})")
    print(f"95% CI for the difference: [{low:.4f}, {high:.4f}]")

    # Cross-check with statsmodels (compare='diff' means p_B - p_A here)
    sm_low, sm_high = confint_proportions_2indep(conv_b, n_b, conv_a, n_a,
                                                 method="wald", compare="diff")
    print(f"statsmodels check:        [{sm_low:.4f}, {sm_high:.4f}]")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python analyze.py
```

**You should see something like:**

```
=== Conversion rates ===
group  users  conversions   rate
    A  10000         1003 0.1003
    B  10000         1098 0.1098
Absolute lift (B - A): 0.0095  (relative lift 9.5%)
95% CI for the difference: [0.0010, 0.0180]
statsmodels check:        [0.0010, 0.0180]
```

**Quick check.** Your hand-computed CI and the statsmodels CI match to 4 decimals. The CI width is about ±0.0085 — the true lift (0.01) should usually sit inside it. Your counts depend on the random draws, so they will not match these exactly.

---

## Step 3 — Run a two-proportion z-test and a chi-square test; compare results

**What and why.** The CI tells you the plausible range; a **hypothesis test** gives a yes/no decision at alpha = 0.05.

- **H0:** p_A = p_B (the new page changes nothing). **H1:** p_A ≠ p_B.
- **Two-proportion z-test** uses the *pooled* rate, because under H0 both groups share one rate:

```
p_pool = (conv_A + conv_B) / (n_A + n_B)
SE     = sqrt(p_pool * (1 - p_pool) * (1/n_A + 1/n_B))
z      = (p_B - p_A) / SE
```

- **Chi-square test of independence** on the 2x2 table (group x converted). For a 2x2 table without Yates' continuity correction, chi2 = z², so both tests give the **same p-value**. With scipy's default correction (`correction=True`), the chi-square p-value is slightly larger (more conservative).

**Code** — add these functions to `analyze.py` (above `main`) and extend `main`:

```python
def ztest(conv_a: int, n_a: int, conv_b: int, n_b: int) -> tuple[float, float]:
    """Two-sided two-proportion z-test of B vs A (pooled variance)."""
    z, p = proportions_ztest(count=[conv_b, conv_a], nobs=[n_b, n_a])
    return float(z), float(p)


def chi_square(conv_a: int, n_a: int, conv_b: int, n_b: int, correction: bool) -> tuple[float, float]:
    table = np.array([
        [conv_a, n_a - conv_a],   # A: converted, not converted
        [conv_b, n_b - conv_b],   # B
    ])
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=correction)
    return float(chi2), float(p)
```

Add to the end of `main()`:

```python
    z, p_z = ztest(conv_a, n_a, conv_b, n_b)
    print("\n=== Two-proportion z-test ===")
    print(f"z = {z:.3f}, p-value = {p_z:.4f}")

    chi2, p_chi = chi_square(conv_a, n_a, conv_b, n_b, correction=False)
    print("=== Chi-square test (no continuity correction) ===")
    print(f"chi2 = {chi2:.3f}, p-value = {p_chi:.4f}   (chi2 = z^2 -> {z ** 2:.3f})")

    chi2_y, p_chi_y = chi_square(conv_a, n_a, conv_b, n_b, correction=True)
    print("=== Chi-square test (Yates correction, scipy default) ===")
    print(f"chi2 = {chi2_y:.3f}, p-value = {p_chi_y:.4f}")

    decision = "REJECT H0 - difference is statistically significant" if p_z < ALPHA \
        else "FAIL TO REJECT H0 - not enough evidence of a difference"
    print(f"\nDecision at alpha = {ALPHA}: {decision}")
```

**Run it** again: `python analyze.py`

**You should see something like** (after the step 2 output):

```
=== Two-proportion z-test ===
z = 2.191, p-value = 0.0285
=== Chi-square test (no continuity correction) ===
chi2 = 4.800, p-value = 0.0285   (chi2 = z^2 -> 4.800)
=== Chi-square test (Yates correction, scipy default) ===
chi2 = 4.699, p-value = 0.0302

Decision at alpha = 0.05: REJECT H0 - difference is statistically significant
```

**Quick check.** z-test p-value equals the uncorrected chi-square p-value; chi2 equals z². If your z is negative, you passed the counts in the order A, B — the p-value is the same, only the sign flips.

**Important.** Depending on your random draw you may get p > 0.05 even though B truly is better. That is not a bug — it is a **Type II error**, and step 4 shows why it is likely here. Try `SEED = 1, 2, 3 ...` in `simulate.py` and re-run both scripts to see the result flip between significant and not.

---

## Step 4 — Compute the sample size needed for 80% power

**What and why.** **Power** is the probability that your test detects a real effect. Before running a test, you should choose the smallest effect worth detecting (the **minimum detectable effect, MDE**) and compute how many users you need for 80% power. Here you check whether 10,000 per group was enough to detect 10% → 11%.

Formula, written plainly (per group):

```
n = (z_{alpha/2} * sqrt(2 * p_bar * (1 - p_bar)) + z_beta * sqrt(p1*(1-p1) + p2*(1-p2)))^2 / (p2 - p1)^2
z_{alpha/2} = 1.96 (alpha 0.05, two-sided),  z_beta = 0.84 (power 0.80),  p_bar = (p1 + p2) / 2
```

statsmodels does the same with **Cohen's h**, an effect size for proportions: `h = 2*asin(sqrt(p2)) - 2*asin(sqrt(p1))`.

**Code** — create `power_analysis.py`:

```python
"""Sample size and power for a two-proportion A/B test."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

ALPHA = 0.05
POWER = 0.80
BASELINE = 0.10


def n_per_group_formula(p1: float, p2: float, alpha: float = ALPHA, power: float = POWER) -> float:
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return num / (p2 - p1) ** 2


def n_per_group_statsmodels(p1: float, p2: float, alpha: float = ALPHA, power: float = POWER) -> float:
    h = proportion_effectsize(p2, p1)
    return NormalIndPower().solve_power(effect_size=h, alpha=alpha, power=power, ratio=1.0)


def power_at_n(p1: float, p2: float, n: int, alpha: float = ALPHA) -> float:
    h = proportion_effectsize(p2, p1)
    return NormalIndPower().power(effect_size=h, nobs1=n, alpha=alpha, ratio=1.0)


def main() -> None:
    p1, p2 = BASELINE, 0.11
    print(f"Baseline {p1:.0%} -> target {p2:.0%}, alpha={ALPHA}, power={POWER}")
    print(f"Formula:     {np.ceil(n_per_group_formula(p1, p2)):,.0f} users per group")
    print(f"statsmodels: {np.ceil(n_per_group_statsmodels(p1, p2)):,.0f} users per group")
    print(f"Power of our test with 10,000 per group: {power_at_n(p1, p2, 10_000):.1%}")

    rows = []
    for mde in [0.005, 0.01, 0.02, 0.03]:
        rows.append({
            "baseline": p1,
            "target": p1 + mde,
            "abs_MDE": mde,
            "n_per_group": int(np.ceil(n_per_group_formula(p1, p1 + mde))),
        })
    print("\n=== Sample size vs minimum detectable effect ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python power_analysis.py
```

**You should see something like:**

```
Baseline 10% -> target 11%, alpha=0.05, power=0.8
Formula:     14,751 users per group
statsmodels: 14,745 users per group
Power of our test with 10,000 per group: 63.6%

=== Sample size vs minimum detectable effect ===
 baseline  target  abs_MDE  n_per_group
      0.1   0.105    0.005        57763
      0.1   0.110    0.010        14751
      0.1   0.120    0.020         3841
      0.1   0.130    0.030         1774
```

**Quick check.** The two methods agree within about 0.1%. Halving the MDE (0.01 → 0.005) needs about **4 times** as many users, because n scales with 1 / effect². The key insight: **10,000 per group gives only about 64% power**, so roughly 1 in 3 experiments like this would miss a real 1-point lift.

**Optional simulation check** — add to the end of `power_analysis.py`'s `main()` to see power empirically:

```python
    from statsmodels.stats.proportion import proportions_ztest
    rng = np.random.default_rng(0)
    wins = 0
    for _ in range(2_000):
        conv_a = rng.binomial(10_000, p1)
        conv_b = rng.binomial(10_000, p2)
        _, p = proportions_ztest([conv_b, conv_a], [10_000, 10_000])
        wins += p < ALPHA
    print(f"\nSimulated power at 10,000/group: {wins / 2_000:.1%}")   # about 63-65%
```

---

## Step 5 — Write a one-page recommendation: ship or not, and why

**What and why.** Stakeholders don't want z-scores; they want a decision, the expected impact, and the risk. A good report fits on one page and leads with the answer.

**Create `REPORT.md`** and fill it in with *your* numbers. Template with example wording:

```markdown
# A/B test: new landing page (B) vs current page (A)

## Recommendation
**Ship version B** — with a note that the test was under-powered.
(If your p-value was above 0.05, write instead: **Do not ship yet — extend the test to ~14,750 users per group.**)

## Results
| Group | Users | Conversions | Rate |
|---|---|---|---|
| A (current) | 10,000 | 1,003 | 10.03% |
| B (new) | 10,000 | 1,098 | 10.98% |

- Lift: +0.95 percentage points (+9.5% relative).
- 95% confidence interval for the lift: +0.10 to +1.80 points. The whole range is above zero.
- Two-proportion z-test: z = 2.19, p = 0.028. The chi-square test gives the same p-value.

## What this means for the business
At 100,000 visitors a month, +0.95 points is about 950 extra conversions a month
(plausible range 100 to 1,800, from the confidence interval).

## Risks and caveats
- Power was only ~64% for a 1-point lift; we needed ~14,750 users per group for 80%.
  A significant result from an under-powered test tends to over-estimate the true lift.
- One primary metric (conversion). Check guardrail metrics (refunds, page load time) before full rollout.
- Simulated data: assignment was perfectly random and there were no novelty effects.

## Next steps
1. Roll out B to 50% of traffic for two more weeks and confirm the lift holds.
2. For future tests, compute sample size before starting (see power_analysis.py) and do not stop early.
```

**Quick check.** Someone who reads only the first two lines knows the decision. Every number in the report matches your script output.

---

## Run the whole thing

```bat
cd /d "D:\Data Science\03-statistics\practice\w06-ab-test-report"
python simulate.py
python analyze.py
python power_analysis.py
```

Final folder tree:

```
w06-ab-test-report/
├── README.md
├── REPORT.md
├── simulate.py
├── analyze.py
├── power_analysis.py
└── data/
    └── ab_data.csv        (local only, ignored by git)
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 03-statistics/practice/w06-ab-test-report
git commit -m "Week 6: A/B test simulation, z-test, chi-square, power analysis and report"
git push
```

`git status` should **not** list `data/ab_data.csv` — it is ignored. That's intended: `python simulate.py` recreates it.

---

## Common errors and fixes

| Error / symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'statsmodels'` | Not installed or venv not active | `venv\Scripts\activate` then `pip install statsmodels` |
| `FileNotFoundError: ...ab_data.csv not found` | Ran `analyze.py` before `simulate.py` | `python simulate.py` first |
| `python` opens the Microsoft Store | Windows app alias, venv not active | Activate the venv; or turn off **Settings → Apps → Advanced app settings → App execution aliases → python.exe** |
| z-test p-value differs from chi-square | Chi-square used Yates correction | Pass `correction=False` to compare like with like |
| Negative z | Counts passed as A, B instead of B, A | Same p-value; keep the order B, A for a positive lift |
| `ImportError: cannot import name 'confint_proportions_2indep'` | Old statsmodels | `pip install -U statsmodels` |
| Non-significant result although B is truly better | Type II error — the test is under-powered | Expected sometimes; see step 4 and try other seeds |
| `UnicodeEncodeError` printing to cmd | Non-ASCII characters in print statements | Keep prints ASCII, or run `chcp 65001` first |

---

## Stretch goals

1. **Peeking simulation.** Simulate 1,000 A/A tests (both 10%) and check the p-value after every 1,000 users; stop at the first p < 0.05. Show the false-positive rate climbs far above 5%.
2. **Bayesian A/B test.** Use Beta(1 + conversions, 1 + failures) posteriors for each group, sample 100,000 draws from each, and report P(B > A).
3. **Sample ratio mismatch check.** Make the split 10,200 vs 9,800 and test it with `stats.chisquare([10200, 9800])`.
4. **Plot.** Bar chart of both rates with 95% CI error bars (`statsmodels.stats.proportion.proportion_confint`), saved to `figures/`.
5. **Retail twist.** Use your week 4 `retail.db` to define a realistic baseline metric (for example repeat-purchase rate) and size a test for it.

---

## What to write in the project README / resume

- Designed and analysed a simulated A/B test (20,000 users): 95% CI for lift, two-proportion z-test and chi-square test in statsmodels/SciPy, with a plain-English ship recommendation.
- Ran a power analysis showing the original design had only 64% power and sized the test at ~14,750 users per group for 80% power at a 1-point minimum detectable effect.
- Verified analytic power with a 2,000-run Monte Carlo simulation.
