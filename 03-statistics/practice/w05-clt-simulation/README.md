# Week 5 mini project — See the CLT happen

One notebook that makes the most important idea in statistics stick: **the Central Limit Theorem (CLT)**.

You will draw numbers from a very skewed distribution, take thousands of small samples, and watch the *averages* of those samples form a bell curve — exactly as the theory predicts, with spread `sigma / sqrt(n)`. Then you repeat it for a uniform and a Poisson distribution and write the result in five plain sentences.

**What you'll build**

- `clt_simulation.ipynb` — a notebook with charts and a short written conclusion.
- `figures/` — saved PNG charts you can show in your GitHub README.

A sample of the final printed summary (your numbers will be very close):

```
distribution   n  mean_of_means  observed_SE  theory_SE  ratio
 exponential   5          1.001        0.446      0.447   1.00
 exponential  30          0.999        0.183      0.183   1.00
 exponential 100          1.000        0.100      0.100   1.00
     uniform   5          0.500        0.129      0.129   1.00
     ...
```

**Skills practised:** numpy random generators, matplotlib histograms and subplots, `scipy.stats` distributions, writing reusable functions in a notebook, explaining a statistical result in plain English.

**Time estimate:** 3–4 hours.

---

## Setup

### 1. Activate your venv and install packages

Open **cmd** (not PowerShell) and run:

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install numpy pandas scipy matplotlib ipykernel
```

`ipykernel` lets VS Code run notebooks with your venv. If you like, record versions for this project later with `pip freeze > 03-statistics\practice\w05-clt-simulation\requirements.txt`.

### 2. Create the folder structure

```bat
mkdir "03-statistics\practice\w05-clt-simulation\figures"
cd /d "D:\Data Science\03-statistics\practice\w05-clt-simulation"
code .
```

Target structure (this README is already there):

```
w05-clt-simulation/
├── README.md
├── clt_simulation.ipynb     <- you create this
└── figures/                 <- charts are saved here
```

### 3. Create the notebook

1. In VS Code: **File → New File → Jupyter Notebook**, then save it as `clt_simulation.ipynb` in this folder.
2. Top right, click **Select Kernel → Python Environments** and choose the one in `D:\Data Science\venv`.
3. Add a first **Markdown** cell:

```markdown
# See the CLT happen
Goal: show that sample means become normally distributed with spread sigma / sqrt(n),
even when the data itself is skewed.
```

### 4. Dataset

None to download. All data is simulated with numpy, so this project is fully reproducible from a seed.

---

## Step 1 — Draw 10,000 values from a skewed distribution (exponential) and plot the histogram

**What and why.** The **exponential distribution** models waiting times (minutes until the next customer). It is heavily right-skewed: lots of small values and a long tail. If the CLT works here, it works almost anywhere. With `scale=1.0`, its true mean is 1 and its true standard deviation (`sigma`) is also 1.

**Code** — new code cell in `clt_simulation.ipynb`:

```python
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(42)          # fixed seed -> same results every run
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

POP_SIZE = 10_000
exp_pop = rng.exponential(scale=1.0, size=POP_SIZE)

print(f"mean   = {exp_pop.mean():.3f}")
print(f"median = {np.median(exp_pop):.3f}")
print(f"std    = {exp_pop.std():.3f}")
print(f"skew   = {stats.skew(exp_pop):.2f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(exp_pop, bins=60, color="steelblue", edgecolor="white")
ax.axvline(exp_pop.mean(), color="red", linestyle="--", label="mean")
ax.axvline(np.median(exp_pop), color="orange", linestyle="--", label="median")
ax.set_title("Population: 10,000 draws from Exponential(scale=1)")
ax.set_xlabel("value")
ax.set_ylabel("count")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "01_exponential_population.png", dpi=120)
plt.show()
```

**Run it.** Click the play button on the cell (or press `Shift+Enter`).

**You should see something like:**

```
mean   = 0.995
median = 0.690
std    = 0.990
skew   = 1.97
```

and a histogram that starts tall on the left and has a long tail to the right.

**Quick check.** Mean > median and skew close to 2 (the theoretical skew of an exponential). If the histogram looks like a bell, you used `rng.normal` by mistake.

---

## Step 2 — Take 1,000 samples of size 5, 30 and 100; plot the distribution of sample means

**What and why.** Now pretend you can only afford a small survey. You take a random sample of `n` values and compute its mean. Repeat 1,000 times. The question: what does the histogram of those 1,000 means look like? You do it for n = 5, 30 and 100 to see how sample size changes the picture.

You write one function now and reuse it for every distribution later.

**Code** — new cell:

```python
N_SAMPLES = 1_000
SAMPLE_SIZES = [5, 30, 100]


def sample_means(population: np.ndarray, n: int, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Draw n_samples random samples of size n (with replacement) and return their means."""
    idx = rng.integers(0, len(population), size=(n_samples, n))
    return population[idx].mean(axis=1)


def plot_sample_means(population: np.ndarray, name: str, filename: str) -> dict:
    """Plot histograms of sample means for each n. Returns {n: array_of_means}."""
    results = {}
    fig, axes = plt.subplots(1, len(SAMPLE_SIZES), figsize=(14, 4), sharex=True)
    for ax, n in zip(axes, SAMPLE_SIZES):
        means = sample_means(population, n)
        results[n] = means
        ax.hist(means, bins=40, density=True, color="seagreen", edgecolor="white")
        ax.set_title(f"{name}: means of samples, n = {n}")
        ax.set_xlabel("sample mean")
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=120)
    plt.show()
    return results


exp_means = plot_sample_means(exp_pop, "Exponential", "02_exponential_means.png")
for n, m in exp_means.items():
    print(f"n={n:>3}: mean of means = {m.mean():.3f}, std of means = {m.std(ddof=1):.3f}")
```

`rng.integers(..., size=(n_samples, n))` builds a 1,000 x n grid of random positions in one go — much faster than a Python loop. `density=True` scales the histogram so its area is 1, which you need in step 3 to overlay a curve.

**You should see something like:**

```
n=  5: mean of means = 0.998, std of means = 0.442
n= 30: mean of means = 0.996, std of means = 0.180
n=100: mean of means = 0.995, std of means = 0.099
```

Three histograms: n = 5 is still a bit skewed to the right; n = 30 looks nearly like a bell; n = 100 is a narrow, symmetric bell.

**Quick check.** All three "mean of means" are close to the population mean (about 1). The spread shrinks as n grows. If the spread does *not* shrink, check you passed `n` (not `N_SAMPLES`) as the sample size.

---

## Step 3 — Overlay the normal curve and compare spread with sigma/sqrt(n)

**What and why.** The CLT makes a precise prediction: the sample means follow approximately

```
Normal(mean = mu, std = sigma / sqrt(n))
```

where `mu` and `sigma` are the population's mean and std. `sigma / sqrt(n)` is called the **standard error (SE)**. You now draw that predicted curve on top of each histogram and put observed vs predicted SE in a table.

**Code** — new cell:

```python
def overlay_normal(population: np.ndarray, means_by_n: dict, name: str, filename: str) -> pd.DataFrame:
    """Overlay the CLT-predicted normal curve and return a comparison table."""
    mu = population.mean()
    sigma = population.std()          # population std (ddof=0)
    rows = []
    fig, axes = plt.subplots(1, len(means_by_n), figsize=(14, 4))
    for ax, (n, means) in zip(axes, means_by_n.items()):
        theory_se = sigma / np.sqrt(n)
        ax.hist(means, bins=40, density=True, color="seagreen", edgecolor="white", alpha=0.7)
        x = np.linspace(means.min(), means.max(), 200)
        ax.plot(x, stats.norm.pdf(x, loc=mu, scale=theory_se), color="red", lw=2,
                label="CLT prediction")
        ax.set_title(f"{name}, n = {n}")
        ax.legend()
        rows.append({
            "distribution": name.lower(),
            "n": n,
            "mean_of_means": round(means.mean(), 3),
            "observed_SE": round(means.std(ddof=1), 3),
            "theory_SE": round(theory_se, 3),
            "ratio": round(means.std(ddof=1) / theory_se, 2),
        })
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=120)
    plt.show()
    return pd.DataFrame(rows)


exp_table = overlay_normal(exp_pop, exp_means, "Exponential", "03_exponential_clt_overlay.png")
print(exp_table.to_string(index=False))
```

**You should see something like:**

```
distribution   n  mean_of_means  observed_SE  theory_SE  ratio
 exponential   5          0.998        0.442      0.443   1.00
 exponential  30          0.996        0.180      0.181   0.99
 exponential 100          0.995        0.099      0.099   1.00
```

The red curve should sit on the histogram for n = 30 and n = 100. For n = 5 the histogram leans right of the curve's peak and has a longer right tail — the CLT is only an *approximation* that gets better with larger n.

**Quick check.** Every `ratio` is between roughly 0.95 and 1.05. Going from n = 30 to n = 100 should shrink the SE by about `sqrt(100/30)` = 1.83 times.

**Optional extra check (normality test).** Add a cell:

```python
for n, m in exp_means.items():
    print(n, f"skew of means = {stats.skew(m):.2f}")
```

The skew of the means drops towards 0 as n grows (roughly `2 / sqrt(n)`: about 0.9, 0.37, 0.2).

---

## Step 4 — Repeat with a uniform and a Poisson distribution

**What and why.** One example is not proof. You now try two very different shapes:

- **Uniform(0, 1)** — flat, every value equally likely. True mean 0.5, sigma = `1 / sqrt(12)` = 0.289.
- **Poisson(mu = 3)** — discrete counts (0, 1, 2, ...), for example orders per minute. True mean 3, sigma = `sqrt(3)` = 1.732.

Because you wrote functions in steps 2–3, this step is short.

**Code** — new cell:

```python
uni_pop = rng.uniform(low=0, high=1, size=POP_SIZE)
poi_pop = rng.poisson(lam=3, size=POP_SIZE)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(uni_pop, bins=40, color="slateblue", edgecolor="white")
axes[0].set_title("Population: Uniform(0, 1)")
axes[1].hist(poi_pop, bins=np.arange(poi_pop.max() + 2) - 0.5, color="darkorange", edgecolor="white")
axes[1].set_title("Population: Poisson(mu = 3)")
fig.tight_layout()
fig.savefig(FIG_DIR / "04_uniform_poisson_populations.png", dpi=120)
plt.show()

uni_means = plot_sample_means(uni_pop, "Uniform", "05_uniform_means.png")
uni_table = overlay_normal(uni_pop, uni_means, "Uniform", "06_uniform_clt_overlay.png")

poi_means = plot_sample_means(poi_pop.astype(float), "Poisson", "07_poisson_means.png")
poi_table = overlay_normal(poi_pop.astype(float), poi_means, "Poisson", "08_poisson_clt_overlay.png")

summary = pd.concat([exp_table, uni_table, poi_table], ignore_index=True)
print(summary.to_string(index=False))
```

`bins=np.arange(...) - 0.5` puts one bar exactly on each integer for the Poisson chart.

**You should see something like:**

```
distribution   n  mean_of_means  observed_SE  theory_SE  ratio
 exponential   5          0.998        0.442      0.443   1.00
 exponential  30          0.996        0.180      0.181   0.99
 exponential 100          0.995        0.099      0.099   1.00
     uniform   5          0.500        0.129      0.129   1.00
     uniform  30          0.500        0.053      0.053   1.00
     uniform 100          0.500        0.029      0.029   1.00
     poisson   5          3.003        0.777      0.775   1.00
     poisson  30          2.998        0.318      0.316   1.01
     poisson 100          3.000        0.172      0.173   0.99
```

The uniform means already look bell-shaped at n = 5 (a symmetric distribution converges fast). The Poisson means at n = 5 look a little "spiky" because the sample mean of 5 counts can only be a multiple of 0.2; at n = 30 they look smooth.

**Quick check.** Save the summary so you can show it in your README:

```python
summary.to_csv("clt_summary.csv", index=False)
print(len(summary))   # 9  (3 distributions x 3 sample sizes)
```

Note: `.csv` files are ignored by the repo's `.gitignore`, so `clt_summary.csv` stays local. Copy the printed table into your notebook's final markdown cell instead (step 5).

---

## Step 5 — Explain the result in 5 plain sentences and push

**What and why.** If you cannot explain it simply, you do not understand it yet. Interviewers ask "explain the CLT" all the time — this paragraph is your rehearsed answer.

Add a final **Markdown** cell. Write it in your own words; here is a model to compare with:

```markdown
## Conclusion

1. I drew data from three very different shapes: a skewed exponential, a flat uniform and a discrete Poisson.
2. For each, I took 1,000 random samples of size 5, 30 and 100 and plotted the average of each sample.
3. In every case the averages formed a bell curve centred on the true mean, even though the raw data was not bell-shaped.
4. The spread of the averages matched sigma / sqrt(n): four times as much data halves the uncertainty.
5. Skewed data needs bigger samples before the bell shape appears (n = 5 was not enough for the exponential), which is why
   "n >= 30" is only a rule of thumb.

| distribution | n | observed SE | theory SE |
|---|---|---|---|
| exponential | 30 | 0.180 | 0.181 |
| ... | ... | ... | ... |
```

Then **Kernel → Restart Kernel and Run All** (the "Restart" then "Run All" buttons at the top of the notebook) to make sure it runs top to bottom without errors, and save.

---

## Run the whole thing

1. Open `clt_simulation.ipynb` in VS Code with the venv kernel.
2. Click **Restart** then **Run All**.
3. It should finish in a few seconds and fill `figures/` with 8 PNG files.

Final folder tree:

```
w05-clt-simulation/
├── README.md
├── clt_simulation.ipynb
├── clt_summary.csv                      (local only, ignored by git)
└── figures/
    ├── 01_exponential_population.png
    ├── 02_exponential_means.png
    ├── 03_exponential_clt_overlay.png
    ├── 04_uniform_poisson_populations.png
    ├── 05_uniform_means.png
    ├── 06_uniform_clt_overlay.png
    ├── 07_poisson_means.png
    └── 08_poisson_clt_overlay.png
```

---

## Push to GitHub

From the repo root in cmd:

```bat
cd /d "D:\Data Science"
git status
git add 03-statistics/practice/w05-clt-simulation
git commit -m "Week 5: CLT simulation notebook with exponential, uniform and Poisson"
git push
```

Or in GitHub Desktop: tick the files, write the same summary, **Commit to main**, then **Push origin**. On GitHub, open the notebook to check the charts render.

Tip: to show a chart in this README on GitHub, add a line like `![CLT overlay](figures/03_exponential_clt_overlay.png)`.

---

## Common errors and fixes

| Error / symptom | Cause | Fix |
|---|---|---|
| VS Code asks to install `ipykernel` or no kernel listed | Kernel package missing in venv | `venv\Scripts\activate` then `pip install ipykernel`; reload VS Code |
| `ModuleNotFoundError: No module named 'scipy'` | Notebook is using a different Python | Top-right **Select Kernel** → pick `D:\Data Science\venv` |
| `'venv\Scripts\activate' is not recognized` | Not in the repo root, or using PowerShell | `cd /d "D:\Data Science"` first; in PowerShell use `venv\Scripts\Activate.ps1` |
| Charts don't appear | Missing `plt.show()` or cell not run | Run the cell again; make sure `plt.show()` is the last line |
| `FileNotFoundError` when saving figures | Notebook running from a different folder | Open the project folder with `code .`, or use an absolute `Path` for `FIG_DIR` |
| Numbers change every run | No seed, or the cell creating `rng` was re-run mid-way | Keep `default_rng(42)` and use **Restart → Run All** |
| `ratio` far from 1 | Used `n` and `N_SAMPLES` the wrong way round | `size=(n_samples, n)`: rows are samples, columns are the values in one sample |
| Poisson histogram looks striped | Integer data with float bins | Use the `np.arange(...) - 0.5` bins shown in step 4 |

---

## Stretch goals

1. Add a slider with `ipywidgets` (`pip install ipywidgets`) so you can drag n from 1 to 200 and watch the histogram change.
2. Try a distribution where the CLT **fails**: the Cauchy distribution (`rng.standard_cauchy`) has no finite variance — show that its sample means never settle down.
3. Add a Q-Q plot (`stats.probplot(means, dist="norm", plot=ax)`) for each n to judge normality more precisely than a histogram.
4. Simulate 95% confidence intervals: for each of the 1,000 samples, build `mean ± 1.96 * s/sqrt(n)` and count how often it contains the true mean. Compare n = 5 vs n = 100.
5. Use a real skewed column — for example `Revenue` from your week 3 `retail_clean.csv` — as the population.

---

## What to write in the project README / resume

- Built a reproducible NumPy/SciPy simulation demonstrating the Central Limit Theorem across exponential, uniform and Poisson populations; observed standard errors matched sigma/sqrt(n) within 2%.
- Visualised how sample size (n = 5, 30, 100) affects the shape and spread of sampling distributions, and explained the result for a non-technical audience.
- Wrote reusable, vectorised simulation functions (1,000 samples per setting in milliseconds, no Python loops).
