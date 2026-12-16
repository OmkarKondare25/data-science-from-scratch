# Week 15 mini project — Ship Big project 1

Your churn API runs on your laptop, has tests, CI and tracked experiments. This week it goes **live on the internet**, redeploys itself when you push, gets a **drift report** that shows when incoming data stops looking like training data, and gets a **weekly retraining flow**. You finish with a 2-minute demo video. A live URL beats any certificate.

Plan week 15, course Part 7 (MLOps). This is the shipping half of portfolio project 1 (`projects/p1-churn-system`).

**What you'll build**

```text
> python scripts\smoke_test.py https://churn-api-ab12.onrender.com
GET  /health  -> 200 {'status': 'ok', 'model_loaded': True, 'model_source': 'file'}
POST /predict -> 200 {'churn_probability': 0.8132, 'will_churn': True, 'threshold': 0.3}

> python -m src.monitor
column            psi    status
MonthlyCharges    0.412  DRIFT
tenure            0.287  DRIFT
TotalCharges      0.198  watch
Mean predicted churn probability: reference 0.41 -> current 0.58
Evidently report saved to reports\drift_report.html
```

Plus a GitHub Actions workflow that tests and then deploys on every push to `main`, a Prefect deployment scheduled for 06:00 every Monday, and a demo video linked in the README.

**Skills practised:** cloud deployment (Render, with an AWS option), continuous deployment (CD), secrets in CI, data drift (PSI and Evidently), orchestration with Prefect, presenting your work.

**Time:** 8–12 hours.

**Key words used below**

| Term | Meaning |
| --- | --- |
| Deploy | Put your app on a server so others can reach it by URL. |
| CD | Continuous deployment: every change that passes CI is deployed automatically. |
| Deploy hook | A secret URL; sending a POST to it tells Render "deploy the latest code now". |
| Data drift | The input data in production changes its distribution (for example prices rise), so the model is used outside what it learned. |
| PSI | Population Stability Index: one number for how much a column's distribution moved. Under 0.1 stable, 0.1–0.2 watch, over 0.2 drift. |
| Orchestration | Running steps (load, train, evaluate, promote) in order, on a schedule, with retries and logs. |
| Flow / task | Prefect's words for a whole pipeline and one step in it. |

---

## Setup

### 1. Install the new tools

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install "evidently>=0.7" "prefect>=3" requests
```

Prefect, Evidently and MLflow are all large. If `pip` prints "dependency conflicts", make a separate venv just for this project: run `python -m venv .venv` inside the project folder, activate it with `.venv\Scripts\activate`, and install the week 13–15 packages there. Your `.gitignore` already ignores `.venv/`.

### 2. Start from week 14

```bat
cd /d "D:\Data Science\07-mlops\practice"
robocopy w14-mlflow-dvc-ci w15-deploy-monitor /E /XD __pycache__ .pytest_cache .ruff_cache mlruns /XF README.md TUTORIAL.md mlflow.db
cd w15-deploy-monitor
mkdir scripts flows reports
type nul > flows\__init__.py
```

The copy brings `data\`, `models\`, the `.dvc` folder and `data\*.dvc` along. Run `python -m src.train` once so `models\churn_pipeline.joblib` and `models\metrics.json` exist here.

Target tree (new items marked `*`):

```text
w15-deploy-monitor/
├── README.md                    <- this tutorial
├── Dockerfile, .dockerignore, requirements-api.txt, requirements-ci.txt, pyproject.toml
├── configs/config.yaml
├── data/  (CSV ignored, .dvc tracked)
├── models/churn_pipeline.joblib  (force-added for deploy, see Step 1)
├── src/   config ingest transform train predict experiments  monitor.py *
├── api/   schemas.py main.py
├── ui/app.py
├── tests/ ...
├── scripts/smoke_test.py         *
├── flows/__init__.py retrain_flow.py *
└── reports/drift_report.html     *

D:\Data Science\.github\workflows\w15-deploy.yml  *
```

---

## Step 1 — Deploy the churn API to Render or AWS

**What and why.** Render is a hosting service with a free tier that builds your `Dockerfile` straight from GitHub. No servers to manage, a public HTTPS URL in about 10 minutes. AWS is what many employers use; the option is shown after, but it can cost money if you forget to stop things.

The free Render instance sleeps after about 15 minutes without traffic. The first request after that takes up to a minute while it wakes up. Mention that in your README so a recruiter does not think it is broken.

**1a. Put the model in Git (only this small file).** Render builds from your GitHub repo, and the Dockerfile copies `models/`. Your `.gitignore` ignores `*.joblib`, so force-add this one file. It is a few hundred KB and contains no customer data.

```bat
git add -f models/churn_pipeline.joblib
```

In a big team the image would download the model from a registry or S3 instead. Also double-check `requirements-api.txt` pins the exact scikit-learn and numpy versions you trained with (see week 13 Step 4).

**1b. A smoke test script.** A *smoke test* is a quick "does it turn on" check after deploying. Using Python avoids cmd's painful JSON quoting with `curl`.

**File: `scripts/smoke_test.py`**

```python
"""Usage: python scripts/smoke_test.py [BASE_URL]  (default http://127.0.0.1:8000)"""
import sys

import requests

EXAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 89.1, "TotalCharges": 178.2,
}


def main(base_url: str) -> int:
    base_url = base_url.rstrip("/")
    # Long timeout: a sleeping free instance can take ~60 s to wake up
    health = requests.get(f"{base_url}/health", timeout=90)
    print("GET  /health  ->", health.status_code, health.json())
    pred = requests.post(f"{base_url}/predict", json=EXAMPLE, timeout=30)
    print("POST /predict ->", pred.status_code, pred.json())
    ok = health.ok and pred.ok and health.json().get("model_loaded")
    return 0 if ok else 1


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    sys.exit(main(url))
```

Test it locally first: start `uvicorn api.main:app` in one window, then `python scripts\smoke_test.py` in another.

**1c. Push, then create the Render service.**

```bat
cd /d "D:\Data Science"
git add 07-mlops/practice/w15-deploy-monitor
git commit -m "w15: deployable churn API"
git push
```

1. Go to https://render.com and sign up with your GitHub account.
2. **New +** → **Web Service** → connect GitHub and pick your learning repo.
3. Fill in: Name `churn-api`; Language **Docker**; Branch `main`; **Root Directory** `07-mlops/practice/w15-deploy-monitor`; Instance type **Free**.
4. Under Advanced, set **Health Check Path** to `/health`. Optionally add environment variable `CHURN_THRESHOLD` = `0.3`.
5. Click **Create Web Service** and watch the build log. Render sets a `PORT` variable; your Dockerfile's `${PORT:-8000}` picks it up.

**You should see something like** at the end of the log:

```text
==> Deploying...
INFO:     Uvicorn running on http://0.0.0.0:10000 (Press CTRL+C to quit)
==> Your service is live
```

**Quick check.** Copy the URL at the top of the page and run:

```bat
python scripts\smoke_test.py https://churn-api-ab12.onrender.com
```

Both lines show `200`. Also open `<your URL>/docs` on your phone.

**Option B — AWS (EC2 + ECR), outline.** Only if you want AWS on your CV and will clean up afterwards. Install the AWS CLI and run `aws configure` with an IAM user's keys (never the root account). Then:

```bat
aws ecr create-repository --repository-name churn-api --region ap-south-1
aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com
docker tag churn-api:1.0 <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/churn-api:1.0
docker push <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/churn-api:1.0
```

Then launch a free-tier-eligible EC2 instance (Amazon Linux 2023), attach an IAM role with ECR read-only access, allow inbound port 8000 **from your IP only** in the security group, SSH in, and run `sudo dnf install -y docker`, `sudo systemctl start docker`, log in to ECR as above, and `sudo docker run -d -p 8000:8000 <image>`. Set a billing alert first, and **terminate** the instance when you are done.

---

## Step 2 — Auto-deploy on push to main

**What and why.** Render can redeploy on every commit by itself, but then a broken commit also goes live. Better: let GitHub Actions run ruff and pytest first, and only call Render's deploy hook if they pass. The hook URL is a *secret* (anyone with it can trigger deploys), so it lives in GitHub Secrets, never in code.

1. In Render: your service → **Settings** → set **Auto-Deploy** to off. On the same page copy the **Deploy Hook** URL.
2. On GitHub: your repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**. Name `RENDER_DEPLOY_HOOK_URL`, value the copied URL.

**File: `D:\Data Science\.github\workflows\w15-deploy.yml`**

```yaml
name: w15 test and deploy churn API

on:
  push:
    branches: [main]
    paths:
      - "07-mlops/practice/w15-deploy-monitor/**"
      - ".github/workflows/w15-deploy.yml"

jobs:
  test:
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: 07-mlops/practice/w15-deploy-monitor
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: 07-mlops/practice/w15-deploy-monitor/requirements-ci.txt
      - run: pip install -r requirements-ci.txt
      - run: ruff check .
      - run: pytest -v

  deploy:
    needs: test          # only runs if every test passed
    runs-on: ubuntu-latest
    steps:
      - name: Trigger Render deploy
        env:
          HOOK: ${{ secrets.RENDER_DEPLOY_HOOK_URL }}
        run: curl -fsS -X POST "$HOOK"
```

Ruff will also lint `scripts/` and `flows/`; `flows/retrain_flow.py` imports Prefect, but ruff only reads files, so CI does not need Prefect installed. Pytest only collects `tests/`.

**How to run.** Make a visible change (for example `version="1.2.0"` in `api/main.py`), commit and push.

**You should see something like:** on GitHub → Actions, job **test** goes green, then **deploy** runs `curl` and goes green. In Render → Events, "Deploy started for ... triggered via Deploy Hook", then "Deploy live".

**Quick check.** Open `<your URL>/openapi.json` and look for `"version":"1.2.0"`. Then push a commit with a failing test: **deploy** is skipped and the live site keeps the old version.

---

## Step 3 — Generate an Evidently drift report on a shifted sample

**What and why.** After deployment, nobody tells you the world changed. Prices go up, a new plan attracts younger customers, and the model quietly gets worse. You cannot measure accuracy straight away (you only learn who churned months later), but you *can* compare today's inputs with the training inputs. You will simulate a shift (higher charges, shorter tenure, more month-to-month contracts), measure it with PSI that you code yourself, and produce a full Evidently HTML report.

**File: `src/monitor.py`**

```python
"""Compare training data (reference) with a shifted 'production' sample."""
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config, resolve
from src.predict import load_model
from src.train import load_train_test

try:  # Evidently 0.7+
    from evidently import Report
    from evidently.presets import DataDriftPreset

    NEW_EVIDENTLY_API = True
except ImportError:  # Evidently 0.4.x legacy API
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    NEW_EVIDENTLY_API = False


def make_shifted_sample(X: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Simulate production data 6 months later: price rise, newer customers."""
    rng = np.random.default_rng(seed)
    cur = X.copy()
    cur["MonthlyCharges"] = (cur["MonthlyCharges"] * 1.25).round(2)
    cur["tenure"] = (cur["tenure"] * 0.5).round().astype(int)
    flip = (cur["Contract"] != "Month-to-month") & (rng.random(len(cur)) < 0.3)
    cur.loc[flip, "Contract"] = "Month-to-month"
    cur["TotalCharges"] = (cur["tenure"] * cur["MonthlyCharges"]).round(2)
    return cur


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index for a numeric column."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_table(ref: pd.DataFrame, cur: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        value = psi(ref[col], cur[col])
        status = "DRIFT" if value > 0.2 else "watch" if value > 0.1 else "ok"
        rows.append({"column": col, "psi": round(value, 3), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def save_evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, out_path) -> None:
    if NEW_EVIDENTLY_API:
        snapshot = Report([DataDriftPreset()]).run(reference_data=ref, current_data=cur)
        snapshot.save_html(str(out_path))
    else:
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref, current_data=cur)
        report.save_html(str(out_path))


def main() -> pd.DataFrame:
    cfg = load_config()
    X_train, X_test, _, _ = load_train_test(cfg)
    reference, current = X_train, make_shifted_sample(X_test)

    table = psi_table(reference, current, cfg["features"]["numeric"])
    print(table.to_string(index=False))

    model = load_model()
    ref_p = model.predict_proba(reference)[:, 1].mean()
    cur_p = model.predict_proba(current)[:, 1].mean()
    print(f"Mean predicted churn probability: reference {ref_p:.2f} -> current {cur_p:.2f}")

    out = resolve("reports/drift_report.html")
    out.parent.mkdir(exist_ok=True)
    save_evidently_report(reference, current, out)
    print(f"Evidently report saved to {out.relative_to(PROJECT_ROOT)}")
    return table


if __name__ == "__main__":
    main()
```

**How to run.**

```bat
python -m src.monitor
start reports\drift_report.html
```

**You should see something like** the PSI table at the top of this tutorial, and a browser page from Evidently with a summary ("Drifted columns: 3 of 19") and a chart per column comparing the two distributions.

**Quick check.** Change `make_shifted_sample` to return `X.copy()` unchanged and rerun: every PSI should be near 0 and Evidently should report no drift (a small random difference between train and test is normal). Put the shift back. Ask yourself: why does mean predicted churn go *up*? (Shorter tenure and more month-to-month contracts both raise churn risk.)

---

## Step 4 — Schedule a weekly retraining flow with Prefect

**What and why.** Retraining by hand is forgotten. Prefect turns plain Python functions into a *flow* of *tasks* with retries, logs and a UI, and can run it on a schedule. Your flow retrains a candidate, compares it with the current champion's ROC-AUC (from `models/metrics.json`), and only replaces the model if the candidate is better. A *cron* expression `0 6 * * 1` means "minute 0, hour 6, any day of month, any month, Monday".

**File: `flows/retrain_flow.py`**

```python
"""Weekly retraining: train a candidate, promote it only if it beats the champion."""
import json
import sys

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from src.config import load_config, resolve
from src.train import build_pipeline, evaluate, load_train_test, save_model


@task(retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def load_data(cfg: dict):
    return load_train_test(cfg)


@task(cache_policy=NO_CACHE)
def train_candidate(cfg: dict, X_train, X_test, y_train, y_test):
    pipe = build_pipeline(cfg).fit(X_train, y_train)
    return pipe, evaluate(pipe, X_test, y_test, cfg["model"]["threshold"])


@task(cache_policy=NO_CACHE)
def champion_metrics(cfg: dict) -> dict | None:
    path = resolve(cfg["model"]["metrics_path"])
    return json.loads(path.read_text()) if path.exists() else None


@task(cache_policy=NO_CACHE)
def promote(cfg: dict, pipe, metrics: dict) -> None:
    save_model(pipe, cfg, metrics)


@flow(name="weekly-churn-retrain", log_prints=True)
def retrain_flow(min_improvement: float = 0.0) -> dict:
    cfg = load_config()
    X_train, X_test, y_train, y_test = load_data(cfg)
    pipe, metrics = train_candidate(cfg, X_train, X_test, y_train, y_test)
    champion = champion_metrics(cfg)
    print(f"Candidate: {metrics}")
    print(f"Champion:  {champion}")
    if champion is None or metrics["roc_auc"] > champion["roc_auc"] + min_improvement:
        promote(cfg, pipe, metrics)
        print("Promoted the candidate to champion.")
    else:
        print("Kept the current champion.")
    return metrics


if __name__ == "__main__":
    if "--serve" in sys.argv:
        retrain_flow.serve(name="weekly-churn-retrain", cron="0 6 * * 1")
    else:
        retrain_flow()
```

**How to run.** Prefect needs a small server for its UI and schedules. Use two cmd windows (venv active, project folder):

```bat
:: window 1 - leave it running
prefect server start

:: window 2
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
python -m flows.retrain_flow
python -m flows.retrain_flow --serve
```

**You should see something like:**

```text
Created flow run 'amber-otter' for flow 'weekly-churn-retrain'
Candidate: {'roc_auc': 0.8418, 'precision': 0.4612, 'recall': 0.8984, 'f1': 0.6095}
Champion:  {'roc_auc': 0.8421, 'precision': 0.4598, 'recall': 0.9011, 'f1': 0.6089}
Kept the current champion.
Finished in state Completed()
...
Your flow 'weekly-churn-retrain' is being served and polling for scheduled runs!
```

**Quick check.** Open http://127.0.0.1:4200 → **Deployments**: `weekly-churn-retrain` shows the schedule "At 06:00 AM, only on Monday". Click it → **Run** → **Quick run**; the window 2 process picks it up and logs appear in the UI. Stop with Ctrl+C in both windows.

The schedule only fires while `--serve` is running. On a laptop that is fine for learning. In production you would run it on a small always-on server or use Prefect Cloud's managed workers, and the flow would push the new model to the registry and trigger the deploy hook from Step 2.

---

## Step 5 — Record a 2-minute demo video and link it in the README

**What and why.** Recruiters rarely clone repos. A short video proves the thing works and shows you can explain it.

**Script (about 2 minutes):**

1. (15 s) The problem: "Telcos lose customers; a missed churner costs 5x a retention offer."
2. (30 s) Live URL `/docs`: send a high-risk customer, then a low-risk one.
3. (20 s) Streamlit UI calling the live API (`set API_URL=https://...onrender.com` then `streamlit run ui/app.py`).
4. (20 s) GitHub Actions: test then deploy jobs, green.
5. (20 s) MLflow runs comparison and the drift report.
6. (15 s) Prefect deployment with the weekly schedule. Close with what you would do next.

**Rename and write the README.** As in week 13, run `ren README.md TUTORIAL.md` and write a short project `README.md` (copy the week 13 one and add the sections below plus a "Monitoring" line).

**How to record.** Windows 11 Snipping Tool has a **Record** mode (Win + Shift + R on recent builds, or open Snipping Tool and pick the video icon). Clipchamp (built in) can trim it. Upload to YouTube as **Unlisted**. Add to your project README:

```markdown
## Demo
[2-minute demo video](https://youtu.be/YOUR_VIDEO_ID) · Live API: https://churn-api-ab12.onrender.com/docs
(Free hosting sleeps when idle: the first request can take up to a minute.)
```

**Quick check.** Open the README on GitHub in a private browser window and click both links.

---

## Run the whole thing

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
cd 07-mlops\practice\w15-deploy-monitor
dvc pull
python -m src.train
pytest -v
python -m src.monitor
python -m flows.retrain_flow
python scripts\smoke_test.py https://<your-service>.onrender.com
```

Final tree:

```text
w15-deploy-monitor/
├── README.md (your project README) + TUTORIAL.md (this file, renamed)
├── Dockerfile  .dockerignore  pyproject.toml  requirements-api.txt  requirements-ci.txt
├── configs/config.yaml
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc
├── models/churn_pipeline.joblib  metrics.json
├── src/config.py ingest.py transform.py train.py predict.py experiments.py monitor.py
├── api/schemas.py main.py
├── ui/app.py
├── tests/conftest.py test_data.py test_model.py test_api.py
├── scripts/smoke_test.py
├── flows/__init__.py retrain_flow.py
└── reports/drift_report.html
```

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add .github/workflows/w15-deploy.yml 07-mlops/practice/w15-deploy-monitor
git commit -m "w15: Render deploy with CD, Evidently drift report, Prefect retraining flow"
git push
```

That push itself triggers the workflow: watch it deploy.

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| Render build: `COPY failed: ... models: not found` | Model not in Git | `git add -f models/churn_pipeline.joblib`, commit, push |
| Render build fails with `Dockerfile not found` | Root Directory wrong | Set it to `07-mlops/practice/w15-deploy-monitor` exactly |
| Render: "No open ports detected" / health check fails | App not listening on `$PORT` or `0.0.0.0` | Keep the `CMD` from the week 13 Dockerfile |
| First request times out | Free instance was asleep | Wait about a minute and retry; the smoke test uses a 90 s timeout |
| `curl: (22) The requested URL returned error: 404` in deploy job | Wrong or missing secret | Re-copy the Deploy Hook into `RENDER_DEPLOY_HOOK_URL` |
| Deploy job never runs | Pushed to a branch other than `main`, or tests failed | Check the branch and the test job log |
| `ImportError: cannot import name 'Report' from 'evidently'` | Old Evidently and the fallback failed | `pip install -U "evidently>=0.7"` |
| `prefect.exceptions... Cannot connect to Prefect API` | Server not running or URL not set | Start `prefect server start`; run the `prefect config set` line |
| Prefect warning about hashing inputs | Caching tried to hash DataFrames | Keep `cache_policy=NO_CACHE` on the tasks |
| `pip` reports dependency conflicts | Many large libraries in one venv | Use a separate venv for this project (see Setup) |
| Snipping Tool has no Record button | Older Windows build | Update Snipping Tool from the Microsoft Store, or use Xbox Game Bar (Win + Alt + R) |

## Stretch goals

1. Deploy the Streamlit UI as a second Render service (or a Hugging Face Space) with `API_URL` pointing at the live API.
2. Log every live prediction to a file or database, and run `src.monitor` on real traffic instead of a simulated shift.
3. Make the Prefect flow run `src.monitor` first and retrain only when any PSI is over 0.2.
4. Push the image to GitHub Container Registry from Actions and deploy that image instead of building on Render.
5. Add a post-deploy job that waits for the new version and runs `scripts/smoke_test.py` against the live URL.

## What to write in the project README / resume

- "Deployed a Dockerised FastAPI churn model to Render with a GitHub Actions pipeline that runs lint and tests before triggering deployment; live demo at <URL>."
- "Built drift monitoring (custom PSI plus Evidently reports) that flagged a simulated 25% price rise, and a Prefect flow that retrains weekly and promotes a model only if ROC-AUC improves."
