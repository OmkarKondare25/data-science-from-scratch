# Week 24 mini project — Job-ready checklist

This week you package 24 weeks of work so a recruiter understands it in 30 seconds. It is a guided checklist: for each step you fill in a template, check it against a "done" list, and save the result in this folder. One small Python script (`tracker.py`) turns your job-application CSV into a weekly funnel report.

**What you will have at the end**

```text
(venv) D:\Data Science\16-career\practice\w24-job-ready> python tracker.py
Applications: 23  (this week: 10, target 10)  OK
Funnel:  Applied 23 -> Screen 6 -> Interview 3 -> Offer 0
Response rate by source:
  Referral        3 applied   67% got a screen
  LinkedIn       11 applied   18% got a screen
  Naukri          6 applied   17% got a screen
  Company site    3 applied    0% got a screen
Follow up today (no update for 10+ days):
  2027-01-06  DataWorks       GenAI Engineer
  2027-01-11  CloudNine       ML Engineer
```

Plus: 4 pinned GitHub repos with strong READMEs, a `bullets.md` with 3 resume bullets per project, 3 recorded mock system-design answers, and one LinkedIn post published.

**Skills practised:** technical writing, quantifying impact, ML system design communication, pandas for a small personal dashboard, job-search discipline.

**Time:** about 6–8 hours across the week (Saturday: steps 1–2; Sunday: steps 3–5), then 2–3 hours every week afterwards for applications.

Read `16-career/RESOURCES.md` first — this tutorial applies it.

---

## Setup

```cmd
cd /d "D:\Data Science"
venv\Scripts\activate
pip install pandas
```

(pandas is already in your venv from earlier weeks; the command just confirms it.)

Create the folders:

```cmd
cd /d "D:\Data Science\16-career\practice"
mkdir w24-job-ready
cd w24-job-ready
mkdir templates mocks data
```

Folder tree at the start:

```text
w24-job-ready/
├── data/          (git-ignored: your private application tracker lives here)
├── mocks/
├── templates/
└── README.md      (this file)
```

No dataset to download. Your "data" is your own job applications, which you create in step 4. `data/` and `*.csv` are git-ignored, so the companies you apply to stay private.

---

## Step 1 — Pin your 4 best repos on GitHub with clear READMEs

**What and why.** Recruiters open your profile, look at the pinned repos and read the top of each README. If they cannot see the problem, the result and a demo in about 10 seconds, they move on. You pick 4 repos, rewrite each README from one template, and pin them.

### 1a. Choose your 4

Use this table. Score each project 1–5 per column and pick the top 4 (keep at least one GenAI project if you target GenAI roles):

| Project | Runs end to end? | Has a result number? | Has a demo/screenshot? | Matches target role? | Total |
|---|---|---|---|---|---|
| b1 Churn prediction system | | | | | |
| b2 Bank reconciliation matcher | | | | | |
| b3 Sales demand forecasting | | | | | |
| b4 Support ticket classifier | | | | | |
| b5 Production RAG assistant | | | | | |
| b6 AI data-analyst agent with MCP | | | | | |

### 1b. Create `templates/README_template.md`

Copy this into the file, then copy it into each chosen repo's `README.md` and fill it in:

````markdown
# <Project name> — <one line: the business problem it solves>

![CI](<badge link from GitHub Actions>)  **Live demo:** <link or "see GIF below">

<one screenshot or GIF of the app working>

## Results
| Metric | Baseline | This project |
|---|---|---|
| <e.g. recall at 90% precision> | <0.55> | **<0.79>** |
| <e.g. latency p95> | – | <120 ms> |

## What it does
- <3 bullets in plain English: input, what happens, output>

## Architecture
```mermaid
flowchart LR
    A["Data source"] --> B["Processing / model"] --> C["API or app"] --> D["User"]
```

## Tech stack
<Python, pandas, scikit-learn, FastAPI, Docker, GitHub Actions, ...>

## Run it locally
```bash
git clone <repo url>
cd <repo>
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
<one command to run>
```

## Data
<source + link; note that data is not committed; how to download or generate it>

## Key decisions and trade-offs
- <e.g. chose gradient boosting over a neural net: tabular data, 7k rows, needed explainability>
- <e.g. time-based split to avoid leakage>

## What I would do next
- <2 honest improvements>

## Author
<Name> — <LinkedIn link>
````

### 1c. Polish checklist (do this for each of the 4 repos)

- [ ] First line says the **business problem**, not the algorithm.
- [ ] Results table with at least one number versus a baseline.
- [ ] Screenshot or GIF (record with the Windows Snipping Tool's video mode, or Xbox Game Bar `Win+Alt+R`, then convert to GIF with any free converter; or just add 2 screenshots).
- [ ] Mermaid architecture diagram renders on GitHub (open the repo page and check).
- [ ] "Run it locally" works on a fresh clone: actually test it in a new folder.
- [ ] No secrets: search the repo for `sk-ant`, `password`, `.env`. No real bank/customer data.
- [ ] Repo name is descriptive (`bank-recon-matcher`, not `project2`); description and topics set (gear icon next to "About").
- [ ] Notebooks have outputs cleared or are moved to a `notebooks/` folder; main code in `.py` files.

### 1d. Pin them

GitHub → your profile → **Customize your pins** → tick the 4 repos → **Save pins**.

Also create your **profile README**: a new public repo named exactly your GitHub username, with a `README.md` (template in `16-career/RESOURCES.md`, section 3).

**Quick check.** Open your profile in a private/incognito browser window and set a 30-second timer. Can a stranger tell what you build and how good it is? Ask a friend to try and tell you what they remember.

---

## Step 2 — Write 3 resume bullets per project (what, how, result)

**What and why.** Every bullet must prove impact. The formula:

> **Action verb + what you built + how (tools / method) + result (number)**

Three bullets per project lets you swap them depending on the job: one "outcome" bullet, one "engineering" bullet, one "evaluation" bullet.

### 2a. Collect your numbers first

Fill this before writing (from your eval scripts, test runs, READMEs):

| Project | Data size | Main metric + value | Baseline | Engineering facts (tests, CI, latency, Docker) |
|---|---|---|---|---|
| b1 | | | | |
| b2 | | | | |
| … | | | | |

If a number does not exist yet, **measure it now** (run the eval, time the pipeline). Never invent numbers; every bullet will be questioned in interviews.

### 2b. Create `bullets.md` with this structure

```markdown
# Resume bullets

## b1 Customer churn prediction system
- Outcome: Built a churn prediction model on 7,043 telecom customers (scikit-learn pipeline, gradient boosting) that raised recall from 0.55 to 0.79 at equal precision versus logistic regression.
- Engineering: Served the model through a FastAPI endpoint in Docker with a GitHub Actions CI pipeline running 24 tests on every push; p95 latency 40 ms locally.
- Evaluation/ops: Tracked 15 experiments in MLflow and added Evidently drift reports to flag feature drift before retraining.

## b6 AI data-analyst agent with MCP
- Outcome: Built an AI analyst agent (Claude API, LangGraph) that answers business questions over a 400k-row retail warehouse, correctly answering 18 of 20 eval questions (execution accuracy).
- Engineering: Exposed the SQL tool as a Model Context Protocol server used from Claude Desktop and a Streamlit UI that shows the SQL and chart behind every answer.
- Safety: Implemented layered guardrails (read-only connection, SELECT-only validator, 200-row cap, 5 s timeout) covered by unit tests and run in CI.
```

The numbers above are **examples** — replace them with yours. Write all 6 projects (or at least your 4 pinned ones).

### 2c. Bullet checklist

- [ ] Starts with a strong verb: Built, Automated, Reduced, Designed, Deployed, Evaluated, Cut, Raised.
- [ ] Has at least one number (metric, size, time, count).
- [ ] Names 1–3 tools, not 8.
- [ ] One line, at most two, on the resume.
- [ ] You can talk about it for 5 minutes, including what went wrong.

### 2d. Your work experience too

Rewrite 3–5 bullets from your analyst job the same way. Examples of the shape (use your own real figures):
- "Automated daily reconciliation of statements from 3 partner banks with Python and SQL, cutting manual matching from about 4 hours to 25 minutes a day."
- "Built a SQL exception report that surfaced unmatched transactions by age, reducing month-end open items by about 30%."

Then update the resume itself (1 page, single column, PDF) and save the file as `Firstname_Lastname_Resume.pdf` — keep it outside the repo if it contains your phone number and email.

**Quick check.** Read each bullet and ask "so what?". If the bullet has no answer to that, add the result.

---

## Step 3 — Do 3 mock ML system design answers out loud

**What and why.** System design rounds test structure and communication more than knowledge. The only way to get good is to answer out loud, recorded, against a timer. You do three: one classic ML, one fintech, one GenAI.

### 3a. Create `templates/system_design_template.md`

```markdown
# Mock: <question>
Date: <date>   Time taken: <mm:ss>   Recording: <file name, kept locally>

## 1. Clarify (3 min)
- Users and use case:
- Scale (requests/day, data size):
- Latency requirement:
- Cost of a wrong prediction (false positive vs false negative):

## 2. Metrics (3 min)
- Business metric:
- ML / offline metric:
- Guardrail metric (what must not get worse):

## 3. Data (5 min)
- Sources:
- Labels (where from, delay, quality):
- Volume, imbalance, freshness:

## 4. Features / retrieval (5 min)
-

## 5. Model (5 min)
- Baseline:
- Main model and why:
- Alternatives considered:

## 6. Evaluation (4 min)
- Offline split (time-based?):
- Online test (A/B, shadow mode):

## 7. Serving (5 min)
- Batch or real-time:
- Architecture (draw it):
- Fallback if the model fails:

## 8. Monitoring and iteration (3 min)
- What I monitor:
- Retraining trigger:
- Feedback loop:

## Self-review (after watching the recording)
| Criterion | Score 1-5 | Note |
|---|---|---|
| Asked clarifying questions before designing | | |
| Defined metrics tied to the business | | |
| Started with a baseline | | |
| Discussed trade-offs (cost, latency, accuracy) | | |
| Covered monitoring | | |
| Clear, structured speaking; no long silences | | |
One thing to improve next time:
```

### 3b. The three questions

| File | Question | Use as inspiration |
|---|---|---|
| `mocks/01_churn.md` | "Design a system that predicts which telecom customers will cancel next month and triggers retention offers." | Your b1 project |
| `mocks/02_recon.md` | "Design a system that automatically matches bank statement lines to invoices for 50 business clients." | Your b2 project + your job |
| `mocks/03_genai.md` | "Design an assistant that answers employees' questions about company data, using SQL and documents." | Your b5 + b6 projects |

### 3c. How to run each mock

1. Copy the template to the mock file. Read the question only.
2. Start your phone's voice recorder (or Windows Voice Recorder / Sound Recorder) and a 35-minute timer.
3. Answer out loud as if to an interviewer, writing short notes into the template as you go. Draw the architecture on paper (or in a Mermaid block afterwards).
4. Stop. Listen to the recording at 1.5x speed. Fill in the self-review table.
5. Write one "improve next time" line and apply it in the next mock.

Keep the audio recordings on your laptop only (do not commit them). Commit the filled-in `.md` notes.

**Quick check.** After 3 mocks, is your clarify step under 3 minutes and does every answer mention monitoring? Compare the three self-review tables — scores should go up.

If you can, do mock 3 with a friend or peer (DataTalksClub community, colleagues) acting as interviewer and asking "why?" after each decision.

---

## Step 4 — Apply to 10 roles a week and track them

**What and why.** Job hunting is a funnel. Tracking shows you which sources and role types work, and reminds you to follow up. You keep a CSV and a small script that prints a weekly report.

### 4a. Create `data/applications.csv`

Open Notepad, paste the header and your first rows, save as `data\applications.csv` (encoding UTF-8). You can also edit it in Excel later — keep the same column names, and save as CSV.

```text
date_applied,company,role,location,source,status,last_update,link,notes
2027-01-04,Acme Fintech,Data Scientist,Pune,LinkedIn,Rejected,2027-01-15,,auto-reject after 11 days
2027-01-05,ShopKart,ML Engineer,Bengaluru,Referral,Interview,2027-01-18,,referral from ex-colleague
2027-01-06,DataWorks,GenAI Engineer,Remote,Naukri,Applied,2027-01-06,,
2027-01-08,FinServe,Data Scientist,Mumbai,Company site,Screen,2027-01-14,,recruiter call done
2027-01-11,CloudNine,ML Engineer,Hyderabad,LinkedIn,Applied,2027-01-11,,
```

(These rows are made-up examples; replace them with your real applications.)

Allowed values:
- `status`: `Applied`, `Screen`, `Interview`, `Offer`, `Rejected`, `Withdrawn`
- `source`: `LinkedIn`, `Naukri`, `Instahyre`, `Referral`, `Company site`, `Recruiter`, `Other`
- Dates as `YYYY-MM-DD`. Update `status` and `last_update` whenever something happens.

The file is git-ignored (`data/` and `*.csv`), so your list of companies stays private.

### 4b. `tracker.py`

```python
"""Weekly job-search report from data/applications.csv."""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).resolve().parent / "data" / "applications.csv"
WEEKLY_TARGET = 10
FOLLOW_UP_DAYS = 10
STAGES = ["Applied", "Screen", "Interview", "Offer"]
ALLOWED_STATUS = set(STAGES) | {"Rejected", "Withdrawn"}


def load(path: Path = CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date_applied", "last_update"])
    bad = sorted(set(df["status"]) - ALLOWED_STATUS)
    if bad:
        raise ValueError(f"Unknown status values {bad}. Allowed: {sorted(ALLOWED_STATUS)}")
    return df


def furthest_stage(df: pd.DataFrame) -> pd.Series:
    """Index of the furthest funnel stage reached (Rejected/Withdrawn count as Applied)."""
    order = {s: i for i, s in enumerate(STAGES)}
    return df["status"].map(order).fillna(0)


def report(df: pd.DataFrame, today: date | None = None) -> None:
    today = pd.Timestamp(today or date.today())
    week_start = today - timedelta(days=today.weekday())        # Monday of this week
    this_week = int((df["date_applied"] >= week_start).sum())
    flag = "OK" if this_week >= WEEKLY_TARGET else f"need {WEEKLY_TARGET - this_week} more"
    print(f"Applications: {len(df)}  (this week: {this_week}, target {WEEKLY_TARGET})  {flag}")

    stage = furthest_stage(df)
    counts = [int((stage >= i).sum()) for i in range(len(STAGES))]
    print("Funnel:  " + " -> ".join(f"{s} {n}" for s, n in zip(STAGES, counts)))

    print("Response rate by source:")
    by_source = (df.assign(screened=stage >= 1)
                   .groupby("source")["screened"].agg(["count", "mean"])
                   .sort_values("mean", ascending=False))
    for source, row in by_source.iterrows():
        print(f"  {source:<14} {int(row['count']):>2} applied  {row['mean']:>4.0%} got a screen")

    stale = df[df["status"].isin(["Applied", "Screen", "Interview"])
               & ((today - df["last_update"]).dt.days >= FOLLOW_UP_DAYS)]
    print(f"Follow up today (no update for {FOLLOW_UP_DAYS}+ days):")
    if stale.empty:
        print("  nothing - good")
    for _, r in stale.sort_values("date_applied").iterrows():
        print(f"  {r['date_applied']:%Y-%m-%d}  {r['company']:<14}  {r['role']}")


if __name__ == "__main__":
    report(load())
```

Run it:

```cmd
python tracker.py
```

With the 5 example rows, run in late January 2027, you should see something like:

```text
Applications: 5  (this week: 0, target 10)  need 10 more
Funnel:  Applied 5 -> Screen 2 -> Interview 1 -> Offer 0
Response rate by source:
  Company site    1 applied  100% got a screen
  Referral        1 applied  100% got a screen
  LinkedIn        2 applied    0% got a screen
  Naukri          1 applied    0% got a screen
Follow up today (no update for 10+ days):
  2027-01-06  DataWorks       GenAI Engineer
  2027-01-08  FinServe        Data Scientist
  2027-01-11  CloudNine       ML Engineer
```

### 4c. Weekly routine (put it in your calendar)

| Day | Task |
|---|---|
| Mon | Find 10 roles (LinkedIn, Naukri, Instahyre, company sites); for each, check you match at least ~60% of the requirements |
| Tue–Wed | Tailor the resume summary and top bullets; apply; ask for a referral where you know someone |
| Thu | Follow-ups from `tracker.py`; one direct message to a hiring manager or team member |
| Fri | 2 SQL problems (LeetCode Top SQL 50) |
| Sun | `python tracker.py`, update the CSV, note what to change next week |

**Quick check.** After 3 weeks, look at "Response rate by source". If referrals respond far better (they usually do), shift time from cold applications to asking for referrals. If nothing gets a screen, the resume top third needs work — revisit step 2.

---

## Step 5 — Write a LinkedIn post about one project

**What and why.** A short, concrete post about one project shows you can communicate, builds visibility with recruiters and gives people a reason to look at your GitHub. Pick your strongest GenAI project (b5 or b6) or the most domain-relevant one (b2).

### 5a. Create `templates/linkedin_post_template.md`

```markdown
<Hook: one line with the problem or a surprising result>

<2-3 lines: why this problem matters (who has it, what it costs)>

What I built:
- <component 1>
- <component 2>
- <component 3>

Result: <one number vs baseline>

What I learned: <one honest lesson, e.g. a failure and the fix>

Code and demo: <GitHub link>

#MachineLearning #GenAI #Python <1-2 more relevant tags>
```

### 5b. Example (fill with your own numbers)

```text
Most business questions at work start with "can you pull the numbers for...". I built an AI agent that does that safely.

Analysts spend hours writing the same SQL for managers. An LLM can write it, but only if it cannot break anything.

What I built:
- An agent (Claude API + LangGraph) with three tools: list tables, run read-only SQL, make charts
- Guardrails: SELECT-only queries, row limits and timeouts, tested in CI
- An MCP server so the same tool works inside Claude Desktop, plus a Streamlit chat UI that shows the SQL behind every answer

Result: 18 of 20 evaluation questions answered correctly on a 400k-row retail dataset.

What I learned: the biggest accuracy jump did not come from a bigger model. It came from putting the table schema and two sample rows in the prompt.

Code and demo: <link>

#GenAI #AIAgents #Python #SQL
```

### 5c. Post checklist

- [ ] Under ~200 words; short paragraphs.
- [ ] One image: a screenshot of the app or the architecture diagram.
- [ ] One real number and one honest lesson.
- [ ] Link to the repo (put it in the post or the first comment).
- [ ] No confidential employer information, no real customer data.
- [ ] Reply to every comment within a day.

Save your final text as `linkedin_post.md` in this folder, then publish it yourself on LinkedIn.

**Quick check.** Read it aloud. Would a non-technical recruiter understand the first two lines? Would an engineer find the "what I built" section credible?

---

## Run the whole thing

The weekly loop from now on:

```cmd
cd /d "D:\Data Science\16-career\practice\w24-job-ready"
"D:\Data Science\venv\Scripts\activate"
notepad data\applications.csv
python tracker.py
```

Final folder tree:

```text
w24-job-ready/
├── data/
│   └── applications.csv              (git-ignored, private)
├── mocks/
│   ├── 01_churn.md
│   ├── 02_recon.md
│   └── 03_genai.md
├── templates/
│   ├── README_template.md
│   ├── linkedin_post_template.md
│   └── system_design_template.md
├── bullets.md
├── linkedin_post.md
├── tracker.py
└── README.md
```

---

## Push to GitHub

```cmd
cd /d "D:\Data Science"
git status
git add 16-career/practice/w24-job-ready
git commit -m "Week 24: job-ready checklist, templates, mocks and application tracker"
git push
```

Check `git status` before committing: `data/applications.csv` must **not** appear (it is ignored). If `bullets.md` contains anything from your employer you would not want public, keep a private copy outside the repo and commit a cleaned version.

---

## Common errors and fixes

| Problem | Cause | Fix |
|---|---|---|
| `FileNotFoundError: ...data\applications.csv` | CSV not created or saved as `.csv.txt` | In File Explorer turn on View → File name extensions; rename to `applications.csv` |
| `ValueError: Unknown status values ['interview']` | Typo or lower case | Use exactly `Applied`, `Screen`, `Interview`, `Offer`, `Rejected`, `Withdrawn` |
| Dates show as `NaT` or wrong | Excel re-saved dates as `05-01-2027` | Format the date columns as `yyyy-mm-dd` in Excel before saving, or edit in Notepad |
| `UnicodeDecodeError` reading the CSV | Excel saved in ANSI | In Excel use "CSV UTF-8" when saving, or `pd.read_csv(path, encoding="cp1252")` |
| Mermaid diagram shows as plain text on GitHub | Wrong fence | Use three backticks followed by `mermaid`; quote labels with brackets or colons |
| Pinned repos do not update | Browser cache | Refresh; pins only show public repos |
| CSV accidentally committed earlier | Added before the ignore rule | `git rm --cached path\to\file.csv`, commit, and consider the history public |

---

## Stretch goals

1. Add a `weekly_history.csv` that `tracker.py` appends to each Sunday, and plot applications and screens per week with matplotlib.
2. Build a one-page portfolio site with GitHub Pages linking your 4 projects and demo GIFs.
3. Record a 2-minute Loom-style demo video for your best project and add it to the README and LinkedIn Featured section.
4. Do 3 more mocks: one SQL live round (LeetCode medium in 20 minutes), one behavioural (6 STAR stories), one GenAI design with a peer.
5. Write a second LinkedIn post about a failure and what you learned (these often get the most engagement).

---

## What to write in the project README / resume

This week's output *is* your resume and portfolio. For this folder's own README section, you could write:

- Created a reusable job-search toolkit: README, resume-bullet, system-design and LinkedIn templates, plus a pandas tracker that reports the weekly application funnel and follow-ups.
- Completed 3 recorded ML system design mocks (churn, bank reconciliation, GenAI analytics assistant) with self-scored rubrics, improving structure scores across sessions.
- Ran a tracked job search of 10 applications a week, using source-level response rates to shift effort toward referrals.
