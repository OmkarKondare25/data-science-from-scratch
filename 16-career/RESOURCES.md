# Part 16 — Career: portfolio, interviews and job search: study guide

This part turns 24 weeks of learning into job offers. It covers your portfolio and GitHub profile, resume bullets, LinkedIn, how interviews work for data scientist, ML engineer and GenAI engineer roles in India and abroad, a framework for ML system design questions, SQL and Python drills, and a system for tracking applications.
Employers do not hire "someone who did a course". They hire someone who can show working projects, explain decisions with numbers, write SQL under pressure and communicate clearly. This guide is about proving that in 30 seconds on paper and 45 minutes in a call.

---

## Where it fits

| Item | Detail |
|---|---|
| Plan week | **Week 24 — Portfolio and job prep** (phase 6) |
| Course part | Part 15–16 — Data engineering and career (data engineering has its own guide in `15-data-engineering/RESOURCES.md`) |
| Mini project | `16-career/practice/w24-job-ready/` — the job-ready checklist |
| Builds on | Portfolio projects b1–b6 (churn system, bank reconciliation matcher, demand forecasting, ticket classifier, RAG assistant, analyst agent) |
| Habit | 2 SQL problems every Friday since week 4; keep it going while job hunting |

Week 24 topics (from the plan):

1. Polish 3–4 best repos: README, diagram, demo link
2. Resume bullets with numbers
3. LinkedIn and GitHub profile
4. ML system design interview practice
5. SQL and Python interview drills
6. Spark / PySpark basics (see `15-data-engineering/RESOURCES.md`, section 5)

---

## Concepts

### 1. Know the three target roles

Job titles are messy. Read the responsibilities, not just the title.

| | Data scientist | ML engineer | GenAI / AI engineer |
|---|---|---|---|
| Core question | "What does the data say, and what model predicts it?" | "How do we run this model reliably in production?" | "How do we build a useful product on top of LLMs?" |
| Daily work | SQL, EDA, experiments, A/B tests, models, stakeholder reports | Pipelines, APIs, Docker, CI/CD, monitoring, scaling | Prompting, RAG, agents, tool calling, evals, LLM APIs, guardrails |
| Must-show projects | b1 churn, b2 reconciliation, b3 forecasting | b1 with FastAPI + Docker + CI + monitoring | b5 RAG assistant, b6 analyst agent |
| Interview focus | SQL, stats, ML theory, product case | Coding, ML system design, MLOps | Python, LLM system design, RAG/agent trade-offs, evals |

**Your edge as a data analyst moving across:** you already speak business, SQL and dashboards. Fintech and bank-reconciliation experience is rare domain knowledge — lead with it (project b2 is built for exactly this).

**Common mistakes**
- Applying to every "AI" title with the same resume. Tailor the top third of the resume to the role family.
- Hiding the analyst background. It is a strength: you know what business users actually need.

---

### 2. Portfolio: 3–4 polished repos beat 20 half-done ones

**Plain English.** Recruiters spend under a minute on your GitHub. They open the pinned repos, read the top of the README, maybe look at one file. Make that minute count.

**What "polished" means**

| Element | Why it matters |
|---|---|
| One-line pitch at the top | Says the business problem, not the algorithm |
| Demo link or GIF/screenshot | Proof it runs |
| Results with numbers | "Recall 0.81 vs 0.62 baseline", "answers 18/20 eval questions" |
| Architecture diagram (Mermaid) | Shows system thinking |
| "How to run" in 3–5 commands | Shows professional habits |
| Tests + CI badge | Signals engineering maturity |
| Short "decisions and trade-offs" section | Gives interviewers questions you can answer well |
| Clean repo: no secrets, no data dumps, no `Untitled.ipynb` | Basic hygiene |

```mermaid
flowchart LR
    A["Recruiter opens your profile"] --> B["Reads profile README: who you are, 3 links"]
    B --> C["Opens a pinned repo"]
    C --> D{"Top of README: problem, result, demo in 10 seconds?"}
    D -- "Yes" --> E["Clicks demo or diagram"]
    E --> F["Shortlists you"]
    D -- "No" --> G["Moves to the next candidate"]
```

**Which 4 to pin (suggested):** b1 churn system (ML engineer story), b2 bank reconciliation matcher (fintech domain), b5 RAG assistant or b6 analyst agent (GenAI story), plus one more matched to the role you want most.

**Common mistakes**
- Tutorial clones with no change. Add your own data, metric, or feature and say so.
- Notebooks only, with no README. Recruiters will not run your notebook.
- Committing `.env`, API keys or real customer/bank data. Never. Use synthetic data.

---

### 3. GitHub profile

**Plain English.** Your GitHub profile page can show a **profile README**: create a public repo whose name is exactly your username, add a `README.md`, and GitHub displays it on your profile.

Template (keep it short):

```markdown
# Hi, I'm <Name> — data analyst becoming an ML / GenAI engineer

I build data and AI products for fintech: reconciliation, churn, RAG and agents.

**Featured projects**
- [AI data-analyst agent](link) — Claude tool calling + LangGraph + MCP; 18/20 eval questions correct
- [Bank reconciliation matcher](link) — fuzzy + ML matching, 94% auto-match on synthetic statements
- [Churn prediction system](link) — scikit-learn pipeline, FastAPI, Docker, CI, drift monitoring
- [RAG assistant](link) — Chroma + reranking, evaluated with Ragas

**Stack:** Python, SQL, pandas, scikit-learn, PyTorch, FastAPI, Docker, Claude API, LangGraph
**Contact:** LinkedIn link · email
```

Also: a clear photo or avatar, your name, a one-line bio, location ("Pune, India — open to remote"), and 4 pinned repos (Profile → Customize your pins).

**Common mistakes**
- Fake activity (empty commits to colour the contribution graph). Interviewers notice.
- Repo names like `project1`, `test`, `final_final`. Rename to `bank-recon-matcher`, `analyst-agent`.

---

### 4. Resume bullets with numbers

**Plain English.** Each bullet should prove impact, not list duties. Use the formula:

> **Action verb + what you built + how (tools/method) + result (number)**

(This is the "accomplished X, as measured by Y, by doing Z" idea popularised by Google recruiters.)

| Weak | Strong |
|---|---|
| Worked on churn prediction. | Built a churn model (scikit-learn, gradient boosting) on 7,000 telecom customers, lifting recall from 0.55 to 0.79 at the same precision. |
| Made a chatbot using RAG. | Built a RAG assistant over 120 course documents (Chroma, BM25 + reranking); raised answer faithfulness from 0.71 to 0.88 (Ragas) on a 30-question eval set. |
| Did bank reconciliation in Excel. | Automated daily bank-statement reconciliation for 3 partner banks with Python and SQL, cutting manual matching from 4 hours to 25 minutes a day. |

**Where numbers come from:** metrics from your eval scripts, row counts, run time before/after, tests passing, latency, cost per query. Projects in this repo log these on purpose — use them. For work experience, estimate honestly ("~", "about") and be ready to explain how you measured.

**Resume basics**
- 1 page (2 at most with 5+ years). Clean single-column layout so applicant tracking systems (**ATS**) can parse it. PDF.
- Order: Header (name, city, email, phone, LinkedIn, GitHub) → Summary (2 lines, tailored) → Skills (grouped) → Experience → Projects → Education/certifications.
- Mirror keywords from the job description that you genuinely have (e.g. "FastAPI", "RAG", "A/B testing").
- In India, add notice period and current location if relevant; do not add photo, age or religion (not needed and not standard abroad).

**Common mistakes**
- Listing every library you touched. List what you can discuss for 10 minutes.
- Bullets with no result. If there is no number, state the scale or outcome ("used daily by the ops team").
- Claiming numbers you cannot explain. Interviewers dig into every bullet.

---

### 5. LinkedIn

**Plain English.** Recruiters in India and abroad search LinkedIn by keywords and job titles. Your profile is a searchable resume plus proof you communicate.

| Section | What to write |
|---|---|
| Headline | Role you want + domain + proof: "Data Analyst → ML/GenAI Engineer · Fintech · Python, SQL, RAG, Agents" |
| About | 4–6 lines: what you do now, what you build, 2 project results, what you are looking for |
| Featured | Links to your 3 best repos / demo / a post |
| Experience | Same impact bullets as your resume |
| Skills | Top 5 most relevant pinned |
| Open to work | Set to "recruiters only" if you are currently employed |

**Posting.** One post per project: problem → what you built → one chart or screenshot → one lesson learned → link. Short paragraphs, no hype. This builds visibility faster than "Interested!" comments.

**Common mistakes**
- Headline that only says your current title ("Analyst at X"). Recruiters search for the role you want.
- Mass connection requests with no note. Write one line: why you are reaching out.

---

### 6. The interview process

**Typical loop (product companies and startups, India and global):**

```mermaid
flowchart LR
    A["Application or referral"] --> B["Recruiter screen 15-30 min"]
    B --> C["Online assessment: SQL, Python, MCQ, sometimes a take-home"]
    C --> D["Technical round 1: SQL and Python live coding"]
    D --> E["Technical round 2: ML or GenAI fundamentals and your projects"]
    E --> F["System design or case study"]
    F --> G["Hiring manager / behavioural"]
    G --> H["HR: compensation, notice period"]
    H --> I["Offer"]
```

**India specifics**
- Channels: LinkedIn, Naukri, Instahyre, company career pages, and **referrals** (often the highest response rate — ask former colleagues and your network).
- Online assessments on platforms like HackerRank or HackerEarth are common as a first filter, especially at larger companies and service firms.
- Service/consulting firms (TCS, Infosys, Accenture and similar) often have more rounds of aptitude and broad tech; product companies and startups go deeper on coding, ML and system design.
- **Notice period** (often 30–90 days) matters a lot; be ready to state yours and whether it can be bought out.
- Compensation is discussed as **CTC** (cost to company: fixed + variable + benefits). Know your current CTC breakdown and your expected fixed pay.

**Global / remote specifics**
- More emphasis on take-home projects and on behavioural questions (STAR format).
- Visa sponsorship is the main filter for relocating; many remote roles hire through employer-of-record arrangements. Filter early on "sponsorship available" or "remote – India eligible".
- Compensation is discussed as base salary + bonus + equity.

**Behavioural answers — STAR:** **S**ituation (1 line), **T**ask (1 line), **A**ction (most of the answer, "I" not "we"), **R**esult (number + what you learned). Prepare 6 stories: a conflict, a failure, a deadline, ambiguity, influencing without authority, a proud project.

**Common mistakes**
- Not researching the company's product before the call.
- Rambling about tools instead of the problem and the result.
- Never asking questions at the end. Ask about team, data, and how success is measured.

---

### 7. ML system design framework

**Plain English.** "Design a fraud detection system" or "Design a support chatbot over our docs" — open questions with no single right answer. The interviewer judges your **structure**, trade-offs and communication. Use the same 8-step framework every time and say each step out loud.

```mermaid
flowchart TD
    A["1. Clarify the problem and constraints"] --> B["2. Define success metrics: business and ML"]
    B --> C["3. Data: sources, labels, volume, freshness"]
    C --> D["4. Features or retrieval design"]
    D --> E["5. Model: baseline first, then better options"]
    E --> F["6. Evaluation: offline metrics and online A/B test"]
    F --> G["7. Serving: batch or real-time, latency, cost"]
    G --> H["8. Monitoring and iteration: drift, feedback, retraining"]
```

| Step | Questions to ask or answer | Example: card fraud detection |
|---|---|---|
| 1. Clarify | Users? Scale? Latency? What happens on a wrong prediction? | 5M transactions/day; decide in < 100 ms; block vs flag for review |
| 2. Metrics | Business metric + ML metric; which error is worse? | Fraud loss saved; recall at fixed false-positive rate (customer friction) |
| 3. Data | Where do labels come from? Delay? Imbalance? | Chargebacks arrive weeks later; 0.1% positives |
| 4. Features | Real-time vs batch features; leakage risks | Amount vs user's 30-day average, new device, merchant risk, velocity counts |
| 5. Model | Simple baseline, then stronger | Rules baseline → logistic regression → gradient boosting |
| 6. Evaluation | Time-based split; A/B or shadow mode | Train on Jan–Jun, test on Jul; shadow mode 2 weeks |
| 7. Serving | Batch vs online, feature store, fallbacks | Online API with cached features; rules fallback if model down |
| 8. Monitoring | Data drift, performance, feedback loop | Daily drift report, weekly recall on labelled chargebacks, retrain monthly |

**For GenAI system design** (e.g. "chatbot over internal docs"), steps 4–6 become: chunking + embeddings + hybrid retrieval + reranking; model choice and prompt; evaluation set with faithfulness/relevance and LLM-as-judge; plus guardrails, cost per query, caching and latency. Your b5 and b6 projects are ready-made examples.

**Common mistakes**
- Jumping straight to "I'd use a transformer". Always start with clarifying questions and a baseline.
- Only offline metrics. Mention how you would test online and monitor.
- Ignoring cost and latency.

---

### 8. SQL interview drills

**Plain English.** Almost every DS/ML loop has a live SQL round. Patterns repeat: top-N per group, running totals, period-over-period growth, deduplication, consecutive streaks, "users who did X but not Y".

**Top-N per group (second highest salary per department):**

```python
import sqlite3
con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE employees (id INTEGER, name TEXT, dept TEXT, salary INTEGER);
INSERT INTO employees VALUES (1,'Asha','Data',120),(2,'Ravi','Data',150),(3,'Meena','Data',150),
 (4,'John','Ops',90),(5,'Sara','Ops',110);
""")
print(con.execute("""
WITH r AS (
  SELECT dept, name, salary,
         DENSE_RANK() OVER (PARTITION BY dept ORDER BY salary DESC) AS rnk
  FROM employees)
SELECT dept, name, salary FROM r WHERE rnk = 2 ORDER BY dept
""").fetchall())
# [('Data', 'Asha', 120), ('Ops', 'John', 90)]
```

Say out loud why `DENSE_RANK` (Ravi and Meena tie at 150, so the "second highest salary" is 120).

**Consecutive streaks (users who logged in 3+ days in a row)** — the "date minus row number" trick:

```python
con.executescript("""
CREATE TABLE logins (user_id INTEGER, login_date TEXT);
INSERT INTO logins VALUES (1,'2024-01-01'),(1,'2024-01-02'),(1,'2024-01-03'),
 (2,'2024-01-01'),(2,'2024-01-03'),
 (3,'2024-01-05'),(3,'2024-01-06'),(3,'2024-01-07'),(3,'2024-01-08');
""")
print(con.execute("""
WITH g AS (
  SELECT user_id, login_date,
         julianday(login_date)
           - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY login_date) AS grp
  FROM logins)
SELECT user_id, COUNT(*) AS streak
FROM g GROUP BY user_id, grp HAVING COUNT(*) >= 3 ORDER BY user_id
""").fetchall())
# [(1, 3), (3, 4)]
```

**How to approach a live SQL question**
1. Restate the question and ask about edge cases (ties, NULLs, duplicates).
2. Say the grain of the output ("one row per department").
3. Build it in CTE steps; run each step if the tool allows.
4. Check the result against a tiny example in your head.

**Common mistakes**
- Using `RANK` when the question needs `DENSE_RANK` (or the reverse) without asking about ties.
- Forgetting `LEFT JOIN` for "customers with no orders".
- Silent integer division when computing rates.

---

### 9. Python interview drills

DS/ML Python rounds are usually easy-to-medium: dictionaries, sets, string parsing, sliding windows, and pandas. Talk through time complexity (Big-O).

```python
from collections import Counter

# 1. Frequency count (bank narration channels)
narrations = ["UPI/ZOMATO/123", "NEFT/SALARY/ACME", "UPI/SWIGGY/88", "UPI/ZOMATO/991", "ATM/WDL/PUNE"]
channels = Counter(n.split("/")[0] for n in narrations)
print(channels.most_common(2))
# [('UPI', 3), ('NEFT', 1)]

# 2. First duplicate with a set: O(n) time, O(n) memory
def first_duplicate(ids):
    seen = set()
    for x in ids:
        if x in seen:
            return x
        seen.add(x)
    return None
print(first_duplicate([7, 3, 9, 3, 7]))
# 3

# 3. Moving average with a sliding window: O(n) instead of O(n*k)
def moving_average(values, k):
    out, window_sum = [], 0
    for i, v in enumerate(values):
        window_sum += v
        if i >= k:
            window_sum -= values[i - k]
        if i >= k - 1:
            out.append(round(window_sum / k, 2))
    return out
print(moving_average([10, 20, 30, 40, 50], 3))
# [20.0, 30.0, 40.0]
```

**pandas drills to know cold:** `groupby().agg()`, `merge(how="left")`, `pivot_table`, `rolling(7).mean()`, `rank(method="dense")`, `drop_duplicates(keep="last")`, `pd.to_datetime` + `.dt` accessors, `value_counts(normalize=True)`.

**Common mistakes**
- Using a list for membership checks inside a loop (O(n²)). Use a set or dict.
- Not testing with an empty input or one element.
- Writing silently and then explaining. Think out loud from the start.

---

### 10. Job search as a pipeline you track

**Plain English.** Treat the job search like a sales funnel: applications → screens → interviews → offers. Track it in a CSV so you can see what works (which source, which role type) and follow up on time. The plan target: **10 applications a week**.

Columns: `date_applied, company, role, location, source, status, last_update` (status: Applied, Screen, Interview, Offer, Rejected).

```python
import io
import pandas as pd

csv = """date_applied,company,role,location,source,status,last_update
2027-01-04,Acme Fintech,Data Scientist,Pune,LinkedIn,Rejected,2027-01-15
2027-01-05,ShopKart,ML Engineer,Bengaluru,Referral,Interview,2027-01-18
2027-01-06,DataWorks,GenAI Engineer,Remote,Naukri,Applied,2027-01-06
2027-01-08,FinServe,Data Scientist,Mumbai,Company site,Screen,2027-01-14
2027-01-11,CloudNine,ML Engineer,Hyderabad,LinkedIn,Applied,2027-01-11
"""
df = pd.read_csv(io.StringIO(csv), parse_dates=["date_applied", "last_update"])

stages = ["Applied", "Screen", "Interview", "Offer"]
rank = {s: i for i, s in enumerate(stages)}
reached = df["status"].map(rank).fillna(0)          # Rejected counts as "applied"
print("Funnel:", {s: int((reached >= i).sum()) for i, s in enumerate(stages)})
# Funnel: {'Applied': 5, 'Screen': 2, 'Interview': 1, 'Offer': 0}

stale = df[(df["status"] == "Applied")
           & (pd.Timestamp("2027-01-25") - df["last_update"]).dt.days.ge(10)]
print("Follow up:", stale["company"].tolist())
# Follow up: ['DataWorks', 'CloudNine']
```

Your real tracker lives in `16-career/practice/w24-job-ready/` (the w24 tutorial builds it). `*.csv` is git-ignored, which is good: your application list stays private.

**Common mistakes**
- Applying without tracking, so you forget who to follow up with.
- Only cold-applying. Mix in referrals and direct messages to hiring managers.
- Stopping practice once interviews start. Keep 2 SQL problems a week going.

---

### 11. Offers and negotiation basics

- Never give a number first if you can avoid it; ask for the budgeted range. If pushed, give a researched range for the role and city, based on your fixed pay expectation.
- Compare offers on **fixed pay**, learning, team, and the work itself, not just CTC (variable pay and ESOPs are uncertain).
- Get the offer in writing before resigning; confirm joining date against your notice period.

---

## Cheat sheet

| Need | Use |
|---|---|
| Resume bullet | Action verb + what + how (tools) + result (number) |
| Behavioural answer | STAR: Situation, Task, Action (most time), Result |
| ML system design | Clarify → metrics → data → features → model → evaluation → serving → monitoring |
| GenAI design add-ons | Retrieval design, eval set, guardrails, cost per query, caching, latency |
| Top-N per group | `DENSE_RANK() OVER (PARTITION BY g ORDER BY x DESC)` in a CTE |
| Streaks | `date - ROW_NUMBER()` groups consecutive days |
| Growth | `LAG(x) OVER (ORDER BY period)` |
| Python counting | `collections.Counter`, `dict.get(k, 0) + 1` |
| Fast membership | `set` |
| Profile README | Public repo named exactly your username with `README.md` |
| README top | Pitch, demo, result numbers, diagram, how to run |
| Weekly targets | 10 applications, 2 SQL problems, 1 mock interview, 1 post |

---

## Practice exercises

1. **(Easy)** Rewrite 3 duty-style bullets from your current job into impact bullets with numbers.
   *Hint:* ask "how much, how many, how fast, compared to what?"
2. **(Easy)** Write your LinkedIn headline and a 5-line About section using the templates above.
3. **(Easy)** Create your GitHub profile README repo and pin 4 repos.
4. **(Medium)** Solve: "For each country in `retail.db`, find the month with the highest revenue."
   *Hint:* aggregate first, then `RANK() OVER (PARTITION BY Country ...)`.
5. **(Medium)** Solve in Python: given a list of transactions `(id, amount)`, return pairs whose amounts sum to exactly zero (a reversal and its original).
   *Hint:* a dict from amount to ids.
6. **(Medium)** Record yourself (phone) answering "Tell me about yourself" in under 90 seconds. Watch it once and fix one thing.
7. **(Hard)** Do a full 35-minute mock: "Design a system that automatically matches bank statement lines to invoices." Use the 8-step framework.
8. **(Hard)** Do a full mock for GenAI: "Design an assistant that answers customer questions from 10,000 policy PDFs."

<details>
<summary>Answers and sketches</summary>

1. Example: "Prepared daily MIS reports" → "Automated the daily MIS report with Python and SQL, cutting preparation time from 2 hours to 10 minutes for a 12-person ops team."
2. Headline: "Data Analyst → ML & GenAI Engineer · Fintech · Python, SQL, RAG, Agents". About: current role and domain; 2 projects with results; what roles and locations you want.
3. Repo name must exactly equal your username; GitHub shows a note "special repository" when you create it.
4. ```sql
   WITH m AS (SELECT Country, Month, SUM(Revenue) AS rev FROM sales GROUP BY Country, Month),
        r AS (SELECT *, RANK() OVER (PARTITION BY Country ORDER BY rev DESC) AS rnk FROM m)
   SELECT Country, Month, ROUND(rev, 2) FROM r WHERE rnk = 1 ORDER BY rev DESC;
   ```
5. ```python
   def zero_pairs(txns):
       by_amount, pairs = {}, []
       for tid, amt in txns:
           if -amt in by_amount and by_amount[-amt]:
               pairs.append((by_amount[-amt].pop(), tid))
           else:
               by_amount.setdefault(amt, []).append(tid)
       return pairs
   print(zero_pairs([(1, 500), (2, -200), (3, -500), (4, 200)]))  # [(1, 3), (2, 4)]
   ```
6. Structure: present role (20 s) → 2 projects with numbers (40 s) → why this role (20 s).
7. Clarify volumes, bank formats and the cost of a wrong match → metric: auto-match rate at 99% precision; manual review time → data: statements, invoices, historical matches as labels → features: amount difference, date gap, fuzzy name/reference similarity → model: rules baseline, then a pairwise classifier (gradient boosting) on candidate pairs → evaluation: time-based split, precision at threshold → serving: daily batch with review queue for low-confidence pairs → monitoring: match rate per bank, drift when a bank changes its narration format.
8. Clarify users, languages and freshness → metrics: answer accuracy/faithfulness, deflection rate, cost per query → data: PDF parsing, chunking with metadata → retrieval: hybrid BM25 + embeddings, reranker, filters by product → generation: cited answers, refuse when unsure → evaluation: 100-question gold set, LLM-as-judge plus human review → serving: caching, cheap model with escalation to a stronger one → monitoring: thumbs up/down, unanswered queries, prompt-injection attempts.

</details>

---

## Interview questions

1. **Tell me about yourself.**
2. **Walk me through your best project. What would you do differently?**
3. **Why move from data analysis to ML / GenAI engineering?**
4. **How did you evaluate your model / RAG / agent? How do you know it works?**
5. **Tell me about a time a project failed or a result was wrong.**
6. **How would you explain precision vs recall to a business stakeholder?**
7. **What happens after your model is deployed?**
8. **Why should we hire you over someone with an ML degree?**

<details>
<summary>Model answers (adapt to your own story)</summary>

1. "I'm a data analyst in fintech, working on bank reconciliation with Python and SQL. Over the last six months I've built ML and GenAI projects: a churn system deployed with FastAPI and Docker, and an AI analyst agent that answers 18 of 20 business questions correctly using SQL tools. I'm looking for an ML/GenAI engineer role where I can combine that with my domain knowledge."
2. Use problem → data → approach → result (number) → one trade-off → what you would improve (e.g. "add a reranker", "use time-based validation earlier").
3. "I kept seeing the same manual matching and reporting work that models and LLMs can automate. I've proven I can build those systems end to end; now I want to do it full time."
4. Name the eval set, the metric, the baseline and the result: "20 questions with known SQL answers; execution accuracy 90% vs 65% without the schema in the prompt."
5. STAR, own the mistake, quantify the fix, state the lesson (e.g. "data leakage gave 0.98 AUC; I switched to a time-based split, real AUC was 0.81, and now I check feature timing first").
6. "Precision: of the transactions we flagged, how many were really fraud. Recall: of all fraud, how much we caught. Higher recall means more alerts for your team to review."
7. Monitoring for data drift and performance, alerts, a feedback loop for labels, scheduled retraining, versioning and rollback.
8. "I bring production business context, strong SQL, and shipped projects with tests, CI and evaluation. I can talk to stakeholders and turn their problems into measurable ML work from day one."

</details>

---

## Resources

**Watch**
- Krish Naik — `https://www.youtube.com/@krishnaik06` — interview-prep and mock-interview videos from your course instructor.

**Read**
- Chip Huyen — ML interviews book (free) — `https://huyenchip.com/ml-interviews-book/` — read the interview-process chapters now and use the question banks for drills.
- Designing Machine Learning Systems (Chip Huyen) — `https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/` — the reference for ML system design rounds.
- Book: AI Engineering (Chip Huyen, 2025) — `https://www.oreilly.com/library/view/ai-engineering/9781098166298/` — GenAI system design (evals, RAG, agents, cost).
- PySpark getting started — `https://spark.apache.org/docs/latest/api/python/getting_started/index.html` — week 24 Spark topic; enough to answer basic Spark questions.
- GitHub Docs — `https://docs.github.com/` — search "profile README" and "pinned items".

**Do**
- LeetCode — Top SQL 50 — `https://leetcode.com/studyplan/top-sql-50/` — finish it during week 24 and keep 2 a week afterwards.
- DataTalksClub Data Engineering Zoomcamp (free) — `https://github.com/DataTalksClub/data-engineering-zoomcamp` — optional next step after the plan.
- DataTalksClub — `https://github.com/DataTalksClub` — free MLOps and DE cohorts and an active community for referrals.
- Kaggle Learn — `https://www.kaggle.com/learn` — quick refreshers before technical rounds.

---

## Self-check

- [ ] I can explain the difference between data scientist, ML engineer and GenAI engineer roles and which I am targeting first.
- [ ] My 4 best repos are pinned, each with a pitch, result numbers, diagram, demo and run instructions.
- [ ] My GitHub profile README and LinkedIn headline say the role I want.
- [ ] I have 3 impact bullets with numbers for each portfolio project.
- [ ] I can answer "tell me about yourself" in 90 seconds.
- [ ] I have 6 STAR stories written down.
- [ ] I can run the 8-step ML system design framework out loud in 35 minutes, for a classic ML and a GenAI problem.
- [ ] I can solve top-N per group, growth, dedupe and streak SQL problems without help.
- [ ] I can solve easy/medium Python problems with dicts, sets and sliding windows, and state their Big-O.
- [ ] I track every application in a CSV and follow up after 10 days.
- [ ] I apply to 10 roles a week and post about my work on LinkedIn.
