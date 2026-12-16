# Part 11 — Claude Code and AI coding assistants: study guide

AI coding assistants such as Claude Code can read your project, write code, run commands and explain errors. Used well, they make you faster *and* help you learn. Used badly, they hand you code you cannot explain in an interview.

Employers now expect engineers to use these tools. What they really test is whether you can **direct** an assistant, **review** what it writes, and still **understand** the result yourself. This part teaches exactly that.

---

## Where it fits

| Item | Detail |
|---|---|
| Course part | Part 11 — Claude Code and role plays |
| Plan weeks | Not tied to one week. Use it from week 1 as a tutor, and lean on it more in weeks 20–24 (LLM apps, RAG, agents, LLMOps, portfolio). |
| Pairs well with | Part 12 (GenAI and LLMs) — Claude Code is itself an LLM app with tools, so Part 12 explains how it works inside. |
| Golden rule for this plan | During a mini project you **type the code yourself**. Use the assistant to explain, review and debug, not to do the step for you. |

> Note: Tools change fast. Commands and features below are the stable basics. For anything newer, check the official docs at https://docs.anthropic.com/ (Claude Code has its own section there).

---

## Concepts

### 1. What an AI coding assistant is

**Plain English.** An AI coding assistant is a large language model (LLM) connected to *tools*: read a file, edit a file, search the project, run a terminal command. You type a request in normal English. The model decides which tools to call, looks at the results, and keeps going until the task is done or it needs you.

There are three common shapes:

| Shape | Example | Good for |
|---|---|---|
| Chat in a browser | claude.ai | Asking concepts, pasting a small snippet |
| Autocomplete in the editor | Inline suggestions in VS Code | Finishing the line you are already typing |
| Agent in the terminal / IDE | Claude Code | Multi-file work: "read my project, find why this test fails, fix it" |

**Analogy.** A chat window is a tutor you phone. An agent like Claude Code is a tutor sitting at your keyboard — it can open your files and run your code, so it needs clearer instructions and closer supervision.

**How it works (one loop):**

```
you: "Why does train.py crash?"
model: think  -> call tool: read train.py
tool:  returns file text
model: think  -> call tool: run "python train.py"
tool:  returns the traceback
model: think  -> answer: "Line 42 uses df.append, removed in pandas 2.x. Use pd.concat."
```

This is the same *agent loop* you will build yourself in week 22.

**Common mistakes**
- Thinking the assistant "knows" your project. It only knows what it has read in this session.
- Thinking it is always right. It is a prediction machine; it can be confidently wrong.

---

### 2. Installing and starting Claude Code (basics)

**What you need**
- A Claude account (a paid Claude plan) or an Anthropic Console account with API credit. Check the docs for current sign-in options.
- On Windows: a terminal (cmd, PowerShell or the VS Code terminal) and Git for Windows.

**Install.** The docs list the current installers for Windows, macOS and Linux. One long-standing method uses Node.js (version 18 or newer):

```bat
:: cmd — check Node is installed first
node --version
npm install -g @anthropic-ai/claude-code
claude --version
```

If the docs show a newer native installer for Windows, prefer that — it does not need Node.

**Start it inside a project folder** so it can see your files:

```bat
cd /d "D:\Data Science"
claude
```

The first run asks you to sign in through the browser. After that you get a prompt where you type requests.

**Useful commands inside a session** (type them at the Claude Code prompt):

| Command | What it does |
|---|---|
| `/help` | Lists commands available in your version |
| `/init` | Reads the project and drafts a `CLAUDE.md` file (see concept 6) |
| `/clear` | Starts a fresh conversation (forgets the current one) |
| `/compact` | Summarises a long conversation to free up context |
| `/model` | Switch model |
| `Esc` | Interrupt the assistant mid-task |

**One-shot mode** (no interactive session) is handy for quick questions:

```bat
claude -p "Explain what pd.merge(how='left') does in two sentences"
:: you should see something like:
:: A left merge keeps every row of the left DataFrame and adds matching
:: columns from the right one. Rows with no match get NaN in the new columns.
```

**Common mistakes**
- Starting `claude` in `C:\Users\you` instead of the project folder. It then cannot find your files.
- Letting a session grow for hours. Long sessions fill the *context window* (Part 12) and quality drops. Use `/clear` between unrelated tasks.

---

### 3. Permissions and safety

**Plain English.** Claude Code asks before it edits files or runs commands (unless you change that). Each prompt is your chance to stop a bad action.

**Analogy.** It is like a new intern with your laptop. You let them read anything, but they ask before deleting a folder or pushing to GitHub.

Rules for this learning repo:
1. Read every command before you approve it. If you do not understand it, ask "what does this command do?" first.
2. Never approve `git push --force`, `rm -rf` / `rmdir /s`, or anything touching `venv\` unless you know why.
3. Never paste API keys into the chat. Keys live in a `.env` file that is in `.gitignore`.
4. Commit your work *before* a big AI-assisted change. Then `git diff` shows exactly what changed and `git restore .` undoes it.

```bat
git add . && git commit -m "Before AI refactor"
:: ...let Claude Code make changes...
git diff            :: review every line
git restore .       :: undo all uncommitted changes if you don't like them
```

**Common mistakes**
- Clicking "allow" on everything to go faster. That is how files get deleted.
- Working with no commits, so you cannot undo.

---

### 4. Writing good prompts for coding

**Plain English.** The assistant does what you *say*, not what you *mean*. Good prompts give context, a clear goal, limits, and a way to check the result.

A useful template — **Context, Task, Constraints, Check**:

```text
Context:     I'm learning pandas. File: 02-data-analysis/practice/w03-retail-sales-eda/eda.py
Task:        Explain why the monthly revenue chart has a spike in Dec 2011.
Constraints: Don't change any code yet. Explain like I'm new to pandas.
Check:       Show me the pandas command I can run to confirm your explanation.
```

Compare:

| Weak prompt | Strong prompt |
|---|---|
| "fix my code" | "`python train.py` fails with `KeyError: 'Churn'` (traceback below). Explain the cause first, then suggest the smallest fix." |
| "make a RAG app" | "In `13-rag/practice/w21-chat-with-notes/`, I've written `ingest.py`. Review it for bugs only. Don't rewrite it." |
| "write tests" | "Write 3 pytest tests for `chunk_text()` in `chunking.py`: empty string, text shorter than chunk size, overlap correct. Don't touch other files." |

Prompts that help *learning*:
- "Explain this line by line."
- "Give me a hint, not the answer."
- "Quiz me with 3 questions on what this code does."
- "What would break if I removed line 12?"
- "Review my code like a senior engineer. List issues by severity. Don't fix them."

**Common mistakes**
- Pasting a whole traceback with no question. Say what you expected and what happened.
- Asking for "the best" approach. Ask for 2–3 options with trade-offs instead.

---

### 5. Reviewing AI-written code

**Plain English.** You are responsible for every line you commit, whoever typed it. Review AI code the way you would review a stranger's pull request.

**A 7-point review checklist**

| # | Ask yourself | Why |
|---|---|---|
| 1 | Can I explain every line? | If not, ask, or don't commit it. |
| 2 | Does it run? Did *I* run it? | "Looks right" is not "works". |
| 3 | Are the APIs real and current? | Models sometimes invent functions or use removed ones (e.g. `DataFrame.append`). |
| 4 | Does it handle edge cases? | Empty input, missing columns, `NaN`, wrong types. |
| 5 | Are there secrets or hard-coded paths? | Keys belong in `.env`; paths should use `pathlib`. |
| 6 | Is it the smallest change that works? | Assistants like to rewrite whole files. Big diffs hide bugs. |
| 7 | Are there tests, and do they test the right thing? | A test that only checks "no crash" proves little. |

**Example: spotting a hallucinated API**

```python
import pandas as pd

df = pd.DataFrame({"a": [1]})
row = pd.DataFrame({"a": [2]})

# AI suggestion (wrong for pandas 2.x):
# df = df.append(row)        # AttributeError: 'DataFrame' object has no attribute 'append'

# Correct:
df = pd.concat([df, row], ignore_index=True)
print(df)
#    a
# 0  1
# 1  2
```

**Example: data leakage the assistant didn't mention**

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np

X = np.arange(20, dtype=float).reshape(-1, 1)
y = (X.ravel() > 9).astype(int)

# AI suggestion: scale first, then split  -> test data leaks into the scaler
# X_scaled = StandardScaler().fit_transform(X)

# Correct: split first, fit scaler on train only
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
scaler = StandardScaler().fit(X_train)
print(round(scaler.mean_[0], 2))   # mean of the training rows only
# 9.33   (your number depends on the split)
```

**Common mistakes**
- Reviewing only the part you asked about. Check the whole diff.
- Trusting a test the assistant wrote to check its own code. Write at least one test yourself.

---

### 6. CLAUDE.md — giving the assistant standing instructions

**Plain English.** `CLAUDE.md` is a Markdown file in your project root. Claude Code reads it at the start of every session. Put the facts and rules you'd otherwise repeat every time: how to run things, style rules, what not to touch.

**Analogy.** It's the sticky note you leave for a house-sitter: "plants on Tuesday, don't open the back door".

`/init` drafts one for you. Keep it short and specific. A good one for this learning repo:

```markdown
# CLAUDE.md

## About me
I'm learning data science from scratch. Explain *why* before *how*. Prefer hints over full solutions
unless I ask for the solution.

## Environment
- Windows 11, cmd. Python 3.12 venv at D:\Data Science\venv (activate: venv\Scripts\activate).
- Do not install packages without asking. Do not edit anything in venv\.

## Rules
- NEVER edit any notes.md file — those are my own notes.
- Use pathlib for paths. pandas 2.x, scikit-learn 1.5+, pydantic v2.
- Datasets and model files are gitignored (data/, *.csv, *.pkl ...). Never commit them.
- Never print or commit API keys. Keys live in .env.

## How to run things
- A mini project: cd into its folder, then `python <file>.py`
- Tests: `pytest -q`
```

You can also keep a `CLAUDE.md` inside a sub-folder (for example one per portfolio project) for rules that only apply there.

**Common mistakes**
- Writing an essay. Long, vague files get followed less well than short, concrete rules.
- Putting secrets in it. `CLAUDE.md` is usually committed to Git.
- Letting it go stale. If you change how tests run, update the file.

---

### 7. A good learning workflow with an assistant

```mermaid
flowchart TD
    A["Read the step / watch the video"] --> B["Try it yourself first (20-30 min)"]
    B --> C{"Stuck?"}
    C -- "No" --> F["Run it and check the output"]
    C -- "Yes" --> D["Ask for a HINT, not the answer"]
    D --> B
    F --> G["Ask the assistant to REVIEW your code"]
    G --> H{"Can you explain every line?"}
    H -- "No" --> I["Ask: explain line by line"]
    I --> H
    H -- "Yes" --> J["Write the doubt + fix in MY_NOTES.md"]
    J --> K["git commit and push"]
```

**Common mistakes**
- Skipping "try it yourself". You'll finish projects but fail the live-coding interview.
- Not writing down what you learned. Next week you'll ask the same question again.

---

### 8. Using the assistant for debugging

A good debugging prompt contains: the command you ran, the full error, what you expected, and what you already tried.

```text
I ran:  python ingest.py
Error:  (paste full traceback)
Expected: it prints "Stored 214 chunks"
Tried:  checked the data/docs folder exists — it does.
Please explain the cause first. Then suggest the smallest fix.
```

Ask it to **reproduce before fixing**: "Write a 5-line script that reproduces this bug." If it can't reproduce, its fix is a guess.

**Common mistakes**
- Accepting a fix that silences the error (e.g. a bare `try/except: pass`) instead of fixing the cause.
- Fixing three things at once. Change one thing, re-run, repeat.

---

### 9. When NOT to rely on it

| Situation | Why to be careful | What to do instead |
|---|---|---|
| Learning a concept for the first time | You skip the struggle that builds memory | Do the exercise first, then ask for review |
| Interviews and take-home tests | Many forbid it; you must explain everything | Practise without it weekly |
| Real company or bank data | Privacy and policy rules | Never paste it; use synthetic data |
| Secrets (keys, passwords) | They may end up in logs or commits | Keep them in `.env`, never in chat |
| Library versions newer than the model's training | It may suggest old APIs | Check the official docs |
| Maths and statistics claims | It can make subtle errors | Verify with a small numeric check |
| "Just make the test pass" | It may weaken the test | Read test diffs extra carefully |

**Common mistakes**
- Believing "it compiled, so it's right".
- Copying explanations into your notes without checking them.

---

### 10. Role plays: using the assistant as an interviewer or reviewer

The course pairs Claude Code with *role plays*. A role play is a prompt that gives the assistant a persona and a job.

```text
Act as a senior ML engineer interviewing me for a junior ML role.
Ask me one question at a time about train/test split and data leakage.
Wait for my answer. Score it 1-5 and tell me what a strong answer would add.
Stop after 5 questions and summarise my weak spots.
```

Other useful roles:
- "You are a code reviewer at a fintech. Review this pull request for correctness, security and readability."
- "You are a non-technical product manager. Ask me to explain my churn model so you can decide whether to use it."
- "You are a hiring manager reading my README. What's unclear?"

**Common mistakes**
- Not telling it to wait for your answer — it then answers its own questions.
- Accepting a score of 5/5 every time. Ask it to be strict.

---

## Cheat sheet

| Task | Command / prompt |
|---|---|
| Start in a project | `cd /d "D:\Data Science"` then `claude` |
| One-shot question | `claude -p "your question"` |
| See commands | `/help` |
| Create CLAUDE.md | `/init` (then edit it by hand) |
| New topic, fresh context | `/clear` |
| Long session getting slow | `/compact` |
| Stop it mid-action | `Esc` |
| Safety net before changes | `git add . && git commit -m "checkpoint"` |
| See what changed | `git diff` |
| Undo uncommitted changes | `git restore .` |
| Learning prompt | "Give me a hint, not the answer." |
| Review prompt | "Review like a senior engineer. List issues by severity. Don't fix them." |
| Debug prompt | "Explain the cause first, then the smallest fix." |
| Check understanding | "Quiz me with 3 questions on this code." |

---

## Practice exercises

1. **(Easy)** Install Claude Code (or open claude.ai if you can't install yet). Ask it to explain `df.groupby("Country")["Revenue"].sum()` line by line.
   *Hint:* Ask it to also show the output on a 4-row example DataFrame.

2. **(Easy)** Write a `CLAUDE.md` for `D:\Data Science` using the template in concept 6. Add one rule of your own.
   *Hint:* What do you find yourself repeating to the assistant?

3. **(Easy)** Rewrite this weak prompt into Context / Task / Constraints / Check: "my model accuracy is bad fix it".
   *Hint:* Which file? Which metric? What's "bad"? Should it change code?

4. **(Medium)** Take a working script from week 3. Ask the assistant to review it (no fixes). Pick the two most important issues and fix them yourself.
   *Hint:* Use the 7-point checklist to judge which issues matter.

5. **(Medium)** Ask the assistant to write a function that removes duplicate rows. Then write two tests yourself that it did *not* think of.
   *Hint:* Duplicates with different case? Rows that are duplicates except for `NaN`?

6. **(Medium)** Run a 5-question interview role play on a topic you studied last week. Note your weak spots in `MY_NOTES.md`.
   *Hint:* Tell it to wait for your answer and to be strict.

7. **(Hard)** Introduce a bug on purpose into one of your scripts (e.g. fit a scaler before splitting). Ask the assistant "Is there anything wrong with this code?" with no other hints. Did it find it?
   *Hint:* This tests how much you can trust an unguided review.

8. **(Hard)** Use one-shot mode to generate a summary of a `requirements.txt`, then check every package it mentions really exists on PyPI.
   *Hint:* Search https://pypi.org/ for each name.

<details>
<summary>Answers / what a good result looks like</summary>

1. It should explain: select the `Revenue` column, split rows by `Country`, sum each group, return a Series indexed by country.
2. A good extra rule: "Always show me the command to run and the expected output."
3. Example: "Context: churn model in `05-supervised-ml/practice/w09-.../train.py`. Task: accuracy is 0.73 but recall on 'Yes' is 0.40 — explain possible causes. Constraints: don't edit code; list causes ranked by likelihood. Check: for each cause, give a command I can run to test it."
4. Typical important issues: hard-coded Windows paths (use `pathlib`), no handling of missing values, magic numbers with no names.
5. Example tests: `"A"` vs `"a"` (should they be duplicates? decide and test), two rows with `NaN` in the same column (pandas `drop_duplicates` treats `NaN` values as equal).
6. No single answer — the value is in the notes you write.
7. Often it finds it, sometimes it doesn't. Lesson: ask targeted questions ("Is there data leakage?") as well as open ones.
8. Usually all real, but occasionally a name is misspelled or invented. Always check.
</details>

---

## Interview questions

1. **How do you use AI coding assistants in your work?**
   <details><summary>Model answer</summary>
   I use them to speed up boilerplate, explain unfamiliar code and review my changes. I give clear context and constraints, commit before big changes, review every diff, run the code and tests myself, and I never paste secrets or private data.
   </details>

2. **How do you check AI-generated code is correct?**
   <details><summary>Model answer</summary>
   Read and understand each line, run it, write or check tests including edge cases, verify APIs against official docs, and keep the change small so the diff is reviewable.
   </details>

3. **What is a hallucination in a coding assistant? Give an example.**
   <details><summary>Model answer</summary>
   Confident output that is wrong — for example calling a function that doesn't exist or was removed, like `DataFrame.append` in pandas 2.x. You catch it by running the code and checking docs.
   </details>

4. **What would you put in a CLAUDE.md (or similar project instructions file)?**
   <details><summary>Model answer</summary>
   How to build, run and test the project; code style rules; folders or files not to touch; environment details; security rules like "never commit .env". Short and specific.
   </details>

5. **What are the risks of using AI assistants on company code?**
   <details><summary>Model answer</summary>
   Leaking confidential code or data, secrets in prompts, licence issues, subtle bugs or security holes, and over-reliance that reduces team understanding. Mitigate with company-approved tools, policies, review and tests.
   </details>

6. **When would you NOT use an assistant?**
   <details><summary>Model answer</summary>
   When learning a fundamental for the first time, with sensitive data, when policy forbids it, or for decisions that need domain judgement I can't verify.
   </details>

7. **How does an agent like Claude Code actually edit files?**
   <details><summary>Model answer</summary>
   It's an LLM in a loop with tools. The model outputs a tool call (read file, edit file, run command); the program runs it and returns the result; the model decides the next step until done.
   </details>

8. **A test fails and the assistant suggests changing the test. What do you do?**
   <details><summary>Model answer</summary>
   First decide whether the test or the code is wrong by checking the requirement. Only change the test if the requirement changed or the test was wrong — never just to make it pass.
   </details>

---

## Resources

**Read**
- [Anthropic — Claude docs](https://docs.anthropic.com/) — official docs, including the Claude Code section: install, commands, CLAUDE.md, settings. Use when something in this guide seems out of date.

**Do**
- [Anthropic — interactive prompt engineering tutorial](https://github.com/anthropics/prompt-eng-interactive-tutorial) — exercises on writing clear prompts; the skills carry straight over to coding prompts.
- [Anthropic courses (tool use and more)](https://github.com/anthropics/courses) — explains tool use, which is how coding agents work inside (also used in week 22).
- [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/) — 1–2 hour GenAI courses; look for ones on coding with AI.

**Watch**
- [Krish Naik](https://www.youtube.com/@krishnaik06) — your course instructor's channel, for the Part 11 role-play material.

**Your own material**
- `MY_NOTES.md` in `D:\Data Science` — log every doubt and the fix the assistant helped you find.

---

## Self-check

- [ ] I can explain what an AI coding agent is and how its tool loop works.
- [ ] I can install or open Claude Code and start it in the right folder.
- [ ] I know `/help`, `/init`, `/clear`, `/compact` and how to interrupt with `Esc`.
- [ ] I commit before big AI changes and review with `git diff`.
- [ ] I can write a prompt with Context, Task, Constraints and Check.
- [ ] I can review AI code with the 7-point checklist.
- [ ] I have a short, specific `CLAUDE.md` for my learning repo.
- [ ] I know when not to use the assistant (learning, interviews, secrets, real data).
- [ ] I have done at least one interview role play and logged my weak spots.
