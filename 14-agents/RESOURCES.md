# Part 14 — AI agents and MCP: study guide

An **AI agent** is an LLM that can decide, step by step, which tools to call (run SQL, search, call an API) until a task is done. The **Model Context Protocol (MCP)** is the open standard for plugging those tools into any AI app.
Employers hiring "GenAI engineers" and "AI engineers" now expect you to build an agent that works reliably: good tools, error handling, limits, guardrails and evaluation. A demo that works once is not enough.

---

## Where it fits

| Item | Detail |
|---|---|
| Plan week | **Week 22 — AI agents and MCP** (phase 6, GenAI engineering) |
| Course part | Part 14 — Agents (beyond Krish Naik's bootcamp, so this guide fills the gap) |
| Builds on | Week 4 (SQLite warehouse `retail.db`), week 20 (LLM API calls, tool calling, structured output), week 21 (RAG) |
| Mini project | `14-agents/practice/w22-sql-agent/` — SQL data-analyst agent with an MCP server |
| Portfolio project | `projects/p6-analyst-agent/` — big project b6 (weeks 22–24) |
| Next | Week 23 evaluates LLM systems; week 24 packages the agent for your portfolio |

Week 22 topics (from the plan):

1. Agent loop: think → call tool → observe
2. Tool design and error handling
3. LangGraph state graphs
4. Multi-agent patterns
5. Model Context Protocol (MCP) servers
6. Guardrails and human-in-the-loop

---

## Concepts

### 0. Setup for the examples

Most examples below are plain Python and run without any API key. The ones that call Claude need:

```cmd
cd /d "D:\Data Science"
venv\Scripts\activate
pip install anthropic python-dotenv langgraph "mcp[cli]"
```

Create `D:\Data Science\.env` (already git-ignored) with one line:

```text
ANTHROPIC_API_KEY=sk-ant-...your key...
```

Models used in this repo: `claude-haiku-5-5` (cheap, fast, good for learning) and `claude-sonnet-5-5` (stronger, for hard questions). Free local alternative: **Ollama** (`https://ollama.com/`) runs open models such as Llama or Qwen on your laptop, and several of them support tool calling. Code shape differs, but the loop idea is identical.

---

### 1. Workflow vs agent

**Plain English.** A **workflow** is a fixed recipe your code controls: step 1 call the LLM to classify, step 2 call it to summarise. An **agent** lets the LLM choose the next step itself, in a loop, based on what it sees.

**Analogy.** A workflow is a train on rails. An agent is a taxi driver: you give the destination, the driver picks the turns and reacts to traffic.

**When to use which.**

```mermaid
flowchart TD
    A["New task for an LLM"] --> B{"Can you write the steps in advance?"}
    B -- "Yes" --> C["Single call or fixed workflow"]
    B -- "No, steps depend on results" --> D{"Is a wrong step cheap to catch and undo?"}
    D -- "No" --> E["Workflow plus human approval"]
    D -- "Yes" --> F["Agent with tools, limits and logging"]
```

**Common mistakes**
- Building an agent when one prompt would do. Agents cost more (many calls), are slower and harder to test.
- Calling any LLM app "an agent". In interviews, be precise: an agent decides its own tool calls in a loop.

---

### 2. The agent loop: think → call tool → observe

**Plain English.** The loop has three moves, repeated:

1. **Think** — the model reads the conversation and decides: answer now, or call a tool?
2. **Act (call tool)** — your code runs the tool the model asked for. The model never runs code itself; it only *asks*.
3. **Observe** — your code sends the tool's result back. The model reads it and thinks again.

The loop stops when the model gives a final answer, or when your code hits a limit (max steps, max cost, time).

```mermaid
flowchart LR
    U["User question"] --> T["THINK: LLM reads messages"]
    T --> D{"Tool call requested?"}
    D -- "No" --> F["Final answer to user"]
    D -- "Yes" --> G{"Guardrail check passes?"}
    G -- "No" --> E["Return error as tool result"]
    G -- "Yes" --> A["ACT: your code runs the tool"]
    A --> O["OBSERVE: append tool result to messages"]
    E --> O
    O --> L{"Step limit reached?"}
    L -- "No" --> T
    L -- "Yes" --> S["Stop with a safe message"]
```

**Runnable example without an LLM.** A fake "model" stands in so you can see the mechanics:

```python
import json

def get_price(item: str) -> dict:
    prices = {"tea": 20, "coffee": 35}
    if item not in prices:
        return {"error": f"Unknown item '{item}'. Known items: {sorted(prices)}"}
    return {"item": item, "price": prices[item]}

TOOLS = {"get_price": get_price}

def fake_model(messages):
    """Stands in for an LLM: decides the next action from what it has seen."""
    last = messages[-1]
    if last["role"] == "user":
        return {"type": "tool_call", "name": "get_price", "args": {"item": "coffee"}}
    result = json.loads(last["content"])
    return {"type": "answer", "text": f"A coffee costs Rs {result['price']}."}

def run_agent(question, max_steps=5):
    messages = [{"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        action = fake_model(messages)                       # THINK
        if action["type"] == "answer":
            return action["text"]
        print(f"step {step}: calling {action['name']}({action['args']})")
        result = TOOLS[action["name"]](**action["args"])    # ACT
        messages.append({"role": "tool", "content": json.dumps(result)})  # OBSERVE
    return "Stopped: too many steps."

print(run_agent("How much is a coffee?"))
# step 1: calling get_price({'item': 'coffee'})
# A coffee costs Rs 35.
```

**The same loop with Claude (Anthropic tool use).** The model returns `stop_reason == "tool_use"` when it wants a tool. You run it and send back a `tool_result` block with the same `tool_use_id`.

```python
import json
import anthropic
from dotenv import load_dotenv

load_dotenv()                      # reads ANTHROPIC_API_KEY from .env
client = anthropic.Anthropic()

tools = [{
    "name": "get_price",
    "description": "Look up the café price in rupees of one menu item. Use for any price question.",
    "input_schema": {
        "type": "object",
        "properties": {"item": {"type": "string", "description": "Menu item, lower case, e.g. 'tea'"}},
        "required": ["item"],
    },
}]

messages = [{"role": "user", "content": "What do a tea and a coffee cost together?"}]
for step in range(6):                                   # hard step limit
    response = client.messages.create(
        model="claude-haiku-5-5", max_tokens=16000, tools=tools, messages=messages,
    )
    messages.append({"role": "assistant", "content": response.content})  # keep ALL blocks
    if response.stop_reason != "tool_use":
        break
    results = []
    for block in response.content:
        if block.type == "tool_use":
            out = get_price(**block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(out), "is_error": "error" in out})
    messages.append({"role": "user", "content": results})   # all results in ONE message

print(next(b.text for b in response.content if b.type == "text"))
# Something like: A tea costs Rs 20 and a coffee Rs 35, so together they cost Rs 55.
```

Note the model may ask for **both** prices in one turn (parallel tool calls). That is why the code loops over every `tool_use` block and sends all results back together.

**Common mistakes**
- Appending only the text of the assistant reply. Append the whole `response.content` (it can hold thinking and tool-use blocks the API needs to see again).
- No step limit. A confused model can loop forever and burn money.
- Sending each tool result in a separate user message. Send them all in one message.
- Checking `stop_reason == "end_turn"` only. Also handle `"max_tokens"` and `"refusal"` so your app does not crash.

---

### 3. Tool design and error handling

**Plain English.** The model only knows your tool through its **name, description and input schema**. Good tools are like good functions for a new colleague: clear name, clear purpose, few parameters, useful errors.

**Rules of thumb**

| Rule | Why | Example |
|---|---|---|
| One clear job per tool | The model picks better | `run_sql`, `make_chart`, not `do_data_stuff` |
| Description says *when* to use it | Steers the choice | "Use for any question that needs numbers from the sales table." |
| Tight schema (`enum`, `required`) | Fewer bad calls | `"kind": {"enum": ["bar", "line"]}` |
| Return compact, structured text (JSON) | Saves tokens, easy to read | `{"columns": [...], "rows": [...], "truncated": false}` |
| Errors are returned, not raised | The model can fix and retry | `"Error: no such column: Revnue. Columns are: ..."` |
| Read-only by default | Limits damage | Open SQLite with `mode=ro` |
| Cap output size | Context window is finite | Return max 200 rows and say it was cut |
| Idempotent where possible | Retries are safe | Running the same SELECT twice changes nothing |

**Error handling example.** Turn exceptions into helpful messages:

```python
import sqlite3

con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE sales (Country TEXT, Revenue REAL)")

def run_sql(sql: str) -> str:
    try:
        rows = con.execute(sql).fetchmany(200)
        return f"OK: {rows}"
    except sqlite3.Error as e:
        cols = [r[1] for r in con.execute("PRAGMA table_info(sales)")]
        return f"Error: {e}. Columns in sales: {cols}. Fix the query and try again."

print(run_sql("SELECT SUM(Revnue) FROM sales"))
# Error: no such column: Revnue. Columns in sales: ['Country', 'Revenue']. Fix the query and try again.
```

With Anthropic tool use, also set `"is_error": True` on that `tool_result` block.

**Common mistakes**
- Vague descriptions ("Runs a query"). The model then guesses wrong tables or skips the tool.
- Returning a 50,000-row table. It fills the context and costs a lot.
- Letting a Python exception crash the loop instead of returning it to the model.
- Too many similar tools. Above roughly 10–20, choice quality drops; merge or group them.

---

### 4. LangGraph state graphs

**Plain English.** **LangGraph** is a Python library for writing agents as a **graph**:
- **State** — a dictionary (usually a `TypedDict`) that flows through the graph, e.g. messages, step count, last SQL.
- **Node** — a Python function that takes the state and returns the keys it wants to update.
- **Edge** — "after node A go to node B". A **conditional edge** picks the next node with a function (for example "if the model asked for a tool go to `tools`, else end").
- **Reducer** — rule for merging an update into a key, e.g. `Annotated[list, operator.add]` appends instead of replacing.
- **Checkpointer** — saves state after every step, giving you memory across turns and the ability to pause and resume (human-in-the-loop).

**Analogy.** A flowchart that actually runs. Each box is a function; arrows decide where the data goes next.

**Why use it instead of a `while` loop?** Retries, branches, pauses for human approval, and saved state become explicit and testable. For a 20-line loop, plain Python is fine; for production agents, a graph is easier to reason about.

**Runnable example (no LLM needed).**

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    attempts: int
    log: Annotated[list[str], operator.add]   # reducer: append, don't overwrite

def try_query(state: State) -> dict:
    n = state["attempts"] + 1
    ok = n >= 3                                # pretend the 3rd attempt succeeds
    return {"attempts": n, "log": [f"attempt {n}: {'ok' if ok else 'SQL error'}"]}

def route(state: State) -> str:
    if state["log"][-1].endswith("ok") or state["attempts"] >= 5:
        return "done"
    return "retry"

builder = StateGraph(State)
builder.add_node("try_query", try_query)
builder.add_edge(START, "try_query")
builder.add_conditional_edges("try_query", route, {"retry": "try_query", "done": END})
graph = builder.compile()

final = graph.invoke({"attempts": 0, "log": []})
print(final["log"])
# ['attempt 1: SQL error', 'attempt 2: SQL error', 'attempt 3: ok']
```

That is exactly the "retry on SQL error" pattern you build in project p6, with a real LLM inside the node.

**Common mistakes**
- Forgetting the reducer, so each node *overwrites* the list instead of appending.
- Returning the whole state from a node when you meant to update one key (fine, but easy to clobber something).
- No `recursion_limit`. Pass `graph.invoke(state, config={"recursion_limit": 25})` so loops stop.
- Using a checkpointer without a `thread_id` in the config. LangGraph needs it to know which conversation to save.

---

### 5. Multi-agent patterns

**Plain English.** Instead of one agent with 30 tools, you split work across several specialised LLM roles. The common patterns:

| Pattern | How it works | Good for |
|---|---|---|
| **Router** | One cheap call classifies the request and sends it to the right specialist | Support bots: billing vs tech |
| **Supervisor (orchestrator–workers)** | A lead agent breaks the task down, hands parts to worker agents, combines results | Research over many sources |
| **Handoff** | Agent A passes the conversation to agent B when the topic changes | Customer journeys |
| **Evaluator–optimizer** | One agent writes, another critiques, loop until it passes | SQL that must pass a check, report drafts |
| **Parallel fan-out** | Same task on N items at once, then merge | Summarising 100 documents |

```mermaid
flowchart TD
    Q["User question"] --> S["Supervisor agent"]
    S -->|"needs numbers"| W1["SQL worker"]
    S -->|"needs a chart"| W2["Chart worker"]
    S -->|"needs policy text"| W3["RAG worker"]
    W1 --> S
    W2 --> S
    W3 --> S
    S --> A["Final answer"]
```

**Analogy.** A project manager (supervisor) assigning tasks to an analyst, a designer and a researcher.

**Code sketch (router pattern).**

```python
def route_question(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ("chart", "plot", "graph")):
        return "chart_agent"
    if any(w in q for w in ("revenue", "how many", "top", "total")):
        return "sql_agent"
    return "general_agent"

for q in ["Plot monthly revenue", "Top 5 countries by revenue", "Who are you?"]:
    print(q, "->", route_question(q))
# Plot monthly revenue -> chart_agent
# Top 5 countries by revenue -> sql_agent
# Who are you? -> general_agent
```

In real systems the router is usually a cheap LLM call (for example `claude-haiku-5-5`) returning one label.

**Common mistakes**
- Going multi-agent too early. Start with one agent; split only when the tool list or prompt grows too big.
- Workers passing huge outputs back to the supervisor. Ask workers for short summaries.
- No shared definition of "done", so agents bounce work back and forth.

---

### 6. Model Context Protocol (MCP)

**Plain English.** MCP is an open protocol (like USB for AI tools). You write a **server** once that exposes tools, and any MCP-aware **host** (Claude Desktop, Claude Code, IDEs, your own app) can use them.

| Term | Meaning |
|---|---|
| **Host** | The app the user talks to, e.g. Claude Desktop |
| **Client** | The connector inside the host that talks to one server |
| **Server** | Your program that exposes capabilities |
| **Tools** | Functions the model can call (`run_sql`) |
| **Resources** | Read-only data the host can load (a schema file) |
| **Prompts** | Reusable prompt templates |
| **Transport** | How they talk: `stdio` (host starts your script locally) or streamable HTTP (remote server) |

```mermaid
flowchart LR
    H["Host: Claude Desktop"] --> C1["MCP client"]
    C1 -- "stdio" --> S1["Your server: mcp_server.py"]
    S1 --> DB[("retail.db read-only")]
    H --> C2["MCP client"]
    C2 -- "HTTP" --> S2["Another server, e.g. GitHub"]
```

**Minimal server with the official Python SDK (`pip install "mcp[cli]"`):**

```python
# hello_mcp.py
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("hello")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two whole numbers and return the sum."""
    return a + b

if __name__ == "__main__":
    mcp.run()          # stdio transport by default; waits for a host to connect
```

Running `python hello_mcp.py` by itself just waits silently — that is correct. A host starts it and talks to it over stdin/stdout. FastMCP builds the tool schema from the type hints and the docstring, so write good docstrings.

**Register it in Claude Desktop on Windows.** Claude Desktop → Settings → Developer → Edit Config opens `%APPDATA%\Claude\claude_desktop_config.json`. Add:

```json
{
  "mcpServers": {
    "hello": {
      "command": "D:\\Data Science\\venv\\Scripts\\python.exe",
      "args": ["D:\\Data Science\\14-agents\\practice\\hello_mcp.py"]
    }
  }
}
```

Fully quit Claude Desktop (system tray → Quit) and reopen. The tool appears under the tools/connectors menu.

**Common mistakes**
- `print()` in a stdio server. stdout is the protocol channel; printing breaks it. Log to stderr or a file.
- Using `python` instead of the full venv path in the config. Claude Desktop does not activate your venv.
- Single backslashes in JSON. Write `\\` or forward slashes.
- Not fully quitting Claude Desktop after editing the config.

---

### 7. Guardrails and human-in-the-loop

**Plain English.** **Guardrails** are checks in *your code* that limit what the agent can do, no matter what the model says. **Human-in-the-loop (HITL)** means pausing for a person to approve risky steps.

Defence in layers:

| Layer | Example for a SQL agent |
|---|---|
| Least privilege | Open the database read-only (`mode=ro`), separate DB user with SELECT only |
| Input validation | Allow only one statement that starts with SELECT or WITH; block INSERT/UPDATE/DELETE/DROP |
| Resource limits | Max 200 rows, 5-second query timeout, max 8 agent steps |
| Output checks | Validate JSON with pydantic; refuse to show columns with personal data |
| Prompt-injection awareness | Treat text inside data/tool results as data, never as instructions |
| Human approval | Ask "Run this DELETE?" before any write action (if writes exist at all) |
| Logging | Every tool call with input, output size, time and errors |

**SELECT-only check (stdlib, runnable):**

```python
import re

FORBIDDEN = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM)\b", re.I)

def is_safe_select(sql: str) -> bool:
    clean = re.sub(r"--[^\n]*", " ", sql).strip().rstrip(";")
    if ";" in clean:                      # more than one statement
        return False
    if clean.split(None, 1)[0].upper() not in ("SELECT", "WITH"):
        return False
    return not FORBIDDEN.search(clean)

for q in ["SELECT * FROM sales", "DELETE FROM sales", "SELECT 1; DROP TABLE sales"]:
    print(f"{q!r:35} -> {is_safe_select(q)}")
# 'SELECT * FROM sales'               -> True
# 'DELETE FROM sales'                 -> False
# 'SELECT 1; DROP TABLE sales'        -> False
```

A regex alone is not enough — that is why you *also* open the database read-only.

**Human-in-the-loop in LangGraph.** `interrupt()` pauses the graph and saves state (needs a checkpointer); you resume with `Command(resume=...)`:

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

class State(TypedDict):
    sql: str
    status: str

def approve(state: State) -> dict:
    answer = interrupt(f"Approve this query? {state['sql']}")
    return {"status": "approved" if answer == "yes" else "rejected"}

builder = StateGraph(State)
builder.add_node("approve", approve)
builder.add_edge(START, "approve")
builder.add_edge("approve", END)
graph = builder.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "demo-1"}}
graph.invoke({"sql": "SELECT 1", "status": "pending"}, config)   # pauses at interrupt
print(graph.invoke(Command(resume="yes"), config)["status"])
# approved
```

**Common mistakes**
- Relying on the system prompt ("never delete data") as the only guardrail. Prompts can be ignored or injected; code checks cannot.
- Giving the agent a database user that can write "just in case".
- Logging nothing, so you cannot explain what the agent did.
- Asking a human to approve *every* step; people then click "yes" without reading. Gate only risky actions.

---

### 8. Evaluating agents (preview of week 23)

An agent is only as good as its measured success rate. Build a small **eval set**: questions with known answers. For a SQL agent, compare the rows from the agent's query to the rows from a hand-written "gold" query (**execution accuracy**). Also track steps per question, tool errors, cost and latency. Project p6 builds a 20-question eval.

---

## Cheat sheet

| Task | Code / command |
|---|---|
| Install | `pip install anthropic python-dotenv langgraph "mcp[cli]"` |
| Client | `client = anthropic.Anthropic()` (reads `ANTHROPIC_API_KEY`) |
| Call with tools | `client.messages.create(model="claude-haiku-5-5", max_tokens=16000, tools=tools, messages=messages)` |
| Tool definition | `{"name", "description", "input_schema": {JSON schema}}` |
| Wants a tool? | `response.stop_reason == "tool_use"` |
| Tool call block | `block.type == "tool_use"` → `block.id`, `block.name`, `block.input` |
| Return result | `{"type": "tool_result", "tool_use_id": block.id, "content": "...", "is_error": False}` |
| Keep history | `messages.append({"role": "assistant", "content": response.content})` |
| Other stop reasons | `"end_turn"`, `"max_tokens"`, `"refusal"` |
| LangGraph imports | `from langgraph.graph import StateGraph, START, END` |
| Node / edge | `builder.add_node("name", fn)`, `builder.add_edge(START, "name")` |
| Conditional edge | `builder.add_conditional_edges("agent", route_fn, {"tools": "tools", "end": END})` |
| Append reducer | `log: Annotated[list, operator.add]` |
| Step cap | `graph.invoke(state, config={"recursion_limit": 25})` |
| Pause for human | `interrupt("question")` + `MemorySaver()` + `Command(resume="yes")` |
| MCP server | `mcp = FastMCP("name")`, `@mcp.tool()`, `mcp.run()` |
| Claude Desktop config | `%APPDATA%\Claude\claude_desktop_config.json` → `"mcpServers"` |
| SQLite read-only | `sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)` |
| Query timeout | `con.set_progress_handler(check_fn, 10_000)` returning 1 aborts |

---

## Practice exercises

1. **(Easy)** Change the fake-model loop so `fake_model` asks for `"juice"`. What does the loop do with the error? Make the fake model answer "Sorry, we don't sell juice" when it sees an error.
   *Hint:* check `"error" in result` in `fake_model`.
2. **(Easy)** Write a tool definition (JSON schema) for `get_weather(city, unit)` where `unit` can only be `"C"` or `"F"`.
   *Hint:* `enum`.
3. **(Easy)** Add a `max_steps` message to the Claude loop: if it stops because of the limit, print "Gave up after N steps".
4. **(Medium)** Make the SQL `run_sql` function return at most 5 rows plus `"truncated": true` when there were more.
   *Hint:* `fetchmany(limit + 1)`.
5. **(Medium)** Extend `is_safe_select` to also strip `/* ... */` comments before checking. Write 5 test cases.
6. **(Medium)** Build a LangGraph with two nodes, `draft` and `review`, that loops until `review` says the draft is under 20 words (simulate both with plain Python).
7. **(Medium)** Write an MCP server with one tool `word_count(text: str) -> int` and connect it to Claude Desktop.
8. **(Hard)** Add logging to the Claude loop: append one JSON line per tool call to `logs/tool_calls.jsonl` with time, tool name, input and duration in ms.
9. **(Hard)** Turn the router example into an LLM router: one `claude-haiku-5-5` call that must reply with one of three labels. Validate the label and fall back to `general_agent` if invalid.
10. **(Hard)** Add a human approval step to the LangGraph example that only triggers when the SQL contains `JOIN` (pretend joins are expensive).

<details>
<summary>Answers and sketches</summary>

1. In `fake_model`: `result = json.loads(last["content"]); if "error" in result: return {"type": "answer", "text": "Sorry, we don't sell juice."}`.
2. ```python
   {"name": "get_weather", "description": "Current weather for a city.",
    "input_schema": {"type": "object",
       "properties": {"city": {"type": "string"},
                      "unit": {"type": "string", "enum": ["C", "F"]}},
       "required": ["city", "unit"]}}
   ```
3. Use `for ... else:` — the `else` block runs only if the loop never hit `break`: `else: print(f"Gave up after {max_steps} steps")`.
4. ```python
   rows = cur.fetchmany(limit + 1)
   return {"rows": rows[:limit], "truncated": len(rows) > limit}
   ```
5. Add `clean = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)` first. Tests: plain SELECT (True), WITH...SELECT (True), `/* x */ DELETE ...` (False), two statements (False), `UPDATE` (False).
6. State `{"draft": str, "rounds": int}`; `draft` node shortens the text (e.g. drops the last word); `route` returns `"done"` when `len(draft.split()) < 20` else `"again"`.
7. Same as `hello_mcp.py` with `return len(text.split())`; add an entry in `mcpServers` with the full venv python path.
8. Inside the tool loop: `t0 = time.perf_counter()`, run tool, then `f.write(json.dumps({"ts": datetime.now().isoformat(), "tool": block.name, "input": block.input, "ms": round((time.perf_counter()-t0)*1000)}) + "\n")` with the file opened in append mode `"a"`.
9. Prompt: "Reply with exactly one word: sql_agent, chart_agent or general_agent." Then `label = text.strip(); return label if label in VALID else "general_agent"`.
10. In the `approve` node: `if "JOIN" not in state["sql"].upper(): return {"status": "approved"}` before calling `interrupt`.

</details>

---

## Interview questions

1. **What is the difference between an LLM workflow and an agent?**
2. **Walk me through one turn of a tool-calling loop.**
3. **How do you stop an agent from running forever or costing too much?**
4. **What makes a good tool for an LLM?**
5. **What is MCP and why does it matter?**
6. **How would you stop a SQL agent from deleting data?**
7. **What is LangGraph state, and what is a reducer?**
8. **When would you use multiple agents instead of one?**
9. **How do you evaluate an agent?**
10. **What is prompt injection in an agent, and how do you defend against it?**

<details>
<summary>Model answers</summary>

1. A workflow has steps fixed in code; the LLM fills in each step. An agent lets the LLM decide which tool to call next in a loop until done. Workflows are cheaper and more predictable; agents handle open-ended tasks.
2. Send messages + tool definitions. The model replies with `stop_reason="tool_use"` and one or more tool-use blocks (name, input, id). My code validates and runs each tool, then sends back `tool_result` blocks with the matching ids in one user message. Repeat until the model answers normally.
3. Max steps (or LangGraph `recursion_limit`), max tokens per call, timeouts on tools, a budget per request, and cheaper models for simple steps. Log cost per run.
4. One clear job, a descriptive name, a description saying when to use it, a tight JSON schema, compact structured output, capped size, and helpful error messages returned (not raised) so the model can recover.
5. An open protocol for connecting AI hosts to tools and data. You write a server once (tools, resources, prompts) and any MCP host can use it, instead of a custom integration per app.
6. Layers: read-only connection or SELECT-only DB user, a validator allowing one SELECT/WITH statement, blocked keywords, row limits and timeouts, logging, and human approval for anything risky. Never rely on the prompt alone.
7. State is the typed dictionary that flows between nodes; each node returns updates. A reducer defines how an update merges with the old value, e.g. `operator.add` appends to a list instead of overwriting.
8. When one agent's prompt or tool list gets too large, when subtasks are independent and can run in parallel, or when different steps need different models or permissions. Otherwise one agent is simpler.
9. A fixed eval set of tasks with known answers; measure task success (e.g. execution accuracy for SQL), steps, tool errors, latency and cost; re-run after every prompt or model change; review failures by hand.
10. Text inside a tool result (a web page, a database row) that tries to give the model instructions. Defences: least privilege, guardrails in code, treat tool output as data in the system prompt, human approval for sensitive actions, and never expose secrets to the model.

</details>

---

## Resources

**Watch**
- YouTube search: "build AI agent tool calling python tutorial" — pick a recent (2025–2026) video; use it to see a loop built live before you code the mini project.
- Krish Naik — `https://www.youtube.com/@krishnaik06` — your instructor's channel has extra agent and LangGraph project walk-throughs.

**Read**
- LangGraph docs — `https://langchain-ai.github.io/langgraph/` — read the quickstart and the "human-in-the-loop" pages before project p6.
- Model Context Protocol docs — `https://modelcontextprotocol.io/` — read "build a server" (Python) before step 5 of the mini project.
- Anthropic — Claude docs — `https://docs.anthropic.com/` — the tool use pages explain `tool_use` / `tool_result` blocks in detail.

**Do**
- Anthropic courses (tool use and more) — `https://github.com/anthropics/courses` — do the tool use notebooks this week.
- Hugging Face Learn — `https://huggingface.co/learn` — has a free agents course if you want a second angle.
- DeepLearning.AI short courses — `https://www.deeplearning.ai/short-courses/` — 1–2 hour courses on agents and MCP.

---

## Self-check

- [ ] I can explain the agent loop (think → call tool → observe) and draw it from memory.
- [ ] I can say when a fixed workflow is better than an agent.
- [ ] I can write an Anthropic tool definition with a JSON schema and handle `tool_use` / `tool_result` blocks.
- [ ] I always add a step limit and handle `max_tokens` and `refusal` stop reasons.
- [ ] I return tool errors to the model with `is_error` instead of crashing.
- [ ] I can build a LangGraph with a conditional edge, a reducer and a recursion limit.
- [ ] I can name four multi-agent patterns and when to use each.
- [ ] I can write a FastMCP server and register it in Claude Desktop on Windows.
- [ ] I can list at least five guardrails for a SQL agent and explain why a prompt alone is not a guardrail.
- [ ] I can pause a LangGraph for human approval and resume it.
- [ ] I log every tool call and can describe how I would evaluate my agent.
