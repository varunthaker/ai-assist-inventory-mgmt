# AI Warehouse Inventory Assistant

A FastAPI backend with LLM agents that answer warehouse questions and draft
purchase orders, combining two kinds of knowledge:

- **Structured data (tools)** — stock levels, low-stock reports, supplier
  lead times and purchase orders, from Supabase Postgres.
- **Documents (RAG)** — procurement policies and SOPs uploaded as PDFs,
  searched by meaning with pgvector.

The agent decides per question which tools to use, and can combine them:
*"Pallets are low — how many must I order and who approves it?"* uses stock,
supplier and policy lookups in one answer. *"Order what we need"* starts a
small multi-agent workflow: a planner drafts the orders, a reviewer checks
each one against the policy, and a person approves them later.

The agents run on an own harness (`app/harness/`), built without an agent
framework to show how agents work: tools and permissions, the agent loop,
memory, limits and tracing.

The React frontend lives in a separate repository; this repo is the backend.
Requirements and status: [REQUIREMENTS.md](REQUIREMENTS.md). Plan and ordering logic: [docs/PLAN.md](docs/PLAN.md).

## Architecture

One process on port 8000 serves everything:

```
                 ┌────────────────────── FastAPI (port 8000) ──────────────────────┐
 React app ────► │ POST /chat ─► orchestrator agent (own harness) ─► tools          │
 (other repo)    │                     ▲                           read / write
                 │                     │ LLM (OpenAI / Groq)              │        │
                 │ POST /documents ─► RAG pipeline                        │        │
                 └──────────────────────────┬─────────────────────────────┼────────┘
                                            ▼                             ▼
                                  OpenAI embeddings          Supabase Postgres + pgvector
```

Tools are plain Python functions in `app/tools/`, grouped by permission:
**read** (look at data and policy documents) and **write** (change data). A
permission says what can go wrong: reading is harmless, writing is not. Each
agent is given only the groups it needs, plus single tools by name.

## Agents

| Agent | Tools | Job |
|---|---|---|
| Orchestrator (`/chat`) | read + `plan_orders` | Talks to the user, remembers the last 5 questions. Cannot create orders itself |
| Planner | read + write | Creates the draft orders the ordering rules calculate |
| Reviewer | read | Checks one draft against the policy: OK or CONCERN, with citations |

```
/chat ─▶ orchestrator ──plan_orders──▶ planner ─▶ reviewer (per draft) ─▶ code saves review_notes
                      ◀──── drafts + review notes ────┘
```

`plan_orders` (`app/agents/workflows.py`) is a tool to the orchestrator and a
fixed workflow inside: the LLM decides *whether* to order, the code decides
*how*, so the review is never skipped. The planner and reviewer start with a
short brief, not the chat; all agents of one request share one token budget
(50,000); every sub-agent run carries the id of the run that started it.
Details: [docs/PLAN.md](docs/PLAN.md#agents).

## Structure

```
ai-asist-warehouse/
├── app/
│   ├── main.py            # FastAPI app, CORS, routes
│   ├── config.py          # all settings, from .env
│   ├── db.py              # Supabase client
│   ├── harness/           # the agent harness, generic (knows nothing about warehouses)
│   │   ├── tools.py       # Tool, ToolRegistry, ToolBox: schemas, permissions, safe execution
│   │   ├── llm.py         # the LLM behind one method: complete(messages, tools)
│   │   ├── loop.py        # the agent loop: LLM -> tools -> LLM ... -> answer; step + token limits
│   │   ├── memory.py      # conversation memory (last 5 questions), one turn at a time
│   │   ├── agent.py       # Agent: prompt + permissions + LLM + limits (+ memory)
│   │   ├── events.py      # run events and listeners (tracing)
│   │   ├── context.py     # the current run: run id + shared token budget
│   │   └── types.py
│   ├── agents/            # this project's agents, built on the harness
│   │   ├── orchestrator.py # the chat agent behind /chat
│   │   ├── planner.py      # replenishment planner: drafts orders
│   │   ├── reviewer.py     # order review: checks one draft against the policy
│   │   ├── workflows.py    # plan_orders: planner -> reviewer per draft -> save notes
│   │   ├── llm.py          # make_llm(): the OpenAI client from settings
│   │   └── types.py        # ToolCall, AgentReply, OrderPlanResult
│   ├── tools/             # plain functions, grouped by permission
│   │   ├── __init__.py    # READ_TOOLS, WRITE_TOOLS, ALL_TOOLS
│   │   ├── read.py        # products, stock, low stock, supplier, forecast, replenishment plan
│   │   ├── registry.py    # the ToolRegistry: every tool with its permission
│   │   ├── policy.py      # search_procurement_policy (RAG)
│   │   ├── write.py       # create_purchase_order (the only write)
│   │   ├── types.py       # what the tools return (Product, SupplierInfo, PurchaseOrder, ...)
│   │   └── errors.py      # ToolError
│   ├── domain/            # formulas, no database or LLM (tested in tests/domain/)
│   │   ├── forecast.py    # weekday moving average (last 8 same weekdays)
│   │   ├── reorder.py     # when to order, how much, what is already on order
│   │   ├── approval.py    # policy limits: approver by value, trial/probation suppliers
│   │   └── types.py
│   ├── services/
│   │   ├── replenishment.py # loads data, runs the rules, saves forecasts, suggests orders
│   │   └── types.py         # ForecastUpdate, ReorderPlan
│   ├── observability/     # logging for the app, tracing for every agent run
│   │   ├── logging.py     # setup_logging(): format + LOG_LEVEL
│   │   └── log_listener.py # LogListener: logs each LLM call, tool call and totals
│   ├── routes/
│   │   ├── health.py      # GET /health
│   │   ├── chat.py        # POST /chat, GET /chat/tools
│   │   ├── documents.py   # POST/GET /documents, DELETE /documents/{title}
│   │   └── types.py       # ChatRequest, ChatResponse, ToolCallInfo
│   └── rag/               # PDF -> text -> chunks -> embeddings -> DB, and search
│       ├── pdf.py         # extract text per page
│       ├── chunking.py    # ~500-token chunks, 75-token overlap, page ranges
│       ├── embeddings.py  # OpenAI text-embedding-3-small
│       ├── store.py       # save / list / delete in sop_documents
│       ├── search.py      # similarity search via match_sop_documents
│       └── types.py       # Page, Chunk, Embedded
├── sql/
│   ├── schema.sql              # suppliers / products / purchase_orders
│   ├── sop_documents.sql       # pgvector + document chunks table + index
│   └── match_sop_documents.sql # similarity search function
├── scripts/
│   ├── seed_demo_data.py  # suppliers, products, 12 months of generated sales
│   └── update_forecasts.py # 28-day forecasts; prints what to order
├── tests/                 # pytest, no API or database: harness, agents (fake LLM), tools, domain formulas
├── sample_docs/           # supplier-policy.pdf (+ .md source) for testing RAG
├── requirements.txt
├── .env.example           # copy to .env (gitignored) and fill in
├── REQUIREMENTS.md
└── README.md
```

## Setup

### 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Database (Supabase SQL editor)

Run these once, in order. All are safe to re-run.

| File | Creates |
|---|---|
| `sql/schema.sql` | `suppliers`, `products`, `purchase_orders` |
| `sql/sop_documents.sql` | the pgvector extension, the `sop_documents` chunk table, an HNSW index |
| `sql/match_sop_documents.sql` | `match_sop_documents()` — the similarity search (the REST client cannot sort by vector distance itself) |
| `sql/add_unit_price.sql` | `products.unit_price` (EUR) with sample prices |
| `sql/sales_and_forecasts.sql` | `sales_history` (daily sales per SKU) and `forecasts` |
| `sql/replenishment_fields.sql` | `reorder_point` and `safety_stock` (set per product) on `products`; `status` and `review_period_days` on `suppliers` |
| `sql/token_usage.sql` | `token_usage`: tokens and cost of every `/chat` request, for the daily spending limit |
| `sql/purchase_order_workflow.sql` | order statuses `draft` / `approved` / `rejected`, price, value, required approver, decision fields; converts existing `pending` orders to `draft` |

Then load the demo data (suppliers, products and 12 months of generated daily
sales; safe to re-run):

```bash
python -m scripts.seed_demo_data
python -m scripts.update_forecasts # forecasts from the sales; prints what to order
```

and upload the policy document once: `/docs` → `POST /documents` →
`sample_docs/supplier-policy.pdf`.

`vector(1536)` in the SQL must match the embedding model. Changing the model
means changing that number, recreating the table and re-uploading every PDF.

### 3. Environment variables (`.env`)

| Variable | Required | What it is |
|---|---|---|
| `SUPABASE_URL` | yes | Project URL, `https://<ref>.supabase.co` |
| `SUPABASE_SERVICE_ROLE_KEY` | yes | `service_role` / `sb_secret_...` key. Bypasses RLS — backend only |
| `SUPABASE_ANON_KEY` | no | Public key; not used by the backend |
| `OPENAI_API_KEY` | for `/chat` | Key for the **chat** LLM — an OpenAI key, or a Groq key (`gsk_...`) |
| `OPENAI_BASE_URL` | no | Empty for OpenAI; `https://api.groq.com/openai/v1` for Groq |
| `OPENAI_MODEL` | no | Default `gpt-4o-mini`. Recommended: **`gpt-5.4-mini`** (OpenAI). Also works: `openai/gpt-oss-20b` on Groq |
| `OPENAI_REASONING_EFFORT` | no | Reasoning models only. **`none` for gpt-5.x** (tools + reasoning aren't allowed on the chat API), **`low` for Groq gpt-oss-20b** (see Troubleshooting) |
| `EMBEDDING_API_KEY` | for documents | **OpenAI** key for embeddings — separate because Groq has no embeddings |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | no | Default `text-embedding-3-small` / `1536`; must match the SQL |
| `DAILY_COST_LIMIT_USD` | no | Default `0.10`. Once today's LLM cost (UTC day, all requests and agents) reaches it, `/chat` answers 429 until tomorrow. `0` = no limit |
| `PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M` | no | Price per 1M tokens of the chat model, for the cost. Default `0.75` / `4.50` (gpt-5.4-mini) |
| `LOG_LEVEL` | no | `DEBUG`, `INFO` (default), `WARNING` or `ERROR` — see [Logging](#logging) |
| `CORS_ORIGINS` | no | Browser origins allowed to call the API. Default: the Vite dev server, `http://localhost:5173` and `http://127.0.0.1:5173` |

Only the two Supabase values are needed to boot; `/health` works without any
LLM key. `.env` is gitignored — never commit keys or put them in `.env.example`.

## Run

All commands run from the repository root.

```bash
source .venv/bin/activate
uvicorn app.main:app --reload
```

- API docs (try every endpoint, including PDF upload): http://127.0.0.1:8000/docs

`--reload` restarts on `.py` changes but **not** on `.env` changes — restart
manually after editing `.env`.

### Logging

Every agent run is logged in the server output — each LLM call, each tool
call and the totals:

```
17:20:19 INFO    [orchestrator] run 43bb12cd conv=abc12345 "Is PAL-STD-001 low?"
17:20:19 INFO    [orchestrator] llm #1 1.4s 540 tok -> get_stock_level
17:20:19 INFO    [orchestrator]   tool get_stock_level {"sku": "PAL-STD-001"} 0.21s ok
17:20:19 INFO    [orchestrator] llm #2 2.1s 960 tok -> answer
17:20:19 INFO    [orchestrator] done 43bb12cd 2 llm calls, 1 tool, 1500 tok (1400 in / 100 out), 3.8s
```

With several agents, each sub-agent's run names its parent (shortened):

```
[orchestrator] run 0f5da8b0 conv=d571f937 "Order what we need"
[orchestrator] llm #1 1.0s 1374 tok -> plan_orders
[planner] run b92bb1ea parent=0f5da8b0 "Create the draft purchase orders needed now."
[planner] llm #2 1.2s 1957 tok -> create_purchase_order, create_purchase_order, create_purchase_order
[reviewer] run 3ac7883a parent=0f5da8b0 "Review this draft purchase order: {...}"
[reviewer] llm #1 1.2s 1329 tok -> search_procurement_policy, check_supplier_lead_time
[orchestrator]   tool plan_orders {} 13.84s ok
[orchestrator] done 0f5da8b0 2 llm calls, 1 tool, 3473 tok (3286 in / 187 out), 16.5s
```

`LOG_LEVEL` in `.env` sets the detail. Each level also shows every more important level (the rows below it):

| `LOG_LEVEL` | Shows |
|---|---|
| `DEBUG` | everything below, plus the message sent to the model, its full answer and full tool results |
| `INFO` (default) | one line per LLM call and tool call, totals per run |
| `WARNING` | tool errors (the model got an error back, e.g. an unknown SKU) |
| `ERROR` | failed LLM calls, crashed tools, failed runs |

Libraries (`httpx`, `openai`, ...) stay at `WARNING` whatever the level.

**Tracing.** The harness reports every step of a run as an event
(`app/harness/events.py`); `LogListener` (`app/observability/`) turns the
events into these lines, and every agent gets it with
`listeners=[LogListener()]`. Each run has an id, and a sub-agent's run also
carries the id of the run that called it, so one request can be followed
through every agent in the logs. No external tracing service is used.

## API

### `GET /health`

Checks the Supabase connection.

```json
{"status": "ok", "database": "connected", "products_count": 5}
```

HTTP 503 with `"status": "degraded"` and the error if Supabase is unreachable.

### `POST /chat`

Send a message; get the agent's reply plus the tools it used.

```bash
curl -X POST http://127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"message": "Which safety items are low, and who approves orders above 5000 euros?"}'
```

```json
{
  "conversation_id": "bad67739-ccad-4302-bf2f-fd2add609b65",
  "reply": "**Low-stock safety items** ... (procurement-policy.pdf, p. 1)",
  "tool_calls": [
    {"name": "list_low_stock_items", "args": {"category": "safety"},
     "result": {"category": "safety", "count": 1, "items": [...]}, "error": false},
    {"name": "search_procurement_policy", "args": {"query": "approval above 5000 euros"},
     "result": {"count": 3, "results": [{"source": "...", "pages": "1", "similarity": 0.44, "text": "..."}]},
     "error": false}
  ]
}
```

- **Conversations:** omit `conversation_id` to start a new one; send the
  returned id with follow-ups so "order 20 of those" works. The agent remembers
  the **last 5 questions** (`MAX_QUESTIONS` in `harness/memory.py`) with their answers
  and tool calls. History is kept in server memory and is **lost on restart**.
- **`tool_calls`:** the tools called this turn, in order, with their JSON
  results — for rendering tables, order cards and citations. `error: true`
  marks failed attempts (e.g. a guessed SKU that doesn't exist), which the agent
  usually retries.
- HTTP 503 with the reason if the LLM key is missing or the LLM call fails.
- HTTP 429 once the **daily spending limit** is reached (`DAILY_COST_LIMIT_USD`,
  default USD 0.10): each request's input and output tokens, across all agents,
  are priced and stored in `token_usage`, and today's total is checked before
  the next request. About 30 questions or 6 order runs a day at the default.
  Embeddings for the policy search are not counted (a fraction of a cent).

### `GET /chat/tools`

The tools the orchestrator can use, with their permission (`read` or `write`)
— no LLM call. `create_purchase_order` is not among them: only the planner
has it.

### Documents (RAG)

| Endpoint | Does |
|---|---|
| `POST /documents` (multipart `file`) | Upload a PDF: extract → chunk → embed → save. Same file name **replaces** the stored version. Returns 201 with `{title, pages, chunks, replaced_chunks, embedding_tokens}` |
| `GET /documents` | List stored documents with chunk/page counts and upload time |
| `DELETE /documents/{title}` | Delete a document by file name (404 if unknown) |

```bash
curl -X POST http://127.0.0.1:8000/documents -F "file=@sample_docs/supplier-policy.pdf"
```

Rejected uploads: non-PDF files (415), over 20 MB (413), damaged or
password-protected PDFs and scans with no text layer (422 — scans would need OCR).

## Tools

| Tool | Group | Input | Returns |
|---|---|---|---|
| `list_products` | read | — | every product with stock, reorder point, safety stock and unit price (EUR) |
| `get_stock_level` | read | `sku` | name, quantity, unit, reorder point, unit price |
| `list_low_stock_items` | read | `category?` | products below their reorder point, with shortfall |
| `get_demand_forecast` | read | `sku`, `days?` (1–28, default 7) | expected units per day and in total, from the stored forecast |
| `get_replenishment_plan` | read | — | per product: order needed?, quantity, value, approver, allowed (with reasons) — calculated, creates nothing |
| `check_supplier_lead_time` | read | `sku` | supplier name, lead time, minimum order quantity, email |
| `search_procurement_policy` | read | `query`, `top_k?` (1–5, default 3) | most relevant passages with source file, pages and similarity; "no relevant passage" below 0.2 similarity |
| `create_purchase_order` | write | `sku`, `quantity` | new draft order with value and required approver. Rejects unknown SKUs, quantity ≤ 0, quantities below the supplier minimum and orders over a trial/probation supplier's limit. Only the planner has it |
| `plan_orders` | write (orchestrator only, granted by name) | — | runs planner → reviewer per draft; returns the drafts with review notes |

## How ordering works

Each product has two values set by hand (`products`): a **reorder point** and
a **safety stock**. The forecast is the only number that changes with demand.
All numbers come from code (`app/domain/`), never from the LLM.

| Step | Rule |
|---|---|
| Forecast | per weekday, the average of the last 8 same weekdays (`python -m scripts.update_forecasts` saves the next 28 days) |
| When to order | stock on hand + on order < reorder point |
| How much | forecast over (lead time + review period) + safety stock − on hand − on order, at least the supplier minimum |
| Approval | up to EUR 1,000 none, up to 5,000 Warehouse Manager, above Operations Director; suppliers on trial max EUR 2,500, on probation max EUR 1,000 |

Example: 2.5 sold per day, lead time 5 + review period 7 = 12 days → forecast
30; safety stock 20; 25 on hand → 30 + 20 − 25 = **25** to order (at least
the minimum of 10). A sensible reorder point is lead-time demand + safety
stock: 2.5 × 5 + 20 ≈ 33.

"On order" counts draft orders and approved orders younger than the lead
time (older ones are assumed delivered). Tests: `pip install -r
requirements-dev.txt && pytest`.

## How RAG works here

**Ingestion** (`POST /documents`):

1. **Extract** text page by page with pypdf (`rag/pdf.py`).
2. **Chunk** into ~500-token pieces with 75 tokens of overlap, splitting at
   paragraphs, then lines, sentences, words; each chunk records the pages it
   spans (`rag/chunking.py`).
3. **Embed** each chunk with `text-embedding-3-small` (1536 numbers per chunk),
   prefixed with the file name for context (`rag/embeddings.py`).
4. **Save** to `sop_documents`, replacing any previous version of the file
   (`rag/store.py`). Embedding happens first, so an OpenAI failure never touches
   the database.

**Search** (`search_procurement_policy`): the question is embedded with the
same model, `match_sop_documents` returns the closest chunks by cosine
similarity, and chunks below 0.2 are dropped. With this model, relevant matches
typically score 0.3–0.5 and unrelated text ~0.03.

## How tools work

A tool is an ordinary Python function in `app/tools/`:

- its **docstring** is the description the LLM reads to decide when to use it,
  so it is written for that reader;
- its **typed arguments** (with `Field(description=...)`) become the
  parameters the LLM fills in and are validated before the function runs;
- it returns a **Pydantic model**, sent to the LLM (and to the frontend in
  `tool_calls`) as JSON;
- on failure it **raises `ToolError("...")`**. The message goes back to the LLM
  as a failed tool call, which it can explain or retry. Arguments that fail
  validation are handled the same way, with the details.

The harness (`harness/tools.py`) builds each tool's schema from the function
and runs it safely, so the tool functions themselves know nothing about any
agent.

Each folder keeps its data classes in `types.py` and its logic in the other
files.

### Adding a tool

1. Write the function in the file for its topic (`read.py`, `policy.py` or
   `write.py`).
2. Add it to its permission's list (`READ_TOOLS` or `WRITE_TOOLS`) in
   `app/tools/__init__.py`. Every agent with that permission gets it.
3. Save — `--reload` restarts the server. `curl http://127.0.0.1:8000/chat/tools`
   lists it.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `/chat` returns `{"reply": ""}` or 503 `output_parse_failed` | Groq gpt-oss-20b at default reasoning effort fails on multi-tool questions. Set `OPENAI_REASONING_EFFORT=low` |
| 503 "Function tools with reasoning_effort are not supported" | gpt-5.x with reasoning on the chat completions API. Set `OPENAI_REASONING_EFFORT=none` |
| Agent places orders without checking policy / misstates approval rules | Weak model. gpt-oss-20b did this in testing; `gpt-5.4-mini` followed the rules |
| Upload fails with 401 "Invalid API Key" | The embeddings request went to Groq. `EMBEDDING_BASE_URL` must be empty or OpenAI's URL; the default already is |
| Upload fails with 429 `insufficient_quota` | The OpenAI account has no API credit (Settings → Billing) |
| Browser: "blocked by CORS policy" | Add the frontend's origin to `CORS_ORIGINS`, then restart |
| Follow-up questions lose context | The server restarted (history is in memory), or the request lacked `conversation_id` |

## Known limitations

- **No authentication.** Fine on localhost. Anything exposed publicly (e.g. via
  ngrok) lets anyone chat, create purchase orders, and upload/delete/search
  documents — stop the tunnel when not in use.
- **Conversation history is in memory** and lost on restart.
- **`plan_orders` twice at the same moment** (two users) could draft the same
  product twice. One after the other is safe: drafts count as "on order".
- **Re-upload is two steps** (delete old chunks, insert new). If the insert
  fails, the old version is already gone — the error says to re-upload.
