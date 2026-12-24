# Requirements

AI Warehouse Inventory Assistant: an agent that answers inventory questions and
takes procurement actions by combining **tools** (structured lookups and
actions on Postgres) with **RAG** (similarity search over procurement policy
documents). Built in two parts.

## Part 1 — Tools (structured data)

Plain Python functions in `app/tools/`, grouped by permission (read, write),
backed by the Supabase tables (`suppliers`, `products`,
`purchase_orders`). MCP was used here first and removed on 2026-12-13: only
our own agents call the tools, so the extra server hop was not needed.

| Tool | Input | Returns | Status |
|---|---|---|---|
| `list_products` | — | every product with stock + threshold | done |
| `get_stock_level` | `sku` | name, quantity, unit | done |
| `list_low_stock_items` | `category?` | products where `quantity < reorder_threshold` | done |
| `check_supplier_lead_time` | `sku` | supplier name, `lead_time_days`, `min_order_qty` | done |
| `create_purchase_order` | `sku`, `quantity` | new order id + status | done |

Rules:
- `create_purchase_order` is the only write. It rejects unknown SKUs,
  non-positive quantities, and quantities below the supplier's `min_order_qty`.
- The agent only creates an order when the user explicitly asks for one.

## Part 2 — Vector DB / RAG (procurement policy)

| Tool | Input | Returns | Status |
|---|---|---|---|
| `search_procurement_policy` | `query`, `top_k?` | top matching policy chunk(s) + source title + pages | done |

PDF ingestion — **done**: `POST /documents` (upload → extract → chunk → embed →
save, replaces same file name), `GET /documents`, `DELETE /documents/{title}`.
Code in `app/rag/`. Table created (`sql/sop_documents.sql`).

How it is built:
1. `pgvector` enabled in Supabase.
2. `sop_documents` table: `id`, `title`, `chunk_index`, `content`,
   `page_start`, `page_end`, `embedding vector(1536)`, `created_at`.
3. HNSW index on `embedding` (`vector_cosine_ops`).
4. Search query — SQL function `match_sop_documents` called via `rpc()`
   (`sql/match_sop_documents.sql`, run). Chosen over a direct Postgres
   connection for simpler setup; trade-off: re-upload delete + insert is not
   one transaction.
5. Embedding model — OpenAI `text-embedding-3-small` (1536 dims), own key
   `EMBEDDING_API_KEY` (Groq, the chat LLM, has no embeddings).
6. Source documents: procurement policies / SOPs, uploaded as PDFs.
7. Ingestion via `POST /documents`: extract → chunk (500 tokens, 75 overlap) →
   embed (title-prefixed) → replace rows for that file name.
8. The tool: embed the query → `match_sop_documents` (min similarity 0.2) →
   top chunks with source, pages and similarity.

## Later

- ~~`POST /chat` returns metadata about which tool(s) were called~~ — **done**:
  `tool_calls: [{name, args, result, error}]`. CORS enabled for the Vite dev
  server (`CORS_ORIGINS`). Frontend: plain React (no CopilotKit / AG-UI).
- ~~Conversation memory~~ — **done (in RAM)**: `/chat` takes/returns
  `conversation_id`; own `ConversationMemory` (`harness/memory.py`). Keeps the
  last 5 questions (`MAX_QUESTIONS`) with their answers/tool calls. Lost on
  restart. Later maybe: persist in Supabase, summarise long histories.
- Auth on `/chat`, `/documents` — **deferred, maybe not needed**: the
  project runs locally. Required only if exposed publicly (e.g. ngrok).
- React frontend — **separate repository**. Consumes `POST /chat`
  (`conversation_id`, `tool_calls`) and the `/documents` endpoints; this repo's
  `CORS_ORIGINS` must include its dev-server origin.

## Next — demand to purchasing (multi-agent)

Plan: forecast → replenishment plan → policy review → human approval →
purchase order, with an orchestrator, forecasting agent, replenishment planner
and order review agent.

- Step 1 — **done**: MCP removed, tools grouped by permission, logging.
- Step 2 — **done**: `sales_history` (12 months, generated), `forecasts`,
  purchase order statuses (draft / approved / rejected); reorder point and
  safety stock set per product, order quantity from the forecast; rules in
  `app/domain/` with tests; `get_demand_forecast` tool. (A calculated
  reorder point / safety stock from forecast errors was tried and dropped
  for simplicity -- a possible later improvement.)
- Step 3 — **done** (branch `step3-harness`): own agent harness
  (`app/harness/`), orchestrator moved onto it; planner and review agents and
  the `plan_orders` workflow; LangChain removed (only its text splitter stays,
  for PDF chunking). Details:
  [docs/PLAN.md](docs/PLAN.md#agents).
