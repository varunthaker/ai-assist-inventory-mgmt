# Demand to purchasing agent plan

Updated version of the original plan ("Demand to purchasing agent plan
(simple)", 10 Dec 2026), with the decisions made while building steps 1 and 2.

## Summary

The warehouse assistant becomes a small multi-agent system that goes from
demand forecast to an approved purchase order. Work starts from chat or a
manual planner run; there is no scheduled job.

- **Scope:** forecast → replenishment plan → policy review → human approval →
  purchase order. Production planning is out.
- **Agents:** orchestrator (chat), replenishment planner, order review agent,
  and later a forecasting agent.
- **No MCP:** tools are plain Python functions, grouped by permission
  (read, write).
- **Numbers come from code:** forecasts, order quantities, order values and
  required approvers are calculated in `app/domain/`, never by the LLM.
- **Only a human approves orders**, through an endpoint, not through chat.
- **No frontend yet:** test with FastAPI's `/docs` page.

## Changes from the original plan

| Original plan | Now | Why |
|---|---|---|
| Reorder point calculated: ROP = d̄·L + SS, SS = 1.65·σ·√L | **Reorder point and safety stock are fixed values per product**, set by hand | The statistics (σ, backtest, service level) made the model hard to follow and explain; the focus is agents. Calculating them is a possible later improvement. |
| `products.reorder_threshold` | Replaced by `reorder_point` + `safety_stock` | Same idea, clearer names; safety stock is now an explicit value |
| `forecasts`: sku, date, quantity, model, created_at | As planned | — |
| `purchase_orders`: status + review_notes | Also `unit_price`, `total_value`, `required_approver`, `created_by`, `decided_by`, `decided_at`, `reject_reason` | Needed for the approval endpoints and the policy rules |
| — | `suppliers.status` (approved / trial / probation), `suppliers.review_period_days` | The policy limits for trial/probation suppliers can be enforced in code; the review period is part of the order quantity |
| Four agents built together | Orchestrator + planner + reviewer first (step 3), forecasting agent after | Smaller first multi-agent version; the forecasting agent is now judgement only |
| Orchestrator hands work to the other agents | The orchestrator has **no write permission**. Orders go through one workflow tool, `plan_orders`: planner → reviewer once per draft → code saves the notes | The LLM decides *whether* to order; code decides *how*, so the review can never be skipped |
| Three permission groups: read, policy, write | **Two: read and write** (policy search is a read) | A permission says what can go wrong; only writing is risky |
| Own harness (implied) | Own agent harness in `app/harness/` (step 3): tools with permissions, loop, memory, `Agent` class, events, shared token budget. LangChain is removed at the end of step 3 | Build the data and rules first (step 2), so the harness has real work to run; built by hand to learn how agents work |
| — | Logging and tracing of every agent run: harness events + `LogListener`, run ids and parent run ids (`app/harness/events.py`, `app/observability/`) | See each LLM call and tool call, and follow one request through every agent. No external tracing service (Langfuse dropped) |

## Ordering logic

Every number here comes from code (`app/domain/`, run by
`app/services/replenishment.py`). Agents explain and draft; they never
calculate.

### Inputs

| Value | Source | Changes? |
|---|---|---|
| Stock on hand | `products.quantity` | with stock movements |
| Reorder point | `products.reorder_point`, set by hand | fixed |
| Safety stock | `products.safety_stock`, set by hand | fixed |
| Lead time | `suppliers.lead_time_days` | fixed |
| Review period | `suppliers.review_period_days` (how often stock is checked) | fixed |
| Minimum order quantity | `suppliers.min_order_qty` | fixed |
| Forecast | `sales_history` → weekday moving average | **the only dynamic number** |

### Forecast

The forecast for a future day is the average of the **last 8 same weekdays**:
a Monday is forecast from the last 8 Mondays, a Tuesday from the last 8
Tuesdays, and so on. This keeps the weekly pattern (busy weekdays, quiet
weekends). It needs the last 8 weeks (56 days) of sales; missing days count
as 0 sold. `python -m scripts.update_forecasts` saves the next 28 days per
product.

### The rules

```
1. On hand          products.quantity
2. On order         draft orders + approved orders younger than the lead time
                    (older approved orders are assumed delivered; rejected never count)
3. Order needed?    on hand + on order < reorder point
4. Horizon          lead time + review period   (the order must last until the
                                                 next order can arrive)
5. Forecast         sum of the daily forecasts over the horizon
6. Quantity         forecast + safety stock − on hand − on order
7. Minimum          at least the supplier's minimum order quantity (0 if step 3 says no)
8. Value            quantity × unit price
9. Approver         ≤ EUR 1,000 none · ≤ EUR 5,000 Warehouse Manager · above: Operations Director
10. Supplier limit  trial: max EUR 2,500 per order · probation: max EUR 1,000
```

A sensible reorder point is the demand during the lead time plus the safety
stock (e.g. 2.5/day × 5 days + 20 ≈ 33). Then, when demand matches the
forecast, stock never falls below the safety stock; on a busy week the safety
stock is what prevents running out.

### Worked example

2.5 sold per day, lead time 5 days, review period 7 days, minimum order 10,
safety stock 20, reorder point 33. Horizon 12 days → forecast 30.

| On hand | On order | Order needed? | Quantity |
|---|---|---|---|
| 40 | 0 | 40 ≥ 33 → no | 0 |
| 25 | 0 | 25 < 33 → yes | 30 + 20 − 25 = **25** |
| 25 | 20 (draft) | 45 ≥ 33 → no | 0 (already covered) |
| 32 | 0 | 32 < 33 → yes | 30 + 20 − 32 = **18** (≥ 10) |

### Demo data today

| Product | Stock | Reorder point | Safety stock | Order now | EUR | Approver |
|---|---|---|---|---|---|---|
| Euro pallets | 15 | 35 | 10 | 37 | 462.50 | none |
| Boxes | 40 | 120 | 20 | 225 | 270.00 | none |
| Hi-vis vests | 8 | 16 | 6 | 30 (needs ~18, supplier minimum 30) | 207.00 | none |
| Packing tape | 120 | 105 | 20 | — | | |
| Gloves | 200 | 90 | 15 | — | | |

## Agents

```
User ─▶ Orchestrator (chat, memory)          READ + plan_orders
              │ calls the tool plan_orders when the user asks to order
              ▼
        plan_orders (workflow: fixed steps in code, no LLM of its own)
              ├─▶ Planner   READ + WRITE  → get_replenishment_plan → create_purchase_order (drafts)
              ├─▶ Reviewer  READ          → once per draft: search_procurement_policy → OK / CONCERN
              └─▶ code saves the notes as review_notes
              ▼
        drafts + notes back to the orchestrator → answer
                                   ↓
                     Person approves (endpoint, step 4)
```

| Agent | Tools | Memory | Job |
|---|---|---|---|
| Orchestrator (`app/agents/orchestrator.py`) | read + the `plan_orders` tool | last 5 questions | Talks to the user; answers from the read tools, or calls `plan_orders` when asked to order. Cannot create orders itself |
| Replenishment planner (`app/agents/planner.py`) | read, write (drafts only) | none | Gets the plan, creates exactly the drafts it suggests, explains what was skipped and why |
| Order review (`app/agents/reviewer.py`) | read | none | Checks one draft against the policy text, answers OK or CONCERN with citations. Cannot write; the workflow code saves its notes as `review_notes` |
| Forecasting (later) | read | | Judgement on the forecast: trends, uncertainty, "the reorder point may be too low"; changes nothing |

How they work together (`app/agents/workflows.py`, `app/harness/context.py`):

- **Agent as a tool:** to the orchestrator, the whole workflow is one tool.
- **Context isolation:** the planner gets a one-line brief, the reviewer only
  the facts of one draft -- never the chat history.
- **Facts from tool results:** the workflow takes the drafts from the
  planner's `create_purchase_order` results, not from its text.
- **One token budget per request** (50,000), shared by all agents.
- **Trace tree:** each sub-agent run carries the orchestrator's run id as
  its parent, so the logs show one request through every agent.
- **No recursion:** only the orchestrator gets `plan_orders`, so agents cannot
  call agents endlessly.

A live run ("Order what we need") used about 17,000 tokens and 17 seconds in
total: orchestrator 3.5k, planner 5.8k, three reviews 2.7k each.

No agent can approve an order.

## Data

| Table | Contents |
|---|---|
| `sales_history` | sale_date, sku, quantity — one row per product per day (12 months, generated) |
| `forecasts` | sku, forecast_date, quantity, model, created_at |
| `products` | + `reorder_point`, `safety_stock` (fixed per product) |
| `suppliers` | + `status` (approved / trial / probation), `review_period_days` |
| `purchase_orders` | status draft / approved / rejected; `unit_price`, `total_value`, `required_approver`, `review_notes`, `created_by`, `decided_by`, `decided_at`, `reject_reason`. The database enforces: decided orders have `decided_at`, rejected orders have a reason. |

## API endpoints

| Endpoint | Purpose | Status |
|---|---|---|
| `POST /chat` | Orchestrator agent (also runs `plan_orders`) | done |
| `/documents` | Policy PDFs for RAG | done |
| `POST /planner/run` | Update forecasts, run the planner on demand | step 4 |
| `GET /purchase-orders?status=draft` | Approval inbox | step 4 |
| `POST /purchase-orders/{id}/approve` | The only path to a real order | step 4 |
| `POST /purchase-orders/{id}/reject` | Reject with a reason | step 4 |
| `GET /forecasts/{sku}` | Forecast for one SKU | step 4 (the chat tool `get_demand_forecast` exists) |
| `POST /sales/upload` | Upload sales (CSV), then update forecasts | step 4 |

## Steps

| Step | Contents | Status |
|---|---|---|
| 1 | Remove MCP; tools as plain functions grouped by permission; `types.py` per folder; logging of every agent turn | **done** (merged) |
| 2 | Sales history, forecasts, order workflow tables; ordering rules in `app/domain/` with tests; forecast tool | **done** (merged) |
| 3 | Own agent harness: tool permissions per agent, agent loop, memory, step and token limits, tracing; orchestrator moved onto it; **planner + review agents and the `plan_orders` workflow** | **in progress** (branch `step3-harness`): all done except removing LangChain |
| 4 | Planner and approval endpoints, sales upload, user roles for approval | |
| 5 | Forecasting agent | |
| 6 | Deploy | |

## Open questions

| Question | Answer |
|---|---|
| Real or generated sales history, how many months? | **Generated, 12 months** (decided). Real data can replace it via the upload. |
| Which approval limits can be enforced in code? | **Approval limits by value and the trial/probation supplier limits** (done). Emergency purchases and order splitting need judgement: review agent. |
| Same LLM for every agent, or a stronger one for review? | open |
| Who may approve: accounts and roles? | open — needed for the approve endpoint (step 4) |
| Products with little or no sales history? | open — not ordered today; options: manual reorder point only, or flag for a person |
| Hosting platform for deploy? | open |
