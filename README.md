# Gemini Agent Prototype: AI Front Desk

A working agentic AI prototype built on Google Gemini function calling. The demo scenario is an AI front-desk agent for a fictional hotel in Pokhara, but the architecture works for any business: swap one scenario file to change the data and tools.

**What it shows**

- **Agent loop with real tool use.** Gemini decides which tools to call, in what order, with what arguments. The app runs them and feeds the results back until the model gives a final answer. Multi-step chains work (check availability → quote → book).
- **Human-in-the-loop.** Risky actions (bookings) are never executed by the model. They become approval cards that staff approve or reject.
- **Full trace.** Every request shows each tool call, its arguments, results, errors and timing in the UI.
- **Guardrails.** Step budget per request, tool errors returned as data so the model can recover, input length limits, prompt-injection instructions, date and email validation.
- **Evaluation suite.** 10 scripted test conversations check tool choice, facts in the answer and that nothing is booked without approval.
- **Offline demo mode.** Without an API key the app runs a rule-based planner with the same interface, so the UI, tests and CI work anywhere.

## Architecture

```mermaid
flowchart LR
  UI[Browser UI<br/>chat + trace + approvals] -->|POST /api/chat| API[FastAPI]
  API --> AG[Agent loop<br/>max steps, approval gate]
  AG -->|contents + tool declarations| GM[Gemini API<br/>function calling]
  GM -->|function_call| AG
  AG -->|execute| T[Tools<br/>search_knowledge, check_availability,<br/>get_quote, create_booking*, create_support_ticket]
  T --> D[(Data store<br/>in-memory demo)]
  AG -->|*approval required| Q[Pending actions]
  UI -->|POST /api/actions/id| Q
```

| File | Purpose |
|---|---|
| `app/agent.py` | Agent loop, trace, step budget, human approval |
| `app/providers.py` | `GeminiProvider` (manual function calling; preserves thought signatures) and `DemoProvider` (offline) |
| `app/tools.py` | Tool registry: declarations, execution, approval flag |
| `app/scenario_hotel.py` | Scenario: system prompt, data store, five tools |
| `app/main.py` | API and static UI |
| `static/index.html` | Single-page demo UI |
| `evals/` | Evaluation cases and runner |
| `tests/` | Unit and API tests |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                     # add your GEMINI_API_KEY
export $(grep -v '^#' .env | xargs)                      # or set the variables another way
uvicorn app.main:app --reload
```

Open http://localhost:8000. Without a key, the header shows **Demo mode**; with a key it shows **Live · model name**.

```bash
pytest -q                      # 15 tests
python -m evals.run_evals      # evaluation suite (live Gemini if a key is set)
```

## Deploy (Render, free tier)

1. Push this folder to a GitHub repository.
2. On render.com: **New → Blueprint**, select the repo (it reads `render.yaml`).
3. Set `GEMINI_API_KEY` in the service's environment variables.
4. Deploy. The health check is `/api/health`.

Any Docker host works (Railway, Fly.io, Google Cloud Run): `docker build -t agent . && docker run -p 8000:8000 -e GEMINI_API_KEY=... agent`.

## Demo script (2–3 minutes)

1. "Do you have rooms from 2027-02-10 to 2027-02-13 for 2 guests?" → show `check_availability` in the trace.
2. "How much is the Lake View Deluxe for those dates with breakfast?" → availability + `get_quote`, tax breakdown.
3. "Can I bring my dog? And do you do airport pickup?" → `search_knowledge`, grounded answer.
4. "Book the Lake View Deluxe. My name is Asha Gurung, email asha@example.com" → approval card; approve it; show the booking in **Bookings & tickets**.
5. "The hot water in my room is not working, it's urgent" → urgent support ticket.

## Adapting to a new use case

1. Copy `app/scenario_hotel.py` to `app/scenario_<name>.py`.
2. Replace the data, the system prompt and the tools. Mark any irreversible tool with `requires_approval=True`.
3. Import the new `build_registry` and `SYSTEM_PROMPT` in `app/main.py`.
4. Add eval cases for the new scenario.

## Production next steps

Persistent database (Postgres), authentication, rate limiting, streaming responses, retrieval over real documents with embeddings, observability (Langfuse or OpenTelemetry), retries with backoff for the model API, and integrations (CRM, email, WhatsApp, calendars).

## Notes

- The hotel, its prices and policies are fictional.
- `GEMINI_MODEL` defaults to `gemini-3.8-flash`; set any Gemini model that supports function calling.
- Demo-mode eval results only confirm the harness works. Run the evals with a real key to measure the model.
