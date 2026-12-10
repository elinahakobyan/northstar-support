# Northstar Support

Northstar Support is a local customer support demo for a fictional online store. Customers submit tickets, a model prepares a response using company policies and authorized order data, and an operator reviews the draft before a customer can see it. The sample customers, orders, and policies are synthetic.

The main workflow is in English. This is a portfolio project, not a service for real customer data.

## What works

- Customer and operator API routes use separate bearer keys. Customers can see only their own tickets and orders.
- LangGraph runs ticket analysis, tool selection, policy retrieval, draft generation, and validation. A model can call only four declared tools: authorized order lookup, order status, knowledge-base search, and escalation.
- Order calls go through a local MCP server over stdio. Queries are scoped to the customer ID supplied by the authenticated API.
- Policies are embedded with EmbeddingGemma and searched in Qdrant Local. Ticket and review data are stored in SQLite.
- Operators can filter tickets, inspect sources and tool results, edit a draft, and approve, reject, or escalate. Only an approved response appears in the customer view.
- The React and TypeScript frontend has separate customer and operator views.

The model runs locally through Ollama by default (`qwen3.5:2b` for chat and `embeddinggemma` for embeddings). The backend uses Python 3.12, FastAPI, Pydantic, the OpenAI-compatible SDK, LangGraph, MCP, SQLite, and Qdrant Local. Dependencies are locked with `uv.lock` and `frontend/package-lock.json`.

## Architecture

```mermaid
flowchart LR
  UI[React customer and operator views] --> API[FastAPI]
  API --> DB[(SQLite tickets and orders)]
  API --> G[LangGraph workflow]
  G --> O[Ollama]
  G --> Q[Qdrant Local policies]
  G --> C[MCP stdio client]
  C --> S[MCP order tools]
  S --> DB
```

The API owns authentication and review decisions. The graph prepares a draft and ends; operator approval happens in an API route, not in a graph node. Nothing sends email or automatically publishes a draft.

## Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/), Node 22.12+ with npm 10+, and [Ollama](https://ollama.com/).

1. Start Ollama, then install dependencies and pull the models:

   ```sh
   uv sync
   ollama pull qwen3.5:2b
   ollama pull embeddinggemma
   cd frontend && npm ci && cd ..
   ```

2. Set the keys in the shell where the API will run. `.env.example` lists all supported settings; its placeholder keys are not usable credentials.

   ```sh
   export SUPPORT_OPERATOR_KEY="$(openssl rand -hex 24)"
   export ANNA_KEY="$(openssl rand -hex 24)"
   export DAVID_KEY="$(openssl rand -hex 24)"
   export SUPPORT_CUSTOMER_KEYS_JSON="$(uv run python -c 'import json, os; print(json.dumps({os.environ["ANNA_KEY"]: "anna", os.environ["DAVID_KEY"]: "david"}))')"
   ```

   Keep these keys private. The API reads them from environment variables, and the UI keeps the entered key in memory for the current page.

3. Initialize the local data and ingest the bundled policies:

   ```sh
   uv run python -c 'from ai_support_assistant.database import init_db; init_db()'
   uv run python -m ai_support_assistant.ingestion
   ```

4. Start the API and frontend in separate terminals:

   ```sh
   uv run uvicorn ai_support_assistant.api:app --host 127.0.0.1 --port 8000
   ```

   ```sh
   cd frontend && npm run dev
   ```

Open `http://127.0.0.1:5173`. Use `$ANNA_KEY` in Customer mode and `$SUPPORT_OPERATOR_KEY` in Operator mode. API documentation is at `http://127.0.0.1:8000/docs`.

For example, after starting the API:

```sh
curl -X POST http://127.0.0.1:8000/customer/tickets \
  -H "Authorization: Bearer $ANNA_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"message":"Where is order 15482?"}'
```

The API call waits for local inference, so it can take tens of seconds on a CPU. To keep a new demo separate from existing data, set `SUPPORT_DB_PATH` and `SUPPORT_VECTOR_PATH` to writable directories before initialization and ingestion.

## Tests and evaluation

Run backend tests with a separate vector path when the API is running. Qdrant Local locks its storage directory, so the test process cannot share the API's path.

```sh
SUPPORT_VECTOR_PATH="$(mktemp -d)/qdrant" uv run pytest -q
cd frontend && npm run build
```

The test suite covers API access rules, review state changes, tool argument validation, and several failure paths; it mocks model calls. For the local evaluation scripts, first ingest policies and start Ollama:

```sh
uv run python eval/run.py --mode offline
uv run python eval/run.py --mode retrieval
uv run python eval/run.py --mode answers
```

In the December 2026 local checks, 14 isolated backend tests and the production frontend build passed. A real-model HTTP scenario went from customer submission through MCP order lookup and policy retrieval to operator-edited approval and customer visibility; rejection and persistence after an API restart were also checked. Five labeled retrieval queries had Hit Rate@3 and MRR of 1.0. The seven-case answer comparison in `eval/results-final-2026-12-09.jsonl` uses simple keyword and abstention proxies, **not** independently labeled answer accuracy or faithfulness. The dataset is too small for a general quality claim.

## Limits and deployment

Static bearer keys, local SQLite and Qdrant storage, and synchronous inference make this a single-machine demonstration. There is no rate limiting, review audit history, backup procedure, or production identity system. Prompt and output checks reduce some unsafe responses but do not establish reliable grounding; operator approval is required. Russian and Armenian experiments are outside the supported English workflow. Reranking and cross-encoder models are not implemented.

The Dockerfile packages the API only and has not been built or run in this project audit. A container needs a persistent `/data` mount, ingested policies, configured keys, and access to an Ollama server; `localhost` inside a container is not the host machine. The frontend build and API origins also need configuration before remote hosting. Do not use the demo keys or synthetic setup as a production security design.
