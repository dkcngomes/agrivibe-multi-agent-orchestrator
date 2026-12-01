<!--
Project: AgriVibe MCP Multi-Agent Orchestration
Maintained by: D.K.C.N Gomes
-->

# AgriVibe Backend

AgriVibe is a FastAPI backend for a farm advisory app in Sri Lanka. A chat orchestrator routes each farmer's message to specialist agents for farm knowledge, satellite field context, weather, and recommendations. Field context and weather come from a separate FieldSat MCP server. The knowledge agent retrieves evidence from indexed PDFs in Pinecone and returns cited findings.

Chat threads, turns, specialist findings, and long-term farmer field memory are stored in PostgreSQL. The orchestrator's conversation state is persisted with LangGraph's PostgreSQL checkpointer and store.

## Requirements

- Python 3.12 or later
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI API key
- A Pinecone API key and an account with hosted reranking enabled if using the default reranker
- A PostgreSQL database (a Neon database works; use its **direct** connection string, not a transaction-pooler URL)
- The FieldSat MCP server, available from the companion `agrivibe-mcp-server` project

## Configure

Install dependencies and create a local environment file:

```bash
uv sync
cp .env.example .env
```

On Windows PowerShell, use `Copy-Item .env.example .env` instead of `cp` if needed. Set these required values in `.env`:

```dotenv
OPENAI_API_KEY=your-openai-api-key
PINECONE_API_KEY=your-pinecone-api-key
DATABASE_URL=postgresql://user:password@host/database?sslmode=require
```

The app creates the Pinecone index (if missing), its PostgreSQL tables, and LangGraph's PostgreSQL tables at startup. The default Pinecone index is `fieldoracle`, configured for `text-embedding-3-small` with 1536 dimensions.

The app serves the farmer configured by `FARMER_ID` and `FARMER_NAME` (defaults: `frm_7f3a9c2e` and `Gamarala`). `/me` returns this identity. Authentication is not wired in yet; identity is server-side and is not accepted in chat request bodies.

### Optional settings

The defaults are listed in `.env.example`. Common settings include:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CHAT_MODEL` | `openai:gpt-5.6-luna` | Chat model used by the agents |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embeddings used for PDF indexing and retrieval |
| `PINECONE_INDEX` | `fieldoracle` | Vector index name |
| `FIELDSAT_URL` | `http://127.0.0.1:8001/mcp` | FieldSat Streamable HTTP MCP endpoint |
| `RERANKER` | `pinecone` | Set to `none` to disable hosted cross-encoder reranking |
| `RERANK_MODEL` | `bge-reranker-v2-m3` | Pinecone hosted rerank model |
| `RERANK_CANDIDATES` | `20` | Vector results to pass to the reranker |
| `SEARCH_K` | `4` | Best results retained after reranking |
| `CORS_ORIGINS` | `http://localhost:3000` | JSON list of browser origins allowed to call the API |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | unset | Set both to enable tracing |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | Langfuse host for your project region |

## Run locally

Start FieldSat in a separate terminal from the companion server project:

```bash
uv run fieldsat --demo --transport http --port 8001
```

Then start AgriVibe from this repository:

```bash
uv run fastapi dev
```

The API is at <http://127.0.0.1:8000>. Interactive API docs are at <http://127.0.0.1:8000/docs>; the health check is <http://127.0.0.1:8000/health>.

## Run with Docker Compose

The supplied `docker-compose.yml` builds the backend and a demo FieldSat service. Its FieldSat build context expects the companion repository at `../agrivibe-mcp-server`. Create `.env` as described above, then run:

```bash
docker compose up --build
```

The API is published on `127.0.0.1:8000`. The backend container uses the Compose service name for `FIELDSAT_URL` automatically.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health check |
| `GET` | `/me` | Farmer identity configured for this deployment |
| `POST` | `/documents` | Upload and index a PDF; multipart fields: `file`, `category` |
| `POST` | `/search` | Search indexed passages without invoking a chat model |
| `POST` | `/chat` | Send a message to the orchestrator and its specialists |
| `GET` | `/threads` | List the farmer's conversations, newest first |
| `GET` | `/threads/{thread_id}` | Read a conversation and its saved turns/evidence |
| `DELETE` | `/threads/{thread_id}` | Delete a conversation and its persisted agent state |

Document categories are `cultivation_guide`, `policy`, and `farm_record`. PDF text is extracted page by page, split into overlapping chunks, embedded, and upserted to Pinecone. Re-uploading the same filename and content reuses the same chunk IDs.

Search uses vector retrieval followed by hosted reranking by default. The `rerank` request field can disable reranking for a search. Configure `RERANKER=none` to disable it globally.

### Index sample PDFs

From the repository root:

```bash
curl -X POST http://127.0.0.1:8000/documents -F "file=@samples/paddy_cultivation_guide.pdf" -F "category=cultivation_guide"
curl -X POST http://127.0.0.1:8000/documents -F "file=@samples/fertiliser_subsidy_circular_2026.pdf" -F "category=policy"
curl -X POST http://127.0.0.1:8000/documents -F "file=@samples/minneriya_field_records_2026.pdf" -F "category=farm_record"
```

Search the indexed passages:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"subsidy claim deadline","category":"policy"}'
```

On Windows, use `curl.exe` in PowerShell or submit the requests from `/docs`.

### Chat

Start a conversation by omitting `thread_id`:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Is my Minneriya paddy field stressed?"}'
```

The response includes a `thread_id`, `answer`, `tools_called`, current `requirements`, and specialist `findings`. Findings include structured field/weather data and, for knowledge results, cited sources with passage text. Send the returned ID with a follow-up:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Should I spray fungicide this week?","thread_id":"<thread-id>"}'
```

The server checks that the thread belongs to the configured farmer. `/threads` lets a frontend restore saved conversations; deleting a thread removes its saved turns and LangGraph checkpoint state.

## Architecture

The project uses a layered layout under `src/agrivibe/`:

- `api/` defines HTTP routes.
- `service/` handles indexing, search, chat, and persisted thread history.
- `agents/` contains FieldOracle and the weather, farm-context, advisory, and orchestrator agents.
- `core/` provides model, MCP, tracing, and PostgreSQL integrations.
- `db/` provides the Pinecone vector store.
- `models/` defines API request and response schemas.

FieldOracle embeds and indexes PDF passages, retrieves a shortlist from Pinecone, and optionally reranks it with Pinecone's hosted cross-encoder. The orchestrator selects specialists based on the question; the Weather and Farm Context agents call FieldSat tools over MCP. The Advisory Agent composes a recommendation from specialist findings. Langfuse tracing is optional.

## Development

Run the test suite with:

```bash
uv run pytest
```

Most tests use fakes and do not need API keys. Thread and chat persistence tests require a PostgreSQL database; set `TEST_DATABASE_URL` to an empty test database to run them. Those tests clear the test database's AgriVibe farmer rows.

# Startup : uv run fastapi dev