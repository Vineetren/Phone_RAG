# Mobile Phone RAG Assistant

A Retrieval-Augmented Generation (RAG) system that recommends phones based on natural language queries, with built-in guardrails to block off-topic questions and specific brands.

## Features

- **RAG pipeline** — embeds phone data into pgvector and retrieves the most relevant phones per query
- **Tool use** — LLM calls a `get_phones` tool with optional price constraints, enabling accurate price-range filtering in a single LLM call
- **Conversation history** — multi-turn chat with full context, including tool interactions
- **Two-layer guardrails** — semantic + brand check pre-LLM, with BLOCKED sentinel fallback post-LLM
- **Config-driven** — blocked brands managed in `blocked_phones.json`, no code changes needed

## Project Structure

```
Mobile_RAG/
├── api.py               # FastAPI entry point — POST /ask
├── rag.py               # RAG pipeline, tool use, LLM calls
├── guardrails.py        # Pre-LLM off-topic and brand blocking
├── history.py           # Conversation history management
├── ingest.py            # Embed and store phones in pgvector
├── blocked_phones.json  # Blocked brands configuration
├── .env.example         # Format of API keys
└── requirements.txt     # Dependencies
```

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Configure environment**
```bash
# .env
OPENROUTER_API_KEY=your-openrouter-api-key-here
DATABASE_URL=your-postgres-connection-string-here
```

**3. Ingest phone data**
```bash
python ingest.py
```

**4. Run the API**
```bash
uvicorn api:app --reload
```

## Usage

Send a `POST` request to `http://localhost:8000/ask`:

```json
{ "message": "suggest a phone between 15k-20k" }
```

Response:
```json
{ "response": "Based on your budget of ₹15,000–₹20,000, I recommend..." }
```

## Configuration

### Adding or removing blocked brands
Edit `blocked_phones.json`:
```json
{
  "blocked_brands": ["Samsung", "Apple", "Huawei"]
}
```

### Adding more phones
Add entries to `phones.json` and re-run `ingest.py`.

## Design Decisions

| Decision | Reason |
|---|---|
| pgvector + PostgreSQL | Vector search co-located with relational data, no extra infrastructure |
| `all-MiniLM-L6-v2` (local) | No API call needed for embeddings, fast and cost-free |
| `meta-llama/llama-3-8b-instruct` via OpenRouter | Fast and cheap for recommendation tasks |
| Tool use for retrieval | LLM extracts price constraints and calls DB in one pass — no separate extraction call |
| Two-layer guardrails | Semantic + brand check blocks requests pre-LLM; BLOCKED sentinels catch edge cases post-LLM |
| Blocked brands in `blocked_phones.json` | Separates config from code, easy to update without redeployment |

## How to Scale to Production

- Add a **FastAPI** layer to expose `/ask` as a REST endpoint
- Move `blocked_phones.json` → a database table for dynamic rule updates without restart
- Add **streaming** responses for better UX
- Replace in-memory history with a **persistent session store** (Redis, DB) for multi-user support
