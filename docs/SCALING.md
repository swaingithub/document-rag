# Scaling Plan

## Current shape
- One Streamlit process, one user, in-memory BM25 index.
- Chunks/chat/theme persisted to `rag_store.json`; embeddings (if enabled) would be per-session.
- Works well for a few thousand chunks and a single user.

## Target shape (100 users, ~10k documents)
```
Browser ──► Streamlit/React UI replicas (stateless)
              │
              ▼
        API gateway + auth + per-user rate limit
              │
      ┌───────┴────────┐
      ▼                ▼
  Query service     Ingestion queue (Redis/RQ/Celery)
      │                │
      ├─ BM25/vector store (pgvector / Qdrant / Chroma server)
      ├─ metadata DB (Postgres: documents, chunks, users, chats)
      ├─ cache (Redis: rewrites, embeddings, query results)
      └─ LLM provider (per-user key or platform key)
              │
        Object storage (S3: uploaded PDFs/DOCX)
              │
        Observability (OpenTelemetry → traces/metrics/logs)
```

## Query path
1. Auth + rate limit per user.
2. Load the user's document index handle.
3. Rewrite (cached; fast-path for self-contained questions).
4. Hybrid retrieval: BM25 + vector search, fused with RRF, reranked.
5. Stream the grounded answer; record latency/tokens/errors.

## Ingestion path
1. Upload to object storage, enqueue a job.
2. Worker extracts → chunks → embeddings → upserts into the vector store.
3. Metadata rows track status, page/section, URL, content hash.
4. Re-index only changed documents (content hash), delete removed ones.

## Storage choices
- **Vector store**: pgvector if you already run Postgres; Qdrant for a dedicated ANN service.
- **Metadata/chat**: Postgres (replace `rag_store.json`).
- **Files**: S3-compatible object storage.
- **Queue/cache**: Redis.

## Safety
- SSRF guard + egress allowlist for URL ingestion.
- Per-user quotas and page caps; robots.txt respected.
- Secrets from the platform's secret manager (never the repo).
- PII/data-retention policy; provider data-use settings documented.

## Migration order
1. Move state to Postgres + object storage.
2. Add auth and per-user rate limits.
3. Put crawling/embedding on a queue.
4. Add a vector store and hybrid retrieval.
5. Add tracing/metrics and load-test.

## SLOs to track
- p95 answer latency
- retrieval Hit@k / MRR
- error rate per provider
- tokens and cost per answer
- ingestion throughput and failure rate
