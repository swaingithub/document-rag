# Lightweight Document Q&A (RAG)

[![tests](https://github.com/swaingithub/document-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/swaingithub/document-rag/actions/workflows/tests.yml)

Zero-cost, low-load document question-answering app. Upload PDF/DOCX/TXT files, ask questions in plain English, and get grounded answers with inline `[Filename, Page X]` citations — all running locally with no GPU, no PyTorch, and no local model downloads.

**Live app:** https://document-rag-app.streamlit.app/

## Stack

| Layer | Tech | Role |
|---|---|---|
| UI | Streamlit | Dark chat UI, live streaming, source cards, copy answer |
| Extraction | `pypdf`, `python-docx`, `openpyxl`, optional OCR | PDF page-by-page text, DOCX paragraphs/tables, plain TXT, CSV/TSV/XLSX rows labelled by column header, scanned PDF pages/images via optional RapidOCR |
| Web ingestion | stdlib `urllib` + `HTMLParser` | Fetch docs URLs, crawl same-path pages, section-aware chunks, SSRF guard, robots.txt |
| Chunking | Custom word splitter | 350 words per chunk, 60-word overlap; tracks `filename`, `page`, `chunk_id`, `url`, `section` |
| Retrieval | NumPy BM25 | Okapi BM25 + Multi-Query BM25 + RRF + optional dense hybrid (embeddings) + lexical reranker |
| Generation | OpenAI-compatible API | Works with OpenRouter, OpenAI, Groq, Together, DeepSeek, Mistral, Ollama, LM Studio, or any compatible endpoint |
| Query Intelligence | Configured LLM | Typo normalization, follow-up/pronoun resolution, intent routing (`metadata` / `summary` / `qa`) |
| Math rendering | Streamlit KaTeX | LaTeX is normalized (`\[..\]`, `[..]`, bare environments) and rendered properly |

## Features

- **Any model provider**: pick OpenRouter, OpenAI, Groq, Together, DeepSeek, Mistral, xAI, Fireworks, Cerebras, local Ollama/LM Studio, or enter a custom base URL. Anthropic (Claude) and Google Gemini — not OpenAI-compatible — connect through **LangChain** (`pip install -r requirements-langchain.txt`, optional; chat, query rewriting, and Gemini embeddings all go through it)
- **Privacy safeguards (client-side)**: prompts sent to OpenRouter carry `data_collection=deny` by default so providers that train on prompts are excluded (toggle in the sidebar; some models may become unavailable); obvious secrets (API keys, tokens, `password=...`, private keys) are redacted from document text *before* it is sent to any model or embedding provider — stored documents are unchanged; selecting a `:free` model shows a warning that its host may log/train on chunks. For fully private documents use a local Ollama/LM Studio model — nothing leaves the machine
- **Session persistence**: indexed chunks, chat history and theme are saved to `rag_store.json` and restored after a reload
- **Multi-file upload**: PDF, DOCX, TXT, CSV, TSV, XLSX, PNG/JPG/WEBP — indexed with deduplication. Spreadsheets are indexed row by row (`Row 2: Name=Alice | Amount=500`) with the header repeated on every page and the sheet name in the text; saved values are used, not formulas, and legacy `.xls` is not supported
- **Optional OCR for scanned documents**: with `requirements-ocr.txt` installed, PDF pages without a text layer and uploaded images are OCR'd automatically (RapidOCR models ship in the wheel — no Tesseract binary, no downloads). Without it, a scanned-only PDF is rejected with install instructions and a mixed PDF keeps its text pages
- **Optional login & roles**: copy `.streamlit/users.toml.example` to `.streamlit/users.toml` (gitignored) to require sign-in; `admin` can do everything, `member` can ask/index/embed, `viewer` can only ask. No users file = no-login shared workspace (see below). All signed-in users share one workspace — this is action permission, not per-document ACL
- **Optional Google Drive sync**: with `requirements-drive.txt` installed, sync a whole Drive folder (subfolders included, Google Docs/Sheets/Slides exported to TXT/CSV/PDF) using a read-only service account — no per-user OAuth flow. Re-syncing deduplicates unchanged files
- **Optional SharePoint sync**: sync a Microsoft 365 document-library folder via Microsoft Graph (app-only Azure AD credentials, stdlib-only client — no new dependencies). Subfolders are recursed and re-syncs deduplicate
- **Documentation URLs**: index any public docs page (one per line); crawls up to 12 same-path pages, extracts headings and sections, and shows the source URL under each citation
- **BM25 retrieval**: Top-K lexical search, no embeddings, no model downloads
- **Multi-Query BM25 + RRF**: Query variants fused with Reciprocal Rank Fusion for better recall on conceptual questions
- **Optional dense hybrid**: build embeddings from any OpenAI-compatible embeddings endpoint; dense and BM25 rankings are fused with RRF, then reranked
- **Lexical reranker**: boosts exact phrases, query-term coverage and section/title matches at no model cost
- **Rewrite fast-path**: self-contained first questions skip the rewrite LLM call (one less round-trip, fewer tokens)
- **Retrieval evaluation**: `eval_retrieval.py` reports Hit@k and MRR on your own question set
- **Intent routing**: `metadata` (file inventory, page counts), `summary` (opening + sampled chunks), `qa` (targeted questions)
- **Strict grounding**: Answers only from retrieved chunks; the exact fallback sentence is enforced when the model refuses
- **Inline citations**: `[Filename, Page X]` styled as monospace badges after every claim
- **Source cards**: retrieved chunks with filename, page badge, source URL/section, and retrieval score
- **Live activity line**: shows rewrite → retrieval → fusion → generation, then clears as the answer streams
- **Follow-up awareness**: Query rewriter resolves pronouns and references across chat turns
- **Answer style**: direct lead sentence, scannable bullets, tables for comparisons, at most 2-3 headings
- **Copy answer**: one-click copy of the latest response
- **Light/dark theme**: sidebar toggle with a full light palette
- **Long-answer reader**: long answers scroll in a fixed-height area with a sticky Show less / Show more control
- **Clean UI**: sans-serif prose, light-blue accent, compact spacing, hidden Streamlit chrome

## Quick Start

```bash
# 1. Clone
git clone https://github.com/swaingithub/document-rag.git
cd document-rag

# 2. Create virtualenv and install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional, only for scanned PDFs/images: pip install -r requirements-ocr.txt

# 3. Get an API key from your provider
#    OpenRouter (default, free tier): https://openrouter.ai/keys
#    Or use OpenAI, Groq, Together, DeepSeek, Mistral, or a local Ollama/LM Studio.

# 4. Provide the key (env var or .streamlit/secrets.toml)
export OPENROUTER_API_KEY="sk-or-..."

# 5. Run
streamlit run app.py
```

## Model Providers

Choose a provider in the sidebar (or set its environment variable). Any OpenAI-compatible endpoint works.

| Provider | Base URL | Env var | Local |
|---|---|---|---|
| OpenRouter (default) | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | no |
| OpenAI | `https://api.openai.com/v1` | `OPENAI_API_KEY` | no |
| Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | no |
| Together AI | `https://api.together.xyz/v1` | `TOGETHER_API_KEY` | no |
| DeepSeek | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | no |
| Mistral | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` | no |
| xAI | `https://api.x.ai/v1` | `XAI_API_KEY` | no |
| Fireworks AI | `https://api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY` | no |
| Cerebras | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` | no |
| Anthropic (Claude) | via LangChain | `ANTHROPIC_API_KEY` | no |
| Google Gemini | via LangChain | `GOOGLE_API_KEY` | no |
| Ollama | `http://localhost:11434/v1` | none needed | yes |
| LM Studio | `http://localhost:1234/v1` | none needed | yes |
| Custom | your endpoint | `OPENAI_API_KEY` | depends |

On Streamlit Cloud, add the key under **Settings → Secrets**. Locally, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (gitignored) or export the env var.

## Optional login & roles

Generate a password hash with `python auth.py` (interactive prompt; hashes are PBKDF2-HMAC-SHA256, stdlib only), then copy `.streamlit/users.toml.example` to `.streamlit/users.toml` and fill in one `[[users]]` block per person with `username`, `password_hash`, and `role` (`admin` / `member` / `viewer`). With no users file there is no login at all (see the shared-environment section below). Serve login-enabled deployments behind HTTPS or a trusted proxy/VPN — this is a small local/LAN login, not an identity platform, and all signed-in users share the same documents and chat history.

## One shared environment via workspace token (no accounts, use from anywhere)

Deploy **one** instance and share its single link (e.g. the Streamlit Community Cloud URL, or one server/VM your team can reach). With no `.streamlit/users.toml`, visitors need no account: the app asks for a **workspace token** instead. Click **Generate a new token** to create a workspace (the token is shown in the sidebar to copy), or paste an existing token to join it. **Everyone using the same token on any device shares the same documents** — each session adopts other devices' saved changes on its next run (**Refresh shared workspace** forces it), and different tokens are fully separate workspaces, stored per-token under `rag_stores/` on the server (named by a hash of the token). Set the model API key once server-side (Streamlit Cloud → Settings → Secrets, e.g. `OPENROUTER_API_KEY`) so visitors don't each bring a key.

Treat the token like a password: anyone who has it gets full access (index, ask, clear) to that workspace, so share it only with people who should see those documents, and generate a new token to start a fresh/separate workspace. Limits: it is one server/filesystem — running several instances gives each its own workspaces; Streamlit Cloud storage is ephemeral, so stores reset on redeploy/restart (re-sync Drive/SharePoint or re-upload after that); simultaneous edits are last-writer-wins. Enable login (above) instead if you need per-person roles (viewer/member/admin).

## Optional Google Drive sync

`pip install -r requirements-drive.txt`, create a Google Cloud service account key (JSON), share the Drive folder read-only with the service account's email, and save the key at `.streamlit/drive-credentials.json` (gitignored) or point `GOOGLE_SERVICE_ACCOUNT_FILE` at it. Paste the folder ID (from its Drive URL) in the sidebar and click **Sync Drive folder**; subfolders are recursed, unsupported types are skipped, files over 25 MB are reported and skipped, and re-syncs deduplicate. This uses a service account, so it suits a self-hosted server; per-user OAuth is not included.

## Optional SharePoint sync

Register an app in Azure AD (App registrations → client secret), add the Microsoft Graph **application** permission `Sites.Read.All`, and grant admin consent. Set `SHAREPOINT_TENANT_ID`, `SHAREPOINT_CLIENT_ID`, and `SHAREPOINT_CLIENT_SECRET` in the environment or Streamlit secrets (never commit them), then paste a folder URL like `https://<tenant>.sharepoint.com/sites/<site>/<library>/<folder>` in the sidebar and click **Sync SharePoint folder**. Subfolders are recursed, unsupported types are skipped, files over 25 MB are reported and skipped, and re-syncs deduplicate. The Azure app's access is tenant-wide for sites it can read — scope it down with SharePoint site-access policies if your organisation requires that.

## Architecture

```
Upload files → Extract (pypdf / python-docx / TXT / CSV·TSV·XLSX rows) ─┐
Docs URL → Fetch + crawl (urllib) → sections ────────┤
                                                    ↓
                              Chunk (350w / 60w overlap)
     → BM25 Index (NumPy)
     → Query Rewrite (typo fix, pronoun resolution, intent routing)
     → Intent Router:
         metadata → file inventory answer
         summary  → opening + sampled chunks
         qa       → Multi-Query BM25 + RRF fusion → top 6 chunks
     → Configured LLM (OpenAI-compatible) → grounded answer with [Filename, Page X] citations
     → Sources panel + chat history
```

## Example Questions

| Question | Intent | What happens |
|---|---|---|
| "How many pages are in this file?" | `metadata` | File inventory from chunk metadata |
| "Summarize this document" | `summary` | Opening + sampled chunks across the document |
| "How does the Adam optimizer update learning rates?" | `qa` | Multi-Query BM25 + RRF; grounded refusal if not in docs |
| "Explain the second one" (follow-up) | `qa` | Query rewriter resolves "the second one" using chat history |

## Evaluation

Measure retrieval quality without calling an LLM:

```bash
# built-in demo
python eval_retrieval.py --demo

# your documents + questions
python eval_retrieval.py --docs ./docs --questions eval_questions.json --k 4
```

`eval_questions.json`:
```json
[
  {"question": "How many leave days?", "expected_file": "handbook.pdf", "expected_page": 12},
  {"question": "What is the expense limit?", "expected_file": "handbook.pdf"}
]
```

`expected_page` is optional. The script prints per-question hit/rank and a final **Hit@k** and **MRR** summary.

Current result on the included 14-question set (`eval_docs/` + `eval_questions.json`):

```
Hit@4: 1.00   MRR: 1.00
```

This is a small sanity set, not a benchmark. Swapping in your own documents gives a meaningful number.

## Design Decisions

- **BM25 before embeddings** — zero model downloads, deterministic, strong on exact terminology. `rrf_fusion()` is the seam where hybrid retrieval can be added later.
- **Multi-query + RRF** — rank fusion needs no score normalization and is robust across query variants.
- **Chunk sizes** — 350/60 words for files keeps sections coherent; 220/40 for web docs trades context for precision and fewer prompt tokens.
- **Page/section metadata** — every citation stays verifiable, and source cards show the URL and section.
- **Strict grounding** — the prompt forbids outside knowledge, and the app enforces the exact fallback sentence.
- **Intent routing** — metadata and summary questions bypass BM25 because they need structure, not keyword luck.
- **Rewrite fast-path** — self-contained first questions skip the rewrite LLM call.
- **Safety** — public http(s) only, private-IP blocking, redirect validation, `robots.txt`, 2 MB/page, and page caps.
- **Persistence** — local JSON store; credentials are never written.

### Scale plan
For 10k documents and 100 users: move chunks to a vector store (Chroma/pgvector), queue URL crawls, cache rewrites, rate-limit per user, add tracing/metrics, and run the UI stateless behind a shared store.

## Project Layout

```
app.py               Streamlit entrypoint: ingestion, session state, main flow
auth.py              Optional users.toml login + role permissions (stdlib only)
drive.py             Optional Google Drive folder sync (lazy google-api imports)
sharepoint.py        Optional SharePoint sync via Microsoft Graph (stdlib only)
retrieval.py         Chunk model, BM25, RRF fusion, lexical reranker
storage.py           JSON persistence for chunks/chat/theme
llm.py               Providers, prompts, query planning, streaming
ui.py                Theme CSS + reusable UI pieces
text_utils.py        citation formatting + LaTeX normalization (pure)
telemetry.py         stdlib logging + per-session metrics
eval_retrieval.py    Hit@k / MRR evaluation harness
tests/               pytest suite
eval_docs/           sample corpus for evaluation
.github/workflows/   CI
```

Observability: each query is logged to `rag_app.log` (intent, retrieved count, latency, error), and the sidebar shows per-session query/latency/error metrics.

More docs:
- [Scaling plan](docs/SCALING.md)
- [Deployment & recovery](docs/DEPLOYMENT.md)

## Docker

```bash
docker build -t document-rag .
docker run -p 8501:8501 -e OPENROUTER_API_KEY="sk-or-..." document-rag
```

Then open http://localhost:8501.

## Development

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite covers BM25/RRF ranking, chunking and metadata, LaTeX normalization, query fast-path heuristics, URL crawling (SSRF guard, HTML parsing, local server), and state persistence.

## Requirements

- Python 3.10+
- `streamlit`, `openai`, `numpy`, `pypdf`, `python-docx`, `openpyxl`
- An API key for your chosen provider (local Ollama/LM Studio needs none)

## Notes

- URL ingestion works for public, server-rendered documentation pages. JavaScript-only pages, login-gated pages, and paywalls are not supported.
- Indexing a URL respects `robots.txt`, caps each page at 2 MB, and crawls at most 12 same-path pages per URL.

## License

MIT — free to use and modify.
