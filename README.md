# DocuAsk: lightweight document Q&A (RAG)

[![tests](https://github.com/swaingithub/document-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/swaingithub/document-rag/actions/workflows/tests.yml)

Zero-cost, low-load document question-answering app. Upload PDF/DOCX/TXT files, ask questions in plain English, and get grounded answers with inline `[Filename, Page X]` citations — all running locally with no GPU, no PyTorch, and no local model downloads.

**Live app:** https://docuask.up.railway.app

## Stack

| Layer | Tech | Role |
|---|---|---|
| UI | Streamlit | Dark chat UI, live streaming, source cards, copy answer |
| Extraction | `pypdf`, `python-docx`, `openpyxl`, optional OCR | PDF page-by-page text, DOCX paragraphs/tables, plain TXT, CSV/TSV/XLSX rows labelled by column header, scanned PDF pages/images via optional RapidOCR |
| Web ingestion | stdlib `urllib` + `HTMLParser` | Fetch docs URLs, crawl same-path pages, section-aware chunks, SSRF guard, robots.txt |
| Chunking | Custom word splitter | 350 words per chunk, 60-word overlap; tracks `filename`, `page`, `chunk_id`, `url`, `section` |
| Retrieval | NumPy BM25 | Okapi BM25 over many passages, headings from the table of contents, optional search by meaning (embeddings), then only the best sentences |
| Generation | OpenAI-compatible API | Works with OpenRouter, OpenAI, Groq, Together, DeepSeek, Mistral, Ollama, LM Studio, or any compatible endpoint |
| Query Intelligence | Configured LLM | Typo normalization, follow-up/pronoun resolution, intent routing (`metadata` / `summary` / `qa`) |
| Math rendering | Streamlit KaTeX | LaTeX is normalized (`\[..\]`, `[..]`, bare environments) and rendered properly |

## Features

- **Any model provider**: pick OpenRouter, OpenAI, Groq, Together, DeepSeek, Mistral, xAI, Fireworks, Cerebras, local Ollama/LM Studio, or enter a custom base URL. Anthropic (Claude) and Google Gemini — not OpenAI-compatible — connect through **LangChain** (included in `requirements.txt`; chat, query rewriting, and Gemini embeddings all go through it)
- **Privacy safeguards (client-side)**: prompts sent to OpenRouter carry `data_collection=deny` by default so providers that train on prompts are excluded (toggle under AI model; some models may become unavailable); obvious secrets (API keys, tokens, `password=...`, private keys) are redacted from document text *before* it is sent to any model or embedding provider — stored documents are unchanged; selecting a `:free` model shows a warning that its host may log/train on chunks. For fully private documents use a local Ollama/LM Studio model — nothing leaves the machine
- **Encrypted storage**: documents, chats and names are kept in one SQLite database, encrypted with a key that is not stored in it
- **Multi-file upload**: PDF, DOCX, TXT, CSV, TSV, XLSX, PNG/JPG/WEBP — indexed with deduplication. Spreadsheets are indexed row by row (`Row 2: Name=Alice | Amount=500`) with the header repeated on every page and the sheet name in the text; saved values are used, not formulas, and legacy `.xls` is not supported
- **Optional OCR for scanned documents**: with `requirements-ocr.txt` installed, PDF pages without a text layer and uploaded images are OCR'd automatically (RapidOCR models ship in the wheel — no Tesseract binary, no downloads). Without it, a scanned-only PDF is rejected with install instructions and a mixed PDF keeps its text pages
- **Try an example**: the first page opens a made-up rental agreement with questions, without an account or a file
- **Any language**: search works in Hindi, Odia and other Indian scripts, Arabic, Cyrillic, Chinese, Thai and more. A question in another language than the documents is translated for the search, and the answer comes in the language of the question
- **Private mode**: questions go only to AI providers that promise not to train on them, personal details are hidden on the way, and the team can share one key with a daily limit
- **Shared workspaces**: invite people by link as `owner`, `editor` or `viewer`; see who is here, who asked what, and a history of changes. Anyone with its **guest link** can read and ask without an account, if the owner allows it
- **Accounts only where needed**: anyone can start without one. Their documents are saved in their own browser, not on the server. They create an account to share, or to use other devices
- **Clears itself**: chats and documents are deleted after 30 hours, 7, 30 or 90 days, or never. New workspaces start with 30 hours
- **Take your documents along**: **Download as text**, under the files, gives owners and editors the text of every document, for example before it is cleared
- **Google Drive links**: paste links to files or folders. The documents stay in Drive; the app keeps their text and the link, so even a 200 MB PDF takes little space. Sources have an **Open original** link, and changed files can be read again
- **Optional SharePoint sync**: sync a Microsoft 365 document-library folder via Microsoft Graph (app-only Azure AD credentials, stdlib-only client — no new dependencies). Subfolders are recursed and re-syncs deduplicate
- **Documentation URLs**: index any public docs page (one per line); crawls up to 12 same-path pages, extracts headings and sections, and shows the source URL under each citation
- **BM25 retrieval**: Top-K lexical search, no embeddings, no model downloads
- **Best sentences, not whole pages**: a question looks at 30 passages and sends only the sentences that matter, so answers are more accurate and start sooner
- **Optional dense hybrid**: build embeddings from any OpenAI-compatible embeddings endpoint; they are added to the word search with RRF, then reranked
- **Lexical reranker**: boosts exact phrases, query-term coverage and section/title matches at no model cost
- **Rewrite fast-path**: self-contained first questions skip the rewrite LLM call (one less round-trip, fewer tokens)
- **Retrieval evaluation**: `eval_retrieval.py` reports Hit@k and MRR on your own question set
- **Questions are read by a small learned model, not by lists of words**: plan.py trains on the examples in forms.json in half a second, and tells whether someone wants a fact, an explanation, steps, a list, a comparison or an overview. That decides how much text is sent, what the AI is asked to write, and whether the source is searched or shown as a whole. On 74 other questions in English, Hindi and Odia it was right for 88%, and for all 18 about a whole source. To teach it more, add examples.
- **Only what fits**: sentences that match less than about half as well as the best one are not sent. That is 28 to 55% less text with the same results in our tests.
- **A small AI is checked**: counts come from the app, a list may only name parts that exist, numbers must be in the text, and after a wrong "not found" the closest sentences are shown.
- **Strict grounding**: Answers only from retrieved chunks; the exact fallback sentence is enforced when the model refuses
- **Inline citations**: `[Filename, Page X]` styled as monospace badges after every claim
- **Source cards**: retrieved chunks with filename, page badge, source URL/section, and retrieval score
- **Live activity line**: shows rewrite → retrieval → fusion → generation, then clears as the answer streams
- **Follow-up awareness**: Query rewriter resolves pronouns and references across chat turns
- **Answer style**: direct lead sentence, scannable bullets, tables for comparisons, at most 2-3 headings
- **Safe rendering**: HTML and remote images in model answers are shown as text or links, so a malicious document cannot use an answer to leak data
- **Copy answer / Try again**: copy the latest answer, or re-ask a question that failed
- **Light/dark theme**: one stylesheet driven by colour tokens in `ui.py`; both themes are tested for readable contrast
- **Works on phones and tablets**: responsive layout, finger-sized buttons, tables scroll inside themselves
- **Chats**: keep several conversations per workspace; start a new one, reopen or delete old ones without touching documents
- **Manage files**: delete one file, or upload a new version to replace it (Drive, SharePoint and web imports add changed text next to the old, so delete the old file first)
- **Search in chosen files**: limit questions to some files; the answer notes which were searched
- **Safe actions**: deleting anything asks first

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
# Search by meaning (downloads 530 MB once, keeps 100 MB): python meaning.py

# 3. Get an API key from your provider
#    OpenRouter (default, free tier): https://openrouter.ai/keys
#    Or use OpenAI, Groq, Together, DeepSeek, Mistral, or a local Ollama/LM Studio.

# 4. Provide the key (env var or .streamlit/secrets.toml)
export OPENROUTER_API_KEY="sk-or-..."

# 5. Run
streamlit run server.py
```

## Model Providers

Choose a provider under **AI model** (or set its environment variable). Any OpenAI-compatible endpoint works.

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

Each provider's default model is set in `PROVIDERS` in `llm.py` (last checked 2026-12-26). Providers retire models often: if you see "has no model called ...", click **Test connection** under **AI model** to list the models your key can use.

**Choosing a Groq model**: **AI model**, at the top, lists `gpt-oss-120b` (the default), `gpt-oss-20b` and `qwen3.8-27b` with their free daily limit. Each had 200,000 tokens and 100 requests a day in December 2026, shared by everyone on the same Groq account. Groq's other chat models are left out: Prompt Guard and Safeguard check text instead of answering, and `allam-2-7b` can only read about 4,000 tokens at once. The limits are written in `PROVIDERS` in `llm.py`; update them there if your plan changes.

**Saved answers**: when someone asks a clear question again in the same workspace, with the same model and files, the app shows the earlier answer. Nothing is sent and it doesn't count as a question. Any change to the documents ends this, and so does deleting the chat the answer came from. **Get a new answer** asks the model again. Follow-up questions, failed answers and "not found" are never reused, and saved answers are used for 30 days at most.

**Use today**: with a team key, admins see the requests and tokens of each model and the questions of each person, in the menu with their name. The numbers come from the provider's reply where it gives them and are estimated otherwise.

**Speed and failures**: the app asks for low reasoning effort and stops waiting for a silent model after 20 seconds. If a model is retired, rate-limited, slow or returns nothing, it tries another model from the *same provider* where one is configured and says so under the answer. Turn this off with **Switch model if slow or unavailable**. A bad key or a stopped local server is reported straight away.

**Answers** (in the same menu): *Detailed* explains everything the documents say about the question, with headings, lists and tables; *Short* gives the main point and uses fewer tokens.

**Private AI** (AI model > Who writes the answers): a free Qwen3.5 model writes the answers in the visitor's own browser. No question goes to an AI company, there is no daily limit and no key. The server still searches, and still stores documents and chats.

| Model | Download | Memory of the computer (estimate) | In our test of 30 facts and 11 explanations |
|---|---|---|---|
| Light (0.8B) | 0.4 GB | 8 GB is enough | Quick; about half of the English facts right, mixes languages |
| Standard (2B) | 1.1 GB | 8 GB or more | Facts mostly right, a third of the explanations had a mistake |
| Strong (4B) | 2.4 GB | 16 GB or more | Facts about the same, explanations much better; half as fast |

- The page marks the model that suits the computer. Browsers tell the memory only roughly, and Safari not at all: there it is Standard.
- Each browser downloads a model once, from Hugging Face and GitHub, in exact versions with checksums. It doesn't pass through this server. **Manage** switches to another model or removes one.
- **Another browser needs no download**: after the download the app saves one file, such as `DocuAsk private AI.model`, in Downloads. **I already have it** loads that file in any other browser, after checking every part of it. The file isn't needed after that, and can be moved or deleted.
- It needs a browser with WebGPU and enough buffers, which the app checks before the download. On an Apple M2 Pro in December 2026, Chrome 159, Brave and Safari 27 worked, Firefox 155 didn't. It also needs `https` or `localhost`, and `streamlit run server.py`. Phones aren't supported.
- It makes more mistakes than online models. The app finds the source itself, warns when a word of the question or a number of the answer isn't in the passages, and never uses these answers again for other people.

**Key safety**: a key stored on the server is only sent to that provider's own address. With a changed or custom Base URL, visitors must enter their own key (or set `OPENAI_BASE_URL` on the server to trust one custom endpoint). Base URLs must use `https://`, except on this machine or a private network.

On Streamlit Cloud, add the key under **Settings → Secrets**. Locally, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (gitignored) or export the env var.

## Accounts

An app without accounts needs no sign-in: whoever has a workspace's token can change it. Accounts appear in one of these ways:

- **In the app**: open **Share** and create your account. You become the owner of that workspace, and invite others with links.
- **On a server**: run `python auth.py` and put the `name:role:hash` line it prints in the `APP_USERS` environment variable (one line per person), or use `.streamlit/users.toml` (see `users.toml.example`).

With `REQUIRE_LOGIN=1` (the default in Docker) the app stays closed until an account exists. An account's own role only decides whether it may create workspaces: `admin` and `member` may, `viewer` only within the limits for new accounts. Five wrong passwords block that name for five minutes. Always serve the app over HTTPS.

### Accounts people make themselves

Where accounts are used, **Create a new workspace** on the start page lets anyone create an account with a username and password. Admins change this under **New accounts**, or turn it off:

- Each of these accounts may have 1 workspace with up to 1,000 pages. The database checks this, not only the screen.
- All together, at most 20 accounts can be made in 24 hours, and none while the server is 70% full.
- Inviting others passes these limits on. An invitation as editor or owner from an admin or member lifts them.
- With a team key, these accounts use it too, up to the daily number of questions for each person under **Privacy**.
- There is no password reset, and no email address is asked for.

### Without an account

Where accounts are used, **Start without an account** on the start page opens a workspace that the server never saves:

- **Where it is**: in the server's memory while a window is open and for 10 minutes after, and in the visitor's browser (IndexedDB). The browser's copy is sealed with `DATA_KEY`: only this server can open it, and it refuses one that was changed. The server does read the documents, to search them.
- **Never on the server's disk**: files that are added stay in memory. Google Drive and SharePoint need a temporary file, so they need an account.
- **It can get lost**: clearing the browser's data deletes it, and Safari may do so after 7 days without a visit. **Download as text** makes a copy. A new `DATA_KEY` makes the copies unreadable.
- **Delete my data**, under the files, deletes it from the memory and the browser.
- **Share** or **Save online** asks for an account and moves documents and chats there. The browser's copy is then deleted.
- **No fixed limits**: files and pages may be as large as the server's free memory allows at that moment (about 17 KB for a page of 350 words). When nothing is free, new visitors are asked to try again in a few minutes. With a team key all of them together share 100 questions a day; admins change that under **New accounts**, or turn all of this off.
- It needs `streamlit run server.py`.

### Adding files

With `streamlit run server.py` and accounts, the visitor's browser reads PDFs itself (PDF.js) and sends only their text, so a PDF of 200 MB costs the server no more than its words. In a comparison on a book of 417 pages, search found the same pages as before for 96% of them. PDFs in Hindi, Odia and other scripts than Latin and Greek, PDFs with old fonts and those the browser can't open are read by the server, in processes of their own that give their memory back. The same goes for all other kinds of files. They are refused when the server has no room for them.

## Workspaces

| Role | Read and ask | Add and delete documents and chats | People, settings, delete workspace |
|---|---|---|---|
| Owner | yes | yes | yes |
| Editor | yes | yes | |
| Viewer, or guest with the link | yes | | |

- **Invitations** are links that work for 7 days and for a chosen number of people. New people choose their own username and password. Only a hash of the link's code is stored.
- **The guest link**, under **Share**, opens a workspace without an account, for reading and asking. It contains the workspace's token, which can also be typed on the start page. Owners can turn that off or make a new link, which stops the old one. Whoever has the link sees all documents and chats, so treat it like a password.
- **Rights are looked up on every action**, so removing someone works at once, also in windows they have open.
- **Clearing**: a chat goes after its last message, documents after the last time anyone used the workspace. The app does this before it shows anything. While nobody uses the app at all, expired data can stay in the database, encrypted, until the next visit.
- **Everyone in a workspace sees all its chats.**
- **Working at the same time**: every change is one transaction, so nobody undoes someone else's work. Other people's changes appear within a few seconds.
- **Size**: in a test on a laptop with 1,182 passages, 25 people asking within ten seconds got their answers without delay; with 50 it took about four seconds longer. Run one copy of the app: it uses one database file.

## Storage and limits

Only the text of documents is stored: 4 to 5 KB for a full page of about 350 words. Admins see under **Storage** how full the server is and which workspaces are largest.

- **Limit**: each workspace may have 5,000 pages. Admins can change that for all or for one workspace. A file that doesn't fit is refused as a whole, with the numbers. Without accounts there is no limit.
- **Capacity**: the database may use a third of the disk, so that a restore always has room for the backup and for a copy of what it replaces. Set `STORAGE_LIMIT_MB` when the disk is larger than the space you may use.
- **Memory** is what small servers run out of first. Text in Indian scripts takes about three to four times as much as English. Workspaces nobody used lately are unloaded when all together take more than about 200 MB.
- **Warnings**: from 70% on, admins see a notice.

## Languages

- **Matching**: besides whole words, groups of letters are matched. That finds words with endings (ଛୁଟି, ଛୁଟିରେ) and words that a PDF cut apart (कर्मचा री). Spellings that mean the same (हिन्दी, हिंदी; २०, 20) count as one.
- **PDFs** in these scripts are read with PDFium, because the usual reader loses letters. In a small test with 20 questions on Hindi and Odia files, the right page came first every time.
- **Old fonts** such as Kruti Dev or Akruti draw Hindi or Odia over unrelated English letters. Such files are refused with an explanation: save them again as Unicode.
- **Scanned pages** need OCR, and the optional OCR packages don't read Indian scripts.
- **Documents added before this version** should be uploaded again if they are PDFs in one of these scripts. Their stored text has the old reading mistakes.
- **Translation** of a question needs a working AI key. Without one, ask in the language of the documents.

## Private mode

No program can stop a provider once it has the text. What helps is its contract, sending little, and allowing only providers you trust.

- **On from the start** where accounts are used, with Groq as the only approved provider. Admins change it under **Privacy**. Without accounts there is no admin, so everyone chooses for themselves.
- **Approved providers** are used only at their own address and with known models. Providers without a clear promise, such as Gemini's free plan, can't be approved. The promises were read in December 2026; check them again now and then.
- **Turn on Zero Data Retention** in Groq's settings (Data Controls). It belongs to a Groq account, so it covers everyone only with a team key.
- **Team key**: an admin saves one key per provider. It is kept encrypted, never shown again, and limited to 50 questions a day for each person; the guests of a workspace share one limit.
- **Personal details** (phone numbers, email addresses, UPI, Aadhaar, PAN, bank accounts and cards) are replaced by placeholders before anything is sent and put back in the answer. This works by pattern, so it can miss unusual spellings. Names, addresses and everything else are sent as they are.
- **Each workspace has a level**, which its owner sets under **Protection**:
  - *Protected*: as described here. The owner can also list **secret words**, such as names of clients or projects. The provider sees `{{SECRET_1}}`, the answer shows the real word. Only words on the list are hidden, in the spellings that are on it.
  - *Secret*: AI is off. People get the matching passages and pages, and nothing is sent to an AI provider.
- **See what was sent**: under each answer, the exact text that went to the provider. It is kept encrypted with the chat and deleted with it.
- **What is sent**: the question, recent chat when needed, file names, and the best sentences of up to 24 passages: about 4,200 letters, or 6,000 for an explanation. Never whole files. Search by meaning is off in private mode, because it would send all text.

## Staying signed in

"Stay signed in for 14 days" keeps a random token in a cookie that scripts on the page can't read; the database holds only its hash. Signing out or changing the password ends it. It needs `streamlit run server.py`; with `streamlit run app.py` everything else works and the box isn't shown.

A window that nobody uses is closed after 10 minutes, or 30 when its user would have to sign in again. A page without a connection takes its place, so a host that puts quiet apps to sleep can do so. Coming back to the tab opens the same workspace and chat. It waits while an answer is written, a model is downloaded or something is typed.

## Where the data is

`rag_stores/docuask.db`, encrypted with AES-256-GCM. The key is `DATA_KEY`, or on your own computer the file `.streamlit/data.key`, made on the first start. **Keep a copy of the key somewhere else: without it nobody can read the documents again.** Usernames, times and sizes are not encrypted. Keys that people type in are never saved; a team key is saved encrypted. The original files are not kept, only their text.

Workspaces from earlier versions (`rag_store_*.json`) are imported on the first start and never clear until their owner says so. The first admin who opens one with its token becomes its owner. The old files, which are not encrypted, are kept in `rag_stores/old`. An admin can delete them under **Backup** after checking the import.

**Backup** (admins only) downloads everything as one encrypted file and can restore it. What a restore replaces is kept for 7 days as `rag_stores/before-restore.db`.

**Zipped**: passages are zipped before they are encrypted (`packing.py`), which makes real documents about 3 times smaller. Each passage uses only earlier text of its own file, so deleting a file removes all of it. In memory they stay zipped too, and only the passages an answer needs are opened. A database from an earlier version is converted on the first start: every passage is read back and compared before anything is replaced, and the old database is kept for 7 days as `rag_stores/before-zip.db`. Earlier versions of the app can't read zipped passages, so go back to that copy if you go back to an older version.

## Google Drive links

Under **Add from web, Drive or SharePoint**, paste one link per line. The app downloads each file for a moment, reads its text and deletes it again.

- **Anyone with the link**: works without setup, for files and folders (up to 50 files). Google has no official way to list a public folder without an account, so folders may stop working if Google changes that page; links to files don't depend on it.
- **Only chosen people**: give the app a Google address of its own once, and share files or folders with it as Viewer.
  1. In the [Google Cloud console](https://console.cloud.google.com/), create a project and enable the **Google Drive API**.
  2. Create a **service account** and a **JSON key** for it.
  3. Put the content of that file in the environment variable `GOOGLE_SERVICE_ACCOUNT_JSON`, or save it as `.streamlit/drive-credentials.json`.
- **Who can read what**: everyone in the workspace can ask about the text. Who can open the original is up to Drive. A private file can only be added to other workspaces by the person who added it first.
- **Changes in Drive** are read when you click the update icon next to the file.
- **Limits**: PDFs up to 200 MB and 5,000 pages, other files up to 25 MB, one file at a time. PDFs are read in a separate process, 50 pages at a time; a 196 MB PDF needed 70 MB of memory. Pages that are only pictures have no text to search.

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
         metadata → instant file inventory (no model call)
         summary  → opening + sampled chunks
         qa       → BM25 over 30 passages → best sentences of 12
     → Configured LLM (OpenAI-compatible) → grounded answer with [Filename, Page X] citations
     → Sources panel + chat history
```

## Example Questions

| Question | Intent | What happens |
|---|---|---|
| "How many pages are in this file?" | `metadata` | File inventory from chunk metadata |
| "How many topics are there?", "What is in the news?" | `summary` | The AI gets the source's own structure: chapters, or headlines with the day the page was read |
| "Summarize this document" | `summary` | Opening + sampled chunks across the document |
| "How does the Adam optimizer update learning rates?" | `qa` | Best sentences of the best passages; grounded refusal if not in docs |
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

- **Words and meaning together**: BM25 finds exact words. A table of 500,000 word parts in about 100 languages (potion-multilingual-128M by Minish, MIT) finds the same thing in other words, also from Hindi to English. It needs no AI and no key, about 5 MB of memory and a second for a book. Among 819 passages, 45 questions that share almost no word with the answer were found 72% (English), 80% (Hindi) and 67% (Odia, only 3 questions) of the time, against 9%, 0% and 0% with words only; one exact sentence still 98.7% (99.3%).
- **A small AI chooses the lines** (`mind.py`): all-MiniLM-L6-v2 (Apache 2.0), shrunk to 7 MB, in plain NumPy. For English it reads the best 200 lines of a question and says which one answers it. With 158 questions about eight documents in one workspace, the right line reached the online AI 149 times instead of 138. It needs about 10 MB of memory, 62 MB for a moment; when less than 90 MB are free, and for other languages, the search goes by words.
- **Answers without an AI**: when no AI writes, because a key is missing or a limit is reached, the line that answers is shown, if the search is sure enough of it.
- **Many passages, few sentences**: a question looks at 30 passages, and only the best sentences of 12 are sent. On a 417-page book this found the right section for 100% of 210 questions (4 whole passages: 94%) and one exact sentence for 99.3% of 300 (92%), with a quarter less text. A question that names a section also gets the page where it begins.
- **Chunk sizes** — 350/60 words for files keeps sections coherent; 220/40 for web docs trades context for precision and fewer prompt tokens.
- **Page/section metadata** — every citation stays verifiable, and source cards show the URL and section.
- **Strict grounding** — the prompt forbids outside knowledge, and the app enforces the exact fallback sentence.
- **Intent routing** — metadata and summary questions bypass BM25 because they need structure, not keyword luck.
- **Rewrite fast-path** — self-contained first questions skip the rewrite LLM call.
- **Safety** — public http(s) only, private-IP blocking, redirect validation, `robots.txt`, 2 MB/page, and page caps.
- **Persistence** — one encrypted SQLite file: transactions for people working together, nothing to install or pay for. API keys are never written.

### Scale plan
For 10k documents and 100 users: move chunks to a vector store (Chroma/pgvector), queue URL crawls, cache rewrites, rate-limit per user, add tracing/metrics, and run the UI stateless behind a shared store.

## Project Layout

```
app.py               Streamlit entrypoint: ingestion, session state, main flow
auth.py              Accounts from settings, passwords, role permissions (stdlib only)
sharing.py           Opening, inviting, settings, history, backup, who is online
plan.py              What a question wants (learned from forms.json) and how to answer it
outline.py           What a source is made of: chapters, sections, headlines
language.py          Words, spellings and scripts for searching in any language
pdf.py               PDF text, with a second reader for non-English scripts
here.py              Without an account: the copy in the visitor's browser
private_ai.py        Private AI: what the visitor's browser gets, and checking its answer
web/                 Programs for the browser: private AI (WebLLM), PDF.js (both Apache-2.0) and the app's own
privacy.py           Private mode: approved providers, hiding details, team key
server.py            Starts the app, sets the sign-in cookie, hands out web/
staying.py           Staying signed in after a refresh
drive.py             Google Drive links: public files, and private ones shared with the app
sharepoint.py        Optional SharePoint sync via Microsoft Graph (stdlib only)
meaning.py           Search by meaning without an AI; `python meaning.py` installs its table
packing.py           Zips passages on disk and in memory
retrieval.py         Chunk model, BM25, choosing passages and sentences
storage.py           Encrypted SQLite database: workspaces, people, documents, chats, clearing
llm.py               Providers, prompts, query planning, streaming
ui.py                Theme CSS + reusable UI pieces
text_utils.py        citation formatting + LaTeX normalization (pure)
telemetry.py         stdlib logging + per-session metrics
eval_retrieval.py    Hit@k / MRR evaluation harness
tests/               pytest suite
eval_docs/           sample corpus for evaluation
.github/workflows/   CI
```

Observability: each query is logged to `rag_app.log` (intent, retrieved count, latency, error), and the account menu shows per-session query/latency/error metrics.

More docs:
- [Scaling plan](docs/SCALING.md)
- [Deployment & recovery](docs/DEPLOYMENT.md)

## Docker

```bash
docker build -t document-rag .
```

```bash
docker run -p 8501:8501 -v document-rag-data:/app/rag_stores -e DATA_KEY="$(cat data.env)" -e APP_USERS="$(cat accounts.env)" document-rag
```

`accounts.env` holds the lines printed by `python auth.py`, and `data.env` the key printed by `python -c "import storage; print(storage.new_data_key())"`. Use the same key every time. The `-v` volume keeps workspaces when the container is replaced. For a trial without sign-in on your own computer, use `-e REQUIRE_LOGIN=0` instead of `APP_USERS`. Then open http://localhost:8501.

## Development

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite covers the search, chunking and metadata, LaTeX normalization, query fast-path heuristics, provider failures (retired model, bad key, rate limit, timeout, empty answer) against a local fake server, URL crawling (SSRF guard, HTML parsing, local server), and state persistence.

## Requirements

- Python 3.10+
- `streamlit`, `openai`, `numpy`, `pypdf`, `python-docx`, `openpyxl`
- An API key for your chosen provider (local Ollama/LM Studio needs none)

## Notes

- URL ingestion works for public, server-rendered documentation pages. JavaScript-only pages, login-gated pages, and paywalls are not supported.
- Indexing a URL respects `robots.txt` (`robots.py`, following RFC 9309) and caps each page at 2 MB. It reads 10 to 100 new pages at a time, from the site's own list of pages (`sitemap.xml`) and from links. Adding the same address again goes on where it stopped; **See what's on the site** shows how many pages there are and lets you choose sections.

## License

MIT — free to use and modify.
