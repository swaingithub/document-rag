# Deployment & Recovery

## Streamlit Community Cloud
1. Push the repo to GitHub.
2. Open https://share.streamlit.io, select the app, then **Settings → Secrets**.
3. Paste:
   ```toml
   OPENROUTER_API_KEY = "sk-or-..."
   ```
4. Save. The app restarts automatically.

## Local run
```bash
source .venv/bin/activate
export OPENROUTER_API_KEY="sk-or-..."
streamlit run app.py
```
Or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (gitignored).

## Docker
```bash
docker build -t document-rag .
docker run -p 8501:8501 -e OPENROUTER_API_KEY="sk-or-..." document-rag
```

## State recovery
- Indexed chunks, chat history and theme live in `rag_store.json` (gitignored).
- If that file is empty but a browser tab still has the session open, one interaction in that tab re-saves its state.
- Otherwise, re-upload the documents (the original PDFs are not stored by the app).
- Back up a good state with:
  ```bash
  cp rag_store.json rag_store.backup.json
  ```
- Reset:
  ```bash
  rm rag_store.json
  ```

## Troubleshooting
- **Port already in use**:
  ```bash
  lsof -nP -iTCP:8501 -sTCP:LISTEN
  ```
- **401 / missing key**: check the sidebar key, `OPENROUTER_API_KEY`, or the Cloud secret.
- **Model not found**: verify the provider's model ID in the sidebar.
- **Provider unreachable**: switch to another provider or a local Ollama/LM Studio endpoint.
- **URL not indexed**: only public http/https pages; JavaScript-only, login-gated, or robots-disallowed pages are skipped.
