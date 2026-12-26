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
streamlit run server.py
```
Or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (gitignored).

## Railway
One service, built from the `Dockerfile`, with one volume.

1. Make an account line for each person with `python auth.py`.
   Once the service exists, `python online_account.py` does this and saves the line on Railway (put the project's ID in `railway-target.json` first; the top of that file shows how).
2. Create a project and an empty service.
3. Attach a volume at `/app/rag_stores`. Without it, every restart deletes the workspaces.
4. Set the service variables:
   - `DATA_KEY`: the key for the saved documents. Make it once with `python -c "import storage; print(storage.new_data_key())"` and keep a copy in a password manager. Without it the documents can't be read again
   - `APP_USERS`: the account lines, one per line. One admin is enough: invite the others in the app
   - `RAILWAY_RUN_UID` = `0`: Railway volumes belong to root, so the app can't save otherwise
   - `PORT` = `8501`
   - `STORAGE_LIMIT_MB`: the size of the volume, for example `500`
5. Set the health check path to `/_stcore/health`.
6. Deploy from a clean folder that holds only `Dockerfile`, `requirements.txt`, `*.py` and `.streamlit/config.toml`, so no workspace or key is uploaded.
7. Generate a domain. Railway adds HTTPS.

Run one copy only: a volume can't be shared by several. A new deploy stops the app for a moment.

## Docker
See the README.

## State recovery
- Everything is in `rag_stores/docuask.db`, encrypted with `DATA_KEY`. You need both to restore.
- Only the text of documents is stored, not the original files.
- In the app, an admin can download a backup and restore it (**Backup**, on the start page or in the sidebar). Uploads are limited to 50 MB in Docker; raise `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` for a bigger backup.
- Or make a copy on the server while the app runs:
  ```bash
  sqlite3 rag_stores/docuask.db ".backup 'docuask-backup.db'"
  ```
- A backup still holds what has been cleared since. Delete old backups too.
- Files in `rag_stores/old` are from before the database and are not encrypted.

## Troubleshooting
- **Port already in use**:
  ```bash
  lsof -nP -iTCP:8501 -sTCP:LISTEN
  ```
- **401 / missing key**: check the sidebar key, `OPENROUTER_API_KEY`, or the Cloud secret.
- **Model not found**: verify the provider's model ID in the sidebar.
- **Provider unreachable**: switch to another provider or a local Ollama/LM Studio endpoint.
- **URL not indexed**: only public http/https pages; JavaScript-only, login-gated, or robots-disallowed pages are skipped.
