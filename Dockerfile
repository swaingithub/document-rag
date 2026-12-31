FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2

# One thread for the maths: NumPy counts the processors of the whole machine, not the
# share this container has, and dozens of threads then wait for each other.
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Search by meaning: made once, and again only when these two files change.
COPY meaning.py language.py ./
RUN python meaning.py

COPY *.py forms.json minilm.gz ./
COPY web ./web
RUN python plan.py
COPY .streamlit/config.toml ./.streamlit/config.toml

# Run without root rights. Workspaces are saved in rag_stores: attach storage
# to /app/rag_stores, or they are lost with the container.
RUN useradd --create-home appuser && mkdir rag_stores && chown -R appuser /app
USER appuser

# Stay closed until accounts are set in APP_USERS (see docs/DEPLOYMENT.md).
ENV REQUIRE_LOGIN=1 \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=50 \
    PORT=8501

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import os, urllib.request as u; u.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/_stcore/health', timeout=3)" || exit 1

CMD ["sh", "-c", "exec streamlit run server.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true"]
