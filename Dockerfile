FROM python:3.11-slim

WORKDIR /app

# System deps kept minimal: no GPU/model-download tooling needed since the default
# LLM provider is the offline mock client and the default embedder is a local
# hashing embedder (see app/embeddings.py).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts
COPY sample_docs ./sample_docs
COPY .env.example ./.env.example

# Ingest the bundled synthetic sample documents at build time so the container is
# ready to serve /research immediately on start. Mount a volume at /app/data to
# persist the vector store across container restarts.
RUN python scripts/ingest.py

ENV VECTOR_STORE_DIR=/app/data/chroma
EXPOSE 8000

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
