FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv

# Install dependencies first so Docker caches this layer until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Fetch the VAD model at BUILD time (pinned + checksum-verified): fast start, works offline.
COPY scripts/download_model.py scripts/download_model.py
RUN python scripts/download_model.py models/silero_vad.onnx
COPY scripts/download_embedding_model.py scripts/download_embedding_model.py
RUN python scripts/download_embedding_model.py models/bge-small-en-v1.5

COPY . .
RUN useradd --create-home appuser && mkdir -p /srv/data && chown -R appuser /srv  # /srv/data: SQLite metrics (a named volume)
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
