
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --default-timeout=1000 \
    pypdf sentence-transformers qdrant-client

COPY ingestion/ ./ingestion/
COPY data/policies/ ./data/policies/

CMD ["python", "ingestion/main.py"]
