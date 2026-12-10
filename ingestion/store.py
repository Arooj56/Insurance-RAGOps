
from pathlib import Path
import json

from qdrant_client import QdrantClient, models

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
EMBEDDINGS_FILE = PROJECT_DIR / "data" / "embedded" / "embedded_chunks.jsonl"

# Qdrant settings
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "insurance_policies"
VECTOR_SIZE = 384
BATCH_SIZE = 64


def load_records():
    """Read embedded chunks from the JSONL file."""

    records = []

    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def main():
    print("Connecting to Qdrant...")

    client = QdrantClient(url=QDRANT_URL)

    print("Connected successfully!")

    # Create collection if it does not already exist
    if not client.collection_exists(COLLECTION_NAME):
        print("Creating Qdrant collection...")

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print("Collection created!")
    else:
        print("Collection already exists. Reusing it.")

    records = load_records()
    print(f"Loaded {len(records)} embedded chunks.")

    # Upload records in batches
    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]

        points = []

        for record in batch:
            points.append(
                models.PointStruct(
                    id=record["id"],
                    vector=record["embedding"],
                    payload={
                        "text": record["text"],
                        "source": record["source"],
                        "chunk_number": record["chunk_number"]
                    }
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        print(
            f"Uploaded {min(start + BATCH_SIZE, len(records))}"
            f"/{len(records)} chunks"
        )

    # Verify stored points
    result = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    )

    print("\n----------------------------")
    print("QDRANT UPLOAD COMPLETED")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total stored points: {result.count}")
    print("----------------------------")


if __name__ == "__main__":
    main()
