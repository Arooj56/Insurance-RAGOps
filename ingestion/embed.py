
from pathlib import Path
import json
import re
import uuid

from sentence_transformers import SentenceTransformer

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_DIR = PROJECT_DIR / "data" / "chunks"
OUTPUT_DIR = PROJECT_DIR / "data" / "embedded"

# Open-source embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Create a unique namespace for stable chunk IDs
ID_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


def read_chunks(file_path):
    """Read individual chunks from a generated chunk file."""

    content = file_path.read_text(encoding="utf-8")

    pattern = r"--- Chunk \d+ ---\s*(.*?)(?=\n--- Chunk \d+ ---|\Z)"
    matches = re.findall(pattern, content, flags=re.DOTALL)

    return [chunk.strip() for chunk in matches if chunk.strip()]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    chunk_files = list(CHUNKS_DIR.glob("*_chunks.txt"))

    if not chunk_files:
        print("No chunk files found!")
        return

    all_records = []

    for file_path in chunk_files:
        print(f"\nReading: {file_path.name}")

        chunks = read_chunks(file_path)

        source_name = file_path.name.replace("_chunks.txt", "")

        for index, chunk in enumerate(chunks, start=1):
            chunk_id = str(
                uuid.uuid5(
                    ID_NAMESPACE,
                    f"{source_name}:{index}"
                )
            )

            all_records.append({
                "id": chunk_id,
                "text": chunk,
                "source": source_name,
                "chunk_number": index
            })

        print(f"Chunks loaded: {len(chunks)}")

    if not all_records:
        print("No text chunks available!")
        return

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [record["text"] for record in all_records]

    print(f"Generating embeddings for {len(texts)} chunks...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    output_file = OUTPUT_DIR / "embedded_chunks.jsonl"

    with open(output_file, "w", encoding="utf-8") as file:
        for record, embedding in zip(all_records, embeddings):
            record["embedding"] = embedding.tolist()
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n----------------------------")
    print(f"Total embedded chunks: {len(all_records)}")
    print(f"Embedding dimensions: {len(embeddings[0])}")
    print(f"Saved to: {output_file}")
    print("----------------------------")


if __name__ == "__main__":
    main()
