
from pathlib import Path
import json
import uuid

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = PROJECT_DIR / "data" / "policies"
OUTPUT_DIR = PROJECT_DIR / "data" / "embedded"
OUTPUT_FILE = OUTPUT_DIR / "embedded_chunks.jsonl"

# Keep this model consistent with the API
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Chunk settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 32


def extract_pdf_text(pdf_path):
    """Extract text from a PDF file."""
    reader = PdfReader(str(pdf_path))
    pages = []

    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)

    return "\n".join(pages)


def create_chunks(text):
    """Split text into overlapping character-based chunks."""
    text = " ".join(text.split())

    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if len(chunk) >= 50:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def main():
    if not PDF_DIR.exists():
        raise FileNotFoundError(f"PDF folder not found: {PDF_DIR}")

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {PDF_DIR}")

    print(f"Found {len(pdf_files)} PDF files.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = []

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        text = extract_pdf_text(pdf_path)

        if not text.strip():
            print("WARNING: No extractable text found. Skipping this PDF.")
            continue

        chunks = create_chunks(text)
        print(f"Created {len(chunks)} chunks.")

        for chunk_number, chunk in enumerate(chunks):
            all_chunks.append({
                "id": str(uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{pdf_path.name}:{chunk_number}"
                )),
                "text": chunk,
                "source": pdf_path.name,
                "chunk_number": chunk_number
            })

    if not all_chunks:
        raise RuntimeError(
            "No text chunks were generated. PDFs may be scanned images."
        )

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Generating embeddings one by one...")

    embedded_records = []

    for i, item in enumerate(all_chunks):
        try:
            vector = model.encode(
                str(item["text"]),
                normalize_embeddings=True
            )

            record = {
                **item,
                "embedding": vector.tolist()
            }
            embedded_records.append(record)

            if (i + 1) % 10 == 0:
                print(f"Embedded {i + 1}/{len(all_chunks)} chunks")

        except Exception as e:
            print(f"Skipping chunk {i}: {e}")

    print("\nSaving embedded chunks...")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        for record in embedded_records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Embeddings saved to: {OUTPUT_FILE}")
    print(f"Successfully embedded: {len(embedded_records)} chunks")
    print(f"\nEmbeddings saved to: {OUTPUT_FILE}")
    print(f"Total embedded chunks: {len(all_chunks)}")

    # Upload generated embeddings to Qdrant
    print("\nUploading chunks to Qdrant...")
    from store import main as upload_to_qdrant
    upload_to_qdrant()


if __name__ == "__main__":
    main()
