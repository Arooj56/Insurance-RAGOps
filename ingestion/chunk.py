
from pathlib import Path
import re

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_DIR / "data" / "extracted"
OUTPUT_DIR = PROJECT_DIR / "data" / "chunks"

# Chunking settings
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50


def clean_text(text):
    """Clean unnecessary spaces and blank lines."""

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def create_chunks(text):
    """Split text into overlapping chunks."""

    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    text_files = list(INPUT_DIR.glob("*.txt"))

    if not text_files:
        print("No extracted text files found!")
        return

    total_chunks = 0

    for file_path in text_files:
        print(f"\nProcessing: {file_path.name}")

        text = file_path.read_text(encoding="utf-8")
        text = clean_text(text)

        chunks = create_chunks(text)

        output_file = OUTPUT_DIR / f"{file_path.stem}_chunks.txt"

        with open(output_file, "w", encoding="utf-8") as file:
            for index, chunk in enumerate(chunks, start=1):
                file.write(f"\n--- Chunk {index} ---\n")
                file.write(chunk + "\n")

        total_chunks += len(chunks)

        print(f"Chunks created: {len(chunks)}")
        print(f"Saved to: {output_file}")

    print("\n----------------------------")
    print(f"Total chunks created: {total_chunks}")
    print("----------------------------")


if __name__ == "__main__":
    main()
