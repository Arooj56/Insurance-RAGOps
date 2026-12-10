
from pathlib import Path
from pypdf import PdfReader
from pdf2image import convert_from_path
import pytesseract

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = PROJECT_DIR / "data" / "policies"
OUTPUT_DIR = PROJECT_DIR / "data" / "extracted"

# Exact paths on your computer
POPPLER_PATH = (
    r"C:\Users\ST\Downloads\Release-26.09.0-0"
    r"\poppler-26.09.0\Library\bin"
)
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Users\ST\Desktop\Insurance-RAGOps\tesseract.exe"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf(pdf_path):
    print(f"\nProcessing: {pdf_path.name}")

    reader = PdfReader(str(pdf_path))
    page_texts = []

    # First, try normal text extraction
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        page_texts.append(text.strip())

    total_chars = sum(len(text) for text in page_texts)

    # If the PDF is scanned, use OCR
    if total_chars < 100:
        print("Scanned PDF detected. Starting OCR...")

        images = convert_from_path(
            str(pdf_path),
            dpi=250,
            poppler_path=POPPLER_PATH
        )

        page_texts = []

        for page_number, image in enumerate(images, start=1):
            print(f"  OCR page {page_number}/{len(images)}")
            text = pytesseract.image_to_string(image, lang="eng")
            page_texts.append(text.strip())

    # Save extracted text
    output_file = OUTPUT_DIR / f"{pdf_path.stem}.txt"

    with open(output_file, "w", encoding="utf-8") as file:
        for page_number, text in enumerate(page_texts, start=1):
            file.write(f"\n--- Page {page_number} ---\n")
            file.write(text + "\n")

    final_chars = sum(len(text) for text in page_texts)
    print(f"Saved: {output_file}")
    print(f"Extracted characters: {final_chars}")


def main():
    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found!")
        return

    for pdf_path in pdf_files:
        try:
            extract_pdf(pdf_path)
        except Exception as error:
            print(f"ERROR processing {pdf_path.name}: {error}")


if __name__ == "__main__":
    main()
