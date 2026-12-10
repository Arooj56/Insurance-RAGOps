
from pathlib import Path
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_FOLDER = PROJECT_ROOT / "data" / "policies"

for pdf_path in PDF_FOLDER.glob("*.pdf"):

    print("\n" + "=" * 60)
    print("FILE:", pdf_path.name)

    try:
        reader = PdfReader(str(pdf_path))

        print("Total pages:", len(reader.pages))

        total_characters = 0

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            characters = len(text)
            total_characters += characters

            print(
                f"Page {page_number}: {characters} characters"
            )

        print("TOTAL EXTRACTED CHARACTERS:", total_characters)

    except Exception as error:
        print("ERROR:", error)
