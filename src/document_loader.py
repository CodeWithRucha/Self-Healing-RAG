
from pypdf import PdfReader
from pathlib import Path


def load_pdf(file_path):
    """Extract text from a PDF document."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))

    extracted_text = ""

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        extracted_text += f"\n--- Page {page_number} ---\n"
        extracted_text += text

    return extracted_text


if __name__ == "__main__":
    pdf_path = "data/documents/sample.pdf"

    document_text = load_pdf(pdf_path)

    print("\nPDF LOADED SUCCESSFULLY!")
    print("\nExtracted Content:\n")
    print(document_text[:3000])
