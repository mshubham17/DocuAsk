"""Turn PDF bytes into a list of page texts."""
import io

from pypdf import PdfReader


class BadPDF(Exception):
    """The PDF can't be used. The message is safe to show to the visitor."""


def read_pages(data: bytes) -> list[str]:
    """Return one string per page. pages[0] is page 1 of the PDF file."""
    if b"%PDF-" not in data[:1024]:
        raise BadPDF("This file is not a PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise BadPDF("This PDF is password-protected.")
        # Postgres can't store the NUL character, so remove it.
        pages = [(page.extract_text() or "").replace("\x00", "") for page in reader.pages]
    except BadPDF:
        raise
    except Exception as error:  # damaged PDFs can fail in many different ways
        raise BadPDF("This PDF is damaged and could not be read.") from error
    if not any(text.strip() for text in pages):
        raise BadPDF("No text found. This PDF may be empty or scanned.")
    return pages
