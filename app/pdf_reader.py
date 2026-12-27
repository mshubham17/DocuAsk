import io

from pypdf import PdfReader


MAX_PAGES = 100


class BadPDF(Exception):
    pass


def read_pages(data: bytes) -> list[str]:
    if b"%PDF-" not in data[:1024]:
        raise BadPDF("This file is not a PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise BadPDF("This PDF is password-protected.")
        if len(reader.pages) > MAX_PAGES:
            raise BadPDF(f"This PDF has {len(reader.pages)} pages. The limit is {MAX_PAGES}.")
        pages = [(page.extract_text() or "").replace("\x00", "") for page in reader.pages]
        scanned = not any(text.strip() for text in pages) and any(_has_image(page) for page in reader.pages)
    except BadPDF:
        raise
    except Exception as error:
        raise BadPDF("This PDF is damaged and could not be read.") from error
    if scanned:
        raise BadPDF("This PDF is scanned: its pages are pictures, not text. DocuAsk can't read those yet.")
    if not any(text.strip() for text in pages):
        raise BadPDF("This PDF is empty: it has no text.")
    return pages


def _has_image(page) -> bool:
    objects = page["/Resources"].get("/XObject") if "/Resources" in page else None
    return any(item.get_object().get("/Subtype") == "/Image" for item in objects.get_object().values()) if objects else False
