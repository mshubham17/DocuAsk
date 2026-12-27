CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def split_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = CHUNK_SIZE if size is None else size
    overlap = CHUNK_OVERLAP if overlap is None else overlap
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must be less than half of size")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = end
            while cut > start + size // 2 and not text[cut].isspace():
                cut -= 1
            if text[cut].isspace():
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(text):
            break
        start = end - overlap
        while start < end and not text[start - 1].isspace():
            start += 1
    return chunks


def split_pages(pages: list[str]) -> list[dict]:
    return [
        {"page": number, "text": piece}
        for number, text in enumerate(pages, start=1)
        for piece in split_text(text)
    ]
