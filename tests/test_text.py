import io

import pytest
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, StreamObject

from app.chunker import split_pages, split_text
from app.pdf_reader import BadPDF, read_pages
from app.quotes import quote_on_page


def test_pages_keep_their_order(pdf):
    pages = read_pages(pdf(["First page about cats", "Second page about tax"]))
    assert ["cats" in pages[0], "tax" in pages[1], len(pages)] == [True, True, 2]


def test_unusable_pdfs_give_a_clear_message(pdf):
    with pytest.raises(BadPDF, match="not a PDF"):
        read_pages(b"hello")
    with pytest.raises(BadPDF, match="damaged"):
        read_pages(b"%PDF-1.4 broken")
    with pytest.raises(BadPDF, match="empty"):
        read_pages(pdf([""]))
    locked = PdfWriter()
    locked.add_blank_page(100, 100)
    locked.encrypt("secret", algorithm="RC4-128")
    file = io.BytesIO()
    locked.write(file)
    with pytest.raises(BadPDF, match="password"):
        read_pages(file.getvalue())


def test_chunks_fit_overlap_and_lose_no_words():
    words = [f"word{i}" for i in range(1000)]
    chunks = split_text(" ".join(words))
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert {word for chunk in chunks for word in chunk.split()} == set(words)
    for left, right in zip(chunks, chunks[1:]):
        assert right.split()[0] in left.split()


def test_text_without_spaces_still_finishes():
    text = "".join(chr(0x4E00 + i) for i in range(2500))
    chunks = split_text(text)
    assert set("".join(chunks)) == set(text)


def test_chunks_never_cross_pages():
    chunks = split_pages(["a " * 900, "", "b " * 900])
    assert {chunk["page"] for chunk in chunks} == {1, 3}
    assert all(set(chunk["text"]) <= ({"a", " "} if chunk["page"] == 1 else {"b", " "}) for chunk in chunks)


PAGE = "The committee met on 4 May.\nAbout 15 people attended the infor-\nmation session on well-\nknown risks."


@pytest.mark.parametrize("quote", [
    "The committee met on 4 May. About 15 people",
    "attended the information session",
    "session on well-known risks.",
])
def test_real_quotes_pass(quote):
    assert quote_on_page(quote, PAGE)


@pytest.mark.parametrize("quote", [
    "The committee met on 5 May.",       # changed number
    "5 people attended the",             # cut out of "15 people"
    "The committee ... attended the",    # joined passages
    "About",                             # too short to prove anything
    "",
])
def test_fake_quotes_fail(quote):
    assert not quote_on_page(quote, PAGE)


def test_scanned_pdf_is_recognised():
    writer = PdfWriter()
    page = writer.add_blank_page(100, 100)
    picture = StreamObject()
    picture.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Image")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/XObject"): DictionaryObject(
        {NameObject("/Im1"): writer._add_object(picture)})})
    file = io.BytesIO()
    writer.write(file)
    with pytest.raises(BadPDF, match="scanned"):
        read_pages(file.getvalue())
