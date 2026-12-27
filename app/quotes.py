"""Check that a quote really appears on a page."""
import re
import unicodedata

MIN_QUOTE_LENGTH = 10  # a quote like "the" would match any page and prove nothing

_SAME_CHARACTER = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2010": "-", "\u2011": "-", "\u00ad": None,
})


def tidy(text: str) -> str:
    """Make spacing and quote marks consistent. Words, numbers and case stay the same."""
    text = unicodedata.normalize("NFKC", text).translate(_SAME_CHARACTER)
    return " ".join(text.split())


def quote_on_page(quote: str, page_text: str) -> bool:
    wanted = tidy(quote)
    if len(wanted) < MIN_QUOTE_LENGTH:
        return False
    # Whole words only: "5 people came" must not match inside "15 people came".
    before = r"(?<!\w)" if wanted[0].isalnum() else ""
    after = r"(?!\w)" if wanted[-1].isalnum() else ""
    pattern = re.compile(before + re.escape(wanted) + after)
    # PDFs split words at line ends ("infor-\nmation"), so try three readings.
    versions = (
        page_text,
        re.sub(r"[-\u2010\u00ad][ \t]*\n\s*", "", page_text),   # infor-/mation -> information
        re.sub(r"([-\u2010])[ \t]*\n\s*", r"\1", page_text),    # well-/known -> well-known
    )
    return any(pattern.search(tidy(version)) for version in versions)
