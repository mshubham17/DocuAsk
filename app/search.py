"""Find the chunks most likely to answer a question.

Every setting is a switch, so its effect can be measured on its own.
The values here won the comparison in evals/STEP3.md.
"""
from app import ai, db
from app.rerank import rerank

TOP_K = 5  # chunks given to the model
KEYWORDS = True  # also search for the question's words, not only its meaning
RERANK = True  # let a small model re-order the candidates
MAX_PER_DOCUMENT = 3  # leave room in the top 5 for a second document
CANDIDATES = 20  # how many results each search offers before the best are picked


def find_chunks(question: str, visitor: str = db.SAMPLE, embed=None) -> list[dict]:
    """Search the sample PDFs and the visitor's own uploads.

    embed may return None when Gemini is down. Then only the keyword search runs.
    """
    vector = (embed or ai.embed_question)(question)
    rankings = [db.search(vector, CANDIDATES, visitor)] if vector else []
    if KEYWORDS or not vector:
        rankings.append(db.keyword_search(question, CANDIDATES, visitor))
    chunks = combine(rankings)
    if RERANK:
        chunks = rerank(question, chunks)
    return limit_per_document(chunks, MAX_PER_DOCUMENT)[:TOP_K]


def combine(rankings: list[list[dict]]) -> list[dict]:
    """Merge ranked lists (reciprocal rank fusion).

    Each list gives a chunk 1 / (60 + its position). Chunks that are high in
    both lists add up to the best score. 60 is the usual constant.
    """
    scores, chunks = {}, {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            chunks[chunk["id"]] = chunk
            scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (60 + position)
    return [chunks[i] for i in sorted(scores, key=lambda i: -scores[i])]


def limit_per_document(chunks: list[dict], most: int | None) -> list[dict]:
    """Move a document's extra chunks to the end, so they are used only if there is room."""
    if most is None:
        return chunks
    first, extra, used = [], [], {}
    for chunk in chunks:
        document = chunk["document_id"]
        used[document] = used.get(document, 0) + 1
        (first if used[document] <= most else extra).append(chunk)
    return first + extra
