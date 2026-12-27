from app import ai, db
from app.rerank import rerank

TOP_K = 5
KEYWORDS = True
RERANK = True
MAX_PER_DOCUMENT = 3
CANDIDATES = 20


def find_chunks(question: str, visitor: str = db.SAMPLE, embed=None) -> list[dict]:
    vector = (embed or ai.embed_question)(question)
    rankings = [db.search(vector, CANDIDATES, visitor)] if vector else []
    if KEYWORDS or not vector:
        rankings.append(db.keyword_search(question, CANDIDATES, visitor))
    chunks = combine(rankings)
    if RERANK:
        chunks = rerank(question, chunks)
    return limit_per_document(chunks, MAX_PER_DOCUMENT)[:TOP_K]


def combine(rankings: list[list[dict]]) -> list[dict]:
    scores, chunks = {}, {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            chunks[chunk["id"]] = chunk
            scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (60 + position)
    return [chunks[i] for i in sorted(scores, key=lambda i: -scores[i])]


def limit_per_document(chunks: list[dict], most: int | None) -> list[dict]:
    if most is None:
        return chunks
    first, extra, used = [], [], {}
    for chunk in chunks:
        document = chunk["document_id"]
        used[document] = used.get(document, 0) + 1
        (first if used[document] <= most else extra).append(chunk)
    return first + extra
