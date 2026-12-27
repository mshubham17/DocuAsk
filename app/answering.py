"""Question in, checked answer out."""
from app import ai, db
from app.quotes import quote_on_page, tidy

NOT_FOUND = "This is not in your documents."
UNVERIFIED = "I found something related, but could not verify a supporting quote, so I am not showing an answer."


def find_chunks(question: str) -> list[dict]:
    return db.search(ai.embed_question(question))


def answer_question(question: str) -> dict:
    return answer_from_chunks(question, find_chunks(question))


def answer_from_chunks(question: str, chunks: list[dict]) -> dict:
    if not chunks:
        return {"status": "not_found", "answer": NOT_FOUND, "citations": []}

    reply = ai.ask_model(question, chunks)
    if not reply.found:
        return {"status": "not_found", "answer": NOT_FOUND, "citations": []}

    citations = []
    for item in reply.citations:
        if not 1 <= item.source <= len(chunks):
            continue  # the model cited a source that doesn't exist
        chunk = chunks[item.source - 1]
        if not quote_on_page(item.quote, chunk["page_text"]):
            continue  # the quote isn't on that page
        # Document and page come from our database, never from the model.
        citation = {"document": chunk["document"], "page": chunk["page"], "quote": tidy(item.quote)}
        if citation not in citations:
            citations.append(citation)

    if not citations or not reply.answer.strip():
        return {"status": "unverified", "answer": UNVERIFIED, "citations": []}
    return {"status": "answered", "answer": reply.answer.strip(), "citations": citations}
