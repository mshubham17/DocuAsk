"""Question in, checked answer out."""
import hashlib
import json

from app import ai, db, reliable
from app.limits import reserve
from app.quotes import quote_on_page, tidy
from app.search import find_chunks

NOT_FOUND = "This is not in your documents."
UNVERIFIED = "I found something related, but could not verify a supporting quote, so I am not showing an answer."


def answer_question(question: str, visitor: str, record: dict) -> dict:
    """record collects numbers for monitoring. Never put text in it."""
    # The key includes the visitor's current documents, so a new upload means a fresh answer.
    documents = [[d["id"], d["indexed"]] for d in db.list_documents(visitor)]
    key = hashlib.sha256(json.dumps([" ".join(question.lower().split()), documents]).encode()).hexdigest()
    saved = db.get_answer(visitor, key)
    if saved:
        record["status"] = "from cache"
        return saved

    reserve("question", visitor)
    chunks = find_chunks(question, visitor, lambda q: reliable.embed_question(q, visitor))
    record["pages_found"] = len({(chunk["document_id"], chunk["page"]) for chunk in chunks})

    def ask(question, chunks):
        reply = reliable.ask(question, chunks, visitor)
        record["model"], record["tokens"] = reply.model, reply.tokens
        return reply

    result = answer_from_chunks(question, chunks, ask)
    record["status"] = result["status"]
    if result["status"] != "unverified":  # that one may go better next time
        db.save_answer(visitor, key, result)
    return result


def answer_from_chunks(question: str, chunks: list[dict], ask=None) -> dict:
    if not chunks:
        return {"status": "not_found", "answer": NOT_FOUND, "citations": []}

    reply = (ask or ai.ask_model)(question, chunks)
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
        citation = {"document_id": chunk["document_id"], "document": chunk["document"], "page": chunk["page"], "quote": tidy(item.quote)}
        if citation not in citations:
            citations.append(citation)

    if not citations or not reply.answer.strip():
        return {"status": "unverified", "answer": UNVERIFIED, "citations": []}
    return {"status": "answered", "answer": reply.answer.strip(), "citations": citations}
