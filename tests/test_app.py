"""Test the web app with a pretend AI, so no Gemini quota is used."""
import pytest
from fastapi.testclient import TestClient

from app import ai, db, main
from app.ai import Citation, ModelAnswer

CHUNKS = [{"id": 1, "document": "a.pdf", "document_id": 1, "page": 7,
           "text": "The fee is 40 rupees.", "page_text": "Intro. The fee is 40 rupees. End."}]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(db, "create_tables", lambda: None)
    monkeypatch.setattr(ai, "embed_question", lambda q: [0.0])
    monkeypatch.setattr(db, "search", lambda *_: CHUNKS)
    monkeypatch.setattr(db, "keyword_search", lambda *_: [])
    with TestClient(main.app) as c:
        yield c


def ask(client, monkeypatch, *citations, found=True):
    reply = ModelAnswer(found=found, answer="40 rupees", citations=[Citation(source=s, quote=q) for s, q in citations])
    monkeypatch.setattr(ai, "ask_model", lambda q, c: reply)
    return client.post("/api/ask", json={"question": "What is the fee?"}).json()


def test_answer_has_document_page_and_quote(client, monkeypatch):
    result = ask(client, monkeypatch, (1, "The fee is 40 rupees."))
    assert result["status"] == "answered"
    assert result["citations"] == [{"document": "a.pdf", "page": 7, "quote": "The fee is 40 rupees."}]


def test_fake_quote_or_source_hides_the_answer(client, monkeypatch):
    for citation in [(1, "The fee is 90 rupees."), (2, "The fee is 40 rupees."), (0, "The fee is 40 rupees.")]:
        result = ask(client, monkeypatch, citation)
        assert result["status"] == "unverified"
        assert "40 rupees" not in result["answer"]


def test_not_found(client, monkeypatch):
    assert ask(client, monkeypatch, found=False)["answer"] == "This is not in your documents."


def test_no_documents_never_calls_the_model(client, monkeypatch):
    monkeypatch.setattr(db, "search", lambda *_: [])
    monkeypatch.setattr(ai, "ask_model", lambda q, c: pytest.fail("model was called"))
    assert client.post("/api/ask", json={"question": "Hi?"}).json()["status"] == "not_found"


def test_bad_input_is_refused(client):
    assert client.post("/api/ask", json={"question": "  "}).status_code == 400
    assert client.post("/api/documents", files={"file": ("a.pdf", b"hello")}).status_code == 400
    big = b"%PDF-" + b"0" * main.MAX_UPLOAD
    assert client.post("/api/documents", files={"file": ("a.pdf", big)}).status_code == 413


def test_ai_failure_gives_a_friendly_message(client, monkeypatch):
    def fail(*_):
        raise RuntimeError("secret details")
    monkeypatch.setattr(ai, "ask_model", fail)
    response = client.post("/api/ask", json={"question": "Hi?"})
    assert (response.status_code, response.json()["detail"]) == (503, main.BUSY)
