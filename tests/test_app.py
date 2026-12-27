"""Test the web app with a pretend AI, so no Gemini quota is used."""
import pytest
from fastapi.testclient import TestClient

from app import ai, answering, db, limits, main, reliable
from app.ai import Citation

CHUNKS = [{"id": 1, "document": "a.pdf", "document_id": 1, "page": 7,
           "text": "The fee is 40 rupees.", "page_text": "Intro. The fee is 40 rupees. End."}]


@pytest.fixture
def client(monkeypatch):
    for module, name, result in [
        (db, "search", CHUNKS), (db, "keyword_search", []), (db, "list_documents", []), (db, "get_answer", None),
        (db, "save_answer", None), (db, "delete_expired", 0), (limits, "reserve", None), (answering, "reserve", None), (reliable, "reserve", None),
        (ai, "embed_question", [0.0]),
    ]:
        monkeypatch.setattr(module, name, lambda *_, result=result, **__: result)
    monkeypatch.setattr(db, "connect", nowhere)  # monitoring has nowhere to save, and must not mind
    monkeypatch.setattr(reliable, "RETRY_AFTER", 0)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return TestClient(main.app)


def nowhere():
    raise RuntimeError("no database in these tests")


def ask(client, monkeypatch, *citations, found=True):
    reply = ai.Reply(found=found, answer="40 rupees", citations=[Citation(source=s, quote=q) for s, q in citations])
    monkeypatch.setattr(ai, "ask_model", lambda q, c: reply)
    return client.post("/api/ask", json={"question": "What is the fee?"}).json()


def test_answer_has_document_page_and_quote(client, monkeypatch):
    result = ask(client, monkeypatch, (1, "The fee is 40 rupees."))
    assert result["status"] == "answered"
    assert result["citations"] == [{"document_id": 1, "document": "a.pdf", "page": 7, "quote": "The fee is 40 rupees."}]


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


def test_ai_failure_gives_a_friendly_message_and_logs_no_details(client, monkeypatch, caplog):
    def fail(*_):
        raise RuntimeError("secret details")
    monkeypatch.setattr(ai, "ask_model", fail)
    response = client.post("/api/ask", json={"question": "Hi?"})
    assert (response.status_code, response.json()["detail"]) == (503, main.BUSY)
    assert "secret" not in caplog.text and "Hi?" not in caplog.text and "RuntimeError" in caplog.text


def test_page_is_protected_and_cookie_is_private(client):
    page = client.get("/")
    assert "Please don't upload private or confidential documents." in page.text
    assert "default-src 'none'" in page.headers["Content-Security-Policy"]
    cookie = client.get("/api/documents").headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert client.get("/docs").status_code == 404


def test_stats_and_cleanup_need_their_secret(client, monkeypatch):
    for secret in ("ADMIN_PASSWORD", "CRON_SECRET"):
        monkeypatch.delenv(secret, raising=False)
    assert client.get("/stats").status_code == 401
    assert client.get("/stats", auth=("admin", "")).status_code == 401  # no password set: nobody gets in
    assert client.get("/api/cleanup", headers={"Authorization": "Bearer "}).status_code == 401
    monkeypatch.setenv("ADMIN_PASSWORD", "right")
    assert client.get("/stats", auth=("admin", "wrong")).status_code == 401
