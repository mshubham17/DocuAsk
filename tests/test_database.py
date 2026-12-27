"""Test real vector search on Neon, inside a temporary schema that is removed afterwards."""
import os
import uuid

import psycopg
import pytest
from psycopg import sql

from app import ai, db, main  # importing main loads .env
from app.answering import answer_question

pytestmark = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set")


@pytest.fixture
def temporary_schema(monkeypatch):
    schema = "test_" + uuid.uuid4().hex
    name = sql.Identifier(schema)
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(name))
    monkeypatch.setattr(db, "SCHEMA", schema)
    yield
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(name))


def vector(position):
    return [1.0 if i == position else 0.0 for i in range(ai.EMBEDDING_SIZE)]


def test_upload_then_search_returns_the_closest_page(temporary_schema, monkeypatch, pdf):
    from fastapi.testclient import TestClient
    # Each chunk gets its own direction, so we know which one is closest.
    monkeypatch.setattr(ai, "embed_chunks", lambda title, texts: [vector(i) for i in range(len(texts))])
    with TestClient(main.app) as client:
        response = client.post("/api/documents", files={"file": ("pets.pdf", pdf(["Cats purr loudly", "Dogs bark loudly"]))})
        assert response.status_code == 201
        assert [d["name"] for d in client.get("/api/documents").json()] == ["pets.pdf"]
    best = db.search(vector(1), 5)[0]
    assert (best["document"], best["page"]) == ("pets.pdf", 2)

    # Keyword search matches any word of the question, and both searches respect the document filter.
    assert [c["page"] for c in db.keyword_search("Which animals were barking?", 5)] == [2]
    assert db.keyword_search("the & | ! ' of", 5) == []
    own = best["document_id"]
    assert len(db.search(vector(1), 5, [own])) == 2 and db.search(vector(1), 5, [own + 1]) == []
    assert db.keyword_search("bark", 5, [own + 1]) == db.keyword_search("bark", 5, []) == []

    monkeypatch.setattr(ai, "embed_question", lambda q: vector(1))
    monkeypatch.setattr(ai, "ask_model", lambda q, chunks: ai.ModelAnswer(
        found=True, answer="They bark.", citations=[ai.Citation(source=1, quote="Dogs bark loudly")]))
    assert answer_question("What do dogs do?")["citations"][0]["page"] == 2


def test_failed_save_leaves_nothing_behind(temporary_schema):
    db.create_tables()
    with pytest.raises(ValueError):
        db.save_document("a.pdf", ["text"], [{"page": 1, "text": "text"}], [])  # one vector is missing
    assert db.list_documents() == []
