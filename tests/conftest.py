import os
import uuid

import psycopg
import pytest
from psycopg import sql

from app import ai, db, main
from evals.tiny_pdf import make_pdf


@pytest.fixture
def pdf():
    return make_pdf


@pytest.fixture(scope="module")
def database():
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL is not set")
    before, db.SCHEMA = db.SCHEMA, "test_" + uuid.uuid4().hex
    name = sql.Identifier(db.SCHEMA)
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(name))
    try:
        db.create_tables()
        yield
    finally:
        db.SCHEMA = before
        with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(name))


@pytest.fixture
def fake_ai(monkeypatch):
    calls = {"embedded": 0, "asked": []}

    def embed(texts):
        calls["embedded"] += len(texts)
        return [[1.0] + [0.0] * (ai.EMBEDDING_SIZE - 1)] * len(texts)

    def ask(question, chunks):
        calls["asked"].append(chunks)
        return ai.Reply(found=True, answer=chunks[0]["text"], tokens=7,
                        citations=[ai.Citation(source=1, quote=chunks[0]["text"])])

    monkeypatch.setattr(ai, "_embed", embed)
    monkeypatch.setattr(ai, "ask_model", ask)
    return calls


@pytest.fixture
def new_visitor():
    from fastapi.testclient import TestClient
    return lambda: TestClient(main.app)
