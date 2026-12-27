"""Test uploads, indexing and search on real Postgres."""
import pytest

from app import ai, db, limits, main

pytestmark = pytest.mark.usefixtures("database")


def upload(client, data, name="a.pdf"):
    return client.post("/api/documents", files={"file": (name, data)})


def vector(position):
    return [1.0 if i == position else 0.0 for i in range(ai.EMBEDDING_SIZE)]


def test_search_by_meaning_and_by_words():
    chunks = [{"page": 1, "text": "Cats purr loudly"}, {"page": 2, "text": "Dogs bark loudly"}]
    document, new = db.add_document("pets", "h", "pets.pdf", [c["text"] for c in chunks], chunks)
    assert new and db.search(vector(1), 5, "pets") == []  # not indexed yet
    db.index_batch("pets", document, lambda name, texts: [vector(i) for i in range(len(texts))])
    best = db.search(vector(1), 5, "pets")[0]
    assert (best["document"], best["page"]) == ("pets.pdf", 2)
    # Keyword search matches any word of the question.
    assert [c["page"] for c in db.keyword_search("Which animals were barking?", 5, "pets")] == [2]
    assert db.keyword_search("the & | ! ' of", 5, "pets") == []


def test_interrupted_indexing_continues_without_duplicates(new_visitor, fake_ai, monkeypatch, pdf):
    client, count = new_visitor(), db.BATCH + 5
    data = pdf([f"Fact number {i}" for i in range(count)])
    saved = upload(client, data).json()
    url = f"/api/documents/{saved['id']}/index"
    assert client.post(url).json() == {"indexed": db.BATCH, "chunks": count, "wait": 0}

    # Gemini fails in the middle: what was done stays done.
    with monkeypatch.context() as broken:
        broken.setattr(ai, "embed_chunks", lambda *_: 1 / 0)
        assert client.post(url).status_code == 503
    assert client.get("/api/documents").json()[0]["indexed"] == db.BATCH

    # The visitor uploads the same file again: it is not added twice, and indexing goes on.
    assert upload(client, data, "copy.pdf").json() == {"id": saved["id"], "new": False}
    assert client.post(url).json()["indexed"] == count
    assert client.post(url).json()["indexed"] == count
    assert fake_ai["embedded"] == count  # every chunk was sent exactly once
    assert len(client.get("/api/documents").json()) == 1


def test_indexing_waits_for_the_free_limit(new_visitor, fake_ai, monkeypatch, pdf):
    client = new_visitor()
    saved = upload(client, pdf(["Some text"])).json()

    def full(*_):
        raise limits.LimitReached("busy", seconds=15)
    monkeypatch.setattr(limits, "reserve", full)
    assert client.post(f"/api/documents/{saved['id']}/index").json() == {"indexed": 0, "chunks": 1, "wait": 15}
    monkeypatch.setattr(limits, "reserve", lambda *_: (_ for _ in ()).throw(limits.LimitReached("tomorrow")))
    response = client.post(f"/api/documents/{saved['id']}/index")
    assert (response.status_code, response.json()["detail"]) == (429, "tomorrow")


def test_blank_pages_are_reported(new_visitor, pdf):
    client = new_visitor()
    upload(client, pdf(["Text", "", "More text", ""]))
    assert client.get("/api/documents").json()[0]["skipped_pages"] == [2, 4]


def test_limits_count_each_minute_day_and_visitor(monkeypatch):
    monkeypatch.setitem(limits.LIMITS, "x", limits.Limit(per_minute=3, tokens_per_minute=100, per_day=4, per_visitor=3))

    def refused(*request):
        with pytest.raises(limits.LimitReached) as error:
            limits.reserve(*request)
        return error.value.seconds
    limits.reserve("x", "a", 2, 90)
    assert refused("x", "a", 2, 0) is None  # visitor a's day is full
    assert refused("x", "b", 2, 0) == 15  # this minute's requests are full
    assert refused("x", "b", 1, 20) == 15  # this minute's tokens are full
    limits.reserve("x", "b", 1, 10)
    with db.connect() as conn:
        conn.execute("UPDATE usage SET at = at - interval '2 minutes' WHERE name = 'x'")
        today = conn.execute("SELECT min(at) >= date_trunc('day', now(), 'America/Los_Angeles') AS yes"
                             " FROM usage WHERE name = 'x'").fetchone()["yes"]
    if today:  # not in the first 2 minutes of the day
        assert refused("x", "b", 2, 0) is None  # everybody's day is full
        limits.reserve("x", "b", 1, 0)


def test_monitoring_saves_numbers_but_never_text(new_visitor, fake_ai, monkeypatch, pdf):
    monkeypatch.setenv("ADMIN_PASSWORD", "test-password")
    client = new_visitor()
    saved = upload(client, pdf(["Zebrafish glow"]), "zebra-secret.pdf").json()
    client.post(f"/api/documents/{saved['id']}/index")
    assert client.post("/api/ask", json={"question": "Do zebrafish glow?"}).json()["status"] == "answered"
    assert upload(client, b"%PDF-broken").status_code == 400
    with db.connect() as conn:
        events = conn.execute("SELECT * FROM events").fetchall()
    asked = [e for e in events if e["action"] == "ask"]
    assert (asked[0]["status"], asked[0]["model"], asked[0]["tokens"], asked[0]["pages_found"]) == (
        "answered", ai.ANSWER_MODEL, 7, 1)
    assert "BadPDF" in [e["error"] for e in events]
    page = client.get("/stats", auth=("admin", "test-password"))
    assert page.status_code == 200 and "answered" in page.text
    assert "zebra" not in (str(events) + page.text).lower()


def test_file_limits_are_shown_to_the_visitor(new_visitor, pdf):
    response = upload(new_visitor(), pdf(["x"] * 101))
    assert (response.status_code, response.json()["detail"]) == (400, "This PDF has 101 pages. The limit is 100.")
    assert upload(new_visitor(), b"%PDF-" + b"0" * main.MAX_UPLOAD).status_code == 413
