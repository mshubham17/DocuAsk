"""Prove that visitor A can't reach visitor B's files, using the real app and real Postgres."""
import pytest

from app import db

pytestmark = pytest.mark.usefixtures("database")

SECRET = "Bob keeps the spare key under the blue flowerpot"
QUESTION = {"question": "Where is the spare key?"}


@pytest.fixture
def bob(new_visitor, fake_ai, pdf):
    client = new_visitor()
    client.data = pdf([SECRET])
    client.document = client.post("/api/documents", files={"file": ("bob.pdf", client.data)}).json()["id"]
    client.post(f"/api/documents/{client.document}/index")
    assert "flowerpot" in client.post("/api/ask", json=QUESTION).json()["answer"]
    return client


def names(client):
    return [d["name"] for d in client.get("/api/documents").json()]


def set_age(document, hours):
    with db.connect() as conn:
        conn.execute("UPDATE documents SET created_at = now() - make_interval(hours => %s) WHERE id = %s", (hours, document))


def test_visitor_a_cannot_reach_visitor_b(bob, new_visitor, fake_ai):
    alice = new_visitor()
    assert names(alice) == []
    fake_ai["asked"].clear()
    # The same question that Bob asked: no search result, and no saved answer of his.
    reply = alice.post("/api/ask", json=QUESTION)
    assert reply.json()["status"] == "not_found" and "flowerpot" not in reply.text
    assert fake_ai["asked"] == []
    page = f"/api/documents/{bob.document}/pages/1"
    assert SECRET in bob.get(page).json()["text"]
    assert alice.get(page).status_code == 404 and SECRET not in alice.get(page).text
    assert alice.post(f"/api/documents/{bob.document}/index").status_code == 404
    assert alice.delete(f"/api/documents/{bob.document}").status_code == 404
    # Uploading the same file gives Alice her own copy, and doesn't reveal that Bob has it.
    mine = alice.post("/api/documents", files={"file": ("mine.pdf", bob.data)}).json()
    assert mine["new"] and mine["id"] != bob.document
    alice.delete(f"/api/documents/{mine['id']}")
    assert names(alice) == [] and names(bob) == ["bob.pdf"]


def test_guessed_cookies_do_not_work(bob, new_visitor):
    with db.connect() as conn:
        owner = conn.execute("SELECT visitor FROM documents WHERE id = %s", (bob.document,)).fetchone()["visitor"]
    for cookie in (owner, "sample", "", "x" * 43, "%' OR 1=1 --"):  # even the stored hash is not a way in
        mallory = new_visitor()
        mallory.cookies.set("visitor", cookie)
        assert names(mallory) == []


def test_delete_now_removes_everything(bob):
    assert bob.delete(f"/api/documents/{bob.document}").json() == {"deleted": True}
    assert names(bob) == []
    assert "flowerpot" not in bob.post("/api/ask", json=QUESTION).text
    with db.connect() as conn:
        for table in ("pages", "chunks"):
            assert conn.execute(f"SELECT count(*) AS n FROM {table} WHERE document_id = %s", (bob.document,)).fetchone()["n"] == 0


def test_uploads_stop_working_after_24_hours_and_are_deleted(bob, new_visitor, monkeypatch):
    set_age(bob.document, 23)
    assert names(bob) == ["bob.pdf"]
    set_age(bob.document, 25)
    assert bob.get(f"/api/documents/{bob.document}/pages/1").status_code == 404
    # Invisible at once, even before the cleanup runs.
    assert names(bob) == [] and "flowerpot" not in bob.post("/api/ask", json=QUESTION).text
    monkeypatch.setenv("CRON_SECRET", "test")
    assert new_visitor().get("/api/cleanup", headers={"Authorization": "Bearer test"}).json()["deleted"] == 1


def test_everyone_can_search_samples_but_nobody_can_change_them(new_visitor, fake_ai):
    chunks = [{"page": 1, "text": "The Moon has no weather"}]
    sample, _ = db.add_document(db.SAMPLE, "s", "moon.pdf", ["The Moon has no weather"], chunks)
    try:
        alice = new_visitor()
        assert names(alice) == ["moon.pdf"]
        assert "Moon" in alice.post("/api/ask", json={"question": "Does the Moon have weather?"}).json()["answer"]
        assert alice.delete(f"/api/documents/{sample}").status_code == 404
        set_age(sample, 1000)
        db.delete_expired()
        assert names(alice) == ["moon.pdf"]
    finally:
        with db.connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = %s", (sample,))
