"""Test retry, backup model and the fallback to keyword search, with pretend failures."""
import httpx2
import pytest
from google.genai.errors import ClientError, ServerError

from app import ai, reliable
from app.limits import LimitReached

BUSY = ServerError(503, {"error": {"message": "overloaded"}})
OVER_LIMIT = ClientError(429, {"error": {"message": "quota"}})


@pytest.fixture
def models(monkeypatch):
    """Set what each model does, in order. Returns the list of models that were called."""
    called = []

    def play(gemini, groq=None):
        def fake(name, results):
            results = iter(results)

            def call(*_):
                called.append(name)
                result = next(results)
                if isinstance(result, Exception):
                    raise result
                return ai.Reply(found=False, answer="", citations=[], model=name)
            return call
        monkeypatch.setattr(ai, "ask_model", fake("gemini", gemini))
        monkeypatch.setattr(ai, "ask_backup", fake("groq", groq or []))
        return called

    monkeypatch.setattr(reliable, "RETRY_AFTER", 0)
    monkeypatch.setattr(reliable, "reserve", lambda *_, **__: None)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    return play


@pytest.mark.parametrize("gemini, groq, expected", [
    (["ok"], [], ["gemini"]),
    ([BUSY, "ok"], [], ["gemini", "gemini"]),
    ([httpx2.ReadTimeout("slow"), BUSY], ["ok"], ["gemini", "gemini", "groq"]),
    ([OVER_LIMIT], ["ok"], ["gemini", "groq"]),  # asking again would not help
])
def test_retry_then_backup(models, gemini, groq, expected):
    called = models(gemini, groq)
    assert reliable.ask("Q", [], "v").model == expected[-1]
    assert called == expected


def test_everything_down_or_no_backup_key(models, monkeypatch):
    models([BUSY, BUSY], [BUSY])
    with pytest.raises(reliable.Unavailable):
        reliable.ask("Q", [], "v")
    called = models([BUSY, BUSY], ["ok"])
    called.clear()
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(reliable.Unavailable):
        reliable.ask("Q", [], "v")
    assert called == ["gemini", "gemini"]


def test_our_own_limit_skips_gemini(models, monkeypatch):
    def reserve(name, *_, **__):
        if name == ai.ANSWER_MODEL:
            raise LimitReached("full")
    called = models([], ["ok"])
    monkeypatch.setattr(reliable, "reserve", reserve)
    assert reliable.ask("Q", [], "v").model == "groq" and called == ["groq"]


def test_question_embedding_failure_means_keywords_only(models, monkeypatch):
    def fail(_):
        raise BUSY
    models([])
    monkeypatch.setattr(ai, "embed_question", fail)
    assert reliable.embed_question("Q", "v") is None


def test_backup_request_and_reply(monkeypatch):
    sent = {}

    def post(url, **kwargs):
        sent.update(kwargs, url=url)
        content = '{"found": true, "answer": "A", "citations": [{"source": 1, "quote": "text"}]}'
        return httpx2.Response(200, request=httpx2.Request("POST", url), json={
            "choices": [{"message": {"content": content}}], "usage": {"total_tokens": 12}})
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(httpx2, "post", post)
    reply = ai.ask_backup("Q", [{"document": "a.pdf", "page": 1, "text": "text"}])
    assert (reply.answer, reply.model, reply.tokens) == ("A", ai.BACKUP_MODEL, 12)
    assert sent["json"]["messages"][0]["content"] == ai.INSTRUCTIONS  # the same safety rules
