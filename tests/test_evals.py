"""Check the scoring rules and the cache with made-up replies."""
import pytest

from app import ai
from evals import cache as cache_module
from evals import run
from evals.cache import Cache, Limiter
from evals.scoring import changes, mentions, score_question, summarize

A, B, C = ({"document": "a.pdf", "page": n} for n in (1, 2, 3))
MULTI = {"id": "M01", "type": "multi", "question": "?", "facts": [["5"], ["eat", "food"]], "evidence": [[A, B], [C]]}
NONE = {"id": "N01", "type": "no_answer", "question": "?", "facts": [], "evidence": []}


def reply(status, answer="", *citations):
    return {"status": status, "answer": answer, "citations": list(citations)}


@pytest.mark.parametrize("text, option, expected", [
    ("It took 5 days.", "5", True), ("It took 50 days.", "5", False), ("It took 2.5 days.", "5", False),
    ("In 2019", "19", False), ("5,000 pots", "5", False), ("Ends in 5.", "5", True), ("$16.05", "$16", False),
    ("About $16.00", "$16", True), ("to 1,420 °C", "1,420", True), ("Contamination", "contaminat", True),
])
def test_facts_match_whole_numbers_only(text, option, expected):
    assert mentions(text, option) is expected


def test_multi_page_question_needs_every_page():
    assert score_question(MULTI, [B, C], None)["top5"]
    assert not score_question(MULTI, [A, B], None)["top5"]


def test_answer_needs_every_fact_and_a_verified_quote():
    assert score_question(MULTI, [], reply("answered", "5, to eat", A, C))["correct"]
    assert not score_question(MULTI, [], reply("answered", "5", A, C))["correct"]
    assert not score_question(MULTI, [], reply("unverified", "5, to eat"))["correct"]


def test_scores_count_the_right_questions():
    wrong_page = {"document": "b.pdf", "page": 1}
    rows = [score_question(MULTI, [A, C], reply("answered", "5 food", A, wrong_page)),
            score_question(NONE, [A], reply("unverified"))]
    scores = summarize(rows)
    assert scores["Right pages in top 5"] == [1, 1]  # the no-answer question is left out
    assert scores["Citations on a right page"] == [1, 2]
    assert scores["Answers citing every needed page"] == [0, 1]
    assert scores['Correct "not in your documents"'] == [0, 1]


def test_changed_questions_are_listed():
    before, after = [score_question(MULTI, [A], None)], [score_question(MULTI, [A, C], None)]
    assert changes(before, after) == ["M01 top 5: fail -> PASS  ?"]
    assert changes(after, after) == []


def test_same_request_is_sent_once(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(ai, "_embed", lambda texts: sent.append(len(texts)) or [[1.0]] * len(texts))
    monkeypatch.setattr(ai, "ask_model", lambda q, c: sent.append(q) or ai.ModelAnswer(found=False, answer="", citations=[]))
    run.use_cache(Cache(tmp_path / "cache.sqlite"))
    chunk = {"document": "a.pdf", "page": 1, "text": "x"}
    for _ in range(2):
        ai.embed_chunks("a", [str(i) for i in range(40)])
        ai.ask_model("Q", [chunk])
    assert sent == [30, 10, "Q"]
    ai.ask_model("Q", [chunk | {"text": "y"}])  # different search results are a new request
    assert sent[-1] == "Q" and len(sent) == 4


def test_limiter_waits_for_a_free_minute(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cache_module.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    limiter = Limiter(10)
    limiter.wait(10)
    assert clock[0] == 0
    limiter.wait(1)
    assert clock[0] > 60
