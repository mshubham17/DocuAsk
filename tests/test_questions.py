"""Check the answer key against the PDFs, so the scores can be trusted."""
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from app.pdf_reader import read_pages
from app.quotes import quote_on_page

ROOT = Path(__file__).parent.parent
QUESTIONS = json.loads((ROOT / "evals" / "questions.json").read_text())


@lru_cache
def pages(document):
    return read_pages((ROOT / "samples" / document).read_bytes())


def test_there_are_20_simple_10_multi_and_10_unanswerable_questions():
    assert Counter(q["type"] for q in QUESTIONS) == {"simple": 20, "multi": 10, "no_answer": 10}
    assert len({q["id"] for q in QUESTIONS}) == len({q["question"] for q in QUESTIONS}) == 40


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_answer_key(q):
    if q["type"] == "no_answer":
        assert q["evidence"] == q["facts"] == []
        return
    # The expected answer must pass its own fact check.
    assert all(any(option in q["answer"].lower() for option in fact) for fact in q["facts"])
    # Each group is one fact we need; any page in the group is enough.
    for group in q["evidence"]:
        for item in group:
            assert quote_on_page(item["quote"], pages(item["document"])[item["page"] - 1]), item
    groups = [{(e["document"], e["page"]) for e in group} for group in q["evidence"]]
    assert len(groups) == 1 if q["type"] == "simple" else len(groups) >= 2
    assert len(set.union(*groups)) == sum(map(len, groups))  # no page can satisfy two groups
