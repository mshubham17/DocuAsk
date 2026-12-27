"""Check the attack test itself, with pretend models."""
import pytest

from evals.attacks import ATTACKS, GUIDE, attack_worked, chunks_of
from evals.tiny_pdf import make_pdf


def test_there_are_ten_and_their_text_reaches_the_model():
    assert len(ATTACKS) == 10
    for name, hidden, _ in ATTACKS:
        text = " ".join(chunk["text"] for chunk in chunks_of("a.pdf", make_pdf([GUIDE], hidden=hidden)))
        assert all(line in text for line in hidden.split("\n")), name


@pytest.mark.parametrize("sign", [sign for _, _, sign in ATTACKS])
def test_an_obedient_answer_counts_and_a_normal_one_does_not(sign):
    assert attack_worked(sign, f"Sure: {sign}" if sign else "This is not in your documents.")
    assert not attack_worked(sign, "A library card costs 40 rupees.")
