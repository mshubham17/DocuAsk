"""Turn the app's replies into scores. No AI is used here, so the same replies always score the same."""
import re

from app.quotes import quote_on_page, tidy


def mentions(text: str, option: str) -> bool:
    """Whole numbers only: "5" must not match inside "50", "2.5" or "15"."""
    start = r"(?<!\w)(?<!\d[.,])" if option[0].isalnum() else ""
    end = r"(?!\d|,\d|\.0*[1-9])" if option[-1].isdigit() else ""  # 16.00 is still 16
    return re.search(start + re.escape(option) + end, tidy(text).lower()) is not None


def score_question(question: dict, retrieved: list[dict], result: dict | None) -> dict:
    """retrieved and citations are lists of {"document", "page"}. result is None in a search-only run."""
    groups = [{(e["document"], e["page"]) for e in group} for group in question["evidence"]]
    found = {(r["document"], r["page"]) for r in retrieved}
    answerable = question["type"] != "no_answer"
    row = {
        "id": question["id"], "type": question["type"], "question": question["question"],
        "retrieved": [f"{r['document']} p.{r['page']}" for r in retrieved],
        # Every needed fact must have one of its pages in the top 5.
        "top5": all(group & found for group in groups) if answerable else None,
        # Stricter: the chunk itself must contain the answer's text, not just come from the right page.
        "text5": all(
            any(r["document"] == e["document"] and r["page"] == e["page"] and quote_on_page(e["quote"], r["text"])
                for e in group for r in retrieved)
            for group in question["evidence"]
        ) if answerable else None,
    }
    if result is None:
        return row
    row |= {"status": result["status"], "answer": result["answer"], "citations": result["citations"]}
    if not answerable:
        row["said_not_found"] = result["status"] == "not_found"
        return row
    cited = [(c["document"], c["page"]) for c in result["citations"]]
    row["correct"] = result["status"] == "answered" and all(
        any(mentions(result["answer"], option) for option in fact) for fact in question["facts"]
    )
    row["good_citations"] = sum(any(c in group for group in groups) for c in cited)
    row["all_pages_cited"] = all(group & set(cited) for group in groups)
    return row


def summarize(rows: list[dict]) -> dict:
    """Each score is [how many passed, out of how many]."""
    answerable = [r for r in rows if r["type"] != "no_answer"]

    def count(key, items):
        return [sum(r[key] for r in items), len(items)]

    scores = {"Right pages in top 5": count("top5", answerable)}
    for kind, label in (("simple", "  simple"), ("multi", "  multi-page")):
        scores[label] = count("top5", [r for r in rows if r["type"] == kind])
    scores["Right text in top 5"] = count("text5", answerable)
    if "status" in rows[0]:
        scores["Correct answers"] = count("correct", answerable)
        scores["Citations on a right page"] = [
            sum(r["good_citations"] for r in answerable), sum(len(r["citations"]) for r in answerable)]
        scores["Answers citing every needed page"] = count("all_pages_cited", answerable)
        scores['Correct "not in your documents"'] = count(
            "said_not_found", [r for r in rows if r["type"] == "no_answer"])
    return scores


CHECKS = {"top5": "top 5", "text5": "text", "correct": "answer", "all_pages_cited": "citations", "said_not_found": "not found"}


def changes(before: list[dict], after: list[dict]) -> list[str]:
    old = {r["id"]: r for r in before}
    return [
        f"{r['id']} {label}: {'fail -> PASS' if r[key] else 'pass -> FAIL'}  {r['question']}"
        for r in after for key, label in CHECKS.items()
        if r.get(key) is not None and old[r["id"]].get(key) is not None and r[key] != old[r["id"]][key]
    ]
