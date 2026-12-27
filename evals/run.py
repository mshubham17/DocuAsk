"""Run the 40 test questions through the real app code and save the scores.

    python -m evals.run --note "what changed"     full run (up to 40 Gemini answers)
    python -m evals.run --search-only             top-5 score only (no Gemini answers)

The first full run becomes the baseline. Later runs are compared with it.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from google.genai.errors import APIError
from psycopg import sql

from app import ai, answering, chunker, db, search
from app.limits import estimate_tokens
from app.pdf_reader import read_pages
from evals.cache import Cache, DailyLimit, Quota
from evals.scoring import changes, score_question, summarize

HERE = Path(__file__).parent
SAMPLES = HERE.parent / "samples"
QUESTIONS = HERE / "questions.json"
BASELINE = HERE / "baseline.json"
EXPECTED = HERE / "expected.json"  # the search scores that --check protects
EMBEDDINGS = SAMPLES / "embeddings.npz"  # so --check and evals.samples need no Gemini quota
RESULTS = HERE / "results"

# Google's free limits, from AI Studio in December 2026, and what we allow ourselves.
#   gemini-embedding-2:    100 requests and 30,000 tokens a minute, 1,000 requests a day
#   gemini-3.5-flash-lite: 15 requests a minute, 50 a day (maybe 500, not confirmed yet)
EMBEDDING_LIMITS = {"per_minute": 90, "tokens_per_minute": 25_000, "per_day": 1000}
ANSWER_LIMITS = {"per_minute": 12, "tokens_per_minute": 200_000, "per_day": 50}
BATCH_TEXTS, BATCH_TOKENS = 30, 8_000


def settings() -> dict:
    return {
        "search": "vector + keywords" if search.KEYWORDS else "vector", "top_k": search.TOP_K,
        "rerank": search.RERANK, "max_per_document": search.MAX_PER_DOCUMENT,
        "chunk_size": chunker.CHUNK_SIZE, "chunk_overlap": chunker.CHUNK_OVERLAP,
        "embedding_model": ai.EMBEDDING_MODEL, "embedding_size": ai.EMBEDDING_SIZE,
        "answer_model": ai.ANSWER_MODEL,
    }


def batches(items: list[tuple[int, str]]):
    """Group texts so that no batch has too many texts or too many tokens."""
    batch, total = [], 0
    for index, text in items:
        tokens = estimate_tokens(text)
        if batch and (len(batch) == BATCH_TEXTS or total + tokens > BATCH_TOKENS):
            yield batch, total
            batch, total = [], 0
        batch.append((index, text))
        total += tokens
    if batch:
        yield batch, total


def use_cache(cache: Cache) -> tuple[Quota, Quota]:
    """Put the cache and the limits between the app and Gemini."""
    real_embed, real_ask = ai._embed, ai.ask_model
    embed_quota = Quota(cache, ai.EMBEDDING_MODEL, **EMBEDDING_LIMITS)
    answer_quota = Quota(cache, ai.ANSWER_MODEL, **ANSWER_LIMITS)

    def embed(texts):
        def key(text):
            return "embedding", ai.EMBEDDING_MODEL, ai.EMBEDDING_SIZE, text
        vectors = [cache.get(*key(text)) for text in texts]
        missing = [(i, texts[i]) for i, vector in enumerate(vectors) if vector is None]
        for batch, tokens in batches(missing):
            if not os.environ.get("GEMINI_API_KEY"):
                sys.exit("The samples, questions or chunks changed, so new embeddings are needed."
                         " Run this on your computer: python -m evals.run --search-only --save")
            embed_quota.wait(len(batch), tokens)
            for (i, text), vector in zip(batch, real_embed([text for _, text in batch]), strict=True):
                vectors[i] = vector
                cache.put(vector, *key(text))
        return vectors

    def ask_model(question, chunks):
        request = ("answer", ai.ANSWER_MODEL, ai.INSTRUCTIONS, question,
                   [[c["document"], c["page"], c["text"]] for c in chunks])
        saved = cache.get(*request)
        if saved is None:
            answer_quota.wait(1, estimate_tokens(ai.INSTRUCTIONS + question + "".join(c["text"] for c in chunks)))
            saved = real_ask(question, chunks).model_dump()
            cache.put(saved, *request)
        return ai.Reply.model_validate(saved)

    ai._embed, ai.ask_model = embed, ask_model
    return embed_quota, answer_quota


def load_samples() -> None:
    """Index the sample PDFs. Continues where an interrupted run stopped."""
    db.create_tables()
    for file in sorted(SAMPLES.glob("*.pdf")):
        data = file.read_bytes()
        pages = read_pages(data)
        document_id, new = db.add_document(
            db.SAMPLE, hashlib.sha256(data).hexdigest(), file.name, pages, chunker.split_pages(pages))
        if new:
            print(f"Indexing {file.name}", flush=True)
        while db.index_batch(db.SAMPLE, document_id, ai.embed_chunks):
            pass


def use_own_schema() -> None:
    """Keep test documents away from visitors: one schema per combination of index settings."""
    index = ["v2", chunker.CHUNK_SIZE, chunker.CHUNK_OVERLAP, ai.EMBEDDING_MODEL, ai.EMBEDDING_SIZE]
    index += [hashlib.sha256(file.read_bytes()).hexdigest() for file in sorted(SAMPLES.glob("*.pdf"))]
    db.SCHEMA = "eval_" + hashlib.sha256(json.dumps(index).encode()).hexdigest()[:12]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(db.SCHEMA)))


def run_questions(questions: list[dict], search_only: bool) -> list[dict]:
    for question in questions:
        ai.embed_question(question["question"])  # one by one, to respect the speed limit
    with ThreadPoolExecutor(5) as pool:  # the vectors are saved now, so this only waits for the database
        searches = list(pool.map(lambda q: search.find_chunks(q["question"]), questions))
    rows = []
    for question, chunks in zip(questions, searches, strict=True):
        result = None if search_only else answering.answer_from_chunks(question["question"], chunks)
        rows.append(score_question(question, chunks, result))
        print(".", end="", flush=True)
    print()
    return rows


def show(report: dict, before: dict | None) -> None:
    def cell(score):
        return f"{score[0]}/{score[1]}" + (f" ({score[0] / score[1]:.0%})" if score[1] else "")

    print(f"\n{'':36}{'before':>14}{'after':>14}" if before else "")
    for name, score in report["scores"].items():
        old = f"{cell(before['scores'][name]) if name in before['scores'] else 'not measured':>14}" if before else ""
        print(f"{name:36}{old}{cell(score):>14}")
    if before:
        print("\nQuestions that changed:")
        print("\n".join(changes(before["questions"], report["questions"])) or "none")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score DocuAsk on the 40 test questions.")
    parser.add_argument("--note", default="", help="what changed in this run")
    parser.add_argument("--search-only", action="store_true", help="skip the answers and use no answer quota")
    parser.add_argument("--compare", type=Path, default=BASELINE, help="an earlier result to compare with")
    # Try a setting without changing the app. The app's own values are in app/search.py and app/chunker.py.
    parser.add_argument("--chunk-size", type=int, default=chunker.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=chunker.CHUNK_OVERLAP)
    parser.add_argument("--keywords", action=argparse.BooleanOptionalAction, default=search.KEYWORDS)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=search.RERANK)
    parser.add_argument("--max-per-document", type=int, default=search.MAX_PER_DOCUMENT)
    parser.add_argument("--save", action="store_true", help="save these embeddings and scores for --check")
    parser.add_argument("--check", action="store_true", help="fail if the search scores are lower than the saved ones")
    args = parser.parse_args()
    chunker.CHUNK_SIZE, chunker.CHUNK_OVERLAP = args.chunk_size, args.chunk_overlap
    search.KEYWORDS, search.RERANK, search.MAX_PER_DOCUMENT = args.keywords, args.rerank, args.max_per_document
    load_dotenv(HERE.parent / ".env")

    fingerprint = hashlib.sha256(QUESTIONS.read_bytes()).hexdigest()
    before = json.loads(args.compare.read_text()) if args.compare.exists() else None
    if before and before["questions_sha256"] != fingerprint:
        sys.exit("The questions or answer key changed since that result, so the scores can't be compared.")

    cache = Cache(HERE / "cache.sqlite", EMBEDDINGS)
    quotas = use_cache(cache)
    try:
        use_own_schema()
        load_samples()
        rows = run_questions(json.loads(QUESTIONS.read_text()), args.search_only)
    except DailyLimit as limit:
        sys.exit(f"\nStopped before going over a daily limit. {limit}. Run the same command tomorrow to continue.")
    except APIError as error:
        reason = "a free limit was reached" if error.code == 429 else f"Gemini returned error {error.code}"
        sys.exit(f"\nStopped: {reason}. No scores were saved. Run the same command later to continue.")

    now = datetime.now().astimezone()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE)
    report = {
        "date": now.isoformat(timespec="seconds"), "note": args.note, "search_only": args.search_only,
        "commit": commit.stdout.strip(), "settings": settings(),
        "questions_sha256": fingerprint,
        "requests_sent_to_gemini": cache.misses,
        "scores": summarize(rows), "questions": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    path = RESULTS / f"{now:%Y-%m-%d_%H%M%S_%f}{'_search-only' if args.search_only else ''}.json"
    path.write_text(text)
    show(report, before)
    print("\nUsed today:", ", ".join(f"{q.model} {q.used_today()}/{q.per_day}" for q in quotas))
    print(f"Saved {path.relative_to(HERE.parent)}")
    if not BASELINE.exists() and not args.search_only:
        BASELINE.write_text(text)
        print("This first full run is now the baseline.")
    if args.save:
        cache.save_used_embeddings(EMBEDDINGS)
        EXPECTED.write_text(json.dumps(protected(report), indent=1) + "\n")
    if args.check:
        expected = json.loads(EXPECTED.read_text())
        lower = [name for name, score in protected(report).items() if score[0] < expected[name][0]]
        if lower:
            sys.exit(f"FAILED: lower than expected: {', '.join(lower)}. Expected {expected}")
        print("Search quality is as expected.")


def protected(report: dict) -> dict:
    return {name: score for name, score in report["scores"].items() if name.endswith("in top 5")}


if __name__ == "__main__":
    main()
