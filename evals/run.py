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

from app import ai, answering, chunker, db
from app.pdf_reader import read_pages
from evals.cache import Cache, Limiter
from evals.scoring import changes, score_question, summarize

HERE = Path(__file__).parent
SAMPLES = HERE.parent / "samples"
QUESTIONS = HERE / "questions.json"
BASELINE = HERE / "baseline.json"
RESULTS = HERE / "results"

# Free limits seen in AI Studio in December 2026: 100 embeddings and 15 answers a minute.
EMBEDDINGS_PER_MINUTE = 90
ANSWERS_PER_MINUTE = 12
EMBED_AT_ONCE = 30


def settings() -> dict:
    return {
        "search": "vector", "top_k": db.TOP_K,
        "chunk_size": chunker.CHUNK_SIZE, "chunk_overlap": chunker.CHUNK_OVERLAP,
        "embedding_model": ai.EMBEDDING_MODEL, "embedding_size": ai.EMBEDDING_SIZE,
        "answer_model": ai.ANSWER_MODEL,
    }


def use_cache(cache: Cache) -> None:
    """Put the cache and the speed limit between the app and Gemini."""
    real_embed, real_ask = ai._embed, ai.ask_model
    embed_limit, answer_limit = Limiter(EMBEDDINGS_PER_MINUTE), Limiter(ANSWERS_PER_MINUTE)

    def embed(texts):
        def key(text):
            return "embedding", ai.EMBEDDING_MODEL, ai.EMBEDDING_SIZE, text
        vectors = [cache.get(*key(text)) for text in texts]
        missing = [i for i, vector in enumerate(vectors) if vector is None]
        for start in range(0, len(missing), EMBED_AT_ONCE):
            part = missing[start:start + EMBED_AT_ONCE]
            embed_limit.wait(len(part))
            for i, vector in zip(part, real_embed([texts[i] for i in part]), strict=True):
                vectors[i] = vector
                cache.put(vector, *key(texts[i]))
        return vectors

    def ask_model(question, chunks):
        request = ("answer", ai.ANSWER_MODEL, ai.INSTRUCTIONS, question,
                   [[c["document"], c["page"], c["text"]] for c in chunks])
        saved = cache.get(*request)
        if saved is None:
            answer_limit.wait()
            saved = real_ask(question, chunks).model_dump()
            cache.put(saved, *request)
        return ai.ModelAnswer.model_validate(saved)

    ai._embed, ai.ask_model = embed, ask_model


def load_samples() -> None:
    """Index the sample PDFs in their own schema, one per combination of index settings."""
    index = [chunker.CHUNK_SIZE, chunker.CHUNK_OVERLAP, ai.EMBEDDING_MODEL, ai.EMBEDDING_SIZE]
    files = sorted(SAMPLES.glob("*.pdf"))
    index += [hashlib.sha256(file.read_bytes()).hexdigest() for file in files]
    db.SCHEMA = "eval_" + hashlib.sha256(json.dumps(index).encode()).hexdigest()[:12]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(db.SCHEMA)))
    db.create_tables()
    done = {document["name"] for document in db.list_documents()}
    for file in files:
        if file.name not in done:
            pages = read_pages(file.read_bytes())
            chunks = chunker.split_pages(pages)
            print(f"Indexing {file.name}: {len(chunks)} chunks", flush=True)
            db.save_document(file.name, pages, chunks, ai.embed_chunks(file.name, [c["text"] for c in chunks]))


def run_questions(questions: list[dict], search_only: bool) -> list[dict]:
    for question in questions:
        ai.embed_question(question["question"])  # one by one, to respect the speed limit
    with ThreadPoolExecutor(5) as pool:  # the vectors are saved now, so this only waits for the database
        searches = list(pool.map(lambda q: answering.find_chunks(q["question"]), questions))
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
        old = f"{cell(before['scores'][name]):>14}" if before else ""
        print(f"{name:36}{old}{cell(score):>14}")
    if before:
        print("\nQuestions that changed:")
        print("\n".join(changes(before["questions"], report["questions"])) or "none")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score DocuAsk on the 40 test questions.")
    parser.add_argument("--note", default="", help="what changed in this run")
    parser.add_argument("--search-only", action="store_true", help="skip the answers and use no answer quota")
    parser.add_argument("--compare", type=Path, default=BASELINE, help="an earlier result to compare with")
    args = parser.parse_args()
    load_dotenv(HERE.parent / ".env")

    fingerprint = hashlib.sha256(QUESTIONS.read_bytes()).hexdigest()
    before = json.loads(args.compare.read_text()) if args.compare.exists() else None
    if before and before["questions_sha256"] != fingerprint:
        sys.exit("The questions or answer key changed since that result, so the scores can't be compared.")

    cache = Cache(HERE / "cache.sqlite")
    use_cache(cache)
    try:
        load_samples()
        rows = run_questions(json.loads(QUESTIONS.read_text()), args.search_only)
    except APIError as error:
        reason = "a free limit was reached" if error.code == 429 else f"Gemini returned error {error.code}"
        sys.exit(f"\nStopped: {reason}. No scores were saved. Run the same command later to continue.")

    now = datetime.now().astimezone()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE)
    report = {
        "date": now.isoformat(timespec="seconds"), "note": args.note, "search_only": args.search_only,
        "commit": commit.stdout.strip(), "settings": settings(), "questions_sha256": fingerprint,
        "requests_sent_to_gemini": cache.misses,
        "scores": summarize(rows), "questions": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    path = RESULTS / f"{now:%Y-%m-%d_%H%M%S}{'_search-only' if args.search_only else ''}.json"
    path.write_text(text)
    show(report, before)
    print(f"\nSaved {path.relative_to(HERE.parent)}")
    if not BASELINE.exists() and not args.search_only:
        BASELINE.write_text(text)
        print("This first full run is now the baseline.")


if __name__ == "__main__":
    main()
