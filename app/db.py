"""Everything that talks to Postgres (Neon)."""
import json
import os
import time
from contextlib import contextmanager

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from app.ai import EMBEDDING_SIZE

SCHEMA = "public"  # the tests switch this, so they never touch visitors' documents
SAMPLE = "sample"  # owner of the sample PDFs. A visitor's id is a long hash, so it can never be this.
BATCH = 20  # chunks indexed per request
KEEP = "interval '24 hours'"

TABLES = f"""
CREATE TABLE IF NOT EXISTS documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    visitor text NOT NULL,
    file_hash text NOT NULL,
    name text NOT NULL,
    page_count integer NOT NULL,
    skipped_pages integer[] NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (visitor, file_hash)
);
CREATE TABLE IF NOT EXISTS pages (
    document_id bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
    page_number integer NOT NULL,
    text text NOT NULL,
    PRIMARY KEY (document_id, page_number)
);
-- A chunk without an embedding is still waiting to be indexed.
CREATE TABLE IF NOT EXISTS chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL,
    page_number integer NOT NULL,
    text text NOT NULL,
    embedding vector({EMBEDDING_SIZE}),
    FOREIGN KEY (document_id, page_number) REFERENCES pages ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_page ON chunks (document_id, page_number);
CREATE INDEX IF NOT EXISTS chunks_words ON chunks USING gin (to_tsvector('english', text));
CREATE TABLE IF NOT EXISTS answers (
    visitor text NOT NULL,
    key text NOT NULL,
    answer jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (visitor, key)
);
CREATE TABLE IF NOT EXISTS usage (
    at timestamptz NOT NULL DEFAULT clock_timestamp(),
    name text NOT NULL,
    visitor text NOT NULL,
    requests integer NOT NULL,
    tokens integer NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_name_at ON usage (name, at);
-- Monitoring. There is no column for document text, questions, file names or visitors.
CREATE TABLE IF NOT EXISTS events (
    at timestamptz NOT NULL DEFAULT now(),
    action text NOT NULL,
    status text NOT NULL,
    milliseconds integer NOT NULL,
    model text,
    tokens integer,
    pages_found integer,
    error text
);
CREATE INDEX IF NOT EXISTS events_at ON events (at);
"""


_idle = []  # open connections waiting to be used again, with the time they were last used


def _open():
    """Opening a connection is slow, so reuse one from the last minute if possible."""
    while _idle:
        conn, used = _idle.pop()
        if time.monotonic() - used < 60:  # Neon closes connections when it sleeps, after 5 minutes
            return conn
        conn.close()
    return psycopg.connect(
        os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=15, prepare_threshold=None, autocommit=True)


@contextmanager
def connect():
    """Open one transaction: everything inside is saved, or nothing is."""
    conn = _open()
    try:
        with conn.transaction():
            conn.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(SCHEMA)))
            yield conn
    finally:
        if not conn.closed:
            _idle.append((conn, time.monotonic()))


def create_tables() -> None:
    with connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        conn.execute(TABLES)


def _vector(values: list[float]) -> str:
    return "[" + ",".join(map(str, values)) + "]"


# ---- Documents. Every query names the visitor, so one visitor can never reach another's files. ----

# Rows a visitor may see: the samples, and their own uploads for 24 hours.
_VISIBLE = f"(d.visitor = '{SAMPLE}' OR (d.visitor = %(visitor)s AND d.created_at > now() - {KEEP}))"


def add_document(visitor: str, file_hash: str, name: str, pages: list[str], chunks: list[dict]) -> tuple[int, bool]:
    """Save the text, ready to be indexed. Returns (id, True), or (id of the same file, False)."""
    owner = {"visitor": visitor, "hash": file_hash}
    with connect() as conn, conn.cursor() as cur:
        cur.execute(f"DELETE FROM documents WHERE visitor = %(visitor)s AND visitor <> '{SAMPLE}'"
                    f" AND created_at <= now() - {KEEP}", owner)
        same = cur.execute(f"SELECT id FROM documents d WHERE file_hash = %(hash)s AND {_VISIBLE}", owner).fetchone()
        if same:
            return same["id"], False
        skipped = [number for number, text in enumerate(pages, start=1) if not text.strip()]
        new = cur.execute(
            "INSERT INTO documents (visitor, file_hash, name, page_count, skipped_pages)"
            " VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING id",
            (visitor, file_hash, name, len(pages), skipped),
        ).fetchone()
        if not new:  # the same file was uploaded twice at the same moment
            return cur.execute("SELECT id FROM documents WHERE visitor = %(visitor)s AND file_hash = %(hash)s",
                               owner).fetchone()["id"], False
        cur.executemany(
            "INSERT INTO pages (document_id, page_number, text) VALUES (%s, %s, %s)",
            [(new["id"], number, text) for number, text in enumerate(pages, start=1)],
        )
        cur.executemany(
            "INSERT INTO chunks (document_id, page_number, text) VALUES (%s, %s, %s)",
            [(new["id"], chunk["page"], chunk["text"]) for chunk in chunks],
        )
    return new["id"], True


def list_documents(visitor: str) -> list[dict]:
    with connect() as conn:
        return conn.execute(f"""
            SELECT d.id, d.name, d.page_count, d.skipped_pages, d.visitor = '{SAMPLE}' AS sample,
                   count(c.id) AS chunks, count(c.embedding) AS indexed
            FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
            WHERE {_VISIBLE} GROUP BY d.id ORDER BY sample, d.id
            """, {"visitor": visitor}).fetchall()


def get_page(visitor: str, document_id: int, number: int) -> dict | None:
    with connect() as conn:
        return conn.execute(f"""
            SELECT d.name, d.page_count, p.page_number AS page, p.text
            FROM documents d JOIN pages p ON p.document_id = d.id
            WHERE d.id = %(document)s AND p.page_number = %(page)s AND {_VISIBLE}
            """, {"document": document_id, "page": number, "visitor": visitor}).fetchone()


def index_batch(visitor: str, document_id: int, embed) -> int:
    """Index the next few waiting chunks of the visitor's own document. Returns how many were done.

    The rows stay locked while embed(name, texts) runs, so a second tab skips them
    instead of paying for them twice. If embed fails, they simply stay waiting.
    """
    with connect() as conn, conn.cursor() as cur:
        rows = cur.execute(f"""
            SELECT c.id, c.text, d.name FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE d.id = %(document)s AND d.visitor = %(visitor)s AND {_VISIBLE} AND c.embedding IS NULL
            ORDER BY c.id LIMIT {BATCH} FOR UPDATE OF c SKIP LOCKED
            """, {"document": document_id, "visitor": visitor}).fetchall()
        if rows:
            vectors = embed(rows[0]["name"], [row["text"] for row in rows])
            cur.executemany(
                "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                [(_vector(vector), row["id"]) for row, vector in zip(rows, vectors, strict=True)],
            )
    return len(rows)


def delete_document(visitor: str, document_id: int) -> bool:
    """Delete the visitor's own document, and their saved answers, which may quote it."""
    with connect() as conn:
        deleted = conn.execute(f"DELETE FROM documents WHERE id = %s AND visitor = %s AND visitor <> '{SAMPLE}'",
                               (document_id, visitor)).rowcount
        if deleted:
            conn.execute("DELETE FROM answers WHERE visitor = %s", (visitor,))
    return bool(deleted)


def delete_expired() -> int:
    """Remove what is past its time. Expired uploads are already invisible before this runs."""
    with connect() as conn:
        conn.execute(f"DELETE FROM answers WHERE created_at <= now() - {KEEP}")
        conn.execute("DELETE FROM usage WHERE at <= now() - interval '2 days'")
        conn.execute("DELETE FROM events WHERE at <= now() - interval '30 days'")
        return conn.execute(f"DELETE FROM documents WHERE visitor <> '{SAMPLE}'"
                            f" AND created_at <= now() - {KEEP}").rowcount


# ---- Search ----

# Both searches return the same columns.
_CHUNKS = f"""
    SELECT c.id, d.name AS document, c.document_id, c.page_number AS page, c.text, p.text AS page_text
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    JOIN pages p ON p.document_id = c.document_id AND p.page_number = c.page_number
    WHERE {_VISIBLE}
"""


def search(question_vector: list[float], limit: int, visitor: str) -> list[dict]:
    """Search by meaning. <=> is pgvector's cosine distance: smaller means closer."""
    with connect() as conn:
        return conn.execute(
            _CHUNKS + "AND c.embedding IS NOT NULL ORDER BY c.embedding <=> %(vector)s::vector, c.id LIMIT %(limit)s",
            {"vector": _vector(question_vector), "limit": limit, "visitor": visitor},
        ).fetchall()


def keyword_search(question: str, limit: int, visitor: str) -> list[dict]:
    """Search by words, using Postgres full-text search. Matching more of the words ranks higher."""
    with connect() as conn:
        # Postgres joins the words with & (all must match). A question needs | (any may match).
        words = conn.execute(
            "SELECT replace(plainto_tsquery('english', %s)::text, '&', '|') AS query", (question,)
        ).fetchone()["query"]
        return conn.execute(
            _CHUNKS + """
            AND to_tsvector('english', c.text) @@ %(words)s::tsquery
            ORDER BY ts_rank(to_tsvector('english', c.text), %(words)s::tsquery) DESC, c.id LIMIT %(limit)s
            """,
            {"words": words, "limit": limit, "visitor": visitor},
        ).fetchall()


# ---- Saved answers, one private set per visitor ----

def get_answer(visitor: str, key: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(f"SELECT answer FROM answers WHERE visitor = %s AND key = %s"
                           f" AND created_at > now() - {KEEP}", (visitor, key)).fetchone()
    return row and row["answer"]


def save_answer(visitor: str, key: str, answer: dict) -> None:
    with connect() as conn:
        conn.execute("INSERT INTO answers (visitor, key, answer) VALUES (%s, %s, %s) ON CONFLICT (visitor, key)"
                     " DO UPDATE SET answer = excluded.answer, created_at = now()", (visitor, key, json.dumps(answer)))
