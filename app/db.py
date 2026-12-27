"""Everything that talks to Postgres (Neon)."""
import os
from contextlib import contextmanager

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from app.ai import EMBEDDING_SIZE

SCHEMA = "public"  # the tests switch this, so they never touch visitors' documents

TABLES = f"""
CREATE TABLE IF NOT EXISTS documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL,
    page_count integer NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS pages (
    document_id bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
    page_number integer NOT NULL,
    text text NOT NULL,
    PRIMARY KEY (document_id, page_number)
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL,
    page_number integer NOT NULL,
    text text NOT NULL,
    embedding vector({EMBEDDING_SIZE}) NOT NULL,
    FOREIGN KEY (document_id, page_number) REFERENCES pages ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_page ON chunks (document_id, page_number);
CREATE INDEX IF NOT EXISTS chunks_words ON chunks USING gin (to_tsvector('english', text));
"""


@contextmanager
def connect():
    """Open one transaction: everything inside is saved, or nothing is."""
    with psycopg.connect(
        os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=15, prepare_threshold=None
    ) as conn:
        conn.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(SCHEMA)))
        yield conn


def create_tables() -> None:
    with connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        conn.execute(TABLES)


def _vector(values: list[float]) -> str:
    return "[" + ",".join(map(str, values)) + "]"


def save_document(name: str, pages: list[str], chunks: list[dict], vectors: list[list[float]]) -> int:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO documents (name, page_count) VALUES (%s, %s) RETURNING id", (name, len(pages))
        )
        document_id = cur.fetchone()["id"]
        cur.executemany(
            "INSERT INTO pages (document_id, page_number, text) VALUES (%s, %s, %s)",
            [(document_id, number, text) for number, text in enumerate(pages, start=1)],
        )
        cur.executemany(
            "INSERT INTO chunks (document_id, page_number, text, embedding) VALUES (%s, %s, %s, %s::vector)",
            [
                (document_id, chunk["page"], chunk["text"], _vector(vector))
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )
    return document_id


def list_documents() -> list[dict]:
    with connect() as conn:
        return conn.execute("SELECT id, name, page_count FROM documents ORDER BY id").fetchall()


# Both searches return the same columns. A NULL document list means "all documents".
_CHUNKS = """
    SELECT c.id, d.name AS document, c.document_id, c.page_number AS page, c.text, p.text AS page_text
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    JOIN pages p ON p.document_id = c.document_id AND p.page_number = c.page_number
    WHERE (%(documents)s::bigint[] IS NULL OR c.document_id = ANY(%(documents)s))
"""


def search(question_vector: list[float], limit: int, document_ids: list[int] | None = None) -> list[dict]:
    """Search by meaning. <=> is pgvector's cosine distance: smaller means closer."""
    with connect() as conn:
        return conn.execute(
            _CHUNKS + "ORDER BY c.embedding <=> %(vector)s::vector, c.id LIMIT %(limit)s",
            {"vector": _vector(question_vector), "limit": limit, "documents": document_ids},
        ).fetchall()


def keyword_search(question: str, limit: int, document_ids: list[int] | None = None) -> list[dict]:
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
            {"words": words, "limit": limit, "documents": document_ids},
        ).fetchall()
