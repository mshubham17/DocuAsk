"""Stay under the free limits. The count is in Postgres, because Vercel runs many copies of the app."""
from dataclasses import dataclass

from app import db
from app.ai import ANSWER_MODEL, BACKUP_MODEL, EMBEDDING_MODEL


@dataclass(frozen=True)
class Limit:
    per_minute: int | None = None
    tokens_per_minute: int | None = None
    per_day: int | None = None
    per_visitor: int | None = None  # a day


LIMITS = {
    # Google's free limits: 100 requests and 30,000 tokens a minute, 1,000 a day.
    EMBEDDING_MODEL: Limit(per_minute=90, tokens_per_minute=25_000, per_day=950, per_visitor=400),
    # 15 a minute and 50 a day (maybe 500, not confirmed).
    ANSWER_MODEL: Limit(per_minute=12, tokens_per_minute=200_000, per_day=48),
    # Groq's free limits: 10 requests and 8,000 tokens a minute, 100 requests a day.
    BACKUP_MODEL: Limit(per_minute=8, tokens_per_minute=7_000, per_day=95),
    "question": Limit(per_visitor=20),
    "upload": Limit(per_visitor=10),
}


class LimitReached(Exception):
    """Sending this now could go over a limit. seconds is None if it must wait until tomorrow."""

    def __init__(self, message: str, seconds: int | None = None):
        super().__init__(message)
        self.seconds = seconds


def estimate_tokens(text: str) -> int:
    """Guess high on purpose: digits and symbols often take a whole token each."""
    letters = sum(c.isalpha() or c.isspace() for c in text)
    return letters // 3 + (len(text) - letters) + 1


def reserve(name: str, visitor: str, requests: int = 1, tokens: int = 0) -> None:
    """Count a request before it is sent, or raise LimitReached. Failed requests stay counted."""
    limit = LIMITS[name]
    with db.connect() as conn:
        # One at a time, so two requests can't both take the last place.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (name,))
        used = conn.execute("""
            SELECT COALESCE(sum(requests) FILTER (WHERE at > clock_timestamp() - interval '61 seconds'), 0) AS minute,
                   COALESCE(sum(tokens) FILTER (WHERE at > clock_timestamp() - interval '61 seconds'), 0) AS tokens,
                   COALESCE(sum(requests), 0) AS day,
                   COALESCE(sum(requests) FILTER (WHERE visitor = %s), 0) AS visitor
            FROM usage WHERE name = %s
              -- Google's day starts at midnight Pacific time.
              AND at >= date_trunc('day', now(), 'America/Los_Angeles')
            """, (visitor, name)).fetchone()
        if limit.per_visitor and used["visitor"] + requests > limit.per_visitor:
            raise LimitReached("You have reached today's free limit. Please come back tomorrow.")
        if limit.per_day and used["day"] + requests > limit.per_day:
            raise LimitReached("DocuAsk has reached today's free limit. Please come back tomorrow.")
        if (limit.per_minute and used["minute"] + requests > limit.per_minute
                or limit.tokens_per_minute and used["tokens"] + tokens > limit.tokens_per_minute):
            raise LimitReached("Many people are using DocuAsk. Please try again in a minute.", seconds=15)
        conn.execute("INSERT INTO usage (name, visitor, requests, tokens) VALUES (%s, %s, %s, %s)",
                     (name, visitor, requests, tokens))
