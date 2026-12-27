"""Remember Gemini's replies on disk and stay under the free limits.

An identical request is never sent twice. So a run that stops halfway can
continue later, and an unchanged question costs nothing.
"""
import hashlib
import json
import sqlite3
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo


class Cache:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()  # searches run a few at a time
        self.db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS sent (time REAL, model TEXT, requests INTEGER, tokens INTEGER)")
        self.hits = self.misses = 0

    def get(self, *request):
        with self.lock:
            row = self.db.execute("SELECT value FROM replies WHERE key = ?", (self._key(request),)).fetchone()
            self.hits, self.misses = self.hits + bool(row), self.misses + (not row)
        return json.loads(row[0]) if row else None

    def put(self, value, *request) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?)", (self._key(request), json.dumps(value)))

    @staticmethod
    def _key(request) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


class DailyLimit(Exception):
    """Sending more today could go over the free daily limit."""


def estimate_tokens(text: str) -> int:
    """Guess high on purpose: digits and symbols often take a whole token each."""
    letters = sum(c.isalpha() or c.isspace() for c in text)
    return letters // 3 + (len(text) - letters) + 1


class Quota:
    """Our own count of what we send to one model. It is saved on disk, so it survives a restart."""

    def __init__(self, cache: Cache, model: str, per_minute: int, per_day: int, tokens_per_minute: int):
        self.cache, self.model = cache, model
        self.per_minute, self.per_day, self.tokens_per_minute = per_minute, per_day, tokens_per_minute

    def _sent_since(self, moment: float) -> tuple[int, int]:
        return self.cache.db.execute(
            "SELECT COALESCE(SUM(requests), 0), COALESCE(SUM(tokens), 0) FROM sent WHERE model = ? AND time >= ?",
            (self.model, moment),
        ).fetchone()

    def used_today(self) -> int:
        # Google's daily count restarts at midnight Pacific time.
        now = datetime.fromtimestamp(time.time(), ZoneInfo("America/Los_Angeles"))
        return self._sent_since(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())[0]

    def wait(self, requests: int, tokens: int) -> None:
        """Wait until this fits in the last minute's limits, then count it. Counted even if it fails."""
        if requests > self.per_minute or tokens > self.tokens_per_minute:
            raise ValueError("This batch is larger than a whole minute's limit")
        if self.used_today() + requests > self.per_day:
            raise DailyLimit(f"{self.model}: {self.used_today()} of {self.per_day} requests used today")
        while True:
            sent, sent_tokens = self._sent_since(time.time() - 61)
            if sent + requests <= self.per_minute and sent_tokens + tokens <= self.tokens_per_minute:
                break
            time.sleep(1)
        with self.cache.lock, self.cache.db:
            self.cache.db.execute("INSERT INTO sent VALUES (?, ?, ?, ?)", (time.time(), self.model, requests, tokens))
