"""Remember Gemini's replies on disk and stay under the free limits.

An identical request is never sent twice. So a run that stops halfway can
continue later, and an unchanged question costs nothing.
"""
import hashlib
import json
import sqlite3
import threading
import time
from collections import deque


class Limiter:
    """Wait when needed, so no more than `per_minute` requests go out in any 60 seconds."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.sent = deque()

    def wait(self, count: int = 1) -> None:
        while True:
            now = time.monotonic()
            while self.sent and now - self.sent[0] > 61:
                self.sent.popleft()
            if len(self.sent) + count <= self.per_minute:
                self.sent.extend([now] * count)
                return
            time.sleep(1)


class Cache:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()  # searches run a few at a time
        self.db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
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
