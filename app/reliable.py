"""Call the AI models safely: count the request, retry once, then use the backup."""
import logging
import os
import time

from google.genai.errors import APIError

from app import ai
from app.limits import LimitReached, estimate_tokens, reserve

log = logging.getLogger("uvicorn.error")
RETRY_AFTER = 1  # seconds


class Unavailable(Exception):
    """No model could answer."""


def _try(model: str, tries: int, visitor: str, tokens: int, call):
    """Return call()'s result, or None if this model can't help right now."""
    for attempt in range(tries):
        if attempt:
            time.sleep(RETRY_AFTER)
        try:
            reserve(model, visitor, tokens=tokens)
            return call()
        except LimitReached:
            return None
        except Exception as error:
            code = getattr(error, "code", None)
            # Only the kind of error: its message could contain document text.
            log.warning("%s failed: %s %s", model, type(error).__name__, code if isinstance(code, int) else "")
            # A 4xx error would fail again: a limit was reached or the key is wrong.
            if isinstance(error, APIError) and 400 <= error.code < 500:
                return None
    return None


def embed_question(question: str, visitor: str) -> list[float] | None:
    """None means: search by keywords only."""
    return _try(ai.EMBEDDING_MODEL, 2, visitor, estimate_tokens(question) + 10, lambda: ai.embed_question(question))


def ask(question: str, chunks: list[dict], visitor: str) -> ai.Reply:
    tokens = estimate_tokens(ai.INSTRUCTIONS + question + "".join(chunk["text"] for chunk in chunks))
    reply = _try(ai.ANSWER_MODEL, 2, visitor, tokens, lambda: ai.ask_model(question, chunks))
    if reply is None and os.environ.get("GROQ_API_KEY"):
        reply = _try(ai.BACKUP_MODEL, 1, visitor, tokens, lambda: ai.ask_backup(question, chunks))
    if reply is None:
        raise Unavailable
    return reply
