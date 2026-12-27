"""Numbers about each request, for the private stats page. Never text, questions or file names."""
import html
import logging
import time
from contextlib import contextmanager

from app import db

log = logging.getLogger("uvicorn.error")


@contextmanager
def measure(action: str):
    """Save how long the block took and how it ended. The block may fill in more numbers."""
    record = {"status": "ok", "model": None, "tokens": None, "pages_found": None, "error": None}
    start = time.perf_counter()
    try:
        yield record
    except Exception as error:
        # Only the kind of error: its message could contain document text.
        record["status"], record["error"] = "error", type(error).__name__
        log.error("%s failed: %s", action, record["error"])
        raise
    finally:
        record |= {"action": action, "milliseconds": round((time.perf_counter() - start) * 1000)}
        try:
            with db.connect() as conn:
                conn.execute("INSERT INTO events (action, status, milliseconds, model, tokens, pages_found, error) VALUES"
                             " (%(action)s, %(status)s, %(milliseconds)s, %(model)s, %(tokens)s, %(pages_found)s, %(error)s)",
                             record)
        except Exception as error:  # monitoring must never break the app
            log.error("could not save an event: %s", type(error).__name__)


REPORTS = {
    "Last 7 days": """
        SELECT action, status, count(*) AS requests,
               round(percentile_cont(0.5) WITHIN GROUP (ORDER BY milliseconds)) AS median_ms,
               round(percentile_cont(0.95) WITHIN GROUP (ORDER BY milliseconds)) AS p95_ms,
               sum(tokens) AS tokens, round(avg(pages_found), 1) AS average_pages_found
        FROM events WHERE at > now() - interval '7 days' GROUP BY 1, 2 ORDER BY 1, 2""",
    "Answers by model, last 7 days": """
        SELECT model, count(*) AS answers, sum(tokens) AS tokens FROM events
        WHERE model IS NOT NULL AND at > now() - interval '7 days' GROUP BY 1 ORDER BY 1""",
    "Free limits used today": """
        SELECT name, sum(requests) AS requests, sum(tokens) AS estimated_tokens FROM usage
        WHERE at >= date_trunc('day', now(), 'America/Los_Angeles') GROUP BY 1 ORDER BY 1""",
    "Latest 50 requests": """
        SELECT to_char(at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS') AS utc, action, status, milliseconds,
               model, tokens, pages_found, error FROM events ORDER BY at DESC LIMIT 50""",
}

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>DocuAsk stats</title>
<style>:root{color-scheme:light dark}body{font:15px/1.5 system-ui,sans-serif;margin:24px}
div{overflow-x:auto}table{border-collapse:collapse}th,td{text-align:left;padding:5px 14px 5px 0;border-bottom:1px solid #8886;white-space:nowrap}</style>
<h1>DocuAsk stats</h1><p>Numbers only. Questions and document text are never logged.</p>"""


def stats_page() -> str:
    page = PAGE
    with db.connect() as conn:
        for title, query in REPORTS.items():
            result = conn.execute(query)
            rows = result.fetchall()
            head = "".join(f"<th>{column.name.replace('_', ' ')}</th>" for column in result.description)
            body = "".join(
                "<tr>" + "".join(f"<td>{'' if v is None else html.escape(str(v))}</td>" for v in row.values()) + "</tr>"
                for row in rows)
            page += f"<h2>{title}</h2><div><table><tr>{head}</tr>{body}</table></div>" if rows else f"<h2>{title}</h2><p>Nothing yet.</p>"
    return page
