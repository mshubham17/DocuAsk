"""The web app: one page and a few small API routes."""
import hashlib
import logging
import os
import secrets
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from app import ai, db, limits
from app.answering import answer_question
from app.chunker import split_pages
from app.monitoring import measure, stats_page
from app.pdf_reader import BadPDF, read_pages

ROOT = Path(__file__).parent
load_dotenv(ROOT.parent / ".env")
log = logging.getLogger("uvicorn.error")

MAX_UPLOAD = 4 * 1024 * 1024  # Vercel rejects requests over 4.5 MB
BUSY = "The service is busy or unavailable. Please try again in a minute."
WEEK = 7 * 24 * 60 * 60

app = FastAPI(title="DocuAsk", docs_url=None, redoc_url=None, openapi_url=None)


# ---- Errors: visitors get a friendly message, never the details ----

@app.exception_handler(BadPDF)
def bad_pdf(_: Request, error: BadPDF):
    return JSONResponse({"detail": str(error)}, 400)


@app.exception_handler(limits.LimitReached)
def limit_reached(_: Request, error: limits.LimitReached):
    return JSONResponse({"detail": str(error)}, 429)


@app.middleware("http")
async def protect(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception as error:
        # Caught here because the server would log the full message, which could contain document text.
        log.error("request failed: %s", type(error).__name__)
        response = JSONResponse({"detail": BUSY}, 503)
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;"
        " connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path != "/":
        response.headers["Cache-Control"] = "no-store"
    return response


# ---- Who is asking ----

def get_visitor(request: Request, response: Response) -> str:
    """Each browser gets a random secret cookie. The database only sees its hash."""
    secret = request.cookies.get("visitor", "")
    if len(secret) != 43:  # the length token_urlsafe(32) always gives
        secret = secrets.token_urlsafe(32)
        response.set_cookie("visitor", secret, max_age=WEEK, httponly=True, samesite="strict",
                            secure=bool(os.environ.get("VERCEL")))
    return hashlib.sha256(secret.encode()).hexdigest()


Visitor = Annotated[str, Depends(get_visitor)]


def is_secret(given: str, name: str) -> bool:
    """Compare with a secret from the settings. If the secret isn't set, nothing matches."""
    expected = os.environ.get(name, "")
    return bool(expected) and secrets.compare_digest(given.encode(), expected.encode())


# ---- Routes ----

class Question(BaseModel):
    question: str = Field(max_length=500)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/documents")
def documents(visitor: Visitor):
    return db.list_documents(visitor)


@app.post("/api/documents", status_code=201)
def upload(visitor: Visitor, file: UploadFile = File()):
    """Save the text only. The page then calls /index until every chunk is searchable."""
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "This PDF is too large. The limit is 4 MB.")
    name = Path((file.filename or "").replace("\\", "/").replace("\x00", "")).name[:200] or "document.pdf"
    with measure("upload"):
        limits.reserve("upload", visitor)
        db.delete_expired()
        pages = read_pages(data)
        document_id, new = db.add_document(visitor, hashlib.sha256(data).hexdigest(), name, pages, split_pages(pages))
    return {"id": document_id, "new": new}


@app.get("/api/documents/{document_id}/pages/{number}")
def page(document_id: int, number: int, visitor: Visitor):
    """The text of one page, so visitors can read a quote in its place."""
    found = db.get_page(visitor, document_id, number)
    if not found:
        raise HTTPException(404, "This page is not available.")
    return found


@app.post("/api/documents/{document_id}/index")
def index(document_id: int, visitor: Visitor):
    """Index one small batch. Calling it again continues where it stopped."""
    def embed(name, texts):
        limits.reserve(ai.EMBEDDING_MODEL, visitor, len(texts), sum(map(limits.estimate_tokens, texts)))
        return ai.embed_chunks(name, texts)

    wait = 0
    with measure("index") as record:
        try:
            if not db.index_batch(visitor, document_id, embed):
                wait = 3  # finished, or another tab is working on the last chunks
        except limits.LimitReached as limit:
            if limit.seconds is None:
                raise
            record["status"], wait = "waiting", limit.seconds
    document = next((d for d in db.list_documents(visitor) if d["id"] == document_id), None)
    if document is None:
        raise HTTPException(404, "This document no longer exists.")
    return {"indexed": document["indexed"], "chunks": document["chunks"], "wait": wait}


@app.delete("/api/documents/{document_id}")
def delete(document_id: int, visitor: Visitor):
    with measure("delete"):
        deleted = db.delete_document(visitor, document_id)
    if not deleted:
        raise HTTPException(404, "This document no longer exists.")
    return {"deleted": True}


@app.post("/api/ask")
def ask(body: Question, visitor: Visitor):
    question = body.question.replace("\x00", "").strip()
    if not question:
        raise HTTPException(400, "Please type a question.")
    with measure("ask") as record:
        return answer_question(question, visitor, record)


@app.get("/api/cleanup")
def cleanup(request: Request):
    """Vercel calls this once a day, so uploads are removed even when nobody visits."""
    if not is_secret(request.headers.get("authorization", "").removeprefix("Bearer "), "CRON_SECRET"):
        raise HTTPException(401)
    with measure("cleanup"):
        return {"deleted": db.delete_expired()}


@app.get("/stats", response_class=HTMLResponse)
def stats(login: Annotated[HTTPBasicCredentials, Depends(HTTPBasic())]):
    if not is_secret(login.password, "ADMIN_PASSWORD"):
        raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})
    return stats_page()
