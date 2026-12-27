"""The web app: one page and three small API routes."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import ai, db
from app.answering import answer_question
from app.chunker import split_pages
from app.pdf_reader import BadPDF, read_pages

ROOT = Path(__file__).parent
load_dotenv(ROOT.parent / ".env")
log = logging.getLogger("uvicorn.error")

MAX_UPLOAD = 4 * 1024 * 1024  # Vercel rejects requests over 4.5 MB
BUSY = "The service is busy or unavailable. Please try again in a minute."


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.create_tables()
    yield


app = FastAPI(title="DocuAsk", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(max_length=500)


def unavailable(error: Exception) -> HTTPException:
    # Log only the kind of error: its message could contain document text.
    log.error("request failed: %s", type(error).__name__)
    return HTTPException(503, BUSY)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/documents")
def documents():
    try:
        return db.list_documents()
    except Exception as error:
        raise unavailable(error) from error


@app.post("/api/documents", status_code=201)
def upload(file: UploadFile = File()):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "This PDF is too large. The limit is 4 MB.")
    name = Path((file.filename or "").replace("\\", "/").replace("\x00", "")).name[:200] or "document.pdf"
    try:
        pages = read_pages(data)
    except BadPDF as error:
        raise HTTPException(400, str(error)) from error
    chunks = split_pages(pages)
    try:
        vectors = ai.embed_chunks(name, [chunk["text"] for chunk in chunks])
        document_id = db.save_document(name, pages, chunks, vectors)
    except Exception as error:
        raise unavailable(error) from error
    return {"id": document_id, "name": name, "page_count": len(pages), "chunk_count": len(chunks)}


@app.post("/api/ask")
def ask(body: Question):
    question = body.question.replace("\x00", "").strip()
    if not question:
        raise HTTPException(400, "Please type a question.")
    try:
        return answer_question(question)
    except Exception as error:
        raise unavailable(error) from error
