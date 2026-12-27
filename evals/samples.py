"""Prepare the database: create the tables and add the sample PDFs that every visitor can search.

    python -m evals.samples

Safe to run again. It uses the saved embeddings, so it needs no Gemini quota.
"""
from dotenv import load_dotenv

from app import db
from evals.cache import Cache
from evals.run import EMBEDDINGS, HERE, load_samples, use_cache

if __name__ == "__main__":
    load_dotenv(HERE.parent / ".env")
    use_cache(Cache(HERE / "cache.sqlite", EMBEDDINGS))
    load_samples()
    for document in db.list_documents(db.SAMPLE):
        print(f"{document['name']}: {document['indexed']} of {document['chunks']} chunks indexed")
