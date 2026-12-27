# DocuAsk

Upload PDFs, ask a question, and get an answer with the page number and the exact quote.
If the answer isn't in the documents, DocuAsk says so.

**Live demo:** not deployed yet

![Asking a question that needs two documents](docs/demo.gif)

*The recording uses a saved answer. The first time, this question took about 7 seconds on a laptop.*

## How it works

```mermaid
flowchart LR
    PDF --> Pages[Text per page] --> Chunks --> DB[(Postgres + pgvector)]
    Question --> Meaning[Search by meaning] & Words[Search by words]
    DB --- Meaning & Words
    Meaning & Words --> Rerank[Small model re-orders,<br>at most 3 per document] --> LLM[Gemini,<br>or Groq as backup]
    LLM --> Check{Is the quote really<br>on that page?}
    Check -- yes --> Answer[Answer + page + quote]
    Check -- no --> Hide[No answer shown]
```

- **Checked quotes:** code, not the AI, checks that each quote is on its page. The page number comes from the database.
- **See the proof:** click a source to open its page beside the answer, with the quote highlighted.
- **Private uploads:** each browser can only search the samples and its own files. [Tests](tests/test_privacy.py) try to break this.
  Uploads stop working after 24 hours, and "Delete now" removes them at once.
- **Survives trouble:** indexing continues after an interruption. If Gemini fails, the app retries, then uses Groq, then shows a friendly message.
- **Monitoring:** a private page shows time, tokens, pages found and errors. Questions and document text are never logged.
- **Free to run:** Vercel Hobby, Neon, and the free tiers of Gemini and Groq.

## Results

Measured on 40 fixed questions about 5 public NASA and science PDFs (160 pages):
30 with an answer in the PDFs, 10 without. "In the top 5" means search found **all** the pages a question needs.

| | First version | Now |
|---|---|---|
| Right pages in the top 5 | 25/30 (83%) | **27/30 (90%)** |
| ... questions that need one page | 20/20 | 20/20 |
| ... questions that need several pages | 5/10 | 7/10 |
| Correct answers | 24/30 (80%) | not measured yet |
| Correctly says "not in your documents" | 10/10 | not measured yet |

[What each search change gained and lost](evals/STEP3.md). The settings were chosen on these same 30 questions,
so expect a smaller gain on new ones.

## What it gets wrong

- **Questions that need several pages:** 3 of 10 still miss a page.
- **Scanned pages:** it can't read pictures of text. It tells you which pages it skipped.
- **Very short quotes:** quotes under 10 characters are rejected, because they prove little. So a correct fact can lose its source.
- **A real quote doesn't prove a right answer:** the check stops invented quotes, not wrong conclusions.
- **Limits:** 4 MB and 100 pages per PDF. The free AI limits are shared, so the app can run out for the day.
- **Deletion:** an expired upload can't be opened after 24 hours, but it may stay in the database until the next daily cleanup.

## Run it yourself

Needs Python 3.12, a Postgres database with pgvector, and a free Gemini key.

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env               # then fill in your keys
python -m evals.samples            # create the tables and add the sample PDFs
uvicorn app.main:app --reload      # http://localhost:8000
```

```sh
python -m pytest                             # tests, with a pretend AI
python -m evals.run --note "what changed"    # score the 40 questions (uses up to 40 free answers)
python -m evals.run --search-only --check    # search score only, no AI quota. GitHub runs this on every push
python -m evals.attacks                      # 10 PDFs with hidden instructions
```

Sample PDF sources and licences: [samples/CREDITS.md](samples/CREDITS.md)
