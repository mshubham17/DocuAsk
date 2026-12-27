# DocuAsk

Upload PDFs, ask a question, and get an answer with the page number and the exact quote.
If the answer isn't in the documents, DocuAsk says so.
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

The settings were chosen on these same 30 questions,so expect a smaller gain on new ones.

## Run it yourself

Needs Python 3.12, a Postgres database with pgvector, and a free Gemini key.

1. Install it and create your settings file:

   ```sh
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-dev.txt
   cp .env.example .env
   ```

2. Fill in `.env`. `GROQ_API_KEY` is optional: it is the backup when Gemini is down.
   `ADMIN_PASSWORD` opens `/stats` and `CRON_SECRET` protects the daily cleanup. Make up a long random value for each.

3. Create the tables, add the sample PDFs and start the app at http://localhost:8000:

   ```sh
   python -m evals.samples
   uvicorn app.main:app --reload
   ```

| Command | What it does |
|---|---|
| `python -m pytest` | Runs the tests with a pretend AI |
| `python -m evals.run --note "what changed"` | Scores the 40 questions. Uses up to 40 free answers |
| `python -m evals.run --search-only --check` | Scores search only, with no AI quota. GitHub runs this on every push |
| `python -m evals.attacks` | Tests 10 PDFs with hidden instructions |

Sample PDF sources and licences: [samples/CREDITS.md](samples/CREDITS.md)
