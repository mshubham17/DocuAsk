# Step 3: which search changes helped?

Measured on 27 December 2026 with `python -m evals.run --search-only`, on the 30 answerable questions.

- **Right pages**: every page the answer needs is in the top 5.
- **Right text**: stricter. The exact passage from the answer key is in the top 5, not only its page.

| Search | Right pages | Right text | Gained | Lost |
|---|---|---|---|---|
| Vector only (baseline) | 25 | 23 | | |
| Chunks of 1,500 characters instead of 1,000 | 23 | 22 | S18 text | M07, M10 |
| + keyword search | 24 | 23 | M09 text | M07 |
| + rerank | 25 | 24 | S18 text, M09 text | M08 text |
| + at most 3 chunks per document | 26 | 24 | M06 | none |
| + at most 2 chunks per document | 26 | 24 | M06 | none |
| + search only the right documents | 25 | 23 | none | none |
| Right documents, at most 3 | 26 | 24 | M06 | none |
| Keywords, at most 3 | 27 | 25 | M02 page, M03, M06, M09 text | M07 |
| Rerank, at most 3 | 26 | 25 | S18 text, M06, M09 text | M08 text |
| Keywords, rerank | 24 | 24 | S18 text, M09 text | M08 |
| **Keywords, rerank, at most 3 (kept)** | **27** | **27** | S18 text, M02, M03, M06, M09 text | M08 |
| The same with 1,500-character chunks | 25 | 24 | S18 text, M03, M06, M09 text | S01, S11 text, M08 |

"Gained" and "Lost" compare with the baseline. "text" means only the stricter score changed.

**Kept:** keywords, rerank and at most 3 per document, together. Alone, each one gains little.
**Dropped:** larger chunks (worse) and choosing documents first (no effect).

**Be careful with these numbers.** We tried 12 settings on only 30 questions and kept the best one.
Part of the gain is probably luck, so expect less on new questions.
Chunks smaller than 1,000 characters are not tested yet.
