# text-similarity-api

A FastAPI service that scores how similar two short texts are, plus a small in-memory
TF-IDF index for "find me the closest article" over a handful of documents.

```
pip install -r requirements.txt
python demo.py
python -m pytest -q      # 12 passed, 1 warning in 0.26s
uvicorn app:app --reload # interactive docs at /docs
```

## Endpoints

| method | path | purpose |
| --- | --- | --- |
| GET | `/health` | status and indexed document count |
| POST | `/similar` | `{"a": "...", "b": "..."}` -> cosine, jaccard, edit_ratio, hybrid |
| POST | `/documents` | `{"id": "...", "text": "..."}` add or replace a document |
| DELETE | `/documents/{id}` | remove one |
| POST | `/search` | `{"q": "...", "k": 3}` -> top-k by TF-IDF cosine |

## Why three measures

- **cosine on TF-IDF** is the workhorse: length-invariant, weights rare shared terms.
- **Jaccard on token sets** ignores repetition and word order, so it is stable for keyword overlap.
- **edit ratio** (normalized Levenshtein) catches typos and morphology that bag-of-words misses.

`hybrid = 0.5*cosine + 0.3*jaccard + 0.2*edit_ratio` is a reasonable default for duplicate
detection. The demo shows where they disagree: `reset my password` vs `how do I reset my
passwrod` scores 0.319 on cosine but 0.577 on edit ratio, because the typo breaks the token match.

## Real output (`python demo.py`)

```
a                     b                                  cos   jac  edit hybrid
reset my password     password reset link expired      0.411 0.400 0.296  0.385
reset my password     how do I reset my passwrod       0.319 0.286 0.577  0.360
refund my order       where is my refund               0.503 0.500 0.278  0.457
refund my order       the app crashes on upload        0.000 0.000 0.160  0.032

indexed 5 documents

query: password reset
  0.534  kb-1  how to reset your password from the login screen
  0.000  kb-2  requesting a refund for a duplicate charge

query: app crash upload
  0.190  kb-3  the mobile app crashes when uploading a large file
  0.000  kb-1  how to reset your password from the login screen

query: refund duplicate
  0.707  kb-2  requesting a refund for a duplicate charge
  0.000  kb-1  how to reset your password from the login screen
```

## Limits

- TF-IDF is lexical: `refund` and `money back` score 0 unless they share a token.
- The index rebuilds its vectors on every add/remove, which is fine for hundreds of documents
  and wrong for hundreds of thousands; swap in a real vector store past that.
- No stemming or lemmatization, English stopword list only.
- Unauthenticated and unbounded input lengths are capped at 5000 characters per field.

## Files

| file | purpose |
| --- | --- |
| `similarity.py` | scoring functions and `VectorIndex` |
| `app.py` | FastAPI routes |
| `demo.py` | pair scores and three search queries, printed above |
| `tests/test_similarity.py` | scoring identities, typo case, index ranking |
| `tests/test_app.py` | endpoint contract, 422/404 paths |
