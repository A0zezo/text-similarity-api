"""Similarity scores for short texts, and a tiny in-memory vector index.

Three complementary measures, each cheap and explainable:
  * cosine on TF-IDF  - good when documents share vocabulary, length-invariant
  * Jaccard on tokens - exact set overlap, insensitive to repetition
  * normalized Levenshtein ratio - catches typos and morphological variants
`hybrid()` blends them, which is usually better than any single one for search
suggestions and duplicate detection.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

WORD_RE = re.compile(r"[a-z0-9]+")

STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
    "are", "was", "were", "be", "by", "at", "as", "it", "this", "that",
}


def tokens(text: str, drop_stop: bool = True) -> list[str]:
    out = WORD_RE.findall(text.lower())
    return [t for t in out if t not in STOP] if drop_stop else out


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokens(a)), set(tokens(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _tfidf_vectors(docs: list[str]) -> list[dict[str, float]]:
    counts = [Counter(tokens(d)) for d in docs]
    df: Counter = Counter()
    for c in counts:
        df.update(set(c))
    n = len(docs)
    vecs = []
    for c in counts:
        v = {}
        for term, tf in c.items():
            idf = math.log((1 + n) / (1 + df[term])) + 1.0
            v[term] = (1 + math.log(tf)) * idf
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({k: x / norm for k, x in v.items()})
    return vecs


def cosine(a: str, b: str) -> float:
    """Cosine over TF-IDF computed from just these two documents."""
    va, vb = _tfidf_vectors([a, b])
    return sum(w * vb.get(t, 0.0) for t, w in va.items())


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def hybrid(a: str, b: str) -> float:
    return 0.5 * cosine(a, b) + 0.3 * jaccard(a, b) + 0.2 * edit_ratio(a.lower(), b.lower())


@dataclass
class Scored:
    doc_id: str
    text: str
    score: float


class VectorIndex:
    """TF-IDF cosine index over a document set, rebuilt on add/remove."""

    def __init__(self):
        self._docs: dict[str, str] = {}
        self._vecs: dict[str, dict[str, float]] = {}

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, doc_id: str, text: str) -> None:
        self._docs[doc_id] = text
        self._rebuild()

    def remove(self, doc_id: str) -> None:
        self._docs.pop(doc_id, None)
        self._rebuild()

    def _rebuild(self) -> None:
        ids = list(self._docs)
        vecs = _tfidf_vectors([self._docs[i] for i in ids])
        self._vecs = dict(zip(ids, vecs))

    def search(self, query: str, k: int = 3) -> list[Scored]:
        if not self._docs:
            return []
        qv = _tfidf_vectors(list(self._docs.values()) + [query])[-1]
        scored = []
        for doc_id, v in self._vecs.items():
            s = sum(w * v.get(t, 0.0) for t, w in qv.items())
            scored.append(Scored(doc_id, self._docs[doc_id], round(s, 4)))
        scored.sort(key=lambda x: (-x.score, x.doc_id))
        return scored[:k]
