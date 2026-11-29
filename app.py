"""FastAPI service for text similarity and a small in-memory search index.

Run:  uvicorn app:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import similarity as sim

app = FastAPI(title="text-similarity-api", version="1.0")
index = sim.VectorIndex()


class Pair(BaseModel):
    a: str = Field(min_length=1, max_length=5000)
    b: str = Field(min_length=1, max_length=5000)


class Document(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=5000)


class SearchQuery(BaseModel):
    q: str = Field(min_length=1, max_length=5000)
    k: int = Field(default=3, ge=1, le=50)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": len(index)}


@app.post("/similar")
def similar(pair: Pair) -> dict:
    return {
        "cosine": round(sim.cosine(pair.a, pair.b), 4),
        "jaccard": round(sim.jaccard(pair.a, pair.b), 4),
        "edit_ratio": round(sim.edit_ratio(pair.a.lower(), pair.b.lower()), 4),
        "hybrid": round(sim.hybrid(pair.a, pair.b), 4),
    }


@app.post("/documents")
def add_document(doc: Document) -> dict:
    index.add(doc.id, doc.text)
    return {"indexed": doc.id, "documents": len(index)}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    if doc_id not in index._docs:
        raise HTTPException(status_code=404, detail="document not found")
    index.remove(doc_id)
    return {"deleted": doc_id, "documents": len(index)}


@app.post("/search")
def search(query: SearchQuery) -> dict:
    hits = index.search(query.q, k=query.k)
    return {"query": query.q, "hits": [h.__dict__ for h in hits]}
