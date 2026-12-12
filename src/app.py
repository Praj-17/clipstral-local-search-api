"""A tiny local image and video search API powered by Clipstral and ChromaDB."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from embedder import ClipstralEmbedder

ROOT = Path(__file__).resolve().parents[1]
DB_DIR = Path(os.environ.get("CLIPSTRAL_DB", ROOT / "chroma_db"))
COLLECTION = "media"


class SearchBody(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)


class ImageSearchBody(BaseModel):
    path: str
    k: int = Field(default=5, ge=1, le=20)


class IngestBody(BaseModel):
    path: str
    kind: str = Field(description="image or video")
    title: str | None = None
    license: str | None = None
    author: str | None = None
    source_url: str | None = None


embedder: ClipstralEmbedder | None = None
collection = None


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedder, collection
    embedder = ClipstralEmbedder()
    collection = get_collection()
    yield


app = FastAPI(title="Local Clipstral search", lifespan=lifespan)


@app.get("/health")
def health():
    count = collection.count() if collection is not None else 0
    return {"ok": True, "items": count, "dtype": str(embedder.dtype) if embedder else None}


def _add_item(item_id: str, embedding, metadata: dict) -> dict:
    # Chroma rejects None metadata values.
    clean = {k: v for k, v in metadata.items() if v is not None}
    collection.upsert(ids=[item_id], embeddings=[embedding.tolist()], metadatas=[clean])
    return {"id": item_id, "items": collection.count()}


@app.post("/ingest")
def ingest(body: IngestBody):
    path = Path(body.path).expanduser().resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"file not found: {path}")
    if body.kind not in {"image", "video"}:
        raise HTTPException(status_code=400, detail="kind must be image or video")
    if body.kind == "image":
        vector = embedder.embed_images([path])[0]
    else:
        vector = embedder.embed_video(path)[0]
    metadata = {
        "path": str(path),
        "kind": body.kind,
        "title": body.title or path.name,
        "license": body.license,
        "author": body.author,
        "source_url": body.source_url,
    }
    return _add_item(f"{body.kind}:{path.name}", vector, metadata)


def _hits(query_vector, k: int) -> dict:
    result = collection.query(query_embeddings=[query_vector.tolist()], n_results=min(k, max(collection.count(), 1)))
    items = []
    if result["ids"] and result["ids"][0]:
        for i, item_id in enumerate(result["ids"][0]):
            distance = result["distances"][0][i]
            # Cosine space in ChromaDB stores 1 - cosine similarity as the distance.
            score = 1.0 - float(distance)
            meta = result["metadatas"][0][i] or {}
            items.append({"id": item_id, "score": round(score, 4), **meta})
    return {"results": items}


@app.post("/search")
def search(body: SearchBody):
    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="index is empty")
    vector = embedder.embed_text([body.query])[0]
    return _hits(vector, body.k)


@app.post("/search-image")
def search_image(body: ImageSearchBody):
    path = Path(body.path).expanduser().resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"file not found: {path}")
    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="index is empty")
    vector = embedder.embed_images([path])[0]
    return _hits(vector, body.k)
