"""Ingest the sample folder, run searches, and write real timings to results.json."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import chromadb
import psutil

from embedder import ClipstralEmbedder

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
DB_DIR = ROOT / "chroma_db"
OUT = ROOT / "docs" / "results.json"

CATALOG = [
    {
        "kind": "image",
        "file": SAMPLES / "images/cat.jpg",
        "title": "Orange tabby cat",
        "license": "CC BY-SA 4.0",
        "author": "Vanillabean43",
        "source_url": "https://commons.wikimedia.org/wiki/File:Orange_tabby_cat.jpg",
    },
    {
        "kind": "image",
        "file": SAMPLES / "images/coffee.jpg",
        "title": "Cappuccino at Sightglass Coffee",
        "license": "CC BY-SA 4.0",
        "author": "Jonathan McIntosh",
        "source_url": "https://commons.wikimedia.org/wiki/File:Cappuccino_at_Sightglass_Coffee.jpg",
    },
    {
        "kind": "image",
        "file": SAMPLES / "images/matterhorn.jpg",
        "title": "Matterhorn from Domhuette",
        "license": "CC BY-SA 3.0",
        "author": "chil / Zacharie Grossen",
        "source_url": "https://commons.wikimedia.org/wiki/File:Matterhorn_from_Domh%C3%BCtte_-_2.jpg",
    },
    {
        "kind": "image",
        "file": SAMPLES / "images/sunflowers.jpg",
        "title": "Sunflowers",
        "license": "Public domain",
        "author": "Bruce Fritz, U.S. Department of Agriculture",
        "source_url": "https://commons.wikimedia.org/wiki/File:Sunflowers_helianthus_annuus.jpg",
    },
    {
        "kind": "image",
        "file": SAMPLES / "images/golden-gate.jpg",
        "title": "Golden Gate Bridge at sunset",
        "license": "CC BY 2.5",
        "author": "Rich Niewiroski Jr.",
        "source_url": "https://commons.wikimedia.org/wiki/File:GoldenGateBridge-001.jpg",
    },
    {
        "kind": "image",
        "file": SAMPLES / "images/husky.jpg",
        "title": "Siberian Husky",
        "license": "CC BY 2.5",
        "author": "Per Harald Olsen",
        "source_url": "https://commons.wikimedia.org/wiki/File:Siberian_Husky_pho.jpg",
    },
    {
        "kind": "image",
        "file": SAMPLES / "images/locomotive.jpg",
        "title": "A steam locomotive",
        "license": "CC BY-SA 4.0",
        "author": "Katee87",
        "source_url": "https://commons.wikimedia.org/wiki/File:A_steam_locomotive.jpg",
    },
    {
        "kind": "image",
        "file": SAMPLES / "images/beach.jpg",
        "title": "White sand beach",
        "license": "CC0",
        "author": "Sam Wheeler",
        "source_url": "https://commons.wikimedia.org/wiki/File:White_sand_beach_(Unsplash).jpg",
    },
    {
        "kind": "video",
        "file": SAMPLES / "videos/bee-on-flower.webm",
        "title": "Flying bee on a flower, slow motion",
        "license": "CC BY-SA 4.0",
        "author": "Pittigrilli",
        "source_url": "https://commons.wikimedia.org/wiki/File:Flying_bee_on_flower_in_slow_motion_V.2.webm",
    },
]

TEXT_QUERIES = [
    "a cup of cappuccino with foam",
    "a snowy mountain peak",
    "an orange cat looking at the camera",
    "a steam train",
    "a bee visiting a flower",
    "a sandy tropical beach",
    "the Golden Gate Bridge at sunset",
    "a husky dog",
]


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def index_size_mb(path: Path) -> float:
    total = 0
    if path.exists():
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    return total / (1024 * 1024)


def main() -> None:
    report: dict = {
        "errors": [],
        "notes": [],
        "load": {},
        "ingest": [],
        "searches": [],
        "image_search": {},
    }
    peak = rss_mb()
    t0 = time.perf_counter()
    try:
        embedder = ClipstralEmbedder()
        load_s = time.perf_counter() - t0
        peak = max(peak, rss_mb())
        report["load"] = {
            "seconds": round(load_s, 3),
            "dtype": str(embedder.dtype),
            "rss_mb_after_load": round(rss_mb(), 1),
        }
    except Exception as exc:
        report["errors"].append({"stage": "load", "type": type(exc).__name__, "message": str(exc), "trace": traceback.format_exc()})
        OUT.write_text(json.dumps(report, indent=2))
        print("LOAD FAILED")
        raise

    if DB_DIR.exists():
        # Fresh index for a clean timing run.
        import shutil
        shutil.rmtree(DB_DIR)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(name="media", metadata={"hnsw:space": "cosine"})

    for item in CATALOG:
        path = item["file"]
        t1 = time.perf_counter()
        try:
            if item["kind"] == "image":
                vector = embedder.embed_images([path])[0]
            else:
                frames = embedder.read_frames(path)
                report["notes"].append({"video_frames_decoded": len(frames), "path": str(path)})
                vector = embedder.embed_video(path)[0]
            elapsed = time.perf_counter() - t1
            peak = max(peak, rss_mb())
            item_id = f"{item['kind']}:{path.name}"
            meta = {k: item[k] for k in ("kind", "title", "license", "author", "source_url")}
            meta["path"] = str(path)
            collection.upsert(ids=[item_id], embeddings=[vector.tolist()], metadatas=[meta])
            report["ingest"].append({
                "id": item_id,
                "kind": item["kind"],
                "file": path.name,
                "seconds": round(elapsed, 3),
                "ok": True,
            })
            print(f"INGEST ok {item_id} {elapsed:.3f}s")
        except Exception as exc:
            elapsed = time.perf_counter() - t1
            report["errors"].append({"stage": "ingest", "id": str(path), "type": type(exc).__name__, "message": str(exc), "trace": traceback.format_exc()})
            report["ingest"].append({"id": str(path), "kind": item["kind"], "file": path.name, "seconds": round(elapsed, 3), "ok": False, "error": str(exc)})
            print(f"INGEST FAIL {path.name} {type(exc).__name__}: {exc}")

    for query in TEXT_QUERIES:
        t1 = time.perf_counter()
        try:
            vector = embedder.embed_text([query])[0]
            embed_s = time.perf_counter() - t1
            t2 = time.perf_counter()
            result = collection.query(query_embeddings=[vector.tolist()], n_results=3)
            query_s = time.perf_counter() - t2
            hits = []
            if result["ids"] and result["ids"][0]:
                for i, item_id in enumerate(result["ids"][0]):
                    score = 1.0 - float(result["distances"][0][i])
                    meta = result["metadatas"][0][i] or {}
                    hits.append({"id": item_id, "score": round(score, 4), "title": meta.get("title"), "kind": meta.get("kind")})
            report["searches"].append({
                "query": query,
                "embed_seconds": round(embed_s, 3),
                "chroma_seconds": round(query_s, 4),
                "total_seconds": round(embed_s + query_s, 3),
                "hits": hits,
            })
            top = hits[0]["id"] if hits else "none"
            print(f"SEARCH {query!r} -> {top} in {embed_s+query_s:.3f}s")
        except Exception as exc:
            report["errors"].append({"stage": "search", "query": query, "type": type(exc).__name__, "message": str(exc), "trace": traceback.format_exc()})
            print(f"SEARCH FAIL {query}: {exc}")

    coffee = SAMPLES / "images/coffee.jpg"
    t1 = time.perf_counter()
    try:
        vector = embedder.embed_images([coffee])[0]
        result = collection.query(query_embeddings=[vector.tolist()], n_results=3)
        elapsed = time.perf_counter() - t1
        hits = []
        if result["ids"] and result["ids"][0]:
            for i, item_id in enumerate(result["ids"][0]):
                score = 1.0 - float(result["distances"][0][i])
                meta = result["metadatas"][0][i] or {}
                hits.append({"id": item_id, "score": round(score, 4), "title": meta.get("title")})
        report["image_search"] = {"query_image": "coffee.jpg", "seconds": round(elapsed, 3), "hits": hits}
        print(f"IMAGE SEARCH coffee.jpg -> {hits[0]['id'] if hits else 'none'} in {elapsed:.3f}s")
    except Exception as exc:
        report["errors"].append({"stage": "image_search", "type": type(exc).__name__, "message": str(exc), "trace": traceback.format_exc()})
        print(f"IMAGE SEARCH FAIL: {exc}")

    report["index"] = {
        "items": collection.count(),
        "chroma_mb": round(index_size_mb(DB_DIR), 3),
        "peak_rss_mb": round(max(peak, rss_mb()), 1),
        "final_rss_mb": round(rss_mb(), 1),
    }
    image_times = [x["seconds"] for x in report["ingest"] if x.get("ok") and x["kind"] == "image"]
    video_times = [x["seconds"] for x in report["ingest"] if x.get("ok") and x["kind"] == "video"]
    search_times = [x["total_seconds"] for x in report["searches"]]
    report["summary"] = {
        "images_ok": len(image_times),
        "videos_ok": len(video_times),
        "mean_image_ingest_s": round(sum(image_times) / len(image_times), 3) if image_times else None,
        "video_ingest_s": video_times[0] if video_times else None,
        "mean_text_search_s": round(sum(search_times) / len(search_times), 3) if search_times else None,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print("WROTE", OUT)
    print(json.dumps(report["summary"], indent=2))
    print("errors:", len(report["errors"]), "peak_rss_mb:", report["index"]["peak_rss_mb"])


if __name__ == "__main__":
    main()
