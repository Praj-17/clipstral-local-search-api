# Local Image and Video Search API with Clipstral, FastAPI and ChromaDB

Companion code for my Medium post **[Build a Local Image and Video Search API with Clipstral, FastAPI and ChromaDB](https://pub.towardsai.net/build-a-local-image-and-video-search-api-with-clipstral-fastapi-and-chromadb-a5f45c18bf4e)** on Towards AI.

📖 **Read the full post:** https://pub.towardsai.net/build-a-local-image-and-video-search-api-with-clipstral-fastapi-and-chromadb-a5f45c18bf4e

Clipstral (Mistral Multimodal Embed 1B) puts images, short videos and text into one 1,024 dimensional space, so a sentence can retrieve a photo or a clip. This repo runs it fully locally on CPU, no GPU and no API key, and serves search with FastAPI and ChromaDB.

![Architecture](images/02-architecture.png)

## 📊 Results on an 8 core CPU with 16 GB RAM

* A typical photo indexed in about 0.29 s after warmup
* A 22 second video clip indexed in 1.52 s
* A text query came back in about 0.03 s
* Peak memory was 2.6 GB with the model in bfloat16 instead of the float32 CPU default
* All 8 text queries ranked the right file first, including one that returned the video

The post explains the bfloat16 trick, how video frames are sampled, and the FastAPI version that broke on me.

![Timings](images/04-timings.png)

## 🚀 Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # CPU builds of torch, fastapi pinned to 0.115.8
python src/run_bench.py           # indexes samples/ and writes docs/results.json
PYTHONPATH=src uvicorn app:app --host 127.0.0.1 --port 8766
```

Then try it:

```bash
curl http://127.0.0.1:8766/health
curl -X POST http://127.0.0.1:8766/search -H "Content-Type: application/json" \
  -d '{"query": "a bee visiting a flower", "k": 3}'
```

The first run downloads the model weights from Hugging Face. `src/make_comic.py` is optional and needs `OPENAI_API_KEY=...` to redraw the cartoon.

## 📁 What's inside

| Path | Purpose |
| --- | --- |
| `src/embedder.py` | `ClipstralEmbedder` for images, videos and text |
| `src/app.py` | FastAPI app with ingest and search endpoints |
| `src/run_bench.py` | Benchmark that produced the numbers above |
| `src/make_images.py` | Draws the diagrams and charts |
| `samples/` | 8 photos and 1 video from Wikimedia Commons, licenses in `samples/ATTRIBUTION.md` |
| `docs/` | Raw benchmark results and an API smoke test |

## 👋 About the author

Hi, I'm Prajwal Waykos. I write hands-on AI engineering tutorials where every number comes from code I actually ran.

* ✍️ Medium: [medium.com/@pwaykos1](https://medium.com/@pwaykos1)
* 🔗 LinkedIn: [linkedin.com/in/prajwal-waykos](https://www.linkedin.com/in/prajwal-waykos/)
* 🐙 GitHub: [github.com/Praj-17](https://github.com/Praj-17)
* 📅 Want to talk through local multimodal search? Book a chat with me on [Topmate](https://topmate.io/prajwal_waykos/2442158)

If this repo helped you, a ⭐ on GitHub and a clap on the Medium post would make my day.
