import base64, os, sys
from pathlib import Path
from openai import OpenAI

out = Path(__file__).resolve().parents[1] / "images" / "01-comic.png"
out.parent.mkdir(exist_ok=True)
if not os.environ.get("OPENAI_API_KEY"):
    print("NO_KEY")
    sys.exit(2)
client = OpenAI()
prompt = (
    "A cheerful single-panel editorial cartoon in flat color, clean outlines, no speech bubbles, no written text, no letters, no logos. "
    "A messy desk is buried under a chaotic pile of printed vacation photographs. A tired young person in a casual hoodie is rummaging through the pile, looking mildly frantic. "
    "Beside them, a small friendly round robot calmly holds up one photo of a foamy cappuccino, as if it found the coffee picture instantly. "
    "Warm daylight, slightly exaggerated expressions, magazine illustration style, generous margins, high clarity."
)
resp = client.images.generate(
    model="gpt-image-2.6-flare",
    prompt=prompt,
    size="1024x1024",
    quality="medium",
    n=1,
)
raw = resp.data[0].b64_json
out.write_bytes(base64.b64decode(raw))
print("wrote", out, "bytes", out.stat().st_size)
# usage if present, no secrets
u = getattr(resp, "usage", None)
if u:
    print("usage_keys", list(u.model_dump().keys()) if hasattr(u, "model_dump") else type(u))
