"""Diagrams for the Clipstral search post. Run after results.json exists."""

from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)
NAVY = "#0f172a"
BLUE = "#2563eb"
GREEN = "#059669"
ORANGE = "#ea580c"
PURPLE = "#7c3aed"
SLATE = "#475569"
BG = "#f8fafc"
TEAL = "#0d9488"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": NAVY,
    "text.color": NAVY,
})


def box(ax, x, y, w, h, text, fc, tc="white", fs=12, weight="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15",
                                facecolor=fc, edgecolor=NAVY, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, weight=weight, wrap=True)


def save(fig, name):
    path = IMG / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


# 02 architecture
fig, ax = plt.subplots(figsize=(13, 7.2))
ax.set_xlim(0, 13)
ax.set_ylim(0, 7.2)
ax.axis("off")
ax.set_title("A local image and video search stack with Clipstral", fontsize=18, weight="bold", color=NAVY, pad=12)
box(ax, 0.4, 5.1, 2.6, 1.4, "Photo\n(JPEG or PNG)", BLUE)
box(ax, 0.4, 3.15, 2.6, 1.4, "Video clip\n(16 frames)", PURPLE)
box(ax, 0.4, 1.2, 2.6, 1.4, "Text query\n(any length)", ORANGE)
box(ax, 4.0, 2.3, 3.4, 3.2, "Clipstral\n1.24B embedder\nshared 1,024-d\nspace, L2-normalized", TEAL, fs=13)
box(ax, 8.2, 3.5, 2.5, 2.0, "ChromaDB\ncosine index", GREEN)
box(ax, 8.2, 1.2, 2.5, 1.7, "FastAPI\n/ingest  /search", SLATE)
box(ax, 11.1, 2.3, 1.6, 2.0, "Top\nmatches", NAVY, fs=13)
for y in (5.8, 3.85, 1.9):
    ax.annotate("", xy=(4.0, 3.9), xytext=(3.0, y),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
ax.annotate("", xy=(8.2, 4.5), xytext=(7.4, 4.2),
            arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
ax.annotate("", xy=(8.2, 2.2), xytext=(7.4, 3.5),
            arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
ax.annotate("", xy=(11.1, 3.3), xytext=(10.7, 3.3),
            arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
ax.text(6.5, 0.45, "Everything stays on the machine. No API key is required at search time.",
        ha="center", fontsize=11, style="italic", color=SLATE)
save(fig, "02-architecture.png")

# 03 request flow
fig, ax = plt.subplots(figsize=(13, 7.0))
ax.set_xlim(0, 13)
ax.set_ylim(0, 7.0)
ax.axis("off")
ax.set_title("What happens on ingest and on search", fontsize=18, weight="bold", color=NAVY, pad=12)
ax.text(3.25, 6.35, "POST /ingest", ha="center", fontsize=14, weight="bold", color=BLUE)
steps_in = [
    (0.4, "1. Read the file"),
    (2.0, "2. Embed with\nClipstral"),
    (3.7, "3. Store the\n1,024-d vector"),
    (5.4, "4. Keep path\nand license"),
]
for x, t in steps_in:
    box(ax, x, 4.2, 1.6, 1.7, t, BLUE, fs=10)
    if x < 5.0:
        ax.annotate("", xy=(x + 2.0, 5.05), xytext=(x + 1.6, 5.05),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.4))
ax.text(9.7, 6.35, "POST /search", ha="center", fontsize=14, weight="bold", color=ORANGE)
steps_q = [
    (7.4, "1. Embed the\ntext query"),
    (9.1, "2. Cosine\nlookup"),
    (10.8, "3. Return top k\nand scores"),
]
for x, t in steps_q:
    box(ax, x, 4.2, 1.6, 1.7, t, ORANGE, fs=10)
    if x < 10.5:
        ax.annotate("", xy=(x + 2.0, 5.05), xytext=(x + 1.6, 5.05),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.4))
box(ax, 1.0, 1.3, 11.0, 2.2, "", "#eef2ff", NAVY, fs=11, weight="normal")
ax.patches[-1].set_edgecolor(NAVY)
ax.text(6.5, 3.05, "On this CPU box, after a warmup call", ha="center", fontsize=12, weight="bold", color=NAVY)
ax.text(6.5, 2.2, "A typical photo took about 0.29 seconds to ingest.\nA 22 second video took 1.52 seconds.\nA text query usually came back in about 0.03 seconds.",
        ha="center", va="center", fontsize=12, color=NAVY)
save(fig, "03-request-flow.png")

# 04 timings from real results
res = json.loads((ROOT / "docs/results.json").read_text())
labels = []
values = []
colors = []
for row in res["ingest"]:
    name = row["file"].replace(".jpg", "").replace(".webm", "")
    labels.append(name)
    values.append(row["seconds"])
    colors.append(PURPLE if row["kind"] == "video" else BLUE)
fig, ax = plt.subplots(figsize=(12, 6.2))
bars = ax.bar(labels, values, color=colors, edgecolor=NAVY, width=0.72)
ax.set_ylabel("Seconds", fontsize=12)
ax.set_title("Time to embed each sample on an 8 core CPU, no GPU", fontsize=16, weight="bold", color=NAVY)
ax.tick_params(axis="x", labelrotation=25)
for lab in ax.get_xticklabels():
    lab.set_ha("right")
ax.set_ylim(0, max(values) * 1.25)
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}s", ha="center", fontsize=9, color=NAVY)
# legend
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=BLUE, edgecolor=NAVY, label="Image"),
                   Patch(facecolor=PURPLE, edgecolor=NAVY, label="Video")], loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_facecolor(BG)
fig.tight_layout()
save(fig, "04-timings.png")
print("done")
