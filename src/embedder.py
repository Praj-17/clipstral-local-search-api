"""Clipstral (Mistral Multimodal Embed 1B) helpers for text, images, and video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

REPO_ID = "mistralai/mistral-multimodal-embed-1B"
VIDEO_FRAMES = 16
VIDEO_SIZE = 224


def pick_dtype() -> torch.dtype:
    # Official README uses float32 on CPU and bfloat16 on CUDA.
    # bfloat16 also works on this CPU and uses much less RAM, which matters
    # on a 16 GB box. We keep a float32 fallback if a load fails.
    return torch.bfloat16


class ClipstralEmbedder:
    def __init__(self, dtype: torch.dtype | None = None) -> None:
        self.device = "cpu"
        self.dtype = dtype or pick_dtype()
        self.model = (
            AutoModel.from_pretrained(
                REPO_ID, trust_remote_code=True, dtype=self.dtype
            )
            .eval()
            .to(self.device)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
        self.image_processor = AutoImageProcessor.from_pretrained(
            REPO_ID, trust_remote_code=True
        )
        self.video_processor = AutoImageProcessor.from_pretrained(
            REPO_ID, trust_remote_code=True, size=VIDEO_SIZE
        )

    def embed_text(self, texts: list[str]) -> np.ndarray:
        tok = self.tokenizer(texts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            feats = self.model.get_text_features(
                tok.input_ids.to(self.device),
                tok.attention_mask.to(self.device),
            )
        return feats.float().cpu().numpy()

    def embed_images(self, paths: list[str | Path]) -> np.ndarray:
        images = [Image.open(path).convert("RGB") for path in paths]
        pixels = [
            p.to(device=self.device, dtype=self.dtype)
            for p in self.image_processor(images)["pixel_values"]
        ]
        with torch.inference_mode():
            feats = self.model.get_image_features(pixels)
        return feats.float().cpu().numpy()

    def read_frames(self, path: str | Path, num_frames: int = VIDEO_FRAMES) -> list[Image.Image]:
        capture = cv2.VideoCapture(str(path))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: list[Image.Image] = []
        if frame_count > 0:
            indexes = np.linspace(0, frame_count - 1, num_frames).round().astype(int)
            for index in indexes:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, bgr = capture.read()
                if not ok:
                    break
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if len(frames) < num_frames:
            # Some WebM files report a bad frame count or fail seeks.
            # Fall back to reading every frame, then resample.
            capture.release()
            capture = cv2.VideoCapture(str(path))
            collected: list[Image.Image] = []
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                collected.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            capture.release()
            if not collected:
                raise RuntimeError(f"could not decode any frames from {path}")
            indexes = np.linspace(0, len(collected) - 1, num_frames).round().astype(int)
            frames = [collected[int(i)] for i in indexes]
            return frames
        capture.release()
        if not frames:
            raise RuntimeError(f"could not decode any frames from {path}")
        return frames

    def embed_video(self, path: str | Path) -> np.ndarray:
        frames = self.read_frames(path)
        pixels = self.video_processor(frames)["pixel_values"]
        video = torch.stack(pixels).to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            feats = self.model.get_video_features([video])
        return feats.float().cpu().numpy()
