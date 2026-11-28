"""Decode HEVC clips to RGB frames with the system ffmpeg.

Frames are decoded through a subprocess pipe instead of a QtMultimedia backend so
that HEVC always works and frame-exact stepping is possible. Decoding is done once
per clip into a contiguous uint8 array at a fixed width (default 640 => 640x360,
the exact geometry of the competition test frames), which keeps scrubbing instant.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

DEFAULT_WIDTH = 640


@dataclass(frozen=True)
class ClipFrames:
    frames: np.ndarray  # (N, H, W, 3) uint8, RGB
    fps: float

    @property
    def count(self) -> int:
        return int(self.frames.shape[0])

    @property
    def height(self) -> int:
        return int(self.frames.shape[1])

    @property
    def width(self) -> int:
        return int(self.frames.shape[2])

    @property
    def duration(self) -> float:
        return self.count / self.fps if self.fps else 0.0


def probe(path: Path | str) -> tuple[int, int, float]:
    """Return (width, height, fps) of the first video stream."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    stream = json.loads(out)["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    num, _, den = stream["r_frame_rate"].partition("/")
    fps = float(Fraction(int(num), int(den or 1)))
    return width, height, fps


def decode(path: Path | str, width: int = DEFAULT_WIDTH) -> ClipFrames:
    """Decode a whole clip to RGB frames, scaled to ``width`` (even height)."""
    src_w, src_h, fps = probe(path)
    out_w = max(2, int(round(width / 2)) * 2)
    out_h = max(2, int(round(src_h * out_w / src_w / 2)) * 2)

    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-vf", f"scale={out_w}:{out_h}:flags=bicubic",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = out_w * out_h * 3
    if not raw or len(raw) % frame_bytes:
        raise ValueError(f"unexpected ffmpeg output size for {path}: {len(raw)} bytes")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, out_h, out_w, 3)
    return ClipFrames(frames=frames, fps=fps)


def decode_image_sequence(seq_dir: Path | str, fps: float = 30.0) -> ClipFrames:
    """Load a test sequence (``01.jpg`` .. ``30.jpg``) as a 30 fps clip."""
    from PIL import Image

    files = sorted(Path(seq_dir).glob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"no jpg frames in {seq_dir}")
    frames = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    return ClipFrames(frames=frames, fps=fps)
