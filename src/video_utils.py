"""Fine-tune model video pretrained (Kinetics) per klip 1 detik pada crop orang (notebook 09).

Dataset ditaruh di modul supaya DataLoader multi-proses jalan di Windows.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

cv2.setNumThreads(0)

IMG_W, IMG_H = 640, 360
K_MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
K_STD = np.array([0.225, 0.225, 0.225], dtype=np.float32)
CLIP_LEN = 30


def frame_ids(n_out, start=0):
    """n_out indeks frame yang tersebar merata dalam klip 30 frame."""
    return start + np.linspace(0, CLIP_LEN - 1, n_out).round().astype(int)


def jitter_box(box, rng, scale=(0.85, 1.15), shift=0.06):
    """Augmentasi kotak crop persegi (piksel): ubah ukuran dan geser sedikit, tetap di dalam gambar."""
    x1, y1, x2, y2 = box
    side = min((x2 - x1) * rng.uniform(*scale), IMG_H)
    cx = (x1 + x2) / 2 + rng.uniform(-shift, shift) * side
    cy = (y1 + y2) / 2 + rng.uniform(-shift, shift) * side
    x1 = float(np.clip(cx - side / 2, 0, IMG_W - side))
    y1 = float(np.clip(cy - side / 2, 0, IMG_H - side))
    return np.array([x1, y1, x1 + side, y1 + side], dtype=np.float32)


def load_clip(paths, box, size, flip=False, gain=1.0, bias=0.0):
    x1, y1, x2, y2 = np.round(box).astype(int)
    out = np.empty((len(paths), size, size, 3), dtype=np.float32)
    for i, p in enumerate(paths):
        img = cv2.imread(p)[y1:y2, x1:x2, ::-1]
        out[i] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if flip:
        out = out[:, :, ::-1]
    out = np.clip(out / 255.0 * gain + bias, 0, 1)
    out = (out - K_MEAN) / K_STD
    return torch.from_numpy(np.ascontiguousarray(out.transpose(3, 0, 1, 2)))     # (3, T, H, W)


class TrainClipDataset(Dataset):
    """Setiap item = satu klip dengan titik awal ACAK dari satu video (per epoch: `per_video` klip per video)."""

    def __init__(self, videos, boxes, n_frames=16, size=224, per_video=12, seed=42):
        self.v = videos.reset_index(drop=True)
        self.boxes, self.n_frames, self.size, self.per_video = boxes, n_frames, size, per_video
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.v) * self.per_video

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        v = self.v.iloc[i % len(self.v)]
        start = int(rng.integers(0, v.n_frame - CLIP_LEN + 1))
        ids = frame_ids(self.n_frames, start)
        box = jitter_box(self.boxes[v.offset + start + CLIP_LEN // 2] * [IMG_W, IMG_H, IMG_W, IMG_H], rng)
        x = load_clip([f"{v.frame_dir}\\{t:05d}.jpg" for t in ids], box, self.size,
                      flip=rng.random() < 0.5, gain=rng.uniform(0.8, 1.2), bias=rng.uniform(-0.08, 0.08))
        return x, int(v.label), int(v.behavior_idx)


class EvalClipDataset(Dataset):
    """Klip tetap: list (path 30 frame, kotak crop piksel)."""

    def __init__(self, clip_paths, boxes, n_frames=16, size=224):
        self.clip_paths, self.boxes, self.n_frames, self.size = clip_paths, boxes, n_frames, size

    def __len__(self):
        return len(self.clip_paths)

    def __getitem__(self, i):
        p = self.clip_paths[i]
        return load_clip([p[t] for t in frame_ids(self.n_frames)], self.boxes[i], self.size), i


def make_video_model(name="mvit_v2_s", n_out=10):
    """Model video torchvision pretrained Kinetics-400, kepala diganti: 2 logit biner + 8 logit perilaku."""
    import torchvision.models.video as tv
    m = getattr(tv, name)(weights="DEFAULT")
    if hasattr(m, "head"):                       # mvit, swin3d
        last = m.head[-1] if isinstance(m.head, nn.Sequential) else m.head
        new = nn.Linear(last.in_features, n_out)
        if isinstance(m.head, nn.Sequential):
            m.head[-1] = new
        else:
            m.head = new
    elif hasattr(m, "classifier"):               # s3d
        m.classifier[-1] = nn.Conv3d(m.classifier[-1].in_channels, n_out, 1)
    else:                                        # r3d, r2plus1d
        m.fc = nn.Linear(m.fc.in_features, n_out)
    return m


def cheat_prob_from_logits(logits, w=0.5):
    p_bin = logits[:, :2].softmax(1)[:, 1]
    p_beh = logits[:, 2:].softmax(1)[:, 4:].sum(1)
    return (1 - w) * p_bin + w * p_beh
