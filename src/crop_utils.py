"""Deteksi orang (YOLO), crop yang diperlebar, dan ekstraksi fitur frame dengan backbone beku.

Dipakai oleh notebook 04. Dataset ditaruh di modul supaya DataLoader multi-proses jalan di Windows.
"""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)

IMG_W, IMG_H = 640, 360
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Deteksi orang
# ---------------------------------------------------------------------------
def detect_people(yolo, paths, batch=64, conf=0.25):
    """Kotak orang dengan confidence tertinggi untuk setiap gambar: array (N, 5) = x1, y1, x2, y2, conf.
    Baris berisi NaN kalau tidak ada orang yang terdeteksi."""
    out = np.full((len(paths), 5), np.nan, dtype=np.float32)
    for i in range(0, len(paths), batch):
        res = yolo.predict(paths[i:i + batch], classes=[0], conf=conf, half=True, verbose=False, imgsz=640)
        for j, r in enumerate(res):
            if len(r.boxes):
                k = int(r.boxes.conf.argmax())
                out[i + j, :4] = r.boxes.xyxy[k].cpu().numpy()
                out[i + j, 4] = float(r.boxes.conf[k])
    return out


def union_box(boxes):
    """Gabungan beberapa kotak (mengabaikan NaN). Mengembalikan NaN kalau semuanya kosong."""
    b = boxes[~np.isnan(boxes[:, 0])]
    if len(b) == 0:
        return np.full(4, np.nan, dtype=np.float32)
    return np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()], dtype=np.float32)


def widen_square(box, left=0.15, right=0.15, top=0.10, bottom=0.25):
    """Perlebar kotak (lebih banyak ke bawah supaya meja dan tangan masuk), jadikan persegi, dan jaga tetap di dalam gambar."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = x1 - left * w, x2 + right * w
    y1, y2 = y1 - top * h, y2 + bottom * h
    side = min(max(x2 - x1, y2 - y1), IMG_H)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1 = np.clip(cx - side / 2, 0, IMG_W - side)
    y1 = np.clip(cy - side / 2, 0, IMG_H - side)
    return np.array([x1, y1, x1 + side, y1 + side], dtype=np.float32)


# ---------------------------------------------------------------------------
# Dataset crop
# ---------------------------------------------------------------------------
def crop_resize(img_rgb, box, size=224):
    x1, y1, x2, y2 = np.round(box).astype(int)
    return cv2.resize(img_rgb[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


class CropDataset(Dataset):
    """Setiap item = (frame yang sudah di-crop dan dinormalisasi, indeks)."""

    def __init__(self, paths, boxes, size=224):
        self.paths, self.boxes, self.size = paths, boxes, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        x = crop_resize(img, self.boxes[i], self.size).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)), i


class FullFrameDataset(Dataset):
    """Setiap item = (frame penuh di-resize ke size=(lebar, tinggi), dinormalisasi, indeks)."""

    def __init__(self, paths, size=(392, 224)):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        x = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)), i


def hand_boxes(kp, box):
    """Kotak persegi di sekitar tangan kiri & kanan dari keypoint pose (N, 17, 3) -> (N, 2, 4) piksel.
    Pusat = pergelangan + 0,3 × (pergelangan − siku), karena telapak tangan ada di luar pergelangan."""
    out = np.zeros((len(kp), 2, 4), dtype=np.float32)
    sh_w = np.linalg.norm(kp[:, 5, :2] - kp[:, 6, :2], axis=1)
    bh = box[:, 3] - box[:, 1]
    side = np.clip(np.maximum(1.0 * sh_w, 0.3 * bh), 64, 200)
    for h, (wr, el) in enumerate([(9, 7), (10, 8)]):
        c = kp[:, wr, :2] + 0.3 * (kp[:, wr, :2] - kp[:, el, :2])
        x1 = np.clip(c[:, 0] - side / 2, 0, IMG_W - side)
        y1 = np.clip(c[:, 1] - side / 2, 0, IMG_H - side)
        out[:, h] = np.stack([x1, y1, x1 + side, y1 + side], 1)
    return out


class HandCropDataset(Dataset):
    """Setiap item = 2 crop tangan (kiri, kanan) dari satu frame, (2, 3, size, size)."""

    def __init__(self, paths, boxes, size=112):
        self.paths, self.boxes, self.size = paths, boxes, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        xs = []
        for b in self.boxes[i]:
            x = crop_resize(img, b, self.size).astype(np.float32) / 255.0
            xs.append(((x - MEAN) / STD).transpose(2, 0, 1))
        return torch.from_numpy(np.stack(xs)), i


@torch.no_grad()
def extract_hand_features(backbone, loader, n, dim, device="cuda", log_every=200):
    """Fitur CLS DINOv2 untuk 2 crop tangan per frame -> (n, 2*dim) float16 (kiri lalu kanan)."""
    feats = np.zeros((n, 2 * dim), dtype=np.float16)
    backbone.eval()
    for step, (x, idx) in enumerate(loader):
        B = x.shape[0]
        with torch.autocast("cuda", dtype=torch.float16):
            tok = backbone.forward_features(x.flatten(0, 1).to(device, non_blocking=True))
        f = tok[:, 0].reshape(B, 2 * dim)
        feats[idx.numpy()] = f.float().cpu().numpy().astype(np.float16)
        if log_every and step % log_every == 0:
            print(f"  batch {step}/{len(loader)}", flush=True)
    return feats


@torch.no_grad()
def extract_features(backbone, loader, n, dim, device="cuda", log_every=200):
    """Fitur per frame: gabungan token CLS dan rata-rata token patch -> (n, 2*dim) float16."""
    feats = np.zeros((n, 2 * dim), dtype=np.float16)
    backbone.eval()
    for step, (x, idx) in enumerate(loader):
        with torch.autocast("cuda", dtype=torch.float16):
            tok = backbone.forward_features(x.to(device, non_blocking=True))
        f = torch.cat([tok[:, 0], tok[:, backbone.num_prefix_tokens:].mean(1)], dim=1)
        feats[idx.numpy()] = f.float().cpu().numpy().astype(np.float16)
        if log_every and step % log_every == 0:
            print(f"  batch {step}/{len(loader)}", flush=True)
    return feats
