"""Kode training dan prediksi yang dipakai ulang oleh notebook 03 dan seterusnya.

Dataset ditaruh di modul (bukan di notebook) karena DataLoader multi-proses di Windows
harus bisa meng-import kelas dataset.
"""
import os
import random
import time
from glob import glob

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset

from .utils import CLIP_LEN, SEED, best_threshold, f1_macro

cv2.setNumThreads(0)  # hindari rebutan thread dengan worker DataLoader

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Path frame
# ---------------------------------------------------------------------------
def clip_frame_paths(frame_dir: str, start: int):
    """30 path frame untuk satu klip train."""
    return [os.path.join(frame_dir, f"{start + i:05d}.jpg") for i in range(CLIP_LEN)]


def test_frame_paths(seq_dir: str):
    """30 path frame untuk satu sequence test (urut berdasarkan nama)."""
    paths = sorted(glob(os.path.join(seq_dir, "*.jpg")))
    assert len(paths) == CLIP_LEN, seq_dir
    return paths


def frame_index(n_frames: int):
    """Indeks frame yang diambil merata dari 30 frame (misalnya 8 frame)."""
    return np.linspace(0, CLIP_LEN - 1, n_frames).round().astype(int)


# ---------------------------------------------------------------------------
# Transformasi
# ---------------------------------------------------------------------------
def train_transform(h: int, w: int):
    return T.Compose([
        T.ToImage(),
        # potong acak 60–100% area, rasio sekitar 16:9 -> meniru framing test yang bervariasi
        T.RandomResizedCrop((h, w), scale=(0.6, 1.0), ratio=(1.5, 2.0), antialias=True),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEAN, STD),
    ])


def eval_transform(h: int, w: int):
    return T.Compose([
        T.ToImage(),
        T.Resize((h, w), antialias=True),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEAN, STD),
    ])


def read_rgb(path: str):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class RandomFrameDataset(Dataset):
    """Training: setiap item = 1 frame acak dari sebuah klip, dengan label klip."""

    def __init__(self, clip_paths, labels, transform):
        self.clip_paths, self.labels, self.tf = clip_paths, np.asarray(labels), transform

    def __len__(self):
        return len(self.clip_paths)

    def __getitem__(self, i):
        path = self.clip_paths[i][np.random.randint(CLIP_LEN)]
        return self.tf(read_rgb(path)), int(self.labels[i])


class EvalFrameDataset(Dataset):
    """Evaluasi: n frame merata per klip, diratakan setelah prediksi."""

    def __init__(self, clip_paths, n_frames, transform):
        idx = frame_index(n_frames)
        self.items = [(c, paths[j]) for c, paths in enumerate(clip_paths) for j in idx]
        self.tf = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, path = self.items[i]
        return self.tf(read_rgb(path)), c


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size, shuffle, workers, seed=SEED):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, worker_init_fn=seed_worker, generator=g,
                      persistent_workers=workers > 0, drop_last=shuffle)


# ---------------------------------------------------------------------------
# Model, prediksi, training
# ---------------------------------------------------------------------------
def make_model(name: str, num_classes: int = 2, pretrained: bool = True, drop_rate: float = 0.2):
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)


@torch.no_grad()
def predict_clips(model, clip_paths, cfg, device="cuda"):
    """Probabilitas cheat per klip = rata-rata softmax dari n frame."""
    ds = EvalFrameDataset(clip_paths, cfg["n_eval_frames"], eval_transform(*cfg["img_size"]))
    dl = make_loader(ds, cfg["batch_size"] * 2, False, cfg["workers"])
    model.eval()
    total = np.zeros(len(clip_paths))
    count = np.zeros(len(clip_paths))
    for x, c in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x.to(device, non_blocking=True)).float().softmax(1)[:, 1].cpu().numpy()
        np.add.at(total, c.numpy(), p)
        np.add.at(count, c.numpy(), 1)
    return total / count


def train_fold(cfg, clips: pd.DataFrame, fold: int, test_paths=None, device="cuda", log=print):
    """Latih satu fold. Mengembalikan prediksi OOF, prediksi test, dan riwayat training."""
    torch.manual_seed(cfg["seed"] + fold)
    np.random.seed(cfg["seed"] + fold)
    random.seed(cfg["seed"] + fold)

    tr = clips[clips.fold != fold].reset_index(drop=True)
    va = clips[clips.fold == fold].reset_index(drop=True)
    tr_paths = [clip_frame_paths(d, s) for d, s in zip(tr.frame_dir, tr.start)]
    va_paths = [clip_frame_paths(d, s) for d, s in zip(va.frame_dir, va.start)]
    # validasi per epoch memakai subset klip tanpa tumpang tindih (lebih cepat)
    va_sub = va.start % 30 == 0

    model = make_model(cfg["model"], pretrained=cfg["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    dl = make_loader(RandomFrameDataset(tr_paths, tr.label, train_transform(*cfg["img_size"])),
                     cfg["batch_size"], True, cfg["workers"], seed=cfg["seed"] + fold)
    total_steps = cfg["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))

    best_f1, best_state, history = -1, None, []
    sub_paths = [p for p, m in zip(va_paths, va_sub) if m]
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
        prob = predict_clips(model, sub_paths, cfg, device)
        f1 = f1_macro(va.label[va_sub], (prob >= 0.5).astype(int))
        history.append({"fold": fold, "epoch": ep, "loss": run_loss / len(dl), "val_f1": f1})
        log(f"fold {fold} | epoch {ep:2d} | loss {run_loss / len(dl):.4f} | val F1-macro {f1:.4f} | {time.time() - t0:.0f} dtk")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    oof = va[["clip_id", "video_id", "subject", "camera", "behavior", "label", "fold"]].copy()
    oof["prob"] = predict_clips(model, va_paths, cfg, device)
    test_prob = predict_clips(model, test_paths, cfg, device) if test_paths is not None else None
    return {"model_state": best_state, "oof": oof, "test_prob": test_prob,
            "history": pd.DataFrame(history), "best_epoch_f1": best_f1}
