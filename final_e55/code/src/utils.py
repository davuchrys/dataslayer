"""Fungsi bersama untuk semua notebook Data Slayer 4.0 MLC.

Dipakai di setiap notebook dengan:
    import sys; sys.path.append('..')
    from src.utils import *
"""
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

# ---------------------------------------------------------------------------
# Path proyek
# ---------------------------------------------------------------------------
ROOT = Path(os.environ.get("DS_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
PROCESSED_DIR = ROOT / "processed"
MODELS_DIR = ROOT / "models"
SUBMISSIONS_DIR = ROOT / "submissions"

SEED = 42

# ---------------------------------------------------------------------------
# Label
# ---------------------------------------------------------------------------
# 8 perilaku: 4 normal (label 0) dan 4 cheat (label 1)
BEHAVIORS = [
    "Writing_Answers", "Thinking", "Looking_Around", "Checking_Smartwatch",        # normal
    "Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch",  # cheat
]
BEHAVIOR_TO_IDX = {b: i for i, b in enumerate(BEHAVIORS)}
CHEAT_BEHAVIORS = set(BEHAVIORS[4:])
CHEAT_IDX = [BEHAVIOR_TO_IDX[b] for b in BEHAVIORS[4:]]

TEST_SIZE = (640, 360)   # resolusi frame test (lebar, tinggi)
CLIP_LEN = 30            # 30 frame = 1 detik


def set_seed(seed: int = SEED) -> None:
    """Mengunci semua sumber acak supaya hasil bisa direproduksi (wajib menurut guidebook)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def list_train_videos(train_dir: Path = TRAIN_DIR) -> pd.DataFrame:
    """Daftar semua video train beserta metadata yang diambil dari path.

    Contoh path: train/cheat/subject_1/front_Using_Smartwatch.MOV
    """
    rows = []
    for path in sorted(train_dir.glob("*/subject_*/*.MOV")):
        kategori = path.parts[-3]                       # 'cheat' / 'normal'
        subject = int(path.parts[-2].split("_")[1])     # 1..26
        camera, behavior = re.match(r"(front|side)_(.+)\.MOV", path.name, re.I).groups()
        label = int(kategori == "cheat")
        assert label == int(behavior in CHEAT_BEHAVIORS), f"Label tidak konsisten: {path}"
        rows.append({
            "path": str(path), "subject": subject, "camera": camera,
            "behavior": behavior, "behavior_idx": BEHAVIOR_TO_IDX[behavior], "label": label,
        })
    return pd.DataFrame(rows)


def list_test_sequences(test_dir: Path = TEST_DIR) -> pd.DataFrame:
    """Daftar sequence test (folder berisi 30 frame jpg)."""
    seqs = sorted(p for p in test_dir.iterdir() if p.is_dir())
    return pd.DataFrame({"id": [p.name for p in seqs], "path": [str(p) for p in seqs]})


def f1_macro(y_true, y_pred) -> float:
    """Metrik lomba: F1-Macro (rata-rata F1 kelas normal dan cheat)."""
    return f1_score(y_true, y_pred, average="macro")


def best_threshold(y_true, prob, grid=np.linspace(0.05, 0.95, 91)):
    """Mencari threshold probabilitas cheat yang memaksimalkan F1-Macro."""
    scores = [f1_macro(y_true, (prob >= t).astype(int)) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])
