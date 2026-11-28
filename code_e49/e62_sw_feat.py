"""E62: fitur interaksi jari ke pergelangan tangan lain (Using vs Checking Smartwatch, FAQ #72.2).
Sumber: cache RTMW semua frame (rtmw_gaze_{split}_raw_s1.npz), diproses per frame dengan cara identik untuk train dan test.
Tidak ada statistik test yang dihitung/dicetak (FAQ #68).
Output processed/feat_sw62_s1/{train,test}.npy (5 dim, float16)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, r'E:\Dataslayer2.0'); from src.utils import PROCESSED_DIR, CLIP_LEN
LH, RH, TIPS = 91, 112, [4, 8, 12, 16, 20]

def feat(kp):
    kp = kp.astype(np.float32)
    shw = np.maximum(np.linalg.norm(kp[:, 5] - kp[:, 6], axis=1), 10.0)           # lebar bahu (px), batas bawah 10 px
    L, R = kp[:, LH:LH + 21], kp[:, RH:RH + 21]
    dLR = np.linalg.norm(L[:, TIPS] - R[:, None, 0], axis=2) / shw[:, None]          # ujung jari kiri -> pergelangan kanan
    dRL = np.linalg.norm(R[:, TIPS] - L[:, None, 0], axis=2) / shw[:, None]          # ujung jari kanan -> pergelangan kiri
    a, b = dLR.min(1), dRL.min(1)
    out = np.stack([a, b, np.minimum(a, b), dLR[:, 1], dRL[:, 1]], 1)                 # min tiap arah, min total, telunjuk
    return np.log1p(np.clip(out, 0, 20))

for split in ['train', 'test']:
    kp = np.load(PROCESSED_DIR / f'rtmw_gaze_{split}_raw_s1.npz')['kp']
    F = np.nan_to_num(feat(kp)).astype(np.float16)
    if split == 'test': F = F.reshape(-1, CLIP_LEN, F.shape[-1])
    out = PROCESSED_DIR / 'feat_sw62_s1'; out.mkdir(exist_ok=True); np.save(out / f'{split}.npy', F)
    print(split, F.shape)
