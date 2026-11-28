"""E23: fitur 'garis badan + gerak' per frame -> processed/feat_body/{train,test}.npy (format sama dengan feat_pose).
Garis badan = tengah pinggul -> tengah bahu. Kecepatan = perpindahan antar-frame dibagi panjang badan."""
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from src.utils import PROCESSED_DIR, CLIP_LEN
from src.pose_utils import full_frames
import os; ST = int(os.environ.get('ST', 2)); SFX = os.environ.get('SFX', '')
videos = pd.read_csv(PROCESSED_DIR / 'videos.csv'); videos['offset'] = np.r_[0, np.cumsum(videos.n_frame.values)[:-1]]
test = pd.read_csv(PROCESSED_DIR / 'test.csv')
rt, rs = np.load(PROCESSED_DIR / f'pose_train_raw{SFX}.npz'), np.load(PROCESSED_DIR / f'pose_test_raw{SFX}.npz')
kp_tr, box_tr = full_frames(rt['kp'], rt['box'], [len(range(0, n, ST)) for n in videos.n_frame], videos.n_frame.values, ST)
n_t = len(range(0, CLIP_LEN, ST))
kp_te, box_te = full_frames(rs['kp'], rs['box'], [n_t] * len(test), [CLIP_LEN] * len(test), ST)

LINE = sys.argv[1] if len(sys.argv) > 1 else 'A'
def axis(k, sh, hp):
    if LINE == 'A': return sh - hp, hp
    if LINE == 'B': return (k[:, 3, :2] + k[:, 4, :2]) / 2 - hp, hp
    if LINE == 'C': return np.stack([np.zeros(len(k)), -np.linalg.norm(sh - hp, axis=1)], 1), sh
    # D: garis best-fit berbobot confidence lewat titik badan atas (PCA 2D per frame)
    idx = [0, 1, 2, 3, 4, 5, 6, 11, 12]; P = k[:, idx, :2]; w = np.clip(k[:, idx, 2], 1e-3, None)[..., None]
    mu = (P * w).sum(1) / w.sum(1); X = (P - mu[:, None]) * np.sqrt(w)
    C = np.einsum('nki,nkj->nij', X, X) / w.sum(1)[:, None]
    ev, evec = np.linalg.eigh(C); d = evec[:, :, -1]
    d = np.where((d[:, 1] > 0)[:, None], -d, d)                        # arah ke atas
    proj = ((P - mu[:, None]) * d[:, None]).sum(2); ln = np.ptp(proj, 1)
    return d * ln[:, None], mu
def static(k, box):
    sh = (k[:, 5, :2] + k[:, 6, :2]) / 2; hp = (k[:, 11, :2] + k[:, 12, :2]) / 2
    bh = np.maximum(box[:, 3] - box[:, 1], 1.0)
    ax, org = axis(k, sh, hp); L = np.maximum(np.linalg.norm(ax, axis=1), 0.15 * bh); u = ax / L[:, None]
    nv = k[:, 0, :2] - (org + ax)
    lean = np.arctan2(ax[:, 0], -ax[:, 1])
    sht = np.arctan2(k[:, 6, 1] - k[:, 5, 1], np.abs(k[:, 6, 0] - k[:, 5, 0]) + 1e-3)
    f = np.stack([np.sin(lean), np.cos(lean),
                  (nv[:, 0] * u[:, 1] - nv[:, 1] * u[:, 0]) / L,      # kepala keluar garis badan (tegak lurus)
                  (nv[:, 0] * u[:, 0] + nv[:, 1] * u[:, 1]) / L,      # kepala sepanjang garis badan
                  np.sin(sht), L / bh, k[:, 11, 2], k[:, 12, 2]], 1)
    return f, L

PTS = [0, 5, 6, 9, 10]   # hidung, bahu kiri/kanan, pergelangan kiri/kanan
def speed(k, L, groups):
    v = np.zeros((len(k), len(PTS) + 1), np.float32)
    for a, b in groups:
        d = np.linalg.norm(np.diff(k[a:b, PTS, :2], axis=0), axis=2) / L[a + 1:b, None]
        v[a + 1:b, :len(PTS)] = d; v[a, :len(PTS)] = d[0]          # frame pertama = frame kedua (samakan train & test)
    v[:, -1] = v[:, :len(PTS)].mean(1)
    return np.log1p(v * 50)                                         # skala log supaya gerak besar tidak mendominasi

def build(k, box, groups):
    f, L = static(k, box)
    return np.nan_to_num(np.concatenate([f, speed(k, L, groups)], 1)).astype(np.float16)

g_tr = list(zip(videos.offset, videos.offset + videos.n_frame))
g_te = [(i * CLIP_LEN, (i + 1) * CLIP_LEN) for i in range(len(test))]
Ftr = build(kp_tr, box_tr, g_tr); Fte = build(kp_te, box_te, g_te).reshape(len(test), CLIP_LEN, -1)
out = PROCESSED_DIR / (('feat_body' if LINE == 'A' else f'feat_body{LINE}') + SFX); out.mkdir(exist_ok=True)
np.save(out / 'train.npy', Ftr); np.save(out / 'test.npy', Fte)
print('feat_body', Ftr.shape, Fte.shape, '| mean train', Ftr.astype(np.float32).mean(0).round(2), '\n mean test', Fte.reshape(-1, Fte.shape[-1]).astype(np.float32).mean(0).round(2))
