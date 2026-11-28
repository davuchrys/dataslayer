"""E62b: arah titik pandang (Gaze-LLE) relatif terhadap badan, untuk Peeking vs Looking_Around (FAQ #73.4).
Sumber cache semua frame, diproses per frame identik train/test, tanpa statistik test (FAQ #68).
Output processed/feat_pk62_s1/{train,test}.npy (6 dim)."""
import sys, numpy as np
sys.path.insert(0, r'E:\Dataslayer2.0'); from src.utils import PROCESSED_DIR, CLIP_LEN
W, H = 640, 360
def feat(kp, pt, io):
    kp = kp.astype(np.float32); pt = pt.astype(np.float32) * np.array([W, H], np.float32)
    sh = (kp[:, 5] + kp[:, 6]) / 2; shw = np.maximum(np.linalg.norm(kp[:, 5] - kp[:, 6], axis=1), 10.0)
    hip = (kp[:, 11] + kp[:, 12]) / 2
    gx = (pt[:, 0] - sh[:, 0]) / shw; gy = (pt[:, 1] - sh[:, 1]) / shw
    gh = (pt[:, 1] - hip[:, 1]) / shw                                      # pandangan di atas/bawah pinggul (meja)
    out = np.stack([np.tanh(gx / 3), np.tanh(np.abs(gx) / 3), np.tanh(gy / 3), np.tanh(gh / 3), (np.abs(gx) > 1.5).astype(np.float32), io.astype(np.float32) * np.tanh(np.abs(gx) / 3)], 1)
    return out
for split in ['train', 'test']:
    r = np.load(PROCESSED_DIR / f'rtmw_gaze_{split}_raw_s1.npz')
    F = np.nan_to_num(feat(r['kp'], r['gaze_pt'], r['inout'])).astype(np.float16)
    if split == 'test': F = F.reshape(-1, CLIP_LEN, F.shape[-1])
    out = PROCESSED_DIR / 'feat_pk62_s1'; out.mkdir(exist_ok=True); np.save(out / f'{split}.npy', F); print(split, F.shape)
