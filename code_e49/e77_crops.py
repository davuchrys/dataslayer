"""E77 (salinan E76): crop daerah kepala+bahu dari frame (box dari keypoint RTMW tangan + pergelangan + siku).
Box per frame lalu dihaluskan median: train = jendela 30 frame berpusat di video; test = median 30 frame sequence itu sendiri
(tiap sequence diproses independen, tidak ada statistik test). Simpan uint8 128x128 (memmap)."""
import sys, os, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
sys.path.insert(0, r'E:\Dataslayer2.0'); from src.utils import PROCESSED_DIR
S = 128; OUT = PROCESSED_DIR / 'crop77'
PTS = list(range(0, 7)) + list(range(23, 91))   # E77: kepala (hidung, mata, telinga, 68 titik wajah) + bahu -> arah kepala (Peeking vs Looking Around)

def boxes(kp, sc):
    kp = kp.astype(np.float32); sc = sc.astype(np.float32)
    P = kp[:, PTS]; ok = sc[:, PTS] > 2.0; ok[:, :7] |= True
    big = np.where(ok[..., None], P, np.nan)
    x0, y0 = np.nanmin(big[..., 0], 1), np.nanmin(big[..., 1], 1); x1, y1 = np.nanmax(big[..., 0], 1), np.nanmax(big[..., 1], 1)
    shw = np.maximum(np.linalg.norm(kp[:, 5] - kp[:, 6], axis=1), 20)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; side = np.clip(np.maximum(x1 - x0, y1 - y0) * 1.3, 1.5 * shw, 360)
    return np.stack([cx, cy, side], 1)

def smooth(b, win):
    if win is None: return np.repeat(np.nanmedian(b, 0, keepdims=True), len(b), 0)
    out = np.empty_like(b); n = len(b)
    for i in range(n):
        a, e = max(0, i - win // 2), min(n, i + win // 2); out[i] = np.nanmedian(b[a:e], 0)
    return out

def crop(im, b):
    cx, cy, s = b; h = s / 2
    M = np.float32([[S / s, 0, S / 2 - cx * S / s], [0, S / s, S / 2 - cy * S / s]])
    return cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)

def job(a):
    split, off, files, B, N = a
    mm = np.lib.format.open_memmap(OUT / f'{split}.npy', mode='r+')
    for i, (f, b) in enumerate(zip(files, B)):
        im = cv2.imread(f)
        mm[off + i] = crop(im, b)[..., ::-1]
    mm.flush(); return len(files)

if __name__ == '__main__':
    jobs = []
    v = pd.read_csv(PROCESSED_DIR / 'feat_dinov2s' / 'video_offsets.csv'); vv = pd.read_csv(PROCESSED_DIR / 'videos.csv').set_index('video_id')
    z = np.load(PROCESSED_DIR / 'rtmw_gaze_train_raw_s1.npz'); Bt = boxes(z['kp'], z['sc']); N = len(Bt)
    np.lib.format.open_memmap(OUT / 'train.npy', mode='w+', dtype=np.uint8, shape=(N, S, S, 3)).flush()
    for r in v.itertuples():
        d = vv.frame_dir[r.video_id]; fs = [os.path.join(d, f'{i:05d}.jpg') for i in range(r.n_frame)]
        jobs.append(('train', r.offset, fs, smooth(Bt[r.offset:r.offset + r.n_frame], 30), N))
    t = pd.read_csv(PROCESSED_DIR / 'test.csv'); z = np.load(PROCESSED_DIR / 'rtmw_gaze_test_raw_s1.npz'); Bs = boxes(z['kp'], z['sc'])
    np.lib.format.open_memmap(OUT / 'test.npy', mode='w+', dtype=np.uint8, shape=(len(Bs), S, S, 3)).flush()
    for i, r in enumerate(t.itertuples()):
        fs = sorted(os.path.join(r.path, f) for f in os.listdir(r.path)); assert len(fs) == 30
        jobs.append(('test', i * 30, fs, smooth(Bs[i * 30:(i + 1) * 30], None), len(Bs)))
    with Pool(6) as p:
        n = 0
        for k in p.imap_unordered(job, jobs, chunksize=4): n += k
    print('selesai', n)
