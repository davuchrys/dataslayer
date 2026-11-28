"""E45: fitur gerak padat per wilayah tubuh (optical flow DIS OpenCV, klasik, tanpa pretrained, tanpa unduhan).
Flow frame t = gerak (t-1 -> t). Frame pertama tiap video/sequence = salinan frame kedua
(di model, frame pertama tiap klip juga diganti frame kedua -> sama persis dengan test yang hanya punya 30 frame).
Test: tiap sequence 30 frame diproses sendiri-sendiri (FAQ #66/#27), semua 30 frame dipakai.
Wilayah (dari kotak orang YOLO + titik RTMW frame yang sama): kepala, tangan kiri, tangan kanan, badan (kotak orang), bawah (pinggul ke bawah).
Per wilayah 12 angka: rata-rata & p90 besar gerak, rata-rata dx & dy, histogram arah 8 bin berbobot besar gerak.
Semua besaran dibagi lebar bahu (piksel) -> tidak tergantung jarak/zoom kamera.
Output processed/feat_flow_s1/{train.npy (N,60), test.npy (1515,30,60)} fp16 + kotak disalin dari feat_pose_s1."""
import sys, time, shutil
sys.path.insert(0, r'E:\Dataslayer2.0')
from glob import glob
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd
from src.utils import PROCESSED_DIR

W, H = 640, 360
LH, RH = slice(91, 112), slice(112, 133)
NB = 8; D = 5 * (4 + NB)


def regions(kp, hb, pbox):
    """Kotak wilayah (5, 4) piksel untuk satu frame."""
    sw = np.linalg.norm(kp[5] - kp[6]); sw = sw if np.isfinite(sw) and sw > 5 else 60.0
    r = 0.4 * sw
    out = [np.array([hb[0] * W, hb[1] * H, hb[2] * W, hb[3] * H])]
    for hs, wr in ((LH, 9), (RH, 10)):
        c = np.median(kp[hs], 0)
        if not np.all(np.isfinite(c)): c = kp[wr]
        out.append(np.array([c[0] - r, c[1] - r, c[0] + r, c[1] + r]))
    out.append(pbox[:4].copy())
    hy = np.nanmean([kp[11, 1], kp[12, 1]]); hy = hy if np.isfinite(hy) else (pbox[1] + pbox[3]) / 2
    out.append(np.array([pbox[0], hy, pbox[2], max(pbox[3], hy + 10)]))
    return np.stack(out), sw


def region_feats(flow, boxes, sw):
    f = np.zeros((5, 4 + NB), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, x2 = int(np.clip(x1, 0, W - 1)), int(np.clip(x2, 1, W)); y1, y2 = int(np.clip(y1, 0, H - 1)), int(np.clip(y2, 1, H))
        if x2 - x1 < 2 or y2 - y1 < 2: continue
        fl = flow[y1:y2, x1:x2].reshape(-1, 2) / sw
        mag = np.linalg.norm(fl, axis=1)
        ang = (np.arctan2(fl[:, 1], fl[:, 0]) + np.pi) / (2 * np.pi) * NB
        hist = np.bincount(np.minimum(ang.astype(int), NB - 1), weights=mag, minlength=NB)
        f[i, :4] = [mag.mean(), np.percentile(mag, 90), fl[:, 0].mean(), fl[:, 1].mean()]
        f[i, 4:] = hist / (hist.sum() + 1e-6)
    return f.ravel()


def run(job):
    paths, kp, hb, pb = job                      # satu video train / satu sequence test
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    out = np.zeros((len(paths), D), np.float32); prev = None
    for t, p in enumerate(paths):
        g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
        if g.shape != (H, W): g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        if prev is not None:
            bx, sw = regions(kp[t], hb[t], pb[t])
            out[t] = region_feats(dis.calc(prev, g, None), bx, sw)
        prev = g
    out[0] = out[1]
    return np.nan_to_num(out).astype(np.float16)


def load(split):
    z = np.load(PROCESSED_DIR / f'rtmw_gaze_{split}_raw_s1.npz'); p = np.load(PROCESSED_DIR / f'pose_{split}_raw_s1.npz')
    kp = z['kp'].astype(np.float32); kp[z['sc'].astype(np.float32) < 0.3] = np.nan     # titik tidak yakin -> fallback
    return kp, z['head_box'].astype(np.float32), p['box'].astype(np.float32)


if __name__ == '__main__':
    OUT = PROCESSED_DIR / 'feat_flow_s1'; OUT.mkdir(exist_ok=True); t0 = time.time()
    for split in ['train', 'test']:
        kp, hb, pb = load(split)
        if split == 'train':
            vo = pd.read_csv(PROCESSED_DIR / 'feat_dinov2s' / 'video_offsets.csv'); vd = pd.read_csv(PROCESSED_DIR / 'videos.csv').set_index('video_id')
            jobs = []
            for r in vo.itertuples():
                fd = vd.loc[r.video_id, 'frame_dir']; ps = [f'{fd}\\{t:05d}.jpg' for t in range(r.n_frame)]
                s = slice(r.offset, r.offset + r.n_frame); jobs.append((ps, kp[s], hb[s], pb[s]))
            assert vo.offset.iloc[-1] + vo.n_frame.iloc[-1] == len(kp)
        else:
            te = pd.read_csv(PROCESSED_DIR / 'test.csv'); jobs = []
            for i, p in enumerate(te.path):
                ps = sorted(glob(str(Path(p) / '*.jpg'))); assert len(ps) == 30
                s = slice(30 * i, 30 * i + 30); jobs.append((ps, kp[s], hb[s], pb[s]))
        with Pool(4) as pool: res = pool.map(run, jobs, chunksize=4)
        arr = np.concatenate(res) if split == 'train' else np.stack(res)
        np.save(OUT / f'{split}.npy', arr); print(split, arr.shape, round((time.time() - t0) / 60, 1), 'menit', flush=True)
    for f in ['train_boxes.npy', 'test_boxes.npy']: shutil.copy(PROCESSED_DIR / 'feat_pose_s1' / f, OUT / f)
