"""Fitur gerak padat (optical flow DIS OpenCV) untuk SATU sequence, 60 dim per frame.
Kode sama persis dengan training/exp45_flow_extract.py (fungsi regions, region_feats, run),
hanya frame diterima langsung dari memori (sudah dibaca cv2.imread), bukan dari path.
Flow frame t = gerak (t-1 -> t). Frame pertama = salinan frame kedua. Semua 30 frame dipakai (FAQ #66).
DIS klasik, tanpa pretrained, tanpa unduhan."""
import cv2, numpy as np

W, H = 640, 360
LH, RH = slice(91, 112), slice(112, 133)
NB = 8; D = 5 * (4 + NB)


def regions(kp, hb, pbox):
    """Kotak wilayah (5, 4) piksel untuk satu frame: kepala, tangan kiri, tangan kanan, badan, bawah."""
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
    """Per wilayah 12 angka: rata-rata & p90 besar gerak, rata-rata dx & dy, histogram arah 8 bin. Dibagi lebar bahu."""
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


def flow_features(frames, KP, SC, HB, pbox):
    """frames: 30 frame BGR satu sequence. KP (30,133,2) piksel, SC (30,133), HB (30,4) ternormalisasi, pbox (30,>=4) piksel.
    Return (30, 60) fp16."""
    kp = KP.astype(np.float32).copy(); kp[SC.astype(np.float32) < 0.3] = np.nan   # titik tidak yakin -> fallback
    hb = HB.astype(np.float32); pb = pbox.astype(np.float32)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    out = np.zeros((len(frames), D), np.float32); prev = None
    for t, img in enumerate(frames):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if g.shape != (H, W): g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        if prev is not None:
            bx, sw = regions(kp[t], hb[t], pb[t])
            out[t] = region_feats(dis.calc(prev, g, None), bx, sw)
        prev = g
    out[0] = out[1]
    return np.nan_to_num(out).astype(np.float16)
