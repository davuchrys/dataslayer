"""E26: fitur per frame dari hasil ekstraksi RTMW (wajah 68 titik + 2x21 titik jari) dan Gaze-LLE.
Output (format sama dengan feat_pose):
  processed/feat_rtmw/{train,test}.npy : arah kepala (yaw/pitch/roll dari wajah) + tangan/jari + kecepatan
  processed/feat_gaze/{train,test}.npy : titik pandang relatif kepala, inout, puncak/entropi heatmap + kecepatan
argumen: split (train|test|all)"""
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from src.utils import PROCESSED_DIR, CLIP_LEN
from src.pose_utils import interp_frames
import os; ST = int(os.environ.get('ST', 2)); SFX = os.environ.get('SFX', ''); W, H = 640, 360
F0 = 23; LH, RH = 91, 112                        # awal wajah, tangan kiri, tangan kanan (COCO-WholeBody)
TIPS = [4, 8, 12, 16, 20]

def rtmw_feat(kp, sc, box):
    kp = kp.astype(np.float32); sc = sc.astype(np.float32)
    f = lambda i: kp[:, F0 + i]
    eye_l, eye_r = kp[:, F0 + 36:F0 + 42].mean(1), kp[:, F0 + 42:F0 + 48].mean(1)
    eye_m = (eye_l + eye_r) / 2; nose = f(30); jaw_l, jaw_r, chin = f(0), f(16), f(8)
    fw = np.maximum(np.linalg.norm(jaw_r - jaw_l, axis=1), 4.0)
    fh = np.maximum(np.linalg.norm(chin - eye_m, axis=1), 4.0)
    yaw = ((nose[:, 0] - (jaw_l[:, 0] + jaw_r[:, 0]) / 2) / fw)                         # kiri/kanan
    yaw2 = (np.linalg.norm(nose - jaw_l, axis=1) - np.linalg.norm(nose - jaw_r, axis=1)) / fw
    pitch = ((nose[:, 1] - eye_m[:, 1]) / fh)                                           # atas/bawah
    roll = np.arctan2(eye_r[:, 1] - eye_l[:, 1], np.abs(eye_r[:, 0] - eye_l[:, 0]) + 1e-3)
    bh = np.maximum(box[:, 3] - box[:, 1], 1.0)
    sh = (kp[:, 5] + kp[:, 6]) / 2; shw = np.maximum(np.linalg.norm(kp[:, 5] - kp[:, 6], axis=1), 0.15 * bh)
    face_sc = sc[:, F0:F0 + 68].mean(1)
    out = [yaw, yaw2, pitch, np.sin(roll), fw / bh, face_sc / 10]
    hands = []
    for h0 in (LH, RH):
        hk, hs = kp[:, h0:h0 + 21], sc[:, h0:h0 + 21]
        c = hk.mean(1); wr = hk[:, 0]
        spread = np.linalg.norm(hk[:, TIPS] - wr[:, None], axis=2).mean(1) / shw        # buka/genggam
        out += [(c[:, 0] - nose[:, 0]) / shw, (c[:, 1] - nose[:, 1]) / shw,          # posisi tangan relatif hidung
                (c[:, 1] - sh[:, 1]) / shw, spread, hs.mean(1) / 10]
        hands.append(c)
    out += [np.linalg.norm(hands[0] - hands[1], axis=1) / shw]                         # jarak dua tangan (smartwatch)
    return np.stack(out, 1), np.stack([yaw, pitch], 1), np.stack(hands, 1) / shw[:, None, None]

def gaze_feat(pt, hb, io, hm):
    pt = pt.astype(np.float32); hb = hb.astype(np.float32); hm = hm.astype(np.float32).reshape(len(hm), -1)
    hc = np.stack([(hb[:, 0] + hb[:, 2]) / 2, (hb[:, 1] + hb[:, 3]) / 2], 1)
    hs = np.maximum(hb[:, 3] - hb[:, 1], 0.02)
    d = (pt - hc) / hs[:, None]; ang = np.arctan2(d[:, 1], d[:, 0])
    p = hm / np.maximum(hm.sum(1, keepdims=True), 1e-6); ent = -(p * np.log(p + 1e-9)).sum(1) / np.log(p.shape[1])
    out = np.stack([np.tanh(d[:, 0] / 3), np.tanh(d[:, 1] / 3), np.sin(ang), np.cos(ang), np.log1p(np.linalg.norm(d, axis=1)),
                    pt[:, 1], io.astype(np.float32), hm.max(1), ent], 1)
    return out, d

def speed(x, lengths):
    v = np.zeros_like(x); pos = 0
    for m in lengths:
        dd = np.abs(np.diff(x[pos:pos + m], axis=0)).reshape(m - 1, -1) if m > 1 else None
        if dd is not None: v[pos + 1:pos + m] = dd.reshape(v[pos + 1:pos + m].shape); v[pos] = v[pos + 1]
        pos += m
    return np.log1p(v * 10)

def build(split):
    r = np.load(PROCESSED_DIR / f'rtmw_gaze_{split}_raw{SFX}.npz')
    box = np.load(PROCESSED_DIR / f'pose_{split}_raw{SFX}.npz')['box'][:, :4].copy()
    if split == 'train':
        v = pd.read_csv(PROCESSED_DIR / 'videos.csv'); n_out = v.n_frame.values
    else:
        n_out = np.full(len(pd.read_csv(PROCESSED_DIR / 'test.csv')), CLIP_LEN)
    lengths = [len(range(0, n, ST)) for n in n_out]; assert sum(lengths) == len(box) == len(r['kp'])
    from e26_features import fill_boxes_in_group                 # HANDOFF CHANGE: per-group fallback (0 missing boxes in practice)
    pos = 0
    for m in lengths: box[pos:pos + m] = fill_boxes_in_group(box[pos:pos + m]); pos += m
    fr, hp, hands = rtmw_feat(r['kp'], r['sc'], box)
    fg, gd = gaze_feat(r['gaze_pt'], r['head_box'], r['inout'], r['heatmap16'])
    fr = np.concatenate([fr, speed(hp, lengths), speed(hands.reshape(len(hands), -1), lengths)], 1)
    fg = np.concatenate([fg, speed(gd, lengths)], 1)
    for name, F in [('feat_rtmw', fr), ('feat_gaze', fg)]:
        F = np.nan_to_num(np.clip(F, -10, 10)); full, pos = [], 0
        for m, n in zip(lengths, n_out): full.append(interp_frames(F[pos:pos + m], n, ST)); pos += m
        full = np.concatenate(full).astype(np.float16)
        if split == 'test': full = full.reshape(len(n_out), CLIP_LEN, -1)
        out = PROCESSED_DIR / (name + SFX); out.mkdir(exist_ok=True); np.save(out / f'{split}.npy', full)
        fl = full.reshape(-1, full.shape[-1]).astype(np.float32)
        print(name, split, full.shape, '| mean', fl.mean(0).round(2), '| std', fl.std(0).round(2))

for sp in (['train', 'test'] if sys.argv[1] == 'all' else [sys.argv[1]]): build(sp)
