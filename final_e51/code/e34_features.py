"""Per-frame feature functions for E34 (sama dengan E26, ST=1), copied verbatim (logic) from the experiment scripts:
  pose  : src/pose_utils.py pose_features / norm_box          (notebook 06)      -> 49 dims
  body  : exp23_body_feat.py, line 'A' (hip-mid -> shoulder-mid)                  -> 14 dims
  rtmw  : exp26_rtmw_gaze_feat.py rtmw_feat + speed                               -> 23 dims
  gaze  : exp26_rtmw_gaze_feat.py gaze_feat + speed                               -> 11 dims
All functions work on ONE group (a train video or a single test sequence); no state is shared across groups.
"""
import numpy as np
from src.pose_utils import fill_missing, interp_frames, pose_features, norm_box

W, H = 640, 360
ST = 1                                   # E34: semua 30 frame diproses detektor (FAQ #66); interp_frames dengan ST=1 = identitas

# ---------------- head box for Gaze-LLE (exp24) ----------------
def head_box_from_rtmw(kp, sc):
    face, fs = kp[23:91], sc[23:91]
    good = fs > np.median(fs) * 0.5
    f = face[good] if good.sum() >= 10 else kp[:5]
    x0, y0 = f.min(0); x1, y1 = f.max(0); pad = 0.35 * max(x1 - x0, y1 - y0, 8)
    return np.clip([(x0 - pad) / W, (y0 - pad * 1.3) / H, (x1 + pad) / W, (y1 + pad * 0.7) / H], 0, 1)


def fill_boxes_in_group(box):
    """Missing person box -> nearest previous valid box IN THIS GROUP, else first later valid box, else full image."""
    box = box.copy(); last = None
    for i in list(range(len(box))) + list(range(len(box)))[::-1]:
        if np.isnan(box[i, 0]):
            if last is not None: box[i] = last
        else: last = box[i].copy()
    box[np.isnan(box[:, 0])] = [0, 0, W, H]
    return box

# ---------------- body line A (exp23) ----------------
def body_static(k, box):
    sh = (k[:, 5, :2] + k[:, 6, :2]) / 2; hp = (k[:, 11, :2] + k[:, 12, :2]) / 2
    bh = np.maximum(box[:, 3] - box[:, 1], 1.0)
    ax, org = sh - hp, hp
    L = np.maximum(np.linalg.norm(ax, axis=1), 0.15 * bh); u = ax / L[:, None]
    nv = k[:, 0, :2] - (org + ax)
    lean = np.arctan2(ax[:, 0], -ax[:, 1])
    sht = np.arctan2(k[:, 6, 1] - k[:, 5, 1], np.abs(k[:, 6, 0] - k[:, 5, 0]) + 1e-3)
    f = np.stack([np.sin(lean), np.cos(lean),
                  (nv[:, 0] * u[:, 1] - nv[:, 1] * u[:, 0]) / L,
                  (nv[:, 0] * u[:, 0] + nv[:, 1] * u[:, 1]) / L,
                  np.sin(sht), L / bh, k[:, 11, 2], k[:, 12, 2]], 1)
    return f, L

PTS = [0, 5, 6, 9, 10]
def body_speed(k, L):
    v = np.zeros((len(k), len(PTS) + 1), np.float32)
    d = np.linalg.norm(np.diff(k[:, PTS, :2], axis=0), axis=2) / L[1:, None]
    v[1:, :len(PTS)] = d; v[0, :len(PTS)] = d[0]
    v[:, -1] = v[:, :len(PTS)].mean(1)
    return np.log1p(v * 50)

def body_features(k_full, box_full):
    f, L = body_static(k_full, box_full)
    return np.nan_to_num(np.concatenate([f, body_speed(k_full, L)], 1)).astype(np.float16)

# ---------------- RTMW / gaze (exp26) ----------------
F0 = 23; LH, RH = 91, 112; TIPS = [4, 8, 12, 16, 20]

def rtmw_feat(kp, sc, box):
    kp = kp.astype(np.float32); sc = sc.astype(np.float32)
    f = lambda i: kp[:, F0 + i]
    eye_l, eye_r = kp[:, F0 + 36:F0 + 42].mean(1), kp[:, F0 + 42:F0 + 48].mean(1)
    eye_m = (eye_l + eye_r) / 2; nose = f(30); jaw_l, jaw_r, chin = f(0), f(16), f(8)
    fw = np.maximum(np.linalg.norm(jaw_r - jaw_l, axis=1), 4.0)
    fh = np.maximum(np.linalg.norm(chin - eye_m, axis=1), 4.0)
    yaw = ((nose[:, 0] - (jaw_l[:, 0] + jaw_r[:, 0]) / 2) / fw)
    yaw2 = (np.linalg.norm(nose - jaw_l, axis=1) - np.linalg.norm(nose - jaw_r, axis=1)) / fw
    pitch = ((nose[:, 1] - eye_m[:, 1]) / fh)
    roll = np.arctan2(eye_r[:, 1] - eye_l[:, 1], np.abs(eye_r[:, 0] - eye_l[:, 0]) + 1e-3)
    bh = np.maximum(box[:, 3] - box[:, 1], 1.0)
    sh = (kp[:, 5] + kp[:, 6]) / 2; shw = np.maximum(np.linalg.norm(kp[:, 5] - kp[:, 6], axis=1), 0.15 * bh)
    face_sc = sc[:, F0:F0 + 68].mean(1)
    out = [yaw, yaw2, pitch, np.sin(roll), fw / bh, face_sc / 10]
    hands = []
    for h0 in (LH, RH):
        hk, hs = kp[:, h0:h0 + 21], sc[:, h0:h0 + 21]
        c = hk.mean(1); wr = hk[:, 0]
        spread = np.linalg.norm(hk[:, TIPS] - wr[:, None], axis=2).mean(1) / shw
        out += [(c[:, 0] - nose[:, 0]) / shw, (c[:, 1] - nose[:, 1]) / shw, (c[:, 1] - sh[:, 1]) / shw, spread, hs.mean(1) / 10]
        hands.append(c)
    out += [np.linalg.norm(hands[0] - hands[1], axis=1) / shw]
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

def group_speed(x):
    x = x.reshape(len(x), -1); v = np.zeros_like(x)
    if len(x) > 1: v[1:] = np.abs(np.diff(x, axis=0)); v[0] = v[1]
    return np.log1p(v * 10)

def rtmw_gaze_features(kp, sc, box, head_box, gaze_pt, inout, heatmap16, n_out):
    """Raw RTMW/Gaze outputs on the sampled frames of ONE group -> (n_out, 23), (n_out, 11) float16."""
    fr, hp, hands = rtmw_feat(kp, sc, box)
    fg, gd = gaze_feat(gaze_pt, head_box, inout, heatmap16)
    fr = np.concatenate([fr, group_speed(hp), group_speed(hands)], 1)
    fg = np.concatenate([fg, group_speed(gd)], 1)
    out = []
    for Fm in (fr, fg):
        Fm = np.nan_to_num(np.clip(Fm, -10, 10))
        out.append(interp_frames(Fm, n_out, ST).astype(np.float16))
    return out

def pose_group_features(kp, box, n_out):
    """Raw YOLO pose on the sampled frames of ONE group -> pose feats (n_out, 49), boxes (n_out, 4), body feats (n_out, 14)."""
    m = len(kp)
    k, b = fill_missing(kp, box, [np.arange(m)])
    k, b = interp_frames(k, n_out, ST), interp_frames(b, n_out, ST)
    return pose_features(k, b), norm_box(b), body_features(k.astype(np.float32), b.astype(np.float32))
