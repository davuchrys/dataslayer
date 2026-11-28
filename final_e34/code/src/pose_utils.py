"""Ekstraksi keypoint tubuh (YOLO pose) per frame dan perubahan menjadi fitur (notebook 06).

Fitur pose dibuat tidak bergantung pada skala/posisi orang di gambar: koordinat keypoint
dinyatakan relatif terhadap titik tengah bahu dan dibagi lebar bahu/tinggi badan.
"""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)

IMG_W, IMG_H = 640, 360
# Indeks keypoint COCO
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
UPPER = list(range(13))          # kepala, bahu, siku, pergelangan, pinggul (kaki tertutup meja)


class ImageDataset(Dataset):
    """Membaca frame (BGR) supaya decoding JPEG berjalan paralel dengan inferensi YOLO."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return cv2.imread(self.paths[i]), i


def collate_list(batch):
    imgs, idx = zip(*batch)
    return list(imgs), np.array(idx)


def extract_pose(model, loader, n, log_every=100):
    """Untuk setiap frame: keypoint orang dengan confidence tertinggi.
    Mengembalikan kp (n, 17, 3) = x, y, conf (piksel) dan box (n, 5) = x1, y1, x2, y2, conf. NaN kalau tidak ada orang."""
    kp = np.full((n, 17, 3), np.nan, dtype=np.float32)
    box = np.full((n, 5), np.nan, dtype=np.float32)
    for step, (imgs, idx) in enumerate(loader):
        res = model.predict(imgs, classes=[0], conf=0.25, half=True, verbose=False, imgsz=640)
        for j, r in zip(idx, res):
            if len(r.boxes):
                k = int(r.boxes.conf.argmax())
                box[j, :4] = r.boxes.xyxy[k].cpu().numpy()
                box[j, 4] = float(r.boxes.conf[k])
                kp[j] = r.keypoints.data[k].cpu().numpy()
        if log_every and step % log_every == 0:
            print(f"  batch {step}/{len(loader)}", flush=True)
    return kp, box


def fill_missing(kp, box, groups):
    """Frame tanpa orang diisi dengan frame terdekat sebelumnya di grup (video/sequence) yang sama."""
    kp, box = kp.copy(), box.copy()
    for g in groups:                       # g = array indeks frame berurutan
        last = None
        for i in list(g) + list(g[::-1]):  # maju lalu mundur
            if np.isnan(box[i, 0]):
                if last is not None:
                    kp[i], box[i] = kp[last], box[last]
            else:
                last = i
    return np.nan_to_num(kp), np.nan_to_num(box)


def interp_frames(a, n, stride):
    """a = nilai pada frame 0, stride, 2*stride, ... -> nilai untuk semua n frame (interpolasi linear)."""
    t = np.arange(n)
    lo = np.minimum(t // stride, len(a) - 1)
    hi = np.minimum(lo + 1, len(a) - 1)
    w = np.where(hi > lo, (t % stride) / stride, 0.0).astype(np.float32)
    w = w.reshape(-1, *([1] * (a.ndim - 1)))
    return (1 - w) * a[lo] + w * a[hi]


def full_frames(kp, box, lengths, n_out, stride):
    """Keypoint mentah (tiap `stride` frame, digabung semua video) -> keypoint & kotak untuk SEMUA frame.
    lengths = jumlah frame terproses per video/sequence, n_out = jumlah frame asli."""
    K, B, pos = [], [], 0
    for m, n in zip(lengths, n_out):
        k, b = fill_missing(kp[pos:pos + m], box[pos:pos + m], [np.arange(m)])
        K.append(interp_frames(k, n, stride)); B.append(interp_frames(b, n, stride)); pos += m
    assert pos == len(kp)
    return np.concatenate(K).astype(np.float32), np.concatenate(B).astype(np.float32)


def pose_features(kp, box):
    """kp (N, 17, 3), box (N, 5) -> fitur (N, D) float16.

    - Koordinat 13 keypoint tubuh atas relatif ke tengah bahu, dibagi lebar bahu (26)
    - Confidence 13 keypoint (13)
    - Fitur turunan (10): arah kepala (yaw/pitch), jarak antar-pergelangan, jarak pergelangan
      ke hidung, tinggi pergelangan relatif bahu, sudut siku kiri/kanan
    """
    xy, c = kp[:, UPPER, :2], kp[:, UPPER, 2]
    mid_sh = (kp[:, L_SH, :2] + kp[:, R_SH, :2]) / 2
    sh_w = np.linalg.norm(kp[:, L_SH, :2] - kp[:, R_SH, :2], axis=1)
    bh = np.maximum(box[:, 3] - box[:, 1], 1.0)
    scale = np.maximum(sh_w, 0.15 * bh)[:, None]       # lebar bahu bisa sangat kecil di kamera samping
    rel = (xy - mid_sh[:, None]) / scale[:, None]

    def d(a, b):
        return np.linalg.norm(kp[:, a, :2] - kp[:, b, :2], axis=1) / scale[:, 0]

    mid_ear = (kp[:, L_EAR, :2] + kp[:, R_EAR, :2]) / 2
    mid_eye = (kp[:, L_EYE, :2] + kp[:, R_EYE, :2]) / 2
    yaw = (kp[:, NOSE, 0] - mid_ear[:, 0]) / scale[:, 0]
    pitch = (kp[:, NOSE, 1] - mid_ear[:, 1]) / scale[:, 0]
    eye_yaw = (kp[:, NOSE, 0] - mid_eye[:, 0]) / scale[:, 0]

    def angle(a, b, c_):
        v1, v2 = kp[:, a, :2] - kp[:, b, :2], kp[:, c_, :2] - kp[:, b, :2]
        cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6)
        return np.clip(cos, -1, 1)

    extra = np.stack([
        yaw, pitch, eye_yaw,
        d(L_WR, R_WR), d(L_WR, NOSE), d(R_WR, NOSE),
        (kp[:, L_WR, 1] - mid_sh[:, 1]) / scale[:, 0], (kp[:, R_WR, 1] - mid_sh[:, 1]) / scale[:, 0],
        angle(L_SH, L_EL, L_WR), angle(R_SH, R_EL, R_WR),
    ], 1)
    feat = np.concatenate([rel.reshape(len(kp), -1), c, extra], 1)
    feat = np.clip(np.nan_to_num(feat), -10, 10)
    return feat.astype(np.float16)


def mirror_spec():
    """Permutasi + tanda untuk mencerminkan fitur pose kiri<->kanan (augmentasi flip horizontal).
    Urutan fitur: rel (13 keypoint × x,y) | conf (13) | extra (10)."""
    swap = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9, 11: 12, 12: 11}
    kp_perm = [swap.get(k, k) for k in UPPER]
    perm, sign = [], []
    for k in kp_perm:                                   # rel: x dibalik tandanya
        perm += [2 * k, 2 * k + 1]; sign += [-1.0, 1.0]
    perm += [26 + k for k in kp_perm]; sign += [1.0] * 13
    # extra: yaw, pitch, eye_yaw, d_wr, dL_nose, dR_nose, hL, hR, angL, angR
    e = 39
    perm += [e, e + 1, e + 2, e + 3, e + 5, e + 4, e + 7, e + 6, e + 9, e + 8]
    sign += [-1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    return np.array(perm), np.array(sign, dtype=np.float32)


def norm_box(box):
    """Kotak orang dinormalisasi ke [0, 1] (dipakai sebagai fitur posisi)."""
    return (box[..., :4] / np.array([IMG_W, IMG_H, IMG_W, IMG_H], dtype=np.float32)).astype(np.float32)
