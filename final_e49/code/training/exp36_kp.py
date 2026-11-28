"""E36: aliran keypoint mentah (ala MiGA multi-stream) dari RTMW semua frame (_s1).
Normalisasi PER FRAME saja (pusat = tengah bahu, skala = lebar bahu, minimal 0,15 x tinggi kotak orang),
jadi tidak ada informasi antar-frame / antar-sequence. Semua 30 frame test dipakai (FAQ #66).
Output:
  processed/feat_kpj_s1/{train,test}.npy : joint  (65 titik x [x, y, conf]) = 195 dim
  processed/feat_kpb_s1/{train,test}.npy : bone   (68 ruas x [dx, dy, conf]) = 204 dim
Titik (indeks V): 0-12 badan COCO, 13-22 wajah (rahang kiri, dagu, rahang kanan, hidung, 4 sudut mata, 2 sudut mulut),
23-43 tangan kiri (21), 44-64 tangan kanan (21)."""
import sys; sys.path.append(r'E:\Dataslayer2.0')
import numpy as np
from src.utils import PROCESSED_DIR

F0 = 23
SEL = list(range(13)) + [F0 + i for i in (0, 8, 16, 30, 36, 39, 42, 45, 48, 54)] + list(range(91, 133))
V = len(SEL); assert V == 65
BODY = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (0, 5), (0, 6)]
FACE = [(13, 14), (14, 15), (16, 0), (17, 18), (19, 20), (18, 16), (19, 16), (21, 22), (21, 14), (22, 14), (13, 17), (15, 20)]
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
EDGES = BODY + FACE + [(23 + a, 23 + b) for a, b in HAND] + [(44 + a, 44 + b) for a, b in HAND] + [(9, 23), (10, 44)]
assert len(EDGES) == 68


def build(kp, sc, box):
    kp = kp.astype(np.float32)[:, SEL]; sc = np.clip(sc.astype(np.float32)[:, SEL] / 10, 0, 1)
    bh = np.maximum(box[:, 3] - box[:, 1], 1.0)
    mid = (kp[:, 5] + kp[:, 6]) / 2
    shw = np.maximum(np.linalg.norm(kp[:, 5] - kp[:, 6], axis=1), 0.15 * bh)
    p = np.clip((kp - mid[:, None]) / shw[:, None, None], -6, 6)
    j = np.concatenate([p, sc[..., None]], -1).reshape(len(p), -1)
    a, b = np.array(EDGES).T
    bo = np.concatenate([p[:, b] - p[:, a], np.minimum(sc[:, a], sc[:, b])[..., None]], -1).reshape(len(p), -1)
    return j.astype(np.float16), bo.astype(np.float16)


if __name__ == '__main__':
    for split in ['train', 'test']:
        r = np.load(PROCESSED_DIR / f'rtmw_gaze_{split}_raw_s1.npz'); pz = np.load(PROCESSED_DIR / f'pose_{split}_raw_s1.npz')
        j, bo = build(r['kp'], r['sc'], pz['box'][:, :4].astype(np.float32))
        if split == 'test': j, bo = j.reshape(-1, 30, j.shape[-1]), bo.reshape(-1, 30, bo.shape[-1])
        for name, a in [('feat_kpj_s1', j), ('feat_kpb_s1', bo)]:
            (PROCESSED_DIR / name).mkdir(exist_ok=True); np.save(PROCESSED_DIR / name / f'{split}.npy', a)
        print(split, j.shape, bo.shape, flush=True)
    jt = np.load(PROCESSED_DIR / 'feat_kpj_s1' / 'train.npy').reshape(-1, V, 3).astype(np.float32)
    print('persentil x', np.percentile(jt[..., 0], [1, 50, 99]).round(2), 'y', np.percentile(jt[..., 1], [1, 50, 99]).round(2))
