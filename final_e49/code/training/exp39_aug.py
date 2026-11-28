"""E39: augmentasi geometris aliran keypoint (joint feat_kpj / bone feat_kpb) untuk ketahanan sudut kamera.
Satu transformasi acak per klip (sama untuk 30 frame), hanya saat training:
  rotasi +-ROT derajat, skala 0.8-1.2, skala horizontal tambahan 0.6-1.15 (meniru kamera berputar ke samping),
  shear +-0.2; opsional flip kiri-kanan (titik/ruas kiri<->kanan ditukar, x dinegasi, kotak dicerminkan).
Koordinat sudah relatif tengah bahu, jadi transformasi linear di sekitar titik (0, 0)."""
import math, numpy as np, torch
from exp36_kp import EDGES, V

# pasangan kiri<->kanan pada 65 titik (lihat exp36_kp: 0-12 badan COCO, 13-22 wajah, 23-43 tangan kiri, 44-64 kanan)
_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 15), (17, 20), (18, 19), (21, 22)] + [(23 + i, 44 + i) for i in range(21)]
PERM = np.arange(V)
for a, b in _PAIRS: PERM[a], PERM[b] = b, a
_E = {e: k for k, e in enumerate(EDGES)}
BSRC = np.zeros(len(EDGES), int); BSGN = np.zeros(len(EDGES), np.float32)
for k, (a, b) in enumerate(EDGES):                       # ruas k setelah flip berasal dari ruas mana?
    pa, pb = PERM[a], PERM[b]
    if (pa, pb) in _E: BSRC[_E[(pa, pb)]], BSGN[_E[(pa, pb)]] = k, 1.0
    else: BSRC[_E[(pb, pa)]], BSGN[_E[(pb, pa)]] = k, -1.0
assert sorted(BSRC) == list(range(len(EDGES)))


def kp_aug(x, b, stream, flip, rot=15.0):
    """x (N, 30, D) float, b (N, 30, 4) kotak ternormalisasi 0-1. stream 'kpj' (V x 3) atau 'kpb' (E x 3)."""
    N, T, D = x.shape; dev = x.device
    p = x.view(N, T, D // 3, 3).clone()
    if flip:
        f = torch.rand(N, device=dev) < 0.5
        if stream == 'kpj': q = p[:, :, torch.as_tensor(PERM, device=dev)]
        else: q = p[:, :, torch.as_tensor(BSRC, device=dev)]; q[..., :2] *= torch.as_tensor(BSGN, device=dev)[:, None]
        q[..., 0] *= -1
        p = torch.where(f[:, None, None, None], q, p)
        bf = b.clone(); bf[..., 0], bf[..., 2] = 1 - b[..., 2], 1 - b[..., 0]
        b = torch.where(f[:, None, None], bf, b)
    th = (torch.rand(N, device=dev) * 2 - 1) * math.radians(rot)
    s = 0.8 + 0.4 * torch.rand(N, device=dev); sx = 0.6 + 0.55 * torch.rand(N, device=dev); sh = (torch.rand(N, device=dev) * 2 - 1) * 0.2
    c, si = torch.cos(th), torch.sin(th)
    # M = R(th) @ [[s*sx, sh], [0, s]]
    M = torch.stack([torch.stack([c * s * sx, c * sh - si * s], -1), torch.stack([si * s * sx, si * sh + c * s], -1)], -2)  # (N, 2, 2)
    xy = torch.einsum('nij,ntkj->ntki', M, p[..., :2])
    p = torch.cat([xy.clamp(-6, 6), p[..., 2:]], -1)
    return p.view(N, T, D), b
