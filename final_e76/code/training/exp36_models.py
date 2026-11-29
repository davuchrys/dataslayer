"""E36: model graf (ST-GCN + adjacency yang dipelajari, ala 2s-AGCN) dan model heatmap 3D-CNN (ala PoseC3D)
di atas aliran joint feat_kpj_s1 (65 titik x [x, y, conf]). Input satu klip 30 frame, tanpa info antar-sequence.
Antarmuka sama dengan SeqNet: forward(x, b) -> (logit biner, logit 8 perilaku); kotak b tidak dipakai."""
import numpy as np, torch, torch.nn as nn
from exp36_kp import EDGES, V

C_IN = 3


def adjacency():
    A = np.zeros((3, V, V), np.float32); A[0] = np.eye(V)
    for a, b in EDGES: A[1, b, a] = 1; A[2, a, b] = 1          # inward / outward
    for k in (1, 2):
        d = A[k].sum(0); A[k] = A[k] / np.where(d > 0, d, 1)[None]
    return torch.tensor(A)


class GCNBlock(nn.Module):
    def __init__(self, cin, cout, A, drop, k_t=9):
        super().__init__()
        self.register_buffer('A', A); self.PA = nn.Parameter(torch.zeros_like(A))
        self.g = nn.Conv2d(cin, cout * A.shape[0], 1); self.bn1 = nn.BatchNorm2d(cout)
        self.t = nn.Sequential(nn.Conv2d(cout, cout, (k_t, 1), padding=(k_t // 2, 0)), nn.BatchNorm2d(cout), nn.Dropout(drop))
        self.res = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout))
        self.act = nn.GELU()

    def forward(self, x):                                   # x (B, C, T, V)
        B, _, T, Vn = x.shape; K = self.A.shape[0]
        h = self.g(x).view(B, K, -1, T, Vn)
        h = torch.einsum('bkctv,kvw->bctw', h, self.A + self.PA)
        h = self.act(self.bn1(h))
        return self.act(self.t(h) + self.res(x))


class GCNNet(nn.Module):
    def __init__(self, drop=0.3, chans=(64, 64, 128, 128), n_beh=8):
        super().__init__()
        A = adjacency(); self.data_bn = nn.BatchNorm1d(V * C_IN)
        cs = (C_IN,) + chans
        self.blocks = nn.ModuleList([GCNBlock(cs[i], cs[i + 1], A, drop) for i in range(len(chans))])
        self.drop = nn.Dropout(drop); out = 2 * chans[-1]
        self.head_bin = nn.Linear(out, 2); self.head_beh = nn.Linear(out, n_beh)

    def forward(self, x, b=None):
        B, T, _ = x.shape
        x = self.data_bn(x.transpose(1, 2)).view(B, V, C_IN, T).permute(0, 2, 3, 1)   # (B, C, T, V)
        for blk in self.blocks: x = blk(x)
        h = x.mean(3)                                                                # (B, C, T)
        z = self.drop(torch.cat([h.mean(2), h.amax(2)], -1))
        return self.head_bin(z), self.head_beh(z)


# ---- heatmap: 13 titik badan + 1 wajah + 2 tangan x 5 jari = 24 kanal, grid 32x32 di koordinat ternormalisasi bahu
def _groups():
    g = [[i] for i in range(13)] + [list(range(13, 23))]
    for h0 in (23, 44):
        for f in range(5): g.append([h0] + list(range(h0 + 1 + 4 * f, h0 + 5 + 4 * f)))
    return g


GROUPS = _groups(); R = 32; XR, YR = (-2.5, 4.5), (-2.0, 4.5); SIG = 1.0


def render(x):
    """x (B, T, V*3) -> heatmap (B, 24, T, R, R); amplitudo = confidence titik."""
    p = x.float().view(*x.shape[:2], V, 3)
    gx = (p[..., 0:1] - XR[0]) / (XR[1] - XR[0]) * (R - 1); gy = (p[..., 1:2] - YR[0]) / (YR[1] - YR[0]) * (R - 1)
    ar = torch.arange(R, device=x.device, dtype=torch.float32)
    ex = torch.exp(-(ar - gx) ** 2 / (2 * SIG ** 2)); ey = torch.exp(-(ar - gy) ** 2 / (2 * SIG ** 2)) * p[..., 2:3]
    body = ey[:, :, :13, :, None] * ex[:, :, :13, None, :]
    rest = [(ey[:, :, g, :, None] * ex[:, :, g, None, :]).amax(2) for g in GROUPS[13:]]
    h = torch.cat([body, torch.stack(rest, 2)], 2)                                   # (B, T, 24, R, R)
    return h.permute(0, 2, 1, 3, 4).contiguous()


def c3(cin, cout, k, s):
    pad = tuple(kk // 2 for kk in k)
    return nn.Sequential(nn.Conv3d(cin, cout, k, stride=s, padding=pad, bias=False), nn.BatchNorm3d(cout), nn.ReLU(inplace=True))


class HMNet(nn.Module):
    def __init__(self, drop=0.3, n_beh=8):
        super().__init__()
        self.net = nn.Sequential(c3(len(GROUPS), 32, (1, 3, 3), (1, 2, 2)),            # 16x16
                                 c3(32, 64, (3, 3, 3), 1), c3(64, 64, (3, 3, 3), (1, 2, 2)),  # 8x8
                                 c3(64, 128, (3, 3, 3), 1), c3(128, 128, (3, 3, 3), (1, 2, 2)))  # 4x4
        self.drop = nn.Dropout(drop)
        self.head_bin = nn.Linear(256, 2); self.head_beh = nn.Linear(256, n_beh)

    def forward(self, x, b=None):
        h = self.net(render(x)).mean((3, 4))                                         # (B, 128, T)
        z = self.drop(torch.cat([h.mean(2), h.amax(2)], -1))
        return self.head_bin(z), self.head_beh(z)
