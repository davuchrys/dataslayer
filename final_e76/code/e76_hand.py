"""E76: cabang kedua — R(2+1)D-18 (pretrained Kinetics-400, di-fine-tune) pada crop tangan/meja satu sequence.

Dipanggil per sequence dengan 30 frame BGR dan keypoint RTMW sequence itu (dari E49Predictor.raw), jadi tetap independen.
Box crop: pergelangan + 42 titik tangan RTMW (skor > 2), sisi = 1,25 x bbox (min 0,8 x lebar bahu, maks 360 px),
lalu MEDIAN 30 frame sequence ini -> satu box untuk 30 frame. Kode box/crop identik dengan training/e76_crops.py.
Model: 15 frame (stride 2), center crop 112 dari 128, rata-rata prob asli + flip horizontal.
Per seed: 0,5 x rata-rata 5 model fold + 0,5 x model full-data; lalu rata-rata antar seed.
"""
from pathlib import Path
import numpy as np, cv2, torch, torch.nn as nn
from torchvision.models.video import r2plus1d_18

S, T = 128, 15
PTS = [9, 10] + list(range(91, 133))
import os
dev = os.environ.get('E76_DEV', 'cuda')   # 'cpu' hanya untuk verifikasi


def boxes(kp, sc):
    kp = kp.astype(np.float32); sc = sc.astype(np.float32)
    P = kp[:, PTS]; ok = sc[:, PTS] > 2.0; ok[:, :2] |= True
    big = np.where(ok[..., None], P, np.nan)
    x0, y0 = np.nanmin(big[..., 0], 1), np.nanmin(big[..., 1], 1); x1, y1 = np.nanmax(big[..., 0], 1), np.nanmax(big[..., 1], 1)
    shw = np.maximum(np.linalg.norm(kp[:, 5] - kp[:, 6], axis=1), 20)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; side = np.clip(np.maximum(x1 - x0, y1 - y0) * 1.25, 0.8 * shw, 360)
    return np.stack([cx, cy, side], 1)


def crop(im, b):
    cx, cy, s = b
    M = np.float32([[S / s, 0, S / 2 - cx * S / s], [0, S / s, S / 2 - cy * S / s]])
    return cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)


def seq_crops(frames, KP, SC):
    """frames: 30 BGR; KP (30,133,2), SC (30,133) -> uint8 (30,128,128,3) RGB."""
    b = np.nanmedian(boxes(KP, SC), 0)                        # satu box untuk sequence ini
    return np.stack([crop(f, b)[..., ::-1] for f in frames])


MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1) * 255
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1) * 255


def _model(p):
    m = r2plus1d_18(weights=None); m.fc = nn.Identity()
    m.head = nn.Sequential(nn.Dropout(.5), nn.Linear(512, 9))
    m.load_state_dict(torch.load(p, map_location='cpu', weights_only=True)); return m.to(dev).eval()


class HandR21D:
    def __init__(self, weight_dirs):
        """weight_dirs: daftar folder, satu per seed, berisi fold{0..4}_seed*.pt dan full_seed*.pt."""
        self.seeds = []
        for d in weight_dirs:
            d = Path(d); fo = sorted(d.glob('fold*_seed*.pt')); fu = sorted(d.glob('full_seed*.pt'))
            assert len(fo) == 5 and len(fu) == 1, (d, len(fo), len(fu))
            self.seeds.append(([_model(p) for p in fo], _model(fu[0])))

    @torch.no_grad()
    def predict(self, crops):
        x = torch.from_numpy(np.ascontiguousarray(crops[0:30:2][:T]))[None].to(dev).permute(0, 4, 1, 2, 3).float()
        x = x[..., 8:120, 8:120]
        x = (x.clamp(0, 255) - MEAN.to(dev)) / STD.to(dev)
        def p1(m):
            with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                a = torch.sigmoid(m.head(m(x))[:, 0].float()); b = torch.sigmoid(m.head(m(x.flip(-1)))[:, 0].float())
            return float((a + b) / 2)
        return float(np.mean([.5 * np.mean([p1(m) for m in fo]) + .5 * p1(fu) for fo, fu in self.seeds]))
