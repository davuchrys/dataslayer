"""Model temporal di atas fitur frame yang sudah diekstrak (notebook 05 dan seterusnya).

Semua fitur disimpan di GPU (±300 MB float16), sehingga satu fold selesai dalam hitungan detik.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .utils import CLIP_LEN, best_threshold, f1_macro

AR = torch.arange(CLIP_LEN)


class FeatStore:
    """Fitur frame train/test + kotak crop, dimuat ke GPU."""

    def __init__(self, feat_dir, device="cuda", box_dir=None):
        """feat_dir: satu folder atau list folder (fiturnya digabung di dimensi fitur).
        Kotak diambil dari box_dir (default: folder pertama)."""
        dirs = feat_dir if isinstance(feat_dir, (list, tuple)) else [feat_dir]
        box_dir = box_dir or dirs[0]
        self.device = device
        self.F = torch.cat([torch.from_numpy(np.load(d / "train.npy")).to(device) for d in dirs], -1)  # (N, D) fp16
        self.Ft = torch.cat([torch.from_numpy(np.load(d / "test.npy")).to(device) for d in dirs], -1)  # (T, 30, D)
        self.B = torch.from_numpy(np.load(box_dir / "train_boxes.npy")).float().to(device)  # (N, 4)
        self.Bt = torch.from_numpy(np.load(box_dir / "test_boxes.npy")).float().to(device)  # (T, 30, 4)
        self.dim = self.F.shape[1]
        self.flip = None                     # (perm, sign) di GPU, diisi lewat set_flip() untuk fitur pose

    def set_flip(self, perm, sign):
        self.flip = (torch.as_tensor(perm, device=self.device), torch.as_tensor(sign, device=self.device))

    def train_seq(self, offsets):
        idx = torch.as_tensor(offsets, device=self.device)[:, None] + AR.to(self.device)
        return self.F[idx].float(), self.B[idx]


def box_features(b):
    """Kotak (N, 30, 4) -> kotak + selisih terhadap rata-rata klip + titik pusat (N, 30, 10)."""
    center = torch.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2], -1)
    return torch.cat([b, b - b.mean(1, keepdim=True), center], -1)


class SeqNet(nn.Module):
    """kind: 'msd' (mean/std/diff, tanpa urutan), 'gru' (BiGRU), atau 'conv' (1D-CNN temporal)."""

    def __init__(self, in_dim, kind="gru", hid=128, drop=0.3, n_beh=8, use_box=True):
        super().__init__()
        self.kind, self.use_box = kind, use_box
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(drop), nn.Linear(in_dim, hid), nn.GELU())
        d = hid + (16 if use_box else 0)
        if use_box:
            self.box = nn.Sequential(nn.Linear(10, 16), nn.GELU())
        if kind == "gru":
            self.temporal = nn.GRU(d, hid, batch_first=True, bidirectional=True)
            out = 4 * hid                      # mean + max dari 2*hid
        elif kind == "conv":
            self.temporal = nn.Sequential(
                nn.Conv1d(d, hid, 5, padding=2), nn.GELU(), nn.Dropout(drop),
                nn.Conv1d(hid, hid, 5, padding=2, dilation=1), nn.GELU())
            out = 2 * hid
        else:  # msd
            out = 3 * d
        self.drop = nn.Dropout(drop)
        self.head_bin = nn.Linear(out, 2)
        self.head_beh = nn.Linear(out, n_beh)

    def forward(self, x, b):
        h = self.inp(x)
        if self.use_box:
            h = torch.cat([h, self.box(box_features(b))], -1)
        if self.kind == "gru":
            h, _ = self.temporal(h)
            z = torch.cat([h.mean(1), h.amax(1)], -1)
        elif self.kind == "conv":
            h = self.temporal(h.transpose(1, 2)).transpose(1, 2)
            z = torch.cat([h.mean(1), h.amax(1)], -1)
        else:
            z = torch.cat([h.mean(1), h.std(1), (h[:, 1:] - h[:, :-1]).abs().mean(1)], -1)
        z = self.drop(z)
        return self.head_bin(z), self.head_beh(z)


def cheat_prob(logit_bin, logit_beh, beh_weight):
    p_bin = logit_bin.softmax(1)[:, 1]
    p_beh = logit_beh.softmax(1)[:, 4:].sum(1)      # perilaku indeks 4–7 = cheat
    return (1 - beh_weight) * p_bin + beh_weight * p_beh


@torch.no_grad()
def predict(model, x, b, beh_weight, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        lb, lh = model(x[i:i + bs], b[i:i + bs])
        out.append(cheat_prob(lb, lh, beh_weight))
    return torch.cat(out).cpu().numpy()


def train_seq_fold(cfg, store, videos, clips, fold, seed, device="cuda"):
    """Latih satu fold. Klip training diambil dengan titik awal ACAK di setiap epoch (augmentasi gratis)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_v = videos[videos.fold != fold].reset_index(drop=True)
    va = clips[clips.fold == fold].reset_index(drop=True)
    off_map = videos.set_index("video_id").offset

    xv, bv = store.train_seq(va.video_id.map(off_map).values + va.start.values)
    model = SeqNet(store.dim, cfg["kind"], cfg["hid"], cfg["drop"], use_box=cfg["use_box"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_per_ep = int(np.ceil(len(tr_v) * cfg["samples_per_video"] / cfg["bs"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * steps_per_ep, pct_start=0.1)
    w_beh = cfg["beh_loss"]

    for ep in range(cfg["epochs"]):
        model.train()
        vi = np.repeat(np.arange(len(tr_v)), cfg["samples_per_video"])
        starts = (rng.random(len(vi)) * (tr_v.n_frame.values[vi] - CLIP_LEN + 1)).astype(int)
        offs = tr_v.offset.values[vi] + starts
        y = torch.as_tensor(tr_v.label.values[vi], device=device)
        yb = torch.as_tensor(tr_v.behavior_idx.values[vi], device=device)
        perm = torch.as_tensor(rng.permutation(len(vi)), device=device)
        for s in range(steps_per_ep):
            p = perm[s * cfg["bs"]:(s + 1) * cfg["bs"]]
            x, b = store.train_seq(offs[p.cpu().numpy()])
            if cfg["noise"]:
                x = x + cfg["noise"] * torch.randn_like(x)
            if cfg.get("flip") and store.flip is not None:      # cermin kiri<->kanan untuk separuh batch
                perm, sign = store.flip
                m = torch.rand(len(x), device=device) < 0.5
                x[m] = x[m][..., perm] * sign
                b = b.clone()
                b[m] = torch.stack([1 - b[m][..., 2], b[m][..., 1], 1 - b[m][..., 0], b[m][..., 3]], -1)
            lb, lh = model(x, b)
            loss = Fn.cross_entropy(lb, y[p], label_smoothing=cfg["ls"])
            if w_beh:
                loss = loss + w_beh * Fn.cross_entropy(lh, yb[p], label_smoothing=cfg["ls"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

    oof = va[["clip_id", "video_id", "subject", "camera", "behavior", "label", "fold"]].copy()
    oof["prob"] = predict(model, xv, bv, cfg["beh_weight"])
    test_prob = predict(model, store.Ft.float(), store.Bt, cfg["beh_weight"])
    return oof, test_prob, model


def chain_sim_f1(oof, clips):
    """Simulasi 'gabung per video' seperti struktur test: ambil klip tanpa tumpang tindih
    (start kelipatan 30), rata-ratakan prob per video. Mengembalikan (F1@0.5, F1 terbaik, thr)."""
    o = oof.assign(start=oof.clip_id.map(clips.set_index("clip_id").start).values)
    o = o[o.start % CLIP_LEN == 0].copy()
    o["pv"] = o.groupby("video_id").prob.transform("mean")
    thr, f = best_threshold(o.label, o.pv)
    return f1_macro(o.label, (o.pv >= 0.5).astype(int)), f, thr


def run_cv(cfg, store, videos, clips, seeds=(42,), n_folds=5, verbose=True):
    """CV lengkap (beberapa seed dirata-rata). Mengembalikan OOF, prediksi test, dan ringkasan skor."""
    oof_all, test_all = [], []
    for seed in seeds:
        oofs = []
        for fold in range(n_folds):
            oof, tp, _ = train_seq_fold(cfg, store, videos, clips, fold, seed + fold)
            oofs.append(oof)
            test_all.append(tp)
        oof_all.append(pd.concat(oofs).sort_values("clip_id").reset_index(drop=True))
    oof = oof_all[0].copy()
    oof["prob"] = np.mean([o.prob.values for o in oof_all], axis=0)
    test_prob = np.mean(test_all, axis=0)
    thr, f1b = best_threshold(oof.label, oof.prob)
    per_fold = [f1_macro(d.label, (d.prob >= 0.5).astype(int)) for _, d in oof.groupby("fold")]
    res = dict(f1_05=f1_macro(oof.label, (oof.prob >= 0.5).astype(int)), f1_best=f1b, thr=thr,
               fold_mean=float(np.mean(per_fold)), fold_std=float(np.std(per_fold)))
    if verbose:
        print(f"F1@0.5 {res['f1_05']:.4f} | F1@{thr:.2f} {f1b:.4f} | per fold {np.round(per_fold, 3)}")
    return oof, test_prob, res
