"""E26 training: MIL (frac 0.3) on pose + body + RTMW + Gaze-LLE frame features.

Logic is identical to the original experiment script (exp13_mil.py, args: 0.3 1.0 feat_pose,feat_body,feat_rtmw,feat_gaze).
Additions for the handoff only: saves weights per (seed, fold), OOF per seed, and test probabilities per model.

Run:   DS_ROOT=<project root> python train_e26.py [out_dir]
Needs: processed/videos.csv, processed/clips.csv, processed/feat_{pose,body,rtmw,gaze}/train.npy, feat_pose/train_boxes.npy
       (test.npy / test_boxes.npy are only used for the batch test prediction at the end; omit with NO_TEST=1)
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as Fn
from src.utils import PROCESSED_DIR, CLIP_LEN
from src.seq_utils import SeqNet, box_features  # noqa: F401  (box_features used inside SeqNet)

dev = 'cuda'
FRAC, W_BEH = 0.3, 1.0
FEATS = ['feat_pose', 'feat_body', 'feat_rtmw', 'feat_gaze']          # concat order matters (49 + 14 + 23 + 11 = 97 dims)
CFG = dict(kind='conv', hid=128, drop=0.3, use_box=True, lr=1e-3, wd=1e-2, epochs=20, n_vid=32, K=8, steps=60)
SEEDS = (42, 7, 2024)                                                 # fold f of seed s uses torch/numpy seed s + f
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'e26_out'); OUT.mkdir(parents=True, exist_ok=True)
NO_TEST = os.environ.get('NO_TEST') == '1'

videos = pd.read_csv(PROCESSED_DIR / 'videos.csv')
videos['offset'] = np.r_[0, np.cumsum(videos.n_frame.values)[:-1]]   # row of frame 0 of each video in train.npy
clips = pd.read_csv(PROCESSED_DIR / 'clips.csv')
F = torch.cat([torch.from_numpy(np.load(PROCESSED_DIR / f / 'train.npy')).to(dev) for f in FEATS], -1)
B = torch.from_numpy(np.load(PROCESSED_DIR / 'feat_pose' / 'train_boxes.npy')).float().to(dev)
if not NO_TEST:
    Ft = torch.cat([torch.from_numpy(np.load(PROCESSED_DIR / f / 'test.npy')).to(dev) for f in FEATS], -1)
    Bt = torch.from_numpy(np.load(PROCESSED_DIR / 'feat_pose' / 'test_boxes.npy')).float().to(dev)
AR = torch.arange(CLIP_LEN, device=dev)
off_map = videos.set_index('video_id').offset


def train_seq(offsets):
    idx = torch.as_tensor(offsets, device=dev)[:, None] + AR
    return F[idx].float(), B[idx]


def clip_prob(lb, lh):
    """P(cheat) per clip = 0.5 * sigmoid(binary logit diff) + 0.5 * sum softmax(8-behaviour head)[cheat behaviours 4..7]."""
    return 0.5 * torch.sigmoid(lb[:, 1] - lb[:, 0]) + 0.5 * lh.softmax(1)[:, 4:].sum(1)


@torch.no_grad()
def predict(model, x, b, bs=2048):
    model.eval()
    return torch.cat([clip_prob(*model(x[i:i + bs], b[i:i + bs])) for i in range(0, len(x), bs)]).cpu().numpy()


def train_fold(fold, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr = videos[videos.fold != fold].reset_index(drop=True)           # held-out fold = all videos of its subjects
    model = SeqNet(F.shape[1], CFG['kind'], CFG['hid'], CFG['drop'], use_box=CFG['use_box']).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, CFG['lr'], total_steps=CFG['epochs'] * CFG['steps'], pct_start=0.1)
    K, nv = CFG['K'], CFG['n_vid']; r = max(1, int(round(K * FRAC)))
    for ep in range(CFG['epochs']):
        model.train()
        for s in range(CFG['steps']):
            vi = rng.choice(len(tr), nv, replace=False)
            n = tr.n_frame.values[vi] - CLIP_LEN + 1
            st = ((np.arange(K)[None] + rng.random((nv, K))) / K * n[:, None]).astype(int)   # K stratified clip starts per video
            x, b = train_seq((tr.offset.values[vi][:, None] + st).ravel())
            lb, lh = model(x, b)
            sc = (lb[:, 1] - lb[:, 0]).view(nv, K)
            y = torch.as_tensor(tr.label.values[vi], device=dev).float()
            yb = torch.as_tensor(tr.behavior_idx.values[vi], device=dev)
            top, ti = sc.topk(r, 1)
            l_norm = Fn.binary_cross_entropy_with_logits(sc[y == 0], torch.zeros_like(sc[y == 0]))       # normal video: all K clips normal
            l_cheat = Fn.binary_cross_entropy_with_logits(top[y == 1].mean(1), torch.ones_like(y[y == 1]))  # cheat video: top-r clips cheat
            lhv = lh.view(nv, K, -1)
            ln = Fn.cross_entropy(lhv[y == 0].flatten(0, 1), yb[y == 0].repeat_interleave(K), label_smoothing=0.1)
            sel = lhv[y == 1].gather(1, ti[y == 1][..., None].expand(-1, -1, lhv.shape[-1]))
            lc = Fn.cross_entropy(sel.flatten(0, 1), yb[y == 1].repeat_interleave(r), label_smoothing=0.1)
            loss = l_norm + l_cheat + W_BEH * (ln + lc)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return model


t0 = time.time()
oof_seed = np.full((len(SEEDS), len(clips)), np.nan)
test_model = {}
(OUT / 'weights').mkdir(exist_ok=True)
for si, seed in enumerate(SEEDS):
    for f in range(5):
        m = train_fold(f, seed + f)
        torch.save(m.state_dict(), OUT / 'weights' / f'e26_seed{seed}_fold{f}.pt')
        va = (clips.fold == f).values
        assert not set(clips.subject[va]) & set(videos.subject[videos.fold != f]), 'subject leak'
        x, b = train_seq(clips.video_id[va].map(off_map).values + clips.start[va].values)
        oof_seed[si, va] = predict(m, x, b)
        if not NO_TEST:
            test_model[f'seed{seed}_fold{f}'] = predict(m, Ft.float(), Bt)
        print(f'seed {seed} fold {f} done | {time.time() - t0:.0f}s', flush=True)
assert not np.isnan(oof_seed).any()
np.save(OUT / 'oof_per_seed.npy', oof_seed)
if not NO_TEST:
    np.savez(OUT / 'test_per_model.npz', **test_model)
json.dump(dict(FEATS=FEATS, FRAC=FRAC, W_BEH=W_BEH, CFG=CFG, SEEDS=SEEDS), open(OUT / 'config.json', 'w'), indent=2)
print('done', f'{time.time() - t0:.0f}s')
