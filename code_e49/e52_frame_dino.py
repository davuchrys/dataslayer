"""E52: klasifikasi PER FRAME (ide user) dengan fitur DINOv2-S beku (processed/feat_dinov2s, semua frame).
Label frame: video normal -> 0; video cheat beranotasi: frame di dalam interval -> 1, di luar -> diabaikan; video cheat tanpa anotasi -> diabaikan.
Sequence (klip 30 frame) = cheat kalau >= k frame berprob >= 0,5 (aturan user), juga dibandingkan skor k-terbesar.
OOF GroupKFold per subjek (kolom fold videos.csv). Hanya train."""
import os, sys; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
import torch, torch.nn as nn
FEAT = sys.argv[1] if len(sys.argv) > 1 else 'feat_dinov2s'
X = torch.from_numpy(np.load(PROCESSED_DIR / FEAT / 'train.npy')).cuda().float()
vo = pd.read_csv(PROCESSED_DIR / 'feat_dinov2s' / 'video_offsets.csv'); vd = pd.read_csv(PROCESSED_DIR / 'videos.csv').set_index('video_id')
ivs = {}
for ln in open(r'E:\Dataslayer2.0\anotasi_teman\cheat_intervals_compact.txt'):
    if ln.startswith('#') or not ln.strip(): continue
    v, _, _, s_ = ln.split(); ivs['s' + v] = [tuple(map(int, a.split('-'))) for a in s_.split(';')]
y = np.full(len(X), -1, np.int64); fold = np.zeros(len(X), int); vid_of = np.empty(len(X), object)
for r in vo.itertuples():
    s = slice(r.offset, r.offset + r.n_frame); fold[s] = vd.fold[r.video_id]; vid_of[s] = r.video_id
    if vd.label[r.video_id] == 0: y[s] = 0
    elif r.video_id in ivs:
        for a0, a1 in ivs[r.video_id]: y[r.offset + a0:r.offset + min(a1, r.n_frame - 1) + 1] = 1
mu, sd = X.mean(0), X.std(0) + 1e-6; X = (X - mu) / sd
P = np.zeros(len(X), np.float32)
for f in range(5):
    tr = np.where((fold != f) & (y >= 0))[0]; te = np.where(fold == f)[0]
    torch.manual_seed(f)
    m = nn.Sequential(nn.Dropout(0.5), nn.Linear(X.shape[1], 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1)).cuda()
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); yt = torch.from_numpy(y).cuda().float()
    pw = torch.tensor((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())).cuda()
    for ep in range(6):
        perm = torch.from_numpy(np.random.default_rng(ep + 10 * f).permutation(tr)).cuda()
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]; loss = nn.functional.binary_cross_entropy_with_logits(m(X[b])[:, 0], yt[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): P[te] = torch.sigmoid(m(X[torch.from_numpy(te).cuda()])[:, 0]).cpu().numpy()
    print('fold', f, 'AUC frame', round(roc_auc_score(y[te][y[te] >= 0], P[te][y[te] >= 0]), 3), flush=True)
np.save(MODELS_DIR / f'e52_frame_{FEAT}_oofframe.npy', P)
off = vo.set_index('video_id').offset
idx = np.stack([off[v] + c.start.values[i] + np.arange(30) for i, v in enumerate(c.video_id.values)])
FP = P[idx]                                   # (n_klip, 30) prob per frame
srt = -np.sort(-FP, 1)
print(f'\nE49 (pembanding): F1 A 0,797 | AUC A 0,878')
for k in [1, 2, 3, 5, 10, 15]:
    cnt = (FP >= .5).sum(1) >= k; sk = srt[:, k - 1]
    print(f'>= {k:2d} frame cheat: F1 A {f1_score(yh[kh], cnt[kh], average="macro"):.3f} | %pos normal {100 * cnt[kh & (yh == 0)].mean():.1f} | AUC skor k-terbesar {roc_auc_score(yh[kh], sk[kh]):.3f}')
mean = FP.mean(1); print(f'rata-rata 30 frame: AUC A {roc_auc_score(yh[kh], mean[kh]):.3f} | F1 terbaik di ambang OOF {max(f1_score(yh[kh], mean[kh] >= t, average="macro") for t in np.arange(.1, .9, .05)):.3f}')
