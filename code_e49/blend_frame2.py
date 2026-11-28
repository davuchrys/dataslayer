"""E57b: gabung E55 w2 (MIL) + beberapa model per-frame. Bobot/stacker dipilih hanya dari OOF train (GroupKFold per subjek)."""
import os, sys, itertools; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
from sklearn.linear_model import LogisticRegression
vo = pd.read_csv(PROCESSED_DIR / 'feat_dinov2s' / 'video_offsets.csv'); off = vo.set_index('video_id').offset
idx = np.stack([off[v] + c.start.values[i] + np.arange(30) for i, v in enumerate(c.video_id.values)])
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
FR = {k: np.load(MODELS_DIR / f'{t}_oofframe.npy')[idx] for k, t in [('dino', 'e54_dinov2s'), ('rf', 'e54_rfdetr'), ('yolo', 'e53_yolo26scls'), ('detr', 'e54_detr'), ('deim', 'e54_deim')]}
M = {k: v.mean(1) for k, v in FR.items()}
ev = lambda F: (f1_score(yh[kh], F[kh] >= .5, average='macro'), roc_auc_score(yh[kh], F[kh]), f1_score(yB[kB], F[kB] >= .5, average='macro'), 100 * (F[kh & (yh == 0)] >= .5).mean())
pr = lambda n, F: print(f'{n:34s} F1 A {ev(F)[0]:.4f} | AUC {ev(F)[1]:.4f} | F1 B {ev(F)[2]:.4f} | %pos normal {ev(F)[3]:.1f}')
pr('E55 w2', W)
for a in [.1, .2]: pr(f'w2 + dino {a}', (1 - a) * W + a * M['dino'])
fm = lambda ks: np.mean([M[k] for k in ks], 0)
for ks in [('dino', 'rf'), ('dino', 'yolo'), ('dino', 'rf', 'yolo'), ('dino', 'rf', 'yolo', 'detr')]:
    for a in [.1, .2, .3]: pr(f'w2 + {a}*mean({"+".join(ks)})', (1 - a) * W + a * fm(ks))
# stacking: regresi logistik di logit, CV per fold subjek (fold c.fold)
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
X = np.column_stack([lg(W)] + [lg(M[k]) for k in ['dino', 'rf', 'yolo', 'detr']] + [lg(np.sort(FR['dino'], 1)[:, -5])])
fold = c.fold.values; tr_mask = kh
for C in [.01, .1, 1]:
    S = np.zeros(len(W))
    for f in range(5):
        tr = (fold != f) & kh; te = fold == f
        m = LogisticRegression(C=C, max_iter=2000).fit(X[tr], yh[tr]); S[te] = m.predict_proba(X[te])[:, 1]
    pr(f'stack LR C={C}', S)
