"""E68: cek di OOF apakah blend E55 w2 (kita) + fusion Moreno (satu tim) menaikkan skor, sebelum minta prob test ke Moreno.
OOF Moreno: LOSO unit sequence (stride 30) di 20 subjek beranotasi -> window ke-k = klip kita dengan start 30k.
Hanya data train. Skor Moreno = margin ridge -> di-z-score pakai mean/sd OOF train, lalu dibalik ke skala logit kita."""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
import pandas as pd
M = pd.read_csv(sys.argv[1])
M['video_id'] = 's' + M['clip']; M['start'] = 30 * M['k']
cc = c.reset_index(drop=True).reset_index().rename(columns={'index': 'row'})
J = M.merge(cc[['row', 'video_id', 'start']], on=['video_id', 'start'], how='left')
print(f'baris Moreno {len(M)} | cocok ke klip kita {J.row.notna().sum()}')
J = J[J.row.notna()].copy(); r = J.row.astype(int).values
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
ok = kh[r]                                   # klip evaluasi label A kita
y = yh[r]
print(f'label setuju (y Moreno vs label A kita, klip evaluasi): {(J.y.values[ok] == y[ok]).mean():.4f} | n eval {ok.sum()}')
from scipy.special import logit
w = logit(np.clip(W[r], 1e-4, 1 - 1e-4)); zw = (w - w[ok].mean()) / w[ok].std()
def f1t(s, yy):                              # F1 macro di ambang yang menyamakan %pos normal dengan w2@0.5 (ambang tidak dioptimasi ke label)
    tgt = (W[r][ok][yy == 0] >= .5).mean(); t = np.quantile(s[yy == 0], 1 - tgt)
    return f1_score(yy, s >= t, average='macro')
beh = J.beh.values[ok]
def row(n, s):
    a = roc_auc_score(y[ok], s[ok]); pb = ' '.join(f'{b[:6]} {roc_auc_score(y[ok][beh == b], s[ok][beh == b]):.3f}' for b in sorted(set(beh)))
    print(f'{n:40s} AUC {a:.4f} | F1 {f1t(s[ok], y[ok]):.4f} | {pb}')
row('E55 w2 (kita, LB 0.8472)', zw)
for k in ['fusion+gaze_gazelle@r0.1', 'blend@r0.1', 'fusion@r0.1', 'kinematic@r1', 'gaze_gazelle@r1']:
    m = J[k].values; zm = (m - m[ok].mean()) / m[ok].std()
    row(f'Moreno {k}', zm)
    for a in (.1, .2, .3, .5):
        row(f'  w2 + {a} * {k[:22]}', (1 - a) * zw + a * zm)
# per subjek: berapa subjek yang naik dengan a=0.2 (stream terbaik)
m = J['fusion+gaze_gazelle@r0.1'].values; zm = (m - m[ok].mean()) / m[ok].std(); g = J.grp.values[ok]
up = sum(roc_auc_score(y[ok][g == s], ((.8 * zw + .2 * zm)[ok])[g == s]) > roc_auc_score(y[ok][g == s], zw[ok][g == s]) for s in sorted(set(g)) if len(set(y[ok][g == s])) > 1)
print(f'subjek naik AUC dengan a=0.2: {up}/{len(set(g))}')
