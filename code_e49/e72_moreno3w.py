"""E72: blend E66 mix (LB 0.8512) + fusion_3world Moreno (skor ridge kontinu, run semua subjek).
OOF Moreno (LOSO) dicocokkan ke klip kita via (video, start_frame). Konstanta z-score & ambang dari OOF train saja (FAQ #68).
Penilaian adil: F1 pada %pos OOF yang sama dengan w2@0,5; label A (onset) dan B2 (interval v2)."""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e70_band2.py', encoding='utf-8').read().split('fold = c.fold.values')[0])
import pandas as pd
from scipy.special import logit
fold = c.fold.values
D = 'E:/Dataslayer2.0/_untrusted_teman/moreno_scores_20261127/'
M = pd.read_csv(D + 'oof_scores.csv'); M['video_id'] = 's' + M['clip_id']; M['start'] = M['start_frame']
cc = c.reset_index(drop=True).reset_index().rename(columns={'index': 'row'})
J = M.merge(cc[['row', 'video_id', 'start', 'subject']], on=['video_id', 'start'], how='left')
print(f'OOF Moreno {len(M)} baris, {M.video_id.nunique()} video | cocok {J.row.notna().sum()} | subjek {sorted(J.subject.dropna().astype(int).unique())}')
J = J[J.row.notna()]; r = J.row.astype(int).values; m = J.score.values
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
okA, okB = kh[r], k2[r]
lw = logit(np.clip(W[r], 1e-4, 1 - 1e-4)); mw, sw = lw[okA].mean(), lw[okA].std(); mm, sm = m[okA].mean(), m[okA].std()
zw, zm = (lw - mw) / sw, (m - mm) / sm
def fair(S):
    o = []
    for yy, kk in ((yh[r], okA), (y2[r], okB)):
        t = np.quantile(S[kk], 1 - (W[r][kk] >= .5).mean()); o += [f1_score(yy[kk], S[kk] >= t, average='macro'), roc_auc_score(yy[kk], S[kk])]
    return o
def wins(S):
    g = J.subject.values
    return sum(roc_auc_score(y2[r][okB & (g == s)], S[okB & (g == s)]) > roc_auc_score(y2[r][okB & (g == s)], zw[okB & (g == s)])
               for s in np.unique(g) if len(set(y2[r][okB & (g == s)])) > 1), len(np.unique(g))
b = fair(zw); print(f'{"w2 (kita)":28s} F1 A {b[0]:.4f} AUC A {b[1]:.4f} | F1 B2 {b[2]:.4f} AUC B2 {b[3]:.4f}')
o = fair(zm); print(f'{"Moreno 3world":28s} F1 A {o[0]:.4f} AUC A {o[1]:.4f} | F1 B2 {o[2]:.4f} AUC B2 {o[3]:.4f}')
for a in (.1, .2, .3, .4):
    S = (1 - a) * zw + a * zm; o = fair(S); w = wins(S)
    print(f'  {1-a:.1f} w2 + {a:.1f} Moreno       F1 A {o[0]:.4f} ({o[0]-b[0]:+.4f}) AUC A {o[1]:.4f} | F1 B2 {o[2]:.4f} ({o[2]-b[2]:+.4f}) AUC B2 {o[3]:.4f} | subjek AUC B2 naik {w[0]}/{w[1]}')
beh = c.behavior.values[r]
print('AUC B2 per perilaku cheat (w2 -> 0,8w2+0,2M):', {x[:6]: f'{roc_auc_score(y2[r][okB & (beh == x)], zw[okB & (beh == x)]):.3f}->{roc_auc_score(y2[r][okB & (beh == x)], (.8*zw+.2*zm)[okB & (beh == x)]):.3f}' for x in ['Looking_Under_the_Desk','Reading_Hidden_Notes','Repeated_Peeking','Using_Smartwatch']})
# --- test: basis E66 mix; ambang dari OOF (%pos normal = w2@0,5), konstanta dari OOF ---
T = pd.read_csv(D + 'test_scores.csv'); ref = pd.read_csv('../submissions/e66_mix_w2-5fold+full_thr0.5_LB0.8512.csv')
P = pd.read_csv('../final_e66/e66_test_probs.csv')
assert len(T) == 1515 and T.id.is_unique and set(T.id) == set(ref.id)
X = ref.merge(P, on='id').merge(T, on='id'); R = X.label.values
for a in (.1, .2, .3):
    S = (1 - a) * zw + a * zm; nrm = okA & (yh[r] == 0); t = np.quantile(S[nrm], 1 - (W[r][nrm] >= .5).mean())
    St = (1 - a) * (logit(np.clip(X.prob.values, 1e-4, 1 - 1e-4)) - mw) / sw + a * (X.score.values - mm) / sm; l = (St >= t).astype(int)
    print(f'  test a={a}: thr {t:.3f} | pos {l.sum()} (E66 {R.sum()}) | 0->1 {((R==0)&(l==1)).sum()} | 1->0 {((R==1)&(l==0)).sum()}')
    pd.DataFrame({'id': X.id, 'label': l}).to_csv(f'../submissions/e72_e66mix+moreno3w_a{a}_thr{t:.3f}.csv', index=False)
