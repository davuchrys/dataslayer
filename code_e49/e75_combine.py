"""E75: gabungkan arsitektur conv (w2 = model terbaik, E66 mix) dengan TCN & Transformer resep sama.
Tiap arsitektur: test = 0,5*fold(75) + 0,5*full(15) seperti E66. OOF hanya dari model fold.
Dinilai pada titik operasi LB: recall cheat pada FPR normal (label A) = w2@0,5; ambang tiap kandidat dari OOF (bukan test)."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e70_band2.py', encoding='utf-8').read().split('fold = c.fold.values')[0])
import pandas as pd
fold = c.fold.values
L = lambda t: np.load(MODELS_DIR / f'{t}.npy')
A = {'conv': (L('e55_w2_s1_seeds15_oofseed').mean(0), .5 * L('e55_w2_s1_seeds15_testseed').mean(0) + .5 * L('e66_full_w2_s1_seeds15_testseed').mean(0))}
for k in ('tcn', 'tf'):
    if os.path.exists(MODELS_DIR / f'e75_full_{k}_s1_seeds15_testseed.npy'):
        A[k] = (L(f'e75_{k}_s1_seeds15_oofseed').mean(0), .5 * L(f'e75_{k}_s1_seeds15_testseed').mean(0) + .5 * L(f'e75_full_{k}_s1_seeds15_testseed').mean(0))
W, WT = A['conv']; ref = WT >= .5
nA = kh & (yh == 0); fpr = (W[nA] >= .5).mean()
def show(n, F, T, save=None):
    t = np.quantile(F[nA], 1 - fpr); p = T >= t
    fw = sum((F[kh & (fold == f) & (yh == 1)] >= t).mean() > (W[kh & (fold == f) & (yh == 1)] >= .5).mean() for f in range(5))
    print(f'{n:22s} AUC A {roc_auc_score(yh[kh], F[kh]):.4f} B2 {roc_auc_score(y2[k2], F[k2]):.4f} | thr {t:.3f} recall A {(F[kh & (yh == 1)] >= t).mean():.4f} B2 {(F[k2 & (y2 == 1)] >= t).mean():.4f} | fold recall naik {fw}/5'
          f' | test pos {p.sum()} 0->1 {(~ref & p).sum():2d} 1->0 {(ref & ~p).sum():2d}')
    if save:
        ids = pd.read_csv('../processed/test.csv'); sub = pd.read_csv('../data/sample_submission.csv')
        s = pd.DataFrame({'id': ids[ids.columns[0]].values, 'label': p.astype(int)}).set_index('id').loc[sub.id].reset_index()
        s.to_csv(f'../submissions/{save}_thr{t:.3f}.csv', index=False); print('   ditulis', save)
print(f'FPR normal w2@0,5 = {fpr:.4f} | arsitektur: {list(A)}')
for k, (F, T) in A.items(): show(k, F, T)
ks = list(A)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        show(f'{ks[i]}+{ks[j]}', (A[ks[i]][0] + A[ks[j]][0]) / 2, (A[ks[i]][1] + A[ks[j]][1]) / 2, save=f'e75_mix_{ks[i]}+{ks[j]}')
if len(ks) == 3: show('conv+tcn+tf', np.mean([A[k][0] for k in ks], 0), np.mean([A[k][1] for k in ks], 0), save='e75_mix_conv+tcn+tf')
