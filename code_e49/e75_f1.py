"""E75: macro-F1 OOF (label A & B2) untuk kombinasi, di ambang FPR-cocok (dari OOF) dan di 0,5."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
src = open('e75_combine.py', encoding='utf-8').read().split("print(f'FPR normal")[0]
exec(src)
from sklearn.metrics import f1_score
def f1s(F, t): return f1_score(yh[kh], F[kh] >= t, average='macro'), f1_score(y2[k2], F[k2] >= t, average='macro')
C = {k: A[k] for k in A}
C['conv+tcn'] = tuple((A['conv'][i] + A['tcn'][i]) / 2 for i in (0, 1))
C['conv+tf'] = tuple((A['conv'][i] + A['tf'][i]) / 2 for i in (0, 1))
C['conv+tcn+tf'] = tuple(np.mean([A[k][i] for k in ('conv', 'tcn', 'tf')], 0) for i in (0, 1))
for n, (F, T) in C.items():
    t = np.quantile(F[nA], 1 - fpr); a, b = f1s(F, t); a5, b5 = f1s(F, .5)
    print(f'{n:14s} thrFPR {t:.3f}: F1 A {a:.4f} B2 {b:.4f} pos {(T>=t).sum()} | thr0.5: F1 A {a5:.4f} B2 {b5:.4f} pos {(T>=.5).sum()} 0->1 {(~ref&(T>=.5)).sum()} 1->0 {(ref&(T<.5)).sum()}')
import pandas as pd
F, T = C['conv+tcn+tf']
ids = pd.read_csv('../processed/test.csv'); sub = pd.read_csv('../data/sample_submission.csv')
s = pd.DataFrame({'id': ids[ids.columns[0]].values, 'label': (T >= .5).astype(int)}).set_index('id').loc[sub.id].reset_index()
s.to_csv('../submissions/e75_mix_conv+tcn+tf_thr0.500.csv', index=False); print('ditulis thr0.5', s.label.sum(), len(s))
