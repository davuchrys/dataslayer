"""E61: ensemble antar-varian MIL (fitur pose/gaze/flow, tanpa model tampilan) + sapuan ambang E55 w2.
Hanya OOF train untuk menilai; jumlah positif test dihitung dari prediksi model sendiri (tanpa label test)."""
import os, sys, itertools
SRC = open('blend_frame3.py', encoding='utf-8').read()
exec(SRC[:SRC.index("T = {")])
LB = {'e55_w2': .8472, 'e56_w2lud': .8472, 'e51_ivpos26': .8455, 'e49_ivpos': .8395, 'e55_thr03': .8380, 'e56_w3': .8330, 'e43_bgneg': .8283, 'e46_flow_bgneg': .8275, 'e48_iv': .8143}
O = {k: np.load(MODELS_DIR / f'{k}_s1_seeds15_oofseed.npy').mean(0) for k in LB}
Tt = {k: np.load(MODELS_DIR / f'{k}_s1_seeds15_testseed.npy').mean(0) for k in LB}
ev = lambda F, t=.5: (f1_score(yh[kh], F[kh] >= t, average='macro'), roc_auc_score(yh[kh], F[kh]), f1_score(yB[kB], F[kB] >= t, average='macro'), 100 * (F[kh & (yh == 0)] >= t).mean())
ref = Tt['e55_w2'] >= .5
def pr(n, F, P, t=.5):
    e = ev(F, t); p = P >= t
    print(f'{n:34s} F1 A {e[0]:.4f} | AUC {e[1]:.4f} | F1 B {e[2]:.4f} | %pos normal {e[3]:4.1f} | test pos {p.sum():3d} | 0->1 {(~ref & p).sum():2d} 1->0 {(ref & ~p).sum():2d}')
print('--- model tunggal (LB) ---')
for k in LB: pr(f'{k} ({LB[k]})', O[k], Tt[k])
print('--- ensemble varian MIL (rata-rata prob) ---')
C = [('e55_w2', 'e56_w2lud'), ('e55_w2', 'e51_ivpos26'), ('e55_w2', 'e56_w2lud', 'e51_ivpos26'), ('e55_w2', 'e51_ivpos26', 'e49_ivpos'),
     ('e55_w2', 'e56_w2lud', 'e51_ivpos26', 'e49_ivpos'), ('e55_w2', 'e56_w3'), ('e55_w2', 'e56_w2lud', 'e56_w3'), ('e55_w2', 'e55_thr03'),
     ('e55_w2', 'e56_w2lud', 'e51_ivpos26', 'e55_thr03', 'e49_ivpos')]
for ks in C: pr('+'.join(k.split('_', 1)[1] for k in ks), np.mean([O[k] for k in ks], 0), np.mean([Tt[k] for k in ks], 0))
print('--- sapuan ambang E55 w2 ---')
for t in [.40, .42, .44, .46, .48, .50, .52, .55]: pr(f'w2 thr {t}', O['e55_w2'], Tt['e55_w2'], t)
