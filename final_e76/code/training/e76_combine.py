"""E76: gabungkan conv (E66 mix, LB 0,8512) dengan R(2+1)D crop tangan (fine-tune end-to-end).
Blend di ruang logit yang di-z-score memakai statistik OOF TRAIN saja: (1-a)*z(conv) + a*z(r21d).
Dinilai pada titik operasi LB: ambang dari OOF agar FPR normal (label A) = conv@0,5. Juga per perilaku (pasangan sulit).
Tidak ada statistik test yang dihitung; jumlah positif test hanya diagnostik."""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e70_band2.py', encoding='utf-8').read().split('fold = c.fold.values')[0])
import pandas as pd
from sklearn.metrics import f1_score
fold = c.fold.values; beh = c.behavior.values
L = lambda t: np.load(MODELS_DIR / f'{t}.npy')
W = L('e55_w2_s1_seeds15_oofseed').mean(0); WT = .5 * L('e55_w2_s1_seeds15_testseed').mean(0) + .5 * L('e66_full_w2_s1_seeds15_testseed').mean(0)
RTAGS = os.environ.get('RTAGS', 'e76_r21d').split(',')   # beberapa seed r21d: rata-rata OOF; test = rata-rata (0,5 fold + 0,5 full)
R = np.mean([L(f'{t}_oofseed').mean(0) for t in RTAGS], 0)
RT = np.mean([.5 * L(f'{t}_testseed').mean(0) + .5 * L(f'{t}_full_testseed').mean(0) for t in RTAGS], 0)
SFXN = os.environ.get('SFXN', '')
assert len(R) == len(c)
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
def z(o, t): m, s = lg(o).mean(), lg(o).std(); return (lg(o) - m) / s, (lg(t) - m) / s
Wz, WTz = z(W, WT); Rz, RTz = z(R, RT)
ref = WT >= .5; nA = kh & (yh == 0); fpr = (W[nA] >= .5).mean()
def show(n, F, T, save=None):
    t = np.quantile(F[nA], 1 - fpr); p = T >= t
    rec = lambda b: 100 * (F[kh & (yh == 1) & (beh == b)] >= t).mean()
    fp = lambda b: 100 * (F[kh & (yh == 0) & (beh == b)] >= t).mean()
    fw = sum((F[kh & (fold == f) & (yh == 1)] >= t).mean() > (W[kh & (fold == f) & (yh == 1)] >= .5).mean() for f in range(5))
    print(f'{n:16s} AUC A {roc_auc_score(yh[kh], F[kh]):.4f} B2 {roc_auc_score(y2[k2], F[k2]):.4f} | recall A {(F[kh & (yh == 1)] >= t).mean():.4f} '
          f'F1 A {f1_score(yh[kh], F[kh] >= t, average="macro"):.4f} B2 {f1_score(y2[k2], F[k2] >= t, average="macro"):.4f} | fold naik {fw}/5 | '
          f'rec UseSW {rec("Using_Smartwatch"):4.1f} Peek {rec("Repeated_Peeking"):4.1f} RHN {rec("Reading_Hidden_Notes"):4.1f} | FP ChkSW {fp("Checking_Smartwatch"):4.1f} LookA {fp("Looking_Around"):4.1f} | '
          f'test pos {p.sum()} 0->1 {(~ref & p).sum()} 1->0 {(ref & ~p).sum()}')
    if save:
        ids = pd.read_csv('../processed/test.csv'); sub = pd.read_csv('../data/sample_submission.csv')
        s = pd.DataFrame({'id': ids[ids.columns[0]].values, 'label': p.astype(int)}).set_index('id').loc[sub.id].reset_index()
        s.to_csv(f'../submissions/{save}.csv', index=False); print('   ditulis', save)
print(f'FPR normal conv@0,5 = {fpr:.4f}')
show('conv (E66)', W, WT)
show('r21d tangan', R, RT)
for a in (.1, .2, .3, .5):
    show(f'blend a={a}', (1 - a) * Wz + a * Rz, (1 - a) * WTz + a * RTz, save=(f'e76_conv+r21d{SFXN}_a{a}' if len(sys.argv) > 1 and str(a) in sys.argv[1:] else None))
