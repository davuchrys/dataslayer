"""E73: metrik OOF mana yang meramal LB di keluarga MIL (8 model dengan skor LB). Hanya OOF train + skor LB publik."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e70_band2.py', encoding='utf-8').read().split('fold = c.fold.values')[0])
from scipy.stats import spearmanr
LB = {'e43_bgneg': .8283, 'e46_flow_bgneg': .8275, 'e48_iv': .8143, 'e49_ivpos': .8395, 'e51_ivpos26': .8455,
      'e55_thr03': .8380, 'e55_w2': .8472, 'e56_w2lud': .8472, 'e56_w3': .8330}
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
rows = []
for k, lb in LB.items():
    F = np.load(MODELS_DIR / f'{k}_s1_seeds15_oofseed.npy').mean(0); T = np.load(MODELS_DIR / f'{k}_s1_seeds15_testseed.npy').mean(0)
    r = dict(m=k, LB=lb, aucA=roc_auc_score(yh[kh], F[kh]), aucB2=roc_auc_score(y2[k2], F[k2]),
             f1A=f1_score(yh[kh], F[kh] >= .5, average='macro'), f1B2=f1_score(y2[k2], F[k2] >= .5, average='macro'),
             pos_nrm=(F[kh & (yh == 0)] >= .5).mean(), rec_A=(F[kh & (yh == 1)] >= .5).mean(), rec_B2=(F[k2 & (y2 == 1)] >= .5).mean(),
             pos_test=int((T >= .5).sum()))
    for yy, kk, n in ((yh, kh, 'f1A_adil'), (y2, k2, 'f1B2_adil')):
        t = np.quantile(F[kk], 1 - (W[kk] >= .5).mean()); r[n] = f1_score(yy[kk], F[kk] >= t, average='macro')
    # F1 dengan prevalensi yang menyerupai test: bobot ulang kelas positif supaya 22% (≈334/1515)
    for yy, kk, n in ((yh, kh, 'f1A_w22'), (y2, k2, 'f1B2_w22')):
        pr = yy[kk].mean(); w = np.where(yy[kk] == 1, .22 / pr, .78 / (1 - pr))
        r[n] = f1_score(yy[kk], F[kk] >= .5, average='macro', sample_weight=w)
    rows.append(r)
D = pd.DataFrame(rows).sort_values('LB'); pd.set_option('display.width', 250)
print(D.round(4).to_string(index=False))
print('\nSpearman vs LB:')
for col in D.columns[2:]: print(f'  {col:10s} {spearmanr(D[col], D.LB).correlation:+.2f}')
