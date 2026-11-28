import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e70_band2.py', encoding='utf-8').read().split('fold = c.fold.values')[0])
fold = c.fold.values
Wf = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy')[:3].mean(0)     # seed 42, 7, 2024 = pembanding adil
nA = kh & (yh == 0); fpr = (Wf[nA] >= .5).mean()
def show(n, F):
    t = np.quantile(F[nA], 1 - fpr)
    print(f'{n:22s} AUC A {roc_auc_score(yh[kh], F[kh]):.4f} | AUC B2 {roc_auc_score(y2[k2], F[k2]):.4f} | recall A {(F[kh & (yh == 1)] >= t).mean():.4f} | recall B2 {(F[k2 & (y2 == 1)] >= t).mean():.4f} @FPR {fpr:.3f}'
          f' | fold AUC A naik {sum(roc_auc_score(yh[kh & (fold == f)], F[kh & (fold == f)]) > roc_auc_score(yh[kh & (fold == f)], Wf[kh & (fold == f)]) for f in range(5))}/5')
show('w2 (3 seed sama)', Wf)
for k in ['e74_hand', 'e74_dino', 'e74_both']: show(k, np.load(MODELS_DIR / f'{k}_oofseed.npy').mean(0))
