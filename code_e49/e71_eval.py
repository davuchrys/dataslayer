import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e70_band2.py', encoding='utf-8').read().split('fold = c.fold.values')[0])
fold = c.fold.values
O = np.load(MODELS_DIR / 'e71_tta_oof.npy'); names = ['asli', 'noise0.05x8', 'noise0.1x8', 'warp0.9+1.1', 'reverse']
A0 = O[0]
for n, F in zip(names, O):
    o = []
    for yy, kk in ((yh, kh), (y2, k2)):
        t = np.quantile(F[kk], 1 - (A0[kk] >= .5).mean()); o += [f1_score(yy[kk], F[kk] >= t, average='macro'), roc_auc_score(yy[kk], F[kk]), f1_score(yy[kk], F[kk] >= .5, average='macro')]
    w = sum(roc_auc_score(y2[k2 & (fold == f)], F[k2 & (fold == f)]) > roc_auc_score(y2[k2 & (fold == f)], A0[k2 & (fold == f)]) for f in range(5))
    print(f'{n:12s} F1 A adil {o[0]:.4f} AUC A {o[1]:.4f} | F1 B2 adil {o[3]:.4f} AUC B2 {o[4]:.4f} | F1 A@0.5 {o[2]:.4f} %pos {100*(F[kh]>=.5).mean():.1f} | fold AUC B2 naik {w}/5')
