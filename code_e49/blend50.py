import os, sys; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
L = lambda t: np.load(MODELS_DIR / f'{t}_oofseed.npy').mean(0)
for name, ts in [('E49', ['e49_ivpos']), ('E49+w2', ['e49_ivpos', 'e50_w2']), ('E49+w2+thr03', ['e49_ivpos', 'e50_w2', 'e50_thr03']), ('E49+semua E50', ['e49_ivpos', 'e50_w2', 'e50_thr03', 'e50_pad15', 'e50_pad30'])]:
    F = np.mean([L(t + '_s1_seeds15') for t in ts], 0)
    print(f"{name:16s} F1 A {f1_score(yh[kh], F[kh] >= .5, average='macro'):.4f} | AUC A {roc_auc_score(yh[kh], F[kh]):.4f} | F1 B {f1_score(yB[kB], F[kB] >= .5, average='macro'):.4f}")
