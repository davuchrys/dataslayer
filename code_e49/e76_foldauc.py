import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e76_combine.py', encoding='utf-8').read().split("print(f'FPR normal")[0])
for f in range(5):
    k = kh & (fold == f); B = .7 * Wz + .3 * Rz
    print(f'fold {f}: AUC A conv {roc_auc_score(yh[k], W[k]):.4f} -> blend0.3 {roc_auc_score(yh[k], B[k]):.4f}')
