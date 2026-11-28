import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e70_band2.py', encoding='utf-8').read().split('fold = c.fold.values')[0])
fold = c.fold.values; beh = c.behavior.values
P = np.load(MODELS_DIR / 'e76_r21d_oof_parts.npz'); W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
R = np.full(len(c), np.nan)
for f in range(5):
    if f'oof{f}' in P.files: R[fold == f] = P[f'oof{f}']
m = ~np.isnan(R)
for f in range(5):
    k = kh & (fold == f)
    if f'oof{f}' in P.files: print(f'fold {f}: AUC A r21d {roc_auc_score(yh[k], R[k]):.4f} conv {roc_auc_score(yh[k], W[k]):.4f}')
def pair(pos, neg):
    s = kh & m & (((beh == pos) & (yh == 1)) | ((beh == neg) & (yh == 0)))
    return roc_auc_score(yh[s], R[s]), roc_auc_score(yh[s], W[s])
for a, b in [('Using_Smartwatch', 'Checking_Smartwatch'), ('Repeated_Peeking', 'Looking_Around'), ('Reading_Hidden_Notes', 'Writing_Answers')]:
    r, w = pair(a, b); print(f'{a} vs {b}: AUC r21d {r:.4f} conv {w:.4f}')
k = kh & m; print('gabungan fold tersedia: AUC A r21d', round(roc_auc_score(yh[k], R[k]), 4), 'conv', round(roc_auc_score(yh[k], W[k]), 4), '| korelasi', round(np.corrcoef(R[k], W[k])[0, 1], 3))
