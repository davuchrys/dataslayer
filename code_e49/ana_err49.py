import os, sys; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cmp5.py'), encoding='utf-8').read().split('R = {}')[0])
F = np.load(MODELS_DIR / 'e49_ivpos_s1_seeds15_oofseed.npy').mean(0); P = F >= .5
d = pd.DataFrame({'beh': c.behavior.values, 'cam': c.camera.values, 'sub': c.subject.values, 'y': yh, 'k': kh, 'p': P, 'F': F})[kh]
print('macro-F1 label A', round(f1_score(d.y, d.p, average='macro'), 4), '| n', len(d))
tp = ((d.y == 1) & d.p).sum(); fp = ((d.y == 0) & d.p).sum(); fn = ((d.y == 1) & ~d.p).sum(); tn = ((d.y == 0) & ~d.p).sum()
print('TP FP FN TN', tp, fp, fn, tn)
g = d.groupby(['beh', 'cam']).apply(lambda x: pd.Series({'n': len(x), 'n_pos': int(x.y.sum()), 'FP': int(((x.y == 0) & x.p).sum()), 'FN': int(((x.y == 1) & ~x.p).sum())}))
print(g.to_string())
print('\nper subjek (FP+FN)'); s = d.groupby('sub').apply(lambda x: int((x.y != x.p).sum())); print(s.sort_values(ascending=False).head(10).to_dict())
# upper bound: kalau FP di perilaku tertentu hilang semua
def f1w(mask_fix):
    pp = d.p.values.copy(); pp[mask_fix] = d.y.values[mask_fix]; return f1_score(d.y, pp, average='macro')
for b in d.beh.unique(): print(f'F1 kalau {b} sempurna: {f1w((d.beh == b).values):.4f}')
print('F1 kalau semua FP hilang', round(f1w(((d.y == 0) & d.p).values), 4), '| semua FN hilang', round(f1w(((d.y == 1) & ~d.p).values), 4))
