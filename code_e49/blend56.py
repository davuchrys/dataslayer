"""Blend rata-rata probabilitas (bobot sama, tidak disetel ke test) dari model-model teratas. OOF train + beda label vs CSV E55 w2."""
import os, sys; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
L = lambda t, k: np.load(MODELS_DIR / f'{t}_s1_seeds15_{k}.npy').mean(0)
ids = pd.read_csv(PROCESSED_DIR / 'test.csv'); col = 'id' if 'id' in ids else ids.columns[0]
ss = pd.read_csv(r'E:\Dataslayer2.0\data\sample_submission.csv')
ref = pd.read_csv(r'E:\Dataslayer2.0\submissions\e55_w2_26subjek_15seed_thr0.5_LB0.8472.csv').set_index('id').label
B = {'E55w2': ['e55_w2'], 'w2+w2lud': ['e55_w2', 'e56_w2lud'], 'E51+w2': ['e51_ivpos26', 'e55_w2'], 'E51+w2+w2lud': ['e51_ivpos26', 'e55_w2', 'e56_w2lud'],
     'w2+w2lud+w3': ['e55_w2', 'e56_w2lud', 'e56_w3']}
for name, ts in B.items():
    F = np.mean([L(t, 'oofseed') for t in ts], 0); T = np.mean([L(t, 'testseed') for t in ts], 0)
    sub = ss[['id']].merge(pd.DataFrame({'id': ids[col].values, 'label': (T >= .5).astype(int)}), on='id')
    d = int((sub.set_index('id').label != ref).sum())
    print(f"{name:14s} F1 A {f1_score(yh[kh], F[kh] >= .5, average='macro'):.4f} | AUC A {roc_auc_score(yh[kh], F[kh]):.4f} | F1 B {f1_score(yB[kB], F[kB] >= .5, average='macro'):.4f} | %pos normal {100*(F[kh&(yh==0)]>=.5).mean():.1f} | beda vs E55w2 {d}")
    if len(sys.argv) > 1 and name in sys.argv[1:]:
        out = rf"E:\Dataslayer2.0\submissions\e57_blend_{name.replace('+', '_')}_thr0.5.csv"; sub.to_csv(out, index=False); print('  ditulis', out)
