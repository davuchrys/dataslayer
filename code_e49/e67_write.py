"""E67: kandidat dari model full-data tambahan. Tanpa OOF (model full-data tidak punya fold uji),
jadi yang dilaporkan hanya diagnostik: jumlah positif test dan selisih label vs E66 mix (LB 0.8512). Ambang 0.5."""
import numpy as np, pandas as pd
M = '../models/'
L = lambda t: np.load(M + t + '_testseed.npy')
fold = L('e55_w2_s1_seeds15').mean(0)
f66, fw2b, fe51, flud = L('e66_full_w2_s1_seeds15'), L('e67_full_w2b_s1_seeds15'), L('e67_full_e51_s1_seeds15'), L('e67_full_lud_s1_seeds15')
fw30 = np.concatenate([f66, fw2b]).mean(0)
ids = pd.read_csv('../processed/test.csv')
sub = pd.read_csv('../data/sample_submission.csv')
ref = pd.read_csv('../submissions/e66_mix_w2-5fold+full_thr0.5_LB0.8512.csv').set_index('id').loc[sub.id].label.values
idcol = 'id' if 'id' in ids.columns else ids.columns[0]
C = {'cek_e66mix': .5 * fold + .5 * f66.mean(0),
     'e67_full_w2_30seed': fw30,
     'e67_mix_fold75+full30': .5 * fold + .5 * fw30,
     'e67_mix_fold75+fullfam(w2,e51,lud)': .5 * fold + .5 * (fw30 + fe51.mean(0) + flud.mean(0)) / 3,
     'info_full_e51': fe51.mean(0), 'info_full_lud': flud.mean(0)}
for k, p in C.items():
    s = pd.DataFrame({'id': ids[idcol].values, 'label': (p >= .5).astype(int)}).set_index('id').loc[sub.id].reset_index()
    l = s.label.values
    n_edge = ((p > .45) & (p < .55)).sum()
    print(f'{k:38s} pos {l.sum():3d} | 0->1 {((ref == 0) & (l == 1)).sum():2d} | 1->0 {((ref == 1) & (l == 0)).sum():2d}')
    if k.startswith('e67'): s.to_csv(f'../submissions/{k}_thr0.5.csv', index=False)
