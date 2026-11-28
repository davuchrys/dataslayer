"""E68: tulis CSV blend E66 mix (LB 0.8512) + skor test Moreno.
Pakai: python e68_write.py <moreno_oof.csv> <moreno.scores.csv> [stream] [a]
Semua konstanta (mean/sd z-score, ambang) dari OOF TRAIN saja, tidak ada statistik test (FAQ #68).
Ambang: kuantil OOF yang menyamakan %pos klip normal dengan w2@0.5."""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
import pandas as pd
from scipy.special import logit
oof_csv, sc_csv = sys.argv[1], sys.argv[2]
K = sys.argv[3] if len(sys.argv) > 3 else 'fusion+gaze_gazelle@r0.1'
a = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
M = pd.read_csv(oof_csv)
if 'start' in M.columns:                     # format baru dari predict.py Moreno: clip_id,start,y,score (OOF run yang sama dengan skor test)
    M = M.rename(columns={'clip_id': 'clip', 'score': 'run'}); K = 'run'
else: M['start'] = 30 * M['k']
M['video_id'] = 's' + M['clip']
cc = c.reset_index(drop=True).reset_index().rename(columns={'index': 'row'})
J = M.merge(cc[['row', 'video_id', 'start']], on=['video_id', 'start'])
r = J.row.values; ok = kh[r]; y = yh[r]
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
lw = logit(np.clip(W[r], 1e-4, 1 - 1e-4)); mw, sw = lw[ok].mean(), lw[ok].std()
m = J[K].values; mm, sm = m[ok].mean(), m[ok].std()
S = (1 - a) * (lw - mw) / sw + a * (m - mm) / sm
tgt = (W[r][ok][y[ok] == 0] >= .5).mean(); thr = np.quantile(S[ok][y[ok] == 0], 1 - tgt)
print(f'OOF: AUC {roc_auc_score(y[ok], S[ok]):.4f} | F1 macro {f1_score(y[ok], S[ok] >= thr, average="macro"):.4f} | thr {thr:.3f}')
ref = pd.read_csv('../submissions/e66_mix_w2-5fold+full_thr0.5_LB0.8512.csv')
P = pd.read_csv('../final_e66/e66_test_probs.csv')                      # prob E66 mix dari notebook final
T = pd.read_csv(sc_csv)
assert len(T) == 1515 and T.id.is_unique and set(T.id) == set(ref.id), 'id skor Moreno tidak cocok'
D = ref[['id']].merge(P, on='id').merge(T, on='id')
St = (1 - a) * (logit(np.clip(D.prob.values, 1e-4, 1 - 1e-4)) - mw) / sw + a * (D.score.values - mm) / sm
lab = (St >= thr).astype(int); R = ref.label.values
print(f'test pos {lab.sum()} (E66 {R.sum()}) | 0->1 {((R == 0) & (lab == 1)).sum()} | 1->0 {((R == 1) & (lab == 0)).sum()}')
out = f'../submissions/e68_e66mix+moreno_{a}_thr{thr:.3f}.csv'
pd.DataFrame({'id': D.id, 'label': lab}).to_csv(out, index=False); print('ditulis', out)
