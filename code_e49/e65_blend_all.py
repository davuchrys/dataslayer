"""E65: gabungkan E55 w2 dengan semua model lama yang punya OOF + prediksi test (permintaan user 26 Nov).
Hanya OOF train (GroupKFold per subjek) untuk menilai dan memilih. Jumlah positif test hanya dihitung sebagai diagnostik, tidak dipakai memilih.
Metode: (1) blend berpasangan w2 + a*M; (2) seleksi ensemble greedy (Caruana 2004) dengan penggantian, dinilai NESTED per fold
(seleksi di 4 fold, nilai di fold ke-5) supaya bias seleksi kelihatan."""
import os, sys, glob, re
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
fold = c.fold.values
SKIP = re.compile(r'^(cam_|setA|smoke|full|e63_|e55_w2_s1)')   # cam_/setA = set latih berbeda; full* = prediksi test 0 positif (pipeline lama); e63 gagal; w2 = basis
POOL = os.environ.get('POOL', 'semua')   # 'mil' = hanya keluarga MIL geometri+flow (tanpa aliran keypoint mentah e36/e39)
if POOL == 'mil': SKIP = re.compile(SKIP.pattern[:-2] + r'|e36_|e37_|e38_|e39_)')
O, T = {}, {}
for f in sorted(glob.glob(str(MODELS_DIR / '*_oofseed.npy'))):
    k = os.path.basename(f)[:-len('_oofseed.npy')]
    tf = f.replace('_oofseed', '_testseed')
    if SKIP.match(k) or not os.path.exists(tf): continue
    t = np.load(tf)
    if t.shape[-1] != 1515: continue
    O[k] = np.load(f).mean(0); T[k] = t.mean(0)
W, WT = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0), np.load(MODELS_DIR / 'e55_w2_s1_seeds15_testseed.npy').mean(0)
ref = WT >= .5
m0 = kh                                         # klip evaluasi label A
def ev(F, t=.5):
    return (f1_score(yh[m0], F[m0] >= t, average='macro'), roc_auc_score(yh[m0], F[m0]),
            f1_score(yB[kB], F[kB] >= t, average='macro'), 100 * (F[m0 & (yh == 0)] >= t).mean())
def folds_win(F):
    return sum(f1_score(yh[m0 & (fold == f)], F[m0 & (fold == f)] >= .5, average='macro') >
               f1_score(yh[m0 & (fold == f)], W[m0 & (fold == f)] >= .5, average='macro') for f in range(5))
def pr(n, F, P, t=.5):
    e = ev(F, t); p = P >= t
    print(f'{n:44s} F1 A {e[0]:.4f} | AUC {e[1]:.4f} | F1 B {e[2]:.4f} | %pos nrm {e[3]:4.1f} | fold menang {folds_win(F)}/5 | test pos {p.sum():3d} 0->1 {(~ref & p).sum():2d} 1->0 {(ref & ~p).sum():2d}')
print(f'{len(O)} model kandidat')
pr('E55 w2 (LB 0,8472)', W, WT)

print('\n--- (1) blend berpasangan (1-a)*w2 + a*M, 15 teratas menurut AUC OOF ---')
R = []
for k in O:
    for a in (.1, .2, .3):
        F = (1 - a) * W + a * O[k]; R.append((roc_auc_score(yh[m0], F[m0]), k, a))
R.sort(reverse=True)
for auc, k, a in R[:15]: pr(f'w2 + {a}*{k}', (1 - a) * W + a * O[k], (1 - a) * WT + a * T[k])

print('\n--- (2) seleksi greedy Caruana (dengan penggantian, mulai dari w2, kriteria AUC OOF) ---')
def greedy(mask, steps=20):
    bag = ['W']; S = W.copy(); n = 1
    for _ in range(steps):
        best = max(O, key=lambda k: roc_auc_score(yh[mask], ((S * n + O[k]) / (n + 1))[mask]))
        newS = (S * n + O[best]) / (n + 1)
        if roc_auc_score(yh[mask], newS[mask]) <= roc_auc_score(yh[mask], S[mask]) + 1e-5: break
        S = newS; n += 1; bag.append(best)
    return bag
def apply(bag, src_W, src):
    return np.mean([src_W if b == 'W' else src[b] for b in bag], 0)
nested = np.zeros_like(W)
for f in range(5):
    bag = greedy(m0 & (fold != f))
    nested[fold == f] = apply(bag, W, O)[fold == f]
    print(f'  fold {f}: {len(bag)} anggota, w2 bobot {bag.count("W")/len(bag):.2f} | {", ".join(sorted(set(bag) - {"W"}))}')
e = ev(nested)
print(f'{"NESTED (jujur, seleksi tanpa fold uji)":44s} F1 A {e[0]:.4f} | AUC {e[1]:.4f} | F1 B {e[2]:.4f} | %pos nrm {e[3]:4.1f} | fold menang {folds_win(nested)}/5')
bag = greedy(m0)
from collections import Counter
print('  ensemble penuh:', dict(Counter(bag)))
FO, FT = apply(bag, W, O), apply(bag, WT, T)
pr('greedy penuh (thr 0,5)', FO, FT)
# ambang dari OOF: samakan %pos normal OOF dengan w2 (tanpa melihat test)
tgt = (W[m0 & (yh == 0)] >= .5).mean()
thr = np.quantile(FO[m0 & (yh == 0)], 1 - tgt)
pr(f'greedy penuh (thr {thr:.3f}, %pos OOF = w2)', FO, FT, thr)
np.save(MODELS_DIR / f'e65_greedy_{POOL}_oof.npy', FO); np.save(MODELS_DIR / f'e65_greedy_{POOL}_test.npy', FT)
