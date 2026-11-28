"""E73b: recall cheat pada FPR normal = w2@0,5 (titik operasi LB terbaik). Model tunggal & blend keluarga MIL (bobot sama, prob).
Ambang tiap kandidat diambil dari OOF (kuantil skor klip normal label A), lalu diterapkan ke test -> jumlah positif test diagnostik."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('e70_band2.py', encoding='utf-8').read().split('fold = c.fold.values')[0])
fold = c.fold.values
L = lambda k: (np.load(MODELS_DIR / f'{k}_oofseed.npy').mean(0), np.load(MODELS_DIR / f'{k}_testseed.npy').mean(0))
K = {k: L(k + '_s1_seeds15') for k in ['e55_w2', 'e56_w2lud', 'e51_ivpos26', 'e49_ivpos', 'e48_iv', 'e48_ivbeh', 'e56_w3', 'e55_thr03', 'e50_pad30', 'e50_w2']}
W, WT = K['e55_w2']
fu = np.load(MODELS_DIR / 'e66_full_w2_s1_seeds15_testseed.npy').mean(0); ref = (.5 * WT + .5 * fu) >= .5
nA, nB = kh & (yh == 0), k2 & (y2 == 0)
fprA = (W[nA] >= .5).mean()
def op(F):
    t = np.quantile(F[nA], 1 - fprA)                       # FPR normal label A = w2
    tprA = (F[kh & (yh == 1)] >= t).mean(); tprB = (F[k2 & (y2 == 1)] >= t).mean(); fprB = (F[nB] >= t).mean()
    pf = [((F[kh & (fold == f) & (yh == 1)] >= t).mean() > (W[kh & (fold == f) & (yh == 1)] >= .5).mean()) for f in range(5)]
    return t, tprA, tprB, fprB, sum(pf)
def show(n, F, T):
    t, a, b, fb, w = op(F); p = T >= t
    print(f'{n:34s} thr {t:.3f} | recall A {a:.4f} | recall B2 {b:.4f} (FPR B2 {fb:.4f}) | fold recall A > w2: {w}/5 | test pos {p.sum()} 0->1 {(~ref & p).sum():2d} 1->0 {(ref & ~p).sum():2d}')
print(f'FPR normal label A w2@0,5 = {fprA:.4f}')
for k, (F, T) in K.items(): show(k, F, T)
print('--- blend bobot sama ---')
for combo in [('e55_w2', 'e48_ivbeh'), ('e55_w2', 'e48_iv'), ('e55_w2', 'e51_ivpos26'), ('e55_w2', 'e56_w2lud', 'e51_ivpos26'), ('e55_w2', 'e48_ivbeh', 'e48_iv'),
              ('e55_w2', 'e56_w2lud', 'e48_ivbeh'), ('e55_w2', 'e50_pad30'), ('e55_w2', 'e56_w3')]:
    show('+'.join(x.split('_')[0] + x.split('_')[-1][:4] for x in combo), np.mean([K[x][0] for x in combo], 0), np.mean([K[x][1] for x in combo], 0))
