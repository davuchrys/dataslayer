"""E69: uji di OOF (label A onset & label B interval) cara memakai 2 kepala E55 w2. Semua pemilihan NESTED per fold."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
from sklearn.linear_model import LogisticRegression
fold = c.fold.values
P = np.load(MODELS_DIR / 'e69_parts_oof.npy').mean(0)          # (n, 9) rata 15 seed
bin_, beh = P[:, 0], P[:, 1:]; cs = beh[:, 4:].sum(1)
NAMES = ['Writing', 'Thinking', 'LookAround', 'CheckSW', 'LUD', 'RHN', 'Peek', 'UseSW']
def ev(F, t=.5):
    t = np.broadcast_to(t, F.shape)
    return (f1_score(yh[kh], F[kh] >= t[kh], average='macro'), roc_auc_score(yh[kh], F[kh]),
            f1_score(yB[kB], F[kB] >= t[kB], average='macro'), roc_auc_score(yB[kB], F[kB]))
def pr(n, F, t=.5):
    e = ev(F, t); print(f'{n:46s} F1 A {e[0]:.4f} AUC A {e[1]:.4f} | F1 B {e[2]:.4f} AUC B {e[3]:.4f}')
base = .5 * bin_ + .5 * cs
pr('E55 w2 sekarang (0,5 biner + 0,5 perilaku)', base)
for w in (0, .25, .75, 1): pr(f'  {w} biner + {1-w} perilaku', w * bin_ + (1 - w) * cs)
print('prediksi perilaku (argmax) pada klip normal salah-positif:')
am = beh.argmax(1); fp = kh & (yh == 0) & (base >= .5)
print('  ', {NAMES[i]: int((am[fp] == i).sum()) for i in range(8)})
# (2) ambang per perilaku-terprediksi, dipilih nested (4 fold pilih, 1 fold uji), kriteria F1 A+B
grid = np.round(np.arange(.30, .76, .05), 2)
thr = np.full(len(base), .5)
for f in range(5):
    tr = fold != f; T = np.full(8, .5)
    for i in range(8):
        best = None
        for g in grid:
            Tt = T.copy(); Tt[i] = g; tt = Tt[am]
            m1, m2 = kh & tr, kB & tr
            s = f1_score(yh[m1], base[m1] >= tt[m1], average='macro') + f1_score(yB[m2], base[m2] >= tt[m2], average='macro')
            if best is None or s > best[0] + 1e-9: best = (s, g)
        T[i] = best[1]
    thr[fold == f] = T[am[fold == f]]; print(f'  fold {f} ambang:', dict(zip(NAMES, T)))
pr('NESTED ambang per perilaku-terprediksi', base, thr)
# (3) stacking logistik 9 fitur logit, nested per fold, dilatih label A
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
X = np.c_[lg(bin_), np.log(np.clip(beh, 1e-6, 1))]
st = np.zeros(len(base))
for f in range(5):
    tr = (fold != f) & kh; m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], yh[tr]); st[fold == f] = m.predict_proba(X[fold == f])[:, 1]
tgt = (base[kh & (yh == 0)] >= .5).mean(); t = np.quantile(st[kh & (yh == 0)], 1 - tgt)
pr(f'NESTED stacking logistik 9 fitur (thr {t:.2f}, %pos=w2)', st, t)

print('\n--- adil: skor baru s = base - ambang(perilaku) + 0,5, dinilai AUC & F1 pada %pos OOF sama dengan w2@0,5 ---')
def fair(n, s):
    out = []
    for yy, kk in ((yh, kh), (yB, kB)):
        tg = (base[kk] >= .5).mean(); t = np.quantile(s[kk], 1 - tg)
        out += [f1_score(yy[kk], s[kk] >= t, average='macro'), roc_auc_score(yy[kk], s[kk])]
    print(f'{n:46s} F1 A {out[0]:.4f} AUC A {out[1]:.4f} | F1 B {out[2]:.4f} AUC B {out[3]:.4f}')
fair('E55 w2', base)
fair('ambang per perilaku (nested) sebagai offset', base - thr + .5)
for w in (0, .25): fair(f'{w} biner + {1-w} perilaku', w * bin_ + (1 - w) * cs)
g2 = np.round(np.arange(.30, 1.0, .05), 2)
for f in range(5):   # ulang dengan grid lebih lebar, kriteria AUC A+B (tidak bergantung ambang global)
    tr = fold != f; T = np.zeros(8)
    for it in range(2):
        for i in range(8):
            sc = []
            for g in np.round(np.arange(-.3, .31, .05), 2):
                Tt = T.copy(); Tt[i] = g; s = base - Tt[am]
                sc.append((roc_auc_score(yh[kh & tr], s[kh & tr]) + roc_auc_score(yB[kB & tr], s[kB & tr]), g))
            T[i] = max(sc)[1]
    thr[fold == f] = T[am[fold == f]]; print(f'  fold {f} offset:', dict(zip(NAMES, T.round(2))))
fair('offset per perilaku (nested, kriteria AUC)', base - thr)
