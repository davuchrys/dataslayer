"""Cek OOF kombinasi: E55 w2 + rata-rata beberapa model per-frame (E54 + E58). Hanya OOF train."""
import os, sys, itertools
SRC = open('blend_e58_all.py', encoding='utf-8').read()
exec(SRC[:SRC.index("print('korelasi dengan")])
ks_all = ['dinob', 'dino', 'y58', 'detr58', 'deim58', 'rf58']
pr('E55 w2', W)
hasil = []
for r in range(2, len(ks_all) + 1):
    for ks in itertools.combinations(ks_all, r):
        m = np.mean([M[k] for k in ks], 0)
        for a in [.1, .15, .2, .3]:
            F = (1 - a) * W + a * m
            hasil.append((ev(F)[0], a, ks, F))
hasil.sort(key=lambda h: -h[0])
print('--- 10 kombinasi terbaik (OOF F1 A) ---')
for f, a, ks, F in hasil[:10]: pr(f'{a}*mean({"+".join(ks)})', F)
print('--- tanpa dinob (model yang sudah terbukti turun di LB) ---')
for f, a, ks, F in [h for h in hasil if 'dinob' not in h[2]][:6]: pr(f'{a}*mean({"+".join(ks)})', F)
