"""E74: reduksi fitur appearance per frame (DINOv2) ke 32 dim dengan PCA yang di-fit HANYA di frame train (konstanta train, FAQ #38.1/#68).
Hasil disimpan sebagai folder fitur baru agar bisa jadi input MIL resep w2."""
import sys, numpy as np
from sklearn.decomposition import PCA
P = 'E:/Dataslayer2.0/processed/'
for src in sys.argv[1:]:
    tr = np.load(P + src + '/train.npy', mmap_mode='r'); te = np.load(P + src + '/test.npy', mmap_mode='r')
    sub = np.asarray(tr[::7], np.float32)
    mu, sd = sub.mean(0), sub.std(0) + 1e-6
    pca = PCA(32, random_state=0).fit((sub - mu) / sd)
    f = lambda a: pca.transform((np.asarray(a, np.float32) - mu) / sd).astype(np.float16)
    Tr = np.concatenate([f(tr[i:i + 50000]) for i in range(0, len(tr), 50000)])
    Te = f(np.asarray(te).reshape(-1, te.shape[-1])).reshape(te.shape[0], te.shape[1], 32)
    import os; d = P + src + '_pca32'; os.makedirs(d, exist_ok=True); np.save(d + '/train.npy', Tr); np.save(d + '/test.npy', Te)
    print(src, '-> pca32 | var terjelaskan %.3f' % pca.explained_variance_ratio_.sum(), Tr.shape, Te.shape)
