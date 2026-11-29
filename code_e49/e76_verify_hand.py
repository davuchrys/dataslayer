"""Verifikasi cabang R(2+1)D notebook final (final_e76/code/e76_hand.py) terhadap prediksi test yang tersimpan dari training.
Memakai keypoint RTMW cache test + frame asli, N sequence pertama. Hanya membandingkan dua jalur kode yang sama, tanpa statistik test."""
import os, sys, numpy as np, pandas as pd, cv2
from glob import glob
os.environ.setdefault('E76_DEV', 'cpu')
sys.path.insert(0, r'E:\Dataslayer2.0\final_e76\code'); sys.path.insert(0, r'E:\Dataslayer2.0')
from e76_hand import HandR21D, seq_crops
from pathlib import Path
PROCESSED_DIR, MODELS_DIR = Path('E:/Dataslayer2.0/processed'), Path('E:/Dataslayer2.0/models')
N = int(sys.argv[1]); tags = sys.argv[2].split(',')
h = HandR21D([MODELS_DIR / f'{t}_weights' for t in tags])
ref = np.mean([.5 * np.load(MODELS_DIR / f'{t}_testseed.npy').mean(0) + .5 * np.load(MODELS_DIR / f'{t}_full_testseed.npy').mean(0) for t in tags], 0)
te = pd.read_csv(PROCESSED_DIR / 'test.csv'); z = np.load(PROCESSED_DIR / 'rtmw_gaze_test_raw_s1.npz'); KP, SC = z['kp'], z['sc']
CR = np.load(PROCESSED_DIR / 'crop76' / 'test.npy', mmap_mode='r')
d = []
for i in range(N):
    fr = [cv2.imread(p) for p in sorted(glob(os.path.join(te.path[i], '*.jpg')))]
    c = seq_crops(fr, KP[i * 30:(i + 1) * 30], SC[i * 30:(i + 1) * 30])
    pd_ = np.abs(c.astype(int) - CR[i * 30:(i + 1) * 30].astype(int)).max()
    p = h.predict(c); d.append(abs(p - ref[i]))
    print(f'{te.id[i]}: crop maks beda {pd_} | prob notebook {p:.4f} vs training {ref[i]:.4f}', flush=True)
print('maks beda prob', max(d))
