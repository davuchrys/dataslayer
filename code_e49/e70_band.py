"""E70: blend terbatas. Di klip yang w2 ragu (|p-0.5|<d), apakah model lain lebih bisa memisahkan cheat/normal daripada w2?
Hanya OOF train. Kalau ya, model lain dipakai HANYA di zona ragu (keputusan di luar zona tetap w2)."""
import os, glob, re
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
SKIP = re.compile(r'^(cam_|setA|smoke|full|e63_|e55_w2_s1|e65_|e69_)')
O = {}
for f in sorted(glob.glob(str(MODELS_DIR / '*_oofseed.npy'))):
    k = os.path.basename(f)[:-12]
    if SKIP.match(k) or not os.path.exists(f.replace('_oofseed', '_testseed')): continue
    O[k] = np.load(f).mean(0)
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
for d in (.10, .20):
    band = np.abs(W - .5) < d
    print(f'\n=== zona ragu |p-0.5|<{d}: klip A {int((band & kh).sum())} (cheat {yh[band & kh].mean():.2f}) | klip B {int((band & kB).sum())} (cheat {yB[band & kB].mean():.2f})')
    R = []
    for k, v in O.items():
        a = roc_auc_score(yh[band & kh], v[band & kh]); b = roc_auc_score(yB[band & kB], v[band & kB]); R.append((a + b, k, a, b))
    a0 = roc_auc_score(yh[band & kh], W[band & kh]); b0 = roc_auc_score(yB[band & kB], W[band & kB])
    print(f'  {"w2 sendiri":38s} AUC A {a0:.3f} | AUC B {b0:.3f}')
    for s, k, a, b in sorted(R, reverse=True)[:12]: print(f'  {k:38s} AUC A {a:.3f} | AUC B {b:.3f}')
