"""E57: CSV blend (1-a)*E55 w2 + a*rata-rata 30 frame DINOv2-S fine-tune (E54, 5 fold dirata-rata). a dipilih dari OOF train."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, r'E:\Dataslayer2.0'); from src.utils import PROCESSED_DIR, MODELS_DIR
a = float(sys.argv[1])
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_testseed.npy').mean(0)
D = np.load(MODELS_DIR / 'e54_dinov2s_testframe.npy').mean(0).mean(1)      # (5 fold, n_test, 30) -> per sequence
assert W.shape == D.shape, (W.shape, D.shape)
p = (1 - a) * W + a * D
ids = pd.read_csv(PROCESSED_DIR / 'test.csv'); col = 'id' if 'id' in ids else ids.columns[0]
ss = pd.read_csv(r'E:\Dataslayer2.0\data\sample_submission.csv')
sub = ss[['id']].merge(pd.DataFrame({'id': ids[col].values, 'label': (p >= .5).astype(int)}), on='id'); assert len(sub) == 1515 and sub.label.notna().all()
out = rf'E:\Dataslayer2.0\submissions\e57_w2_dinov2s{int(a*100):02d}_thr0.5.csv'; sub.to_csv(out, index=False)
ref = pd.read_csv(r'E:\Dataslayer2.0\submissions\e55_w2_26subjek_15seed_thr0.5_LB0.8472.csv').set_index('id').label
print(out, '| beda vs E55 w2:', int((sub.set_index('id').label != ref).sum()))
