"""E59: CSV (1-a)*E55 w2 + a*rata-rata(model per-frame: rata-rata 30 frame tiap sequence, rata-rata 5 fold). a, model, dan ambang dipilih dari OOF train.
Pakai: write_blend_frame3.py <a> <model+model> [ambang]"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, r'E:\Dataslayer2.0'); from src.utils import PROCESSED_DIR, MODELS_DIR
a, ks = float(sys.argv[1]), sys.argv[2].split('+'); thr = float(sys.argv[3]) if len(sys.argv) > 3 else .5
T = {'dinob': 'e54_dinov2b_reg', 'dino': 'e54_dinov2s', 'rf': 'e54_rfdetr', 'yolo': 'e53_yolo26scls', 'detr': 'e54_detr', 'rf58': 'e58_rfdetr', 'y58': 'e58_yolo26', 'detr58': 'e58_detr', 'deim58': 'e58_deim'}
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_testseed.npy').mean(0)
D = np.mean([np.load(MODELS_DIR / f'{T[k]}_testframe.npy').mean(0).mean(1) for k in ks], 0)
p = (1 - a) * W + a * D
ids = pd.read_csv(PROCESSED_DIR / 'test.csv'); col = 'id' if 'id' in ids else ids.columns[0]
ss = pd.read_csv(r'E:\Dataslayer2.0\data\sample_submission.csv')
sub = ss[['id']].merge(pd.DataFrame({'id': ids[col].values, 'label': (p >= thr).astype(int)}), on='id'); assert len(sub) == 1515 and sub.label.notna().all()
out = rf'E:\Dataslayer2.0\submissions\e59_w2_{"_".join(ks)}{int(round(a*100)):02d}_thr{thr:g}.csv'; sub.to_csv(out, index=False)
ref = pd.read_csv(r'E:\Dataslayer2.0\submissions\e55_w2_26subjek_15seed_thr0.5_LB0.8472.csv').set_index('id').label
print(out, '| beda vs E55 w2:', int((sub.set_index('id').label != ref).sum()))
