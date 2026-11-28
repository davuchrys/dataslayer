"""Tulis submission dari models/{tag}_testseed.npy: rata-rata seed, ambang 0,5 (tetap, bukan dari test). Urutan id = sample_submission."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, r'E:\Dataslayer2.0'); from src.utils import PROCESSED_DIR, MODELS_DIR
tag, out = sys.argv[1], sys.argv[2]
p = np.load(MODELS_DIR / f'{tag}_testseed.npy').mean(0)
ids = pd.read_csv(PROCESSED_DIR / 'test.csv')
col = 'id' if 'id' in ids else ids.columns[0]
sub = pd.DataFrame({'id': ids[col].values, 'label': (p >= 0.5).astype(int)})
ss = pd.read_csv(r'E:\Dataslayer2.0\data\sample_submission.csv'); sub = ss[['id']].merge(sub, on='id', how='left')
assert len(sub) == 1515 and sub.label.notna().all()
if out != '-': sub.to_csv(out, index=False)
print(tag, 'ditulis' if out != '-' else 'cek', len(sub))
if len(sys.argv) > 3:
    ref = pd.read_csv(sys.argv[3]); print('beda label vs', sys.argv[3], ':', int((ref.set_index('id').label != sub.set_index('id').label).sum()))
