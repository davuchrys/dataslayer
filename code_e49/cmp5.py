"""Bandingkan OOF beberapa varian (5 seed) vs E34 5 seed pertama. Hanya OOF train."""
import sys; sys.path.append(r'E:\Dataslayer2.0')
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from src.utils import *
c = pd.read_csv(PROCESSED_DIR / 'clips.csv'); hi = pd.read_csv('E:/Dataslayer2.0/anotasi_teman/human_annotations_handoff/features/human_intervals.csv').set_index(['subject', 'behaviour'])
on = np.array([np.inf if r.behavior == 'Writing_Answers' else float(hi.loc[(r.subject, r.behavior)].start_s) + (float(hi.loc[(r.subject, r.behavior)].lag_frames) / 30 if r.camera == 'side' else 0) for r in c.itertuples()])
after = np.clip(c.start.values / 30 + 1 - on, 0, 1); ev = (c.start % 30 == 0).values
yh = ((after >= .5 - 1e-9) & (c.label.values == 1)).astype(int); kh = ev & ~((after >= .2 - 1e-9) & (after <= .8 + 1e-9))
s = c.start.values / 30; yp = ((c.label == 1) & (s >= 7.5)).astype(int).values; kp = ev & ~((c.label.values == 1) & (s > 6.5) & (s < 7.5))
def m(o):
    return dict(proxy=f1_score(yp[kp], o[kp] >= .5, average='macro'), manusia=f1_score(yh[kh], o[kh] >= .5, average='macro'),
                AUC_proxy=roc_auc_score(yp[kp], o[kp]), AUC_manusia=roc_auc_score(yh[kh], o[kh]))
R = {}
base = np.load(MODELS_DIR / 'e33_s1_seeds15_oofseed.npy'); R['E34 (5 seed)'] = base[:5].mean(0); R['E34 (15 seed)'] = base.mean(0)
for t in sys.argv[1:]:
    R[t] = np.load(MODELS_DIR / f'{t}_oofseed.npy').mean(0)
    if len(sys.argv) > 1 and '--blend' not in t: R[t + ' + E34(15)'] = (R[t] + R['E34 (15 seed)']) / 2
print(pd.DataFrame({k: m(v) for k, v in R.items()}).T.round(4).to_string())
