import sys, os; sys.path.insert(0, r'E:\Dataslayer2.0\handoff_e26\code')
os.environ.setdefault('MODELS_DIR_PRETRAINED', r'E:\Dataslayer2.0\models\pretrained')
import numpy as np, pandas as pd
import predict_one as P
P.PRE = __import__('pathlib').Path(r'E:\Dataslayer2.0\models\pretrained')
import shutil; shutil.copy(r'E:\Dataslayer2.0\models\yolo11s-pose.pt', P.PRE / 'yolo11s-pose.pt') if not (P.PRE / 'yolo11s-pose.pt').exists() else None
sys.path.insert(0, r'E:\Dataslayer2.0\third_party\gazelle')
pr = P.E26Predictor(r'E:\Dataslayer2.0\handoff_e26\_run\weights')
te = pd.read_csv(r'E:\Dataslayer2.0\processed\test.csv')
FE = np.concatenate([np.load(rf'E:\Dataslayer2.0\processed\{f}\test.npy') for f in ['feat_pose','feat_body','feat_rtmw','feat_gaze']], -1).astype(np.float32)
BT = np.load(r'E:\Dataslayer2.0\processed\feat_pose\test_boxes.npy')
tp = np.load(r'E:\Dataslayer2.0\models\e13_mil_feat_pose+feat_body+feat_rtmw+feat_gaze_f0.3_b1.0_test.npy')
idx = np.random.default_rng(0).choice(len(te), 20, replace=False)
rows = []
for i in idx:
    f, b = pr.features(te.path[i]); p, _ = pr.predict(te.path[i])
    d = np.abs(f.astype(np.float32) - FE[i])
    rows.append(dict(id=te.id[i], feat_maxdiff=d.max(), feat_meandiff=d.mean(), dims=f.shape[1], box_maxdiff=np.abs(b - BT[i]).max(), p_new=p, p_sub=tp[i], label_same=(p >= .5) == (tp[i] >= .5)))
r = pd.DataFrame(rows); pd.set_option('display.width', 200); print(r.round(5).to_string())
print('max |p diff|', (r.p_new - r.p_sub).abs().max(), '| labels same', r.label_same.all())
