"""Step 2a (from notebooks/06_fitur_pose.ipynb): pose_{split}_raw.npz -> processed/feat_pose/{train,test}.npy (+ *_boxes.npy).
Missing person -> nearest frame of the SAME video/sequence (fill_missing); odd frames linear interpolation."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from src.utils import *
from src.pose_utils import fill_missing, interp_frames, pose_features, norm_box
STRIDE = 2; D = PROCESSED_DIR / 'feat_pose'; D.mkdir(parents=True, exist_ok=True)
videos = pd.read_csv(PROCESSED_DIR / 'videos.csv'); test = pd.read_csv(PROCESSED_DIR / 'test.csv')
def build(kp, box, lengths, n_out):
    feats, boxes, pos = [], [], 0
    for m, n in zip(lengths, n_out):
        k, b = fill_missing(kp[pos:pos + m], box[pos:pos + m], [np.arange(m)])
        k, b = interp_frames(k, n, STRIDE), interp_frames(b, n, STRIDE)
        feats.append(pose_features(k, b)); boxes.append(norm_box(b)); pos += m
    assert pos == len(kp); return np.concatenate(feats), np.concatenate(boxes)
rt = np.load(PROCESSED_DIR / 'pose_train_raw.npz')
F, B = build(rt['kp'], rt['box'], [len(range(0, n, STRIDE)) for n in videos.n_frame], videos.n_frame.values)
np.save(D / 'train.npy', F); np.save(D / 'train_boxes.npy', B)
if (PROCESSED_DIR / 'pose_test_raw.npz').exists():
    rs = np.load(PROCESSED_DIR / 'pose_test_raw.npz'); n_t = len(range(0, CLIP_LEN, STRIDE))
    F, B = build(rs['kp'], rs['box'], [n_t] * len(test), [CLIP_LEN] * len(test))
    np.save(D / 'test.npy', F.reshape(len(test), CLIP_LEN, -1)); np.save(D / 'test_boxes.npy', B.reshape(len(test), CLIP_LEN, 4))
