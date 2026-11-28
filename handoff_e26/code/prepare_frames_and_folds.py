"""Step 0 (from notebooks/02_preprocessing.ipynb): train .MOV -> 640x360 JPG frames (quality 95, like test), subject folds, clips.
Outputs: processed/frames/<video_id>/%05d.jpg, processed/videos.csv, processed/clips.csv, processed/test.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import cv2, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from src.utils import *
set_seed(SEED); FRAMES_DIR = PROCESSED_DIR / 'frames'; FRAMES_DIR.mkdir(parents=True, exist_ok=True)
STRIDE, N_FOLDS = 15, 5
videos = list_train_videos(); videos['video_id'] = videos.apply(lambda r: f"s{r.subject:02d}_{r.camera}_{r.behavior}", axis=1)
def ekstrak(row):
    out = FRAMES_DIR / row.video_id; out.mkdir(exist_ok=True); cap = cv2.VideoCapture(row.path); n = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        cv2.imwrite(str(out / f'{n:05d}.jpg'), cv2.resize(fr, TEST_SIZE, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
    cap.release(); return row.video_id, n
with ThreadPoolExecutor(6) as ex: res = dict(ex.map(ekstrak, videos.itertuples()))
videos['n_frame'] = videos.video_id.map(res); videos['frame_dir'] = videos.video_id.map(lambda v: str(FRAMES_DIR / v))
rng = np.random.default_rng(SEED); subj = rng.permutation(sorted(videos.subject.unique()))
videos['fold'] = videos.subject.map({int(s): i % N_FOLDS for i, s in enumerate(subj)})   # GroupKFold by subject (seed 42)
rows = [dict(clip_id=f'{v.video_id}_{k:03d}', video_id=v.video_id, frame_dir=v.frame_dir, start=s, subject=v.subject, camera=v.camera,
             behavior=v.behavior, behavior_idx=v.behavior_idx, label=v.label, fold=v.fold, posisi=round(s / max(v.n_frame - CLIP_LEN, 1), 3))
        for v in videos.itertuples() for k, s in enumerate(range(0, v.n_frame - CLIP_LEN + 1, STRIDE))]
videos[['subject', 'camera', 'behavior', 'behavior_idx', 'label', 'video_id', 'n_frame', 'frame_dir', 'fold']].to_csv(PROCESSED_DIR / 'videos.csv', index=False)
pd.DataFrame(rows).to_csv(PROCESSED_DIR / 'clips.csv', index=False)
t = list_test_sequences(); t['n_frame'] = 30; t.to_csv(PROCESSED_DIR / 'test.csv', index=False)
