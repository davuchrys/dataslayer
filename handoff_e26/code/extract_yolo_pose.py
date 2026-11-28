"""Step 1 (from notebooks/06_fitur_pose.ipynb): YOLO11s-pose on frames 0,2,4,... -> processed/pose_{train,test}_raw.npz
kp (N,17,3) pixel x,y,conf ; box (N,5) x1,y1,x2,y2,conf ; NaN = no person. Highest-confidence person per frame.
Per-image predictions: batching across frames/sequences shares no state (only fp16 numerics can differ slightly)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glob import glob
from pathlib import Path
import numpy as np, pandas as pd, torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER; LOGGER.setLevel('ERROR')
from src.utils import *
from src.pose_utils import ImageDataset, collate_list, extract_pose
set_seed(SEED); STRIDE = 2
model = YOLO(os.environ.get('YOLO_POSE', str(MODELS_DIR / 'yolo11s-pose.pt')))
def run(paths):
    dl = torch.utils.data.DataLoader(ImageDataset(paths), batch_size=64, num_workers=3, collate_fn=collate_list)
    return extract_pose(model, dl, len(paths), log_every=200)
videos = pd.read_csv(PROCESSED_DIR / 'videos.csv'); test = pd.read_csv(PROCESSED_DIR / 'test.csv')
for split in sys.argv[1:] or ['train', 'test']:
    if split == 'train': paths = [f'{v.frame_dir}/{t:05d}.jpg' for v in videos.itertuples() for t in range(0, v.n_frame, STRIDE)]
    else: paths = [p[t] for p in [sorted(glob(str(Path(q) / '*.jpg'))) for q in test.path] for t in range(0, CLIP_LEN, STRIDE)]
    kp, box = run(paths); np.savez(PROCESSED_DIR / f'pose_{split}_raw.npz', kp=kp, box=box)
