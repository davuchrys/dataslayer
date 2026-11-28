"""Predict ONE test sequence (a folder of 30 jpg frames, 640x360) independently with E26.

Every call starts from scratch: no box fallback, cache or statistic is carried between sequences.
Pipeline per sequence:
  frames 0,2,...,28 -> YOLO11s-pose (best person) -> missing box filled inside this sequence only
  -> RTMW-x wholebody (133 kp, given person box) -> head box from face kp -> Gaze-LLE (heatmap, in/out)
  -> features (pose 49 | body 14 | rtmw 23 | gaze 11, odd frames linearly interpolated) -> 15 SeqNet models
  -> mean probability -> label = prob >= 0.5

Run:  python predict_one.py <weights_dir> <seq_folder> [<seq_folder> ...]
Env:  MODELS_DIR_PRETRAINED  (folder with yolo11s-pose.pt, gazelle_dinov2_vitb14_inout.pt, rtmw_x/end2end.onnx)
      GAZELLE_REPO           (clone of github.com/fkryan/gazelle, commit 2d78f9f3bd2a5db360354954ec1a4c526ee8ab55)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, onnxruntime as ort
if hasattr(ort, 'preload_dlls'): ort.preload_dlls()
from glob import glob
from pathlib import Path
import numpy as np, cv2
from src.seq_utils import SeqNet
from e26_features import head_box_from_rtmw, fill_boxes_in_group, pose_group_features, rtmw_gaze_features, ST

PRE = Path(os.environ.get('MODELS_DIR_PRETRAINED', 'pretrained'))
sys.path.insert(0, os.environ.get('GAZELLE_REPO', 'third_party/gazelle'))
CLIP_LEN, THR = 30, 0.5
dev = 'cuda'


class E26Predictor:
    def __init__(self, weights_dir):
        from ultralytics import YOLO
        from ultralytics.utils import LOGGER; LOGGER.setLevel('ERROR')
        from rtmlib import RTMPose
        from gazelle.model import get_gazelle_model
        self.yolo = YOLO(str(PRE / 'yolo11s-pose.pt'))
        self.rtmw = RTMPose(str(PRE / 'rtmw_x/end2end.onnx'), model_input_size=(288, 384), backend='onnxruntime', device='cuda')
        self.gz, _ = get_gazelle_model('gazelle_dinov2_vitb14_inout')
        self.gz.load_gazelle_state_dict(torch.load(PRE / 'gazelle_dinov2_vitb14_inout.pt', map_location='cpu', weights_only=True))
        self.gz.eval().to(dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        self.models = []
        for p in sorted(Path(weights_dir).glob('e26_seed*_fold*.pt')):
            m = SeqNet(97, 'conv', 128, 0.3, use_box=True).to(dev)
            m.load_state_dict(torch.load(p, map_location=dev, weights_only=True)); m.eval(); self.models.append(m)
        assert len(self.models) == 15, len(self.models)

    @torch.no_grad()
    def raw(self, frames):
        """frames: list of BGR images (sampled frames of ONE sequence)."""
        n = len(frames)
        kp = np.full((n, 17, 3), np.nan, np.float32); box = np.full((n, 5), np.nan, np.float32)
        for j, r in enumerate(self.yolo.predict(frames, classes=[0], conf=0.25, half=True, verbose=False, imgsz=640)):
            if len(r.boxes):
                k = int(r.boxes.conf.argmax())
                box[j, :4] = r.boxes.xyxy[k].cpu().numpy(); box[j, 4] = float(r.boxes.conf[k])
                kp[j] = r.keypoints.data[k].cpu().numpy()
        box4 = fill_boxes_in_group(box[:, :4])                      # fallback inside this sequence only
        KP = np.zeros((n, 133, 2), np.float16); SC = np.zeros((n, 133), np.float16); HB = np.zeros((n, 4), np.float16); hbs = []
        for j, img in enumerate(frames):
            k, s = self.rtmw(img, bboxes=[box4[j].tolist()]); KP[j], SC[j] = k[0], s[0]
            hb = head_box_from_rtmw(k[0], s[0]); HB[j] = hb; hbs.append([tuple(hb.tolist())])
        g = np.stack([cv2.resize(f, (448, 448), interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for f in frames])
        x = torch.from_numpy(g.copy()).to(dev).permute(0, 3, 1, 2).float().div(255).sub(self.mean).div(self.std)
        with torch.autocast('cuda', dtype=torch.float16):
            o = self.gz({'images': x, 'bboxes': hbs})
        hm = torch.stack([h[0] for h in o['heatmap']]).float()
        a = hm.flatten(1).argmax(1)
        PT = torch.stack([(a % 64).float() / 64, (a // 64).float() / 64], 1).cpu().numpy().astype(np.float16)
        HM = torch.nn.functional.avg_pool2d(hm[:, None], 4)[:, 0].cpu().numpy().astype(np.float16)
        IO = torch.stack([v[0] for v in o['inout']]).float().cpu().numpy().astype(np.float16)
        return kp, box, box4, KP, SC, HB, PT, IO, HM

    @torch.no_grad()
    def features(self, seq_dir):
        paths = sorted(glob(str(Path(seq_dir) / '*.jpg')))
        assert len(paths) == CLIP_LEN, (seq_dir, len(paths))
        frames = [cv2.imread(paths[t]) for t in range(0, CLIP_LEN, ST)]
        kp, box, box4, KP, SC, HB, PT, IO, HM = self.raw(frames)
        fp, b, fb = pose_group_features(kp, box, CLIP_LEN)
        fr, fg = rtmw_gaze_features(KP, SC, box4, HB, PT, IO, HM, CLIP_LEN)
        return np.concatenate([fp, fb, fr, fg], 1).astype(np.float16), b.astype(np.float32)

    @torch.no_grad()
    def predict(self, seq_dir):
        f, b = self.features(seq_dir)
        x = torch.from_numpy(f).float()[None].to(dev); bb = torch.from_numpy(b)[None].to(dev)
        ps = []
        for m in self.models:
            lb, lh = m(x, bb)
            ps.append((0.5 * torch.sigmoid(lb[:, 1] - lb[:, 0]) + 0.5 * lh.softmax(1)[:, 4:].sum(1)).item())
        return float(np.mean(ps)), ps


if __name__ == '__main__':
    P = E26Predictor(sys.argv[1])
    for d in sys.argv[2:]:
        p, _ = P.predict(d)
        print(f'{Path(d).name},{p:.6f},{int(p >= THR)}')
