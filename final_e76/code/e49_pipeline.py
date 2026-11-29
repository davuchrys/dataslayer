"""Pipeline inferensi E49 untuk SATU sequence test (folder 30 jpg, 640x360), diprediksi secara independen.

Setiap panggilan mulai dari nol: tidak ada cache, kotak cadangan, atau statistik yang dibawa antar-sequence.
Alur per sequence:
  30 frame (semua, FAQ #66) -> YOLO11s-pose (orang dengan confidence tertinggi) -> kotak hilang diisi DI DALAM sequence ini
  -> RTMW-x wholebody (133 titik, diberi kotak orang) -> kotak kepala dari titik wajah -> Gaze-LLE (heatmap, in/out)
  -> fitur 97 dim (pose 49 | badan 14 | rtmw 23 | gaze 11) + gerak DIS 60 dim = 157 dim + kotak
  -> 75 model SeqNet E49 (15 seed x 5 fold)
  -> rata-rata probabilitas -> label = prob >= 0.5

Diadaptasi dari final_e34/code/e34_pipeline.py: ditambah fitur gerak DIS (e49_flow.py) dan 75 bobot E49.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, onnxruntime as ort
if hasattr(ort, 'preload_dlls'): ort.preload_dlls()
from glob import glob
from pathlib import Path
import numpy as np, cv2
from src.seq_utils import SeqNet
from e34_features import head_box_from_rtmw, fill_boxes_in_group, pose_group_features, rtmw_gaze_features, ST
from e49_flow import flow_features

CLIP_LEN, THR, N_MODELS, IN_DIM = 30, 0.5, 75, 157
N_FULL = 15
assert ST == 1
dev = 'cuda'


def clip_prob(lb, lh):
    return 0.5 * torch.sigmoid(lb[:, 1] - lb[:, 0]) + 0.5 * lh.softmax(1)[:, 4:].sum(1)


class E49Predictor:
    def __init__(self, weights_dir, pretrained_dir, gazelle_repo, full_dir=None):
        sys.path.insert(0, str(gazelle_repo))
        from ultralytics import YOLO
        from ultralytics.utils import LOGGER; LOGGER.setLevel('ERROR')
        from rtmlib import RTMPose
        from gazelle.model import get_gazelle_model
        pre = Path(pretrained_dir)
        self.yolo = YOLO(str(pre / 'yolo11s-pose.pt'))
        self.rtmw = RTMPose(str(pre / 'rtmw_x/end2end.onnx'), model_input_size=(288, 384), backend='onnxruntime', device='cuda')
        self.gz, _ = get_gazelle_model('gazelle_dinov2_vitb14_inout')
        self.gz.load_gazelle_state_dict(torch.load(pre / 'gazelle_dinov2_vitb14_inout.pt', map_location='cpu', weights_only=True))
        self.gz.eval().to(dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        self.models = []
        for p in sorted(Path(weights_dir).glob('seed*_fold*.pt')):
            m = SeqNet(IN_DIM, 'conv', 128, 0.3, use_box=True).to(dev)
            m.load_state_dict(torch.load(p, map_location=dev, weights_only=True)); m.eval(); self.models.append(m)
        assert len(self.models) == N_MODELS, len(self.models)
        # E66: 15 model resep sama yang dilatih di SEMUA 26 subjek (seed*_full.pt). Prob akhir = 0,5*rata(75 fold) + 0,5*rata(15 full).
        self.full = []
        if full_dir is not None:
            for p in sorted(Path(full_dir).glob('seed*_full.pt')):
                m = SeqNet(IN_DIM, 'conv', 128, 0.3, use_box=True).to(dev)
                m.load_state_dict(torch.load(p, map_location=dev, weights_only=True)); m.eval(); self.full.append(m)
            assert len(self.full) == N_FULL, len(self.full)

    @torch.no_grad()
    def raw(self, frames):
        """frames: list BGR 30 frame dari SATU sequence."""
        n = len(frames)
        kp = np.full((n, 17, 3), np.nan, np.float32); box = np.full((n, 5), np.nan, np.float32)
        for j, r in enumerate(self.yolo.predict(frames, classes=[0], conf=0.25, half=True, verbose=False, imgsz=640)):
            if len(r.boxes):
                k = int(r.boxes.conf.argmax())
                box[j, :4] = r.boxes.xyxy[k].cpu().numpy(); box[j, 4] = float(r.boxes.conf[k])
                kp[j] = r.keypoints.data[k].cpu().numpy()
        box4 = fill_boxes_in_group(box[:, :4])                      # cadangan hanya di dalam sequence ini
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
        frames = [cv2.imread(p) for p in paths]                      # semua 30 frame
        kp, box, box4, KP, SC, HB, PT, IO, HM = self.raw(frames)
        fp, b, fb = pose_group_features(kp, box, CLIP_LEN)
        fr, fg = rtmw_gaze_features(KP, SC, box4, HB, PT, IO, HM, CLIP_LEN)
        ff = flow_features(frames, KP, SC, HB, box4)                 # gerak DIS 60 dim, frame 0 = salinan frame 1
        f = np.concatenate([fp, fb, fr, fg, ff], 1).astype(np.float16)
        assert f.shape == (CLIP_LEN, IN_DIM), f.shape
        return f, b.astype(np.float32)

    @torch.no_grad()
    def predict(self, seq_dir):
        f, b = self.features(seq_dir)
        x = torch.from_numpy(f).float()[None].to(dev); bb = torch.from_numpy(b)[None].to(dev)
        p = float(np.mean([clip_prob(*m(x, bb)).item() for m in self.models]))
        if self.full: p = 0.5 * p + 0.5 * float(np.mean([clip_prob(*m(x, bb)).item() for m in self.full]))
        return p
