"""Pipeline final E76 untuk SATU sequence test: cabang conv E66 (fitur geometri+gerak, 75 fold + 15 full)
dan cabang R(2+1)D crop tangan (e76_hand.py). Keduanya memakai keypoint RTMW dari sequence yang sama; tidak ada info antar-sequence."""
import numpy as np, cv2, torch
from glob import glob
from pathlib import Path
from e49_pipeline import E49Predictor, clip_prob, CLIP_LEN, IN_DIM
from e34_features import pose_group_features, rtmw_gaze_features
from e49_flow import flow_features
from e76_hand import HandR21D, seq_crops


class E76Predictor(E49Predictor):
    def __init__(self, weights_dir, pretrained_dir, gazelle_repo, full_dir, hand_dirs):
        super().__init__(weights_dir, pretrained_dir, gazelle_repo, full_dir=full_dir)
        self.hand = HandR21D(hand_dirs)

    @torch.no_grad()
    def predict2(self, seq_dir):
        """-> (prob conv E66, prob R(2+1)D tangan) untuk satu sequence."""
        paths = sorted(glob(str(Path(seq_dir) / '*.jpg'))); assert len(paths) == CLIP_LEN, (seq_dir, len(paths))
        frames = [cv2.imread(p) for p in paths]
        kp, box, box4, KP, SC, HB, PT, IO, HM = self.raw(frames)
        fp, b, fb = pose_group_features(kp, box, CLIP_LEN)
        fr, fg = rtmw_gaze_features(KP, SC, box4, HB, PT, IO, HM, CLIP_LEN)
        ff = flow_features(frames, KP, SC, HB, box4)
        f = np.concatenate([fp, fb, fr, fg, ff], 1).astype(np.float16); assert f.shape == (CLIP_LEN, IN_DIM)
        x = torch.from_numpy(f).float()[None].to('cuda'); bb = torch.from_numpy(b.astype(np.float32))[None].to('cuda')
        pc = float(np.mean([clip_prob(*m(x, bb)).item() for m in self.models]))
        pc = 0.5 * pc + 0.5 * float(np.mean([clip_prob(*m(x, bb)).item() for m in self.full]))
        ph = self.hand.predict(seq_crops(frames, KP, SC))
        return pc, ph
