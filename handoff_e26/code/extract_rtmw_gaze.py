"""E24: ekstraksi RTMW (133 titik: badan, wajah, jari) + Gaze-LLE (titik pandang) untuk frame yang sama dengan pose YOLO
(train & test, tiap 2 frame). Hasil mentah: processed/rtmw_gaze_{split}_raw.npz.
Kotak orang = kotak YOLO yang sudah ada. Kotak kepala untuk Gaze-LLE = dari 68 titik wajah RTMW.
argumen: split (train|test)"""
import torch, onnxruntime as ort
ort.preload_dlls()
import sys, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get('GAZELLE_REPO', 'third_party/gazelle'))
from glob import glob
from pathlib import Path
import numpy as np, pandas as pd, cv2
from torch.utils.data import Dataset, DataLoader
from rtmlib import RTMPose
from gazelle.model import get_gazelle_model
from src.utils import PROCESSED_DIR, MODELS_DIR, CLIP_LEN

class DS(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = cv2.imread(self.paths[i])
        return img, cv2.resize(img, (448, 448), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].copy(), i


def coll(b):
    a, g, i = zip(*b); return list(a), torch.from_numpy(np.stack(g)), np.array(i)



def main():
    SPLIT = sys.argv[1]; ST = 2; BS = 32
    torch.manual_seed(0)
    if SPLIT == 'train':
        v = pd.read_csv(PROCESSED_DIR / 'videos.csv')
        paths = [f'{r.frame_dir}\\{t:05d}.jpg' for r in v.itertuples() for t in range(0, r.n_frame, ST)]
    else:
        te = pd.read_csv(PROCESSED_DIR / 'test.csv')
        tp = [sorted(glob(str(Path(p) / '*.jpg'))) for p in te.path]
        paths = [p[t] for p in tp for t in range(0, CLIP_LEN, ST)]
    box = np.load(PROCESSED_DIR / f'pose_{SPLIT}_raw.npz')['box'][:, :4]
    assert len(box) == len(paths), (len(box), len(paths))
    N = len(paths); print(SPLIT, N, 'frame', flush=True)

    # kotak orang yang hilang (tidak terdeteksi) -> pakai kotak valid terdekat sebelumnya, atau seluruh gambar
    # HANDOFF CHANGE: fallback now restricted to each group (train video / test sequence).
    # The original run filled across groups; it had 0 missing boxes on sampled frames in both splits, so outputs are identical.
    from e26_features import fill_boxes_in_group
    if SPLIT == 'train': lens = [len(range(0, n, ST)) for n in v.n_frame]
    else: lens = [len(range(0, CLIP_LEN, ST))] * len(tp)
    pos = 0
    for m in lens: box[pos:pos + m] = fill_boxes_in_group(box[pos:pos + m]); pos += m

    rtmw = RTMPose(str(MODELS_DIR / 'pretrained/rtmw_x/end2end.onnx'), model_input_size=(288, 384), backend='onnxruntime', device='cuda')
    gz, _ = get_gazelle_model('gazelle_dinov2_vitb14_inout')
    gz.load_gazelle_state_dict(torch.load(MODELS_DIR / 'pretrained/gazelle_dinov2_vitb14_inout.pt', map_location='cpu', weights_only=True))
    gz.eval().cuda()
    MEAN = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)


    KP = np.zeros((N, 133, 2), np.float16); SC = np.zeros((N, 133), np.float16)
    HB = np.zeros((N, 4), np.float16); HM = np.zeros((N, 16, 16), np.float16); PT = np.zeros((N, 2), np.float16); IO = np.zeros(N, np.float16)
    t0 = time.time()
    for step, (imgs, g448, idx) in enumerate(DataLoader(DS(paths), BS, shuffle=False, num_workers=4, collate_fn=coll)):
        hbs = []
        for img, i in zip(imgs, idx):
            kp, sc = rtmw(img, bboxes=[box[i].tolist()]); kp, sc = kp[0], sc[0]
            KP[i], SC[i] = kp, sc
            face, fs = kp[23:91], sc[23:91]
            good = fs > np.median(fs) * 0.5
            f = face[good] if good.sum() >= 10 else kp[:5]                 # cadangan: hidung, mata, telinga
            x0, y0 = f.min(0); x1, y1 = f.max(0); pad = 0.35 * max(x1 - x0, y1 - y0, 8)
            hb = np.clip([(x0 - pad) / 640, (y0 - pad * 1.3) / 360, (x1 + pad) / 640, (y1 + pad * 0.7) / 360], 0, 1)
            HB[i] = hb; hbs.append([tuple(hb.tolist())])
        x = g448.cuda().permute(0, 3, 1, 2).float().div(255).sub(MEAN).div(STD)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = gz({'images': x, 'bboxes': hbs})
        hm = torch.stack([h[0] for h in o['heatmap']]).float()             # (B, 64, 64)
        a = hm.flatten(1).argmax(1)
        PT[idx] = torch.stack([(a % 64).float() / 64, (a // 64).float() / 64], 1).cpu().numpy()
        HM[idx] = torch.nn.functional.avg_pool2d(hm[:, None], 4)[:, 0].cpu().numpy()
        IO[idx] = torch.stack([io[0] for io in o['inout']]).float().cpu().numpy()
        if step % 100 == 0:
            el = time.time() - t0; done = (step + 1) * BS
            print(f'  {done}/{N} | {el / 60:.1f} mnt | sisa ±{el / done * (N - done) / 60:.0f} mnt', flush=True)
    np.savez(PROCESSED_DIR / f'rtmw_gaze_{SPLIT}_raw.npz', kp=KP, sc=SC, head_box=HB, heatmap16=HM, gaze_pt=PT, inout=IO)
    print('selesai', SPLIT, f'{(time.time() - t0) / 60:.1f} mnt', flush=True)


if __name__ == '__main__':
    main()
