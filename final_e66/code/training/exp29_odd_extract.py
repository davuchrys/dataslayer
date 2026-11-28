"""E29 (varian B): ekstraksi frame GANJIL (YOLO pose -> RTMW -> Gaze-LLE), lalu digabung dengan frame genap yang sudah ada
=> pose/rtmw/gaze untuk SEMUA frame: processed/pose_{split}_raw_s1.npz, processed/rtmw_gaze_{split}_raw_s1.npz.
Kotak orang yang hilang diisi dari frame terdekat DI DALAM sequence/video yang sama (tidak lintas sequence).
argumen: split (train|test)"""
import torch, onnxruntime as ort
ort.preload_dlls()
import sys, time
sys.path.append(r'E:\Dataslayer2.0'); sys.path.insert(0, r'E:\Dataslayer2.0\third_party\gazelle')
sys.path.append(r'C:\Users\Davu\AppData\Local\Temp\claude\b1957e36ff7979ca\34bb5d7b-50d8-442c-9c18-1207df21f71f\scratchpad')
from glob import glob
from pathlib import Path
import numpy as np, pandas as pd, cv2
from torch.utils.data import DataLoader
from ultralytics import YOLO
from rtmlib import RTMPose
from gazelle.model import get_gazelle_model
from src.utils import PROCESSED_DIR, MODELS_DIR, CLIP_LEN
from src.pose_utils import ImageDataset, collate_list, extract_pose
from exp24_extract_rtmw_gaze import DS, coll


def fill_box(box, lengths):
    box = box.copy(); pos = 0
    for m in lengths:
        g = box[pos:pos + m]; last = None
        for i in list(range(m)) + list(range(m - 1, -1, -1)):          # maju lalu mundur, di dalam grup
            if np.isnan(g[i, 0]):
                if last is not None: g[i] = g[last]
            else: last = i
        g[np.isnan(g[:, 0])] = [0, 0, 640, 360, 0]
        pos += m
    return box


def main():
    SPLIT = sys.argv[1]; BS = 32
    torch.manual_seed(0)
    if SPLIT == 'train':
        v = pd.read_csv(PROCESSED_DIR / 'videos.csv'); n_out = v.n_frame.values
        paths = [f'{r.frame_dir}\{t:05d}.jpg' for r in v.itertuples() for t in range(1, r.n_frame, 2)]
    else:
        te = pd.read_csv(PROCESSED_DIR / 'test.csv'); n_out = np.full(len(te), CLIP_LEN)
        tp = [sorted(glob(str(Path(p) / '*.jpg'))) for p in te.path]; assert all(len(p) == CLIP_LEN for p in tp)
        paths = [p[t] for p in tp for t in range(1, CLIP_LEN, 2)]
    lengths = [len(range(1, n, 2)) for n in n_out]; N = len(paths); assert sum(lengths) == N
    print(SPLIT, N, 'frame ganjil', flush=True); t0 = time.time()

    # 1) YOLO pose (setelan sama dengan notebook 06)
    yolo = YOLO(str(MODELS_DIR / 'yolo11s-pose.pt'))
    loader = DataLoader(ImageDataset(paths), batch_size=64, num_workers=3, collate_fn=collate_list)
    kp_y, box_y = extract_pose(yolo, loader, N, log_every=500)
    np.savez(PROCESSED_DIR / f'pose_{SPLIT}_odd.npz', kp=kp_y, box=box_y)
    print(f'YOLO selesai {(time.time() - t0) / 60:.1f} mnt | terdeteksi {np.mean(~np.isnan(box_y[:, 0])):.2%}', flush=True)
    del yolo; torch.cuda.empty_cache()
    box = fill_box(box_y, lengths)[:, :4]

    # 2) RTMW + Gaze-LLE (setelan sama dengan exp24)
    rtmw = RTMPose(str(MODELS_DIR / 'pretrained/rtmw_x/end2end.onnx'), model_input_size=(288, 384), backend='onnxruntime', device='cuda')
    gz, _ = get_gazelle_model('gazelle_dinov2_vitb14_inout')
    gz.load_gazelle_state_dict(torch.load(MODELS_DIR / 'pretrained/gazelle_dinov2_vitb14_inout.pt', map_location='cpu', weights_only=True))
    gz.eval().cuda()
    MEAN = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)
    KP = np.zeros((N, 133, 2), np.float16); SC = np.zeros((N, 133), np.float16)
    HB = np.zeros((N, 4), np.float16); HM = np.zeros((N, 16, 16), np.float16); PT = np.zeros((N, 2), np.float16); IO = np.zeros(N, np.float16)
    t1 = time.time()
    for step, (imgs, g448, idx) in enumerate(DataLoader(DS(paths), BS, shuffle=False, num_workers=4, collate_fn=coll)):
        hbs = []
        for img, i in zip(imgs, idx):
            k, s = rtmw(img, bboxes=[box[i].tolist()]); k, s = k[0], s[0]
            KP[i], SC[i] = k, s
            face, fs = k[23:91], s[23:91]; good = fs > np.median(fs) * 0.5
            f = face[good] if good.sum() >= 10 else k[:5]
            x0, y0 = f.min(0); x1, y1 = f.max(0); pad = 0.35 * max(x1 - x0, y1 - y0, 8)
            hb = np.clip([(x0 - pad) / 640, (y0 - pad * 1.3) / 360, (x1 + pad) / 640, (y1 + pad * 0.7) / 360], 0, 1)
            HB[i] = hb; hbs.append([tuple(hb.tolist())])
        x = g448.cuda().permute(0, 3, 1, 2).float().div(255).sub(MEAN).div(STD)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = gz({'images': x, 'bboxes': hbs})
        hm = torch.stack([h[0] for h in o['heatmap']]).float(); a = hm.flatten(1).argmax(1)
        PT[idx] = torch.stack([(a % 64).float() / 64, (a // 64).float() / 64], 1).cpu().numpy()
        HM[idx] = torch.nn.functional.avg_pool2d(hm[:, None], 4)[:, 0].cpu().numpy()
        IO[idx] = torch.stack([io[0] for io in o['inout']]).float().cpu().numpy()
        if step % 300 == 0:
            el = time.time() - t1; done = (step + 1) * BS
            print(f'  rtmw/gaze {done}/{N} | {el / 60:.1f} mnt | sisa ±{el / done * (N - done) / 60:.0f} mnt', flush=True)
    np.savez(PROCESSED_DIR / f'rtmw_gaze_{SPLIT}_odd.npz', kp=KP, sc=SC, head_box=HB, heatmap16=HM, gaze_pt=PT, inout=IO)

    # 3) gabung genap (lama) + ganjil (baru) -> semua frame
    def merge(ev, od, keys):
        out = {}; 
        for k in keys:
            e, o = ev[k], od[k]; full = np.zeros((sum(n_out),) + e.shape[1:], e.dtype); pe = po = pf = 0
            for n in n_out:
                ne, no = len(range(0, n, 2)), len(range(1, n, 2))
                full[pf:pf + n:2] = e[pe:pe + ne]; full[pf + 1:pf + n:2] = o[po:po + no]
                pe += ne; po += no; pf += n
            out[k] = full
        return out
    ev = np.load(PROCESSED_DIR / f'pose_{SPLIT}_raw.npz')
    np.savez(PROCESSED_DIR / f'pose_{SPLIT}_raw_s1.npz', **merge(ev, {'kp': kp_y, 'box': box_y}, ['kp', 'box']))
    ev = np.load(PROCESSED_DIR / f'rtmw_gaze_{SPLIT}_raw.npz'); od = np.load(PROCESSED_DIR / f'rtmw_gaze_{SPLIT}_odd.npz')
    np.savez(PROCESSED_DIR / f'rtmw_gaze_{SPLIT}_raw_s1.npz', **merge(ev, od, list(ev.keys())))
    print('selesai', SPLIT, f'{(time.time() - t0) / 60:.1f} mnt', flush=True)


if __name__ == '__main__':
    main()
