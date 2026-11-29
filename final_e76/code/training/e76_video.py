"""E76: fine-tune end-to-end R(2+1)D-18 (pretrained Kinetics-400, torchvision) pada crop tangan/meja (e76_crops.py).
Label klip dari anotasi interval v2 tim: video normal -> 0; video cheat: porsi frame dalam interval >= 0,5 -> 1, <= 0,2 -> 0, sisanya diabaikan.
Kepala tambahan 8 perilaku (hanya klip berlabel pasti). Augmentasi: crop acak, flip, warna, grayscale, geser waktu.
argv: folds '0,1,2,3,4' atau 'full'. Prediksi test per sequence independen (rata-rata asli+flip)."""
import sys, os, time, math, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, r'E:\Dataslayer2.0'); from src.utils import PROCESSED_DIR, MODELS_DIR, set_seed
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
from sklearn.metrics import roc_auc_score

MODE = sys.argv[1] if len(sys.argv) > 1 else '0,1,2,3,4'
EP = int(os.environ.get('EP', 4)); BS = int(os.environ.get('BS', 12))
BENCH = int(os.environ.get('BENCH', 0)); SEED = int(os.environ.get('SEED', 42)); TAG = os.environ.get('TAG', 'e76_r21d')
dev = 'cuda'; T = 15   # 30 frame, stride 2
clips = pd.read_csv(PROCESSED_DIR / 'clips.csv')
off = pd.read_csv(PROCESSED_DIR / 'feat_dinov2s' / 'video_offsets.csv').set_index('video_id')
iv = {}
for ln in open(r'E:\Dataslayer2.0\anotasi_teman\cheat_intervals_compact_v2.txt'):
    if ln.startswith('#') or not ln.strip(): continue
    v, _, _, s = ln.split(); iv['s' + v] = [tuple(map(int, a.split('-'))) for a in s.split(';')]


def frac(r):
    if r.video_id not in iv: return np.nan
    return sum(max(0, min(r.start + 30, e + 1) - max(r.start, a)) for a, e in iv[r.video_id]) / 30


fr = np.array([frac(r) for r in clips.itertuples()])
lab = clips.label.values
y = np.full(len(clips), np.nan)
y[lab == 0] = 0.
ok = (lab == 1) & ~np.isnan(fr)
y[ok & (fr >= .5)] = 1.
y[ok & (fr <= .2)] = 0.
beh = np.where((lab == 0) | (y == 1), clips.behavior_idx.values, -1)
vst = clips.video_id.map(off.offset).values; vn = clips.video_id.map(off.n_frame).values
st0 = vst + clips.start.values
print(f'klip {len(clips)} | berlabel {np.isfinite(y).sum()} | cheat {np.nansum(y):.0f}', flush=True)
CROP = os.environ.get('CROP', 'crop76')   # E77: crop77 = kepala+bahu
TR = np.load(PROCESSED_DIR / CROP / 'train.npy', mmap_mode='r')
TE = np.load(PROCESSED_DIR / CROP / 'test.npy', mmap_mode='r')
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1) * 255   # CPU: worker DataLoader tidak boleh menyentuh CUDA
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1) * 255


class DS(torch.utils.data.Dataset):
    def __init__(s, idx): s.idx = idx
    def __len__(s): return len(s.idx)
    def __getitem__(s, i):
        j = s.idx[i]
        a = int(np.clip(st0[j] + np.random.randint(-6, 7), vst[j], vst[j] + vn[j] - 30)); o = np.random.randint(2)
        x = np.ascontiguousarray(TR[a + o:a + 30:2][:T])
        return torch.from_numpy(x), np.float32(np.nan_to_num(y[j], nan=-1)), np.int64(beh[j])


def prep(x, train):
    x = x.to(dev, non_blocking=True).permute(0, 4, 1, 2, 3).float()      # B,3,T,H,W
    B = x.shape[0]
    if train:
        s = torch.empty(B, device=dev).uniform_(100 / 128, 1.)                 # skala crop acak (sama untuk semua frame satu klip)
        tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - s); ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - s)
        th = torch.zeros(B, 2, 3, device=dev); th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, 0, 2] = tx; th[:, 1, 2] = ty
        th = th.repeat_interleave(T, 0)
        xf = x.permute(0, 2, 1, 3, 4).reshape(B * T, 3, 128, 128)
        xf = Fn.grid_sample(xf, Fn.affine_grid(th, (B * T, 3, 112, 112), align_corners=False), align_corners=False)
        x = xf.view(B, T, 3, 112, 112).permute(0, 2, 1, 3, 4).contiguous()
        fl = torch.rand(B, device=dev) < .5; x[fl] = x[fl].flip(-1)
        g = (torch.rand(B, 1, 1, 1, 1, device=dev) < .2).float(); x = g * x.mean(1, keepdim=True).expand_as(x) + (1 - g) * x
        br = 1 + .4 * (torch.rand(B, 1, 1, 1, 1, device=dev) - .5); ct = 1 + .4 * (torch.rand(B, 1, 1, 1, 1, device=dev) - .5)
        m = x.mean((1, 2, 3, 4), keepdim=True); x = ((x - m) * ct + m) * br
        x = x + 20 * (torch.rand(B, 3, 1, 1, 1, device=dev) - .5)
    else:
        x = x[..., 8:120, 8:120]
    return (x.clamp(0, 255) - MEAN.to(dev)) / STD.to(dev)


def model():
    m = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1); m.fc = nn.Identity()
    m.head = nn.Sequential(nn.Dropout(.5), nn.Linear(512, 9)); return m.to(dev)


def fwd(m, x): return m.head(m(x))


def predict(m, src_idx, from_test=False):
    m.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for k in range(0, len(src_idx), 32):
            ii = src_idx[k:k + 32]
            if from_test: x = torch.from_numpy(np.stack([TE[i * 30:i * 30 + 30:2][:T] for i in ii]))
            else: x = torch.from_numpy(np.stack([TR[st0[i]:st0[i] + 30:2][:T] for i in ii]))
            x = prep(x, False)
            p = (torch.sigmoid(fwd(m, x)[:, 0].float()) + torch.sigmoid(fwd(m, x.flip(-1))[:, 0].float())) / 2
            out.append(p.cpu().numpy())
    return np.concatenate(out)


def train(tr_idx):
    set_seed(SEED); m = model(); torch.backends.cudnn.benchmark = True
    bb = [p for n, p in m.named_parameters() if not n.startswith('head')]
    opt = torch.optim.AdamW([{'params': bb, 'lr': 1e-4}, {'params': m.head.parameters(), 'lr': 1e-3}], weight_decay=1e-2)
    tr_idx = tr_idx[np.isfinite(y[tr_idx])]
    dl = torch.utils.data.DataLoader(DS(tr_idx), batch_size=BS, shuffle=True, num_workers=4, drop_last=True, persistent_workers=True, pin_memory=True)
    tot = EP * len(dl)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 200) * .5 * (1 + math.cos(math.pi * s / tot)))
    scaler = torch.amp.GradScaler(); t0 = time.time(); step = 0
    for ep in range(EP):
        m.train(); L = 0
        for x, yy, bh in dl:
            x = prep(x, True); yy = yy.to(dev); bh = bh.to(dev)
            with torch.autocast('cuda', dtype=torch.float16):
                o = fwd(m, x).float()
            loss = Fn.binary_cross_entropy_with_logits(o[:, 0], yy)
            if (bh >= 0).any(): loss = loss + .3 * Fn.cross_entropy(o[:, 1:], bh, ignore_index=-1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            L += loss.item(); step += 1
            if BENCH and step == BENCH:
                print(f'bench {BENCH} step x {BS}: {time.time()-t0:.1f}s, per epoch ~{(time.time()-t0)/BENCH*len(dl)/60:.1f} mnt, VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB', flush=True)
                sys.exit()
        print(f'  ep {ep} loss {L/len(dl):.4f} | {time.time()-t0:.0f}s', flush=True)
    return m


if __name__ == '__main__':
    os.makedirs(MODELS_DIR / f'{TAG}_weights', exist_ok=True); allidx = np.arange(len(clips)); ti = np.arange(1515)
    if MODE == 'full':
        m = train(allidx); torch.save(m.state_dict(), MODELS_DIR / f'{TAG}_weights' / f'full_seed{SEED}.pt')
        np.save(MODELS_DIR / f'{TAG}_full_testseed.npy', predict(m, ti, True)[None]); print('full selesai', flush=True)
    else:
        fo = clips.fold.values; po = MODELS_DIR / f'{TAG}_oof_parts.npz'
        P = dict(np.load(po)) if po.exists() else {}
        for f in map(int, MODE.split(',')):
            if f'oof{f}' in P: continue
            print(f'fold {f}', flush=True); m = train(allidx[fo != f])
            torch.save(m.state_dict(), MODELS_DIR / f'{TAG}_weights' / f'fold{f}_seed{SEED}.pt')
            P[f'oof{f}'] = predict(m, allidx[fo == f]); P[f'test{f}'] = predict(m, ti, True); np.savez(po, **P)
            yt = y[fo == f]; k = np.isfinite(yt)
            print(f'  fold {f} AUC klip (label v2) {roc_auc_score(yt[k], P[f"oof{f}"][k]):.4f}', flush=True)
        if all(f'oof{f}' in P for f in range(5)):
            O = np.zeros(len(clips), np.float32)
            for f in range(5): O[fo == f] = P[f'oof{f}']
            np.save(MODELS_DIR / f'{TAG}_oofseed.npy', O[None])
            np.save(MODELS_DIR / f'{TAG}_testseed.npy', np.mean([P[f'test{f}'] for f in range(5)], 0)[None]); print('5 fold selesai', flush=True)
