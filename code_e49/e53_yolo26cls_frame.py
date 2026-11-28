"""E53: klasifikasi PER FRAME dengan fine-tune YOLO26s-cls (pretrained ImageNet, AGPL-3.0) - ide user.
Label frame sama dengan E52: video normal -> 0; video cheat beranotasi: frame di dalam interval -> 1,
di luar interval -> diabaikan; video cheat tanpa anotasi -> diabaikan.
Split: GroupKFold per subjek (kolom fold videos.csv). OOF hanya dari train.
Sequence (30 frame) = cheat kalau >= k frame berprob >= 0,5; juga dibandingkan skor k-terbesar dan rata-rata.
Test: tiap frame diprediksi sendiri-sendiri oleh model tiap fold (tanpa info antar-sequence), disimpan per sequence.
Pakai: cd code_e49; ../.venv/Scripts/python.exe e53_yolo26cls_frame.py"""
import os, sys, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
import torchvision.transforms as T

ROOT = r'E:\Dataslayer2.0'
W, H = 320, 192
EPOCHS, BS, LR = 4, 64, 3e-4
SUB_NEG, SUB_POS = 4, 2          # ambil tiap frame ke-4 (normal) / ke-2 (positif) saat training


class Frames(torch.utils.data.Dataset):
    def __init__(self, paths, ys, train):
        self.p, self.y = paths, ys
        self.tf = T.Compose([T.RandomResizedCrop((H, W), scale=(0.8, 1.0), ratio=(1.6, 1.9)),
                             T.ColorJitter(0.3, 0.3, 0.2, 0.02), T.ToTensor()]) if train else \
                  T.Compose([T.Resize((H, W)), T.ToTensor()])

    def __len__(self): return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert('RGB')), np.float32(self.y[i])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        from ultralytics import YOLO
        m = YOLO(os.path.join(ROOT, 'models', 'pretrained', 'yolo26s-cls.pt')).model.float()
        self.body = nn.Sequential(*list(m.model)[:-1]); hd = m.model[-1]
        self.conv, self.pool = hd.conv, hd.pool
        self.drop, self.fc = nn.Dropout(0.3), nn.Linear(hd.linear.in_features, 1)
        for p in self.parameters(): p.requires_grad_(True)

    def forward(self, x): return self.fc(self.drop(self.pool(self.conv(self.body(x))).flatten(1)))[:, 0]


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(net, paths, dev):
    dl = torch.utils.data.DataLoader(Frames(paths, np.zeros(len(paths)), False), 128, num_workers=10)
    net.eval(); out = []
    for x, _ in dl:
        with torch.autocast('cuda', torch.float16): out.append(torch.sigmoid(net(x.to(dev, non_blocking=True)).float()).cpu())
    return torch.cat(out).numpy()


def main():
    os.chdir(os.path.join(ROOT, 'code_e49'))
    g = {'__file__': os.path.abspath('eval_e47.py')}; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0], g)
    c, yh, kh, f1_score, roc_auc_score = g['c'], g['yh'], g['kh'], g['f1_score'], g['roc_auc_score']
    dev = 'cuda'
    vo = pd.read_csv(os.path.join(ROOT, 'processed', 'feat_dinov2s', 'video_offsets.csv'))
    vd = pd.read_csv(os.path.join(ROOT, 'processed', 'videos.csv')).set_index('video_id')
    ivs = {}
    for ln in open(os.environ.get('IVFILE', os.path.join(ROOT, 'anotasi_teman', 'cheat_intervals_compact.txt'))):
        if ln.startswith('#') or not ln.strip(): continue
        v, _, _, s_ = ln.split(); ivs['s' + v] = [tuple(map(int, a.split('-'))) for a in s_.split(';')]
    N = vo.n_frame.sum()
    y = np.full(N, -1, np.int64); fold = np.zeros(N, int); pos_in_vid = np.zeros(N, int); paths = np.empty(N, object)
    for r in vo.itertuples():
        s = slice(r.offset, r.offset + r.n_frame); fold[s] = vd.fold[r.video_id]; pos_in_vid[s] = np.arange(r.n_frame)
        fd = vd.frame_dir[r.video_id]; paths[s] = [os.path.join(fd, f'{i:05d}.jpg') for i in range(r.n_frame)]
        if vd.label[r.video_id] == 0: y[s] = 0
        elif r.video_id in ivs:
            for a0, a1 in ivs[r.video_id]: y[r.offset + a0:r.offset + min(a1, r.n_frame - 1) + 1] = 1
    print('frame: normal', (y == 0).sum(), '| positif', (y == 1).sum(), '| diabaikan', (y < 0).sum(), flush=True)

    te_df = pd.read_csv(os.path.join(ROOT, 'processed', 'test.csv'))
    te_paths = [os.path.join(p, f'{i:02d}.jpg') for p in te_df.path for i in range(1, 31)]
    P = np.zeros(N, np.float32); PT = np.zeros((5, len(te_df), 30), np.float32)
    tag = 'e53_yolo26scls'
    for f in range(5):
        t0 = time.time(); seed_all(f)
        tr = np.where((fold != f) & (((y == 0) & (pos_in_vid % SUB_NEG == 0)) | ((y == 1) & (pos_in_vid % SUB_POS == 0))))[0]
        npos, nneg = (y[tr] == 1).sum(), (y[tr] == 0).sum()
        net = Net().to(dev)
        dl = torch.utils.data.DataLoader(Frames(paths[tr], y[tr], True), BS, shuffle=True, num_workers=10,
                                         drop_last=True, persistent_workers=True,
                                         generator=torch.Generator().manual_seed(f))
        opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(dl), pct_start=0.1)
        scaler = torch.amp.GradScaler(); pw = torch.tensor(nneg / max(1, npos), device=dev)
        for ep in range(EPOCHS):
            net.train(); tot = 0
            for x, yy in dl:
                with torch.autocast('cuda', torch.float16):
                    loss = nn.functional.binary_cross_entropy_with_logits(net(x.to(dev, non_blocking=True)).float(), yy.to(dev), pos_weight=pw)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                tot += loss.item()
            print(f'fold {f} ep {ep} loss {tot / len(dl):.4f} ({time.time() - t0:.0f}s)', flush=True)
        del dl
        te = np.where(fold == f)[0]; P[te] = predict(net, paths[te], dev)
        k = y[te] >= 0
        print(f'fold {f} AUC frame {roc_auc_score(y[te][k], P[te][k]):.3f} | n_train {len(tr)} (pos {npos}) | {time.time() - t0:.0f}s', flush=True)
        PT[f] = predict(net, te_paths, dev).reshape(len(te_df), 30)
        torch.save(net.state_dict(), os.path.join(ROOT, 'models', f'{tag}_fold{f}.pt'))
        np.save(os.path.join(ROOT, 'models', f'{tag}_oofframe.npy'), P); np.save(os.path.join(ROOT, 'models', f'{tag}_testframe.npy'), PT)
        del net; torch.cuda.empty_cache()

    off = vo.set_index('video_id').offset
    idx = np.stack([off[v] + c.start.values[i] + np.arange(30) for i, v in enumerate(c.video_id.values)])
    FP = P[idx]; srt = -np.sort(-FP, 1)
    print('\nE49 (pembanding): F1 A 0,797 | AUC A 0,878 ; E52 DINOv2 beku: F1 0,615-0,663')
    for kk in [1, 2, 3, 5, 10, 15]:
        cnt = (FP >= .5).sum(1) >= kk; sk = srt[:, kk - 1]
        print(f'>= {kk:2d} frame cheat: F1 A {f1_score(yh[kh], cnt[kh], average="macro"):.3f} | %pos normal {100 * cnt[kh & (yh == 0)].mean():.1f} | AUC skor k-terbesar {roc_auc_score(yh[kh], sk[kh]):.3f}')
    mean = FP.mean(1)
    print(f'rata-rata 30 frame: AUC A {roc_auc_score(yh[kh], mean[kh]):.3f} | F1 terbaik di ambang OOF {max(f1_score(yh[kh], mean[kh] >= t, average="macro") for t in np.arange(.1, .9, .05)):.3f}')


if __name__ == '__main__':
    main()
