"""E58: klasifikasi PER FRAME dengan alur DISESUAIKAN per model (permintaan user 24 Nov: jangan samakan alur; pakai resolusi/setelan di mana model itu kuat).
Beda dari E54: resolusi input mendekati resolusi pretraining tiap model (sumber frame 640x360 = resolusi asli test, tidak di-upscale),
augmentasi crop lebih ringan untuk detektor (scale 0,9-1,0) supaya tangan/benda kecil tidak terpotong, akumulasi gradien bila batch kecil,
anotasi 26 subjek (v2).
Label frame sama dengan E52: video normal -> 0; video cheat beranotasi: frame di dalam interval -> 1,
di luar interval -> diabaikan; video cheat tanpa anotasi -> diabaikan.
Split: GroupKFold per subjek (kolom fold videos.csv). OOF hanya dari train.
Sequence (30 frame) = cheat kalau >= k frame berprob >= 0,5; juga dibandingkan skor k-terbesar dan rata-rata.
Test: tiap frame diprediksi sendiri-sendiri oleh model tiap fold (tanpa info antar-sequence), disimpan per sequence.
Pakai: cd code_e49; ../.venv/Scripts/python.exe e58_frame_native.py <backbone>"""
import os, sys, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
import torchvision.transforms as T

ROOT = r'E:\Dataslayer2.0'
BB = sys.argv[1] if len(sys.argv) > 1 else 'dinov2s'
# Resolusi pretraining: YOLO26 deteksi 640 (cls 224, conv bebas ukuran, stride 32) | RF-DETR Small 512 (patch 16, kelipatan 32) | DEIM-S 640 | DETR R50 sisi pendek 800 | DINOv2 224->518 (patch 14)
#           (W,   H,   BS, akumulasi, LR backbone, normalisasi ImageNet, scale crop); head selalu LR 1e-3. bf16 + clip grad 1.0
SET = {'rfdetr': (640, 352, 16, 2, 2e-5, True, 0.9), 'deim': (640, 352, 32, 1, 2e-4, False, 0.9),
       'detr': (640, 360, 8, 4, 2e-5, True, 0.9), 'dinov2s': (448, 252, 32, 2, 2e-5, True, 0.8),
       'dinov2b_reg': (448, 252, 16, 4, 1e-5, True, 0.8),
       'yolo26': (640, 352, 32, 1, 3e-4, False, 0.9)}   # YOLO: input 0-1 tanpa normalisasi ImageNet (cara Ultralytics), 640 = resolusi asli YOLO
HEAD_LR = 1e-3
AMP = torch.bfloat16
W, H, BS, ACC, LR, NORM, SCALE = SET[BB]
EPOCHS = 4
NW = int(os.environ.get('NW', 5))
SUB_NEG, SUB_POS = 4, 2          # ambil tiap frame ke-4 (normal) / ke-2 (positif) saat training


NRM = [T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])] if NORM else []


class Frames(torch.utils.data.Dataset):
    def __init__(self, paths, ys, train):
        self.p, self.y = paths, ys
        self.tf = T.Compose([T.RandomResizedCrop((H, W), scale=(SCALE, 1.0), ratio=(1.6, 1.9)),
                             T.ColorJitter(0.3, 0.3, 0.2, 0.02), T.ToTensor()] + NRM) if train else \
                  T.Compose([T.Resize((H, W)), T.ToTensor()] + NRM)

    def __len__(self): return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert('RGB')), np.float32(self.y[i])


class Net(nn.Module):
    """Backbone pretrained (fine-tune penuh) + head Linear(->1). Detektor dipakai encoder-nya saja, tanpa kotak objek."""
    def __init__(self):
        super().__init__()
        if BB in ('dinov2s', 'dinov2b_reg'):
            import timm
            name = 'vit_small_patch14_dinov2.lvd142m' if BB == 'dinov2s' else 'vit_base_patch14_reg4_dinov2.lvd142m'
            self.m = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True)
            d = self.m.num_features
        elif BB == 'detr':
            from transformers import DetrModel
            self.m = DetrModel.from_pretrained(os.path.join(ROOT, 'models', 'pretrained', 'detr-resnet-50'))
            d = 2 * self.m.config.d_model
        elif BB == 'deim':
            self.m = load_hgnetv2(); d = 1024
        elif BB == 'rfdetr':
            self.m = load_rfdetr_backbone(); d = self.m.out_dim
        elif BB == 'yolo26':
            self.m = load_yolo26cls(); d = self.m.out_dim
        self.drop, self.fc = nn.Dropout(0.3), nn.Linear(d, 1)

    def feat(self, x):
        if BB == 'detr':
            o = self.m(pixel_values=x)
            return torch.cat([o.encoder_last_hidden_state.mean(1), o.last_hidden_state.mean(1)], 1)
        if BB == 'deim':
            return self.m(x)[-1].mean((2, 3))
        return self.m(x)

    def forward(self, x): return self.fc(self.drop(self.feat(x)))[:, 0]


def load_hgnetv2():
    """HGNetv2-B0 dari repo DEIM (external/DEIM, Apache-2.0), bobot backbone dari checkpoint DEIM-S COCO."""
    import types, importlib.util
    base = os.path.join(ROOT, 'external', 'DEIM', 'engine')
    for nm in ('engine', 'engine.backbone', 'engine.core'):
        sys.modules.setdefault(nm, types.ModuleType(nm))
    sys.modules['engine'].__path__ = [base]; sys.modules['engine.backbone'].__path__ = [os.path.join(base, 'backbone')]
    sys.modules['engine.core'].register = lambda *a, **k: (lambda c: c)
    for nm in ('common', 'hgnetv2'):
        sp = importlib.util.spec_from_file_location(f'engine.backbone.{nm}', os.path.join(base, 'backbone', f'{nm}.py'))
        mod = importlib.util.module_from_spec(sp); sys.modules[sp.name] = mod; sp.loader.exec_module(mod)
    net = mod.HGNetv2('B0', use_lab=True, return_idx=[1, 2, 3], freeze_at=-1, freeze_norm=False, pretrained=False)
    ck = torch.load(os.path.join(ROOT, 'models', 'pretrained', 'deim', 'deim_dfine_hgnetv2_s_coco_120e.pth'), map_location='cpu', weights_only=False)
    sd = ck.get('ema', {}).get('module') or ck['model']
    sd = {k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')}
    miss = net.load_state_dict(sd, strict=False); print('DEIM backbone: missing', len(miss.missing_keys), 'unexpected', len(miss.unexpected_keys), flush=True)
    return net


class YoloBody(nn.Module):
    """YOLO26s-cls (Ultralytics, AGPL-3.0, pretrained ImageNet): body + conv/pool head Classify, Linear ImageNet dibuang."""
    def __init__(self, m):
        super().__init__(); hd = m.model[-1]
        self.body, self.conv, self.pool, self.out_dim = nn.Sequential(*list(m.model)[:-1]), hd.conv, hd.pool, hd.linear.in_features

    def forward(self, x): return self.pool(self.conv(self.body(x))).flatten(1)


def load_yolo26cls():
    from ultralytics import YOLO
    m = YOLO(os.path.join(ROOT, 'models', 'pretrained', 'yolo26s-cls.pt')).model.float()
    net = YoloBody(m)
    for p in net.parameters(): p.requires_grad_(True)
    return net


class RFBackbone(nn.Module):
    """Encoder DINOv2-windowed + projector RF-DETR Small; fitur = rata-rata spasial layer encoder terakhir (384) + projector (256)."""
    def __init__(self, b0):
        super().__init__(); self.encoder, self.projector, self.out_dim = b0.encoder, b0.projector, 384 + 256

    def forward(self, x):
        raw = self.encoder(x); pr = self.projector(raw)
        return torch.cat([raw[-1].mean((2, 3)), pr[0].mean((2, 3))], 1)


def load_rfdetr_backbone():
    """RF-DETR Small COCO (Apache-2.0, repo.roboflow.com, MD5 fb37061c... sesuai library rfdetr 1.12.1)."""
    from rfdetr import RFDETRSmall
    r = RFDETRSmall(pretrain_weights=os.path.join(ROOT, 'models', 'pretrained', 'rfdetr', 'rf-detr-small-coco.pth'), device='cpu')
    return RFBackbone(r.model.model.backbone[0])


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(net, paths, dev):
    dl = torch.utils.data.DataLoader(Frames(paths, np.zeros(len(paths)), False), 32, num_workers=NW)
    net.eval(); out = []
    for x, _ in dl:
        with torch.autocast('cuda', AMP): out.append(torch.sigmoid(net(x.to(dev, non_blocking=True)).float()).cpu())
    return torch.cat(out).numpy()


def main():
    os.chdir(os.path.join(ROOT, 'code_e49'))
    g = {'__file__': os.path.abspath('eval_e47.py')}; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0], g)
    c, yh, kh, f1_score, roc_auc_score = g['c'], g['yh'], g['kh'], g['f1_score'], g['roc_auc_score']
    dev = 'cuda'
    vo = pd.read_csv(os.path.join(ROOT, 'processed', 'feat_dinov2s', 'video_offsets.csv'))
    vd = pd.read_csv(os.path.join(ROOT, 'processed', 'videos.csv')).set_index('video_id')
    ivs = {}
    for ln in open(os.environ.get('IVFILE', os.path.join(ROOT, 'anotasi_teman', 'cheat_intervals_compact_v2.txt'))):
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
    tag = f'e58_{BB}'
    F0 = int(os.environ.get('START_FOLD', 0))   # lanjut dari fold tertentu (fold sebelumnya dibaca dari file .npy)
    if F0:
        P = np.load(os.path.join(ROOT, 'models', f'{tag}_oofframe.npy')); PT = np.load(os.path.join(ROOT, 'models', f'{tag}_testframe.npy')); print('lanjut dari fold', F0, flush=True)
    for f in range(F0, 5):
        t0 = time.time(); seed_all(f)
        tr = np.where((fold != f) & (((y == 0) & (pos_in_vid % SUB_NEG == 0)) | ((y == 1) & (pos_in_vid % SUB_POS == 0))))[0]
        npos, nneg = (y[tr] == 1).sum(), (y[tr] == 0).sum()
        net = Net().to(dev)
        dl = torch.utils.data.DataLoader(Frames(paths[tr], y[tr], True), BS, shuffle=True, num_workers=NW,
                                         drop_last=True, persistent_workers=True,
                                         generator=torch.Generator().manual_seed(f))
        opt = torch.optim.AdamW([{'params': net.m.parameters(), 'lr': LR}, {'params': net.fc.parameters(), 'lr': HEAD_LR}], weight_decay=0.05)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, [LR, HEAD_LR], total_steps=EPOCHS * (len(dl) // ACC), pct_start=0.1)
        pw = torch.tensor(nneg / max(1, npos), device=dev)
        for ep in range(EPOCHS):
            net.train(); tot = 0
            opt.zero_grad(set_to_none=True)
            for it, (x, yy) in enumerate(dl):
                with torch.autocast('cuda', AMP):
                    loss = nn.functional.binary_cross_entropy_with_logits(net(x.to(dev, non_blocking=True)).float(), yy.to(dev), pos_weight=pw)
                (loss / ACC).backward(); tot += loss.item()
                if (it + 1) % ACC == 0:
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
                    if sch.last_epoch + 1 < sch.total_steps: sch.step()
            print(f'fold {f} ep {ep} loss {tot / len(dl):.4f} ({time.time() - t0:.0f}s)', flush=True)
        del dl, opt, sch; net.zero_grad(set_to_none=True); torch.cuda.empty_cache()   # buang state optimizer sebelum prediksi/fold berikutnya (VRAM 6 GB)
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
    print(f'\n[{BB} E58 {W}x{H}] E49 (pembanding): F1 A 0,797 | E53 YOLO26s-cls 0,589-0,624 | E52 DINOv2 beku 0,615-0,663')
    for kk in [1, 2, 3, 5, 10, 15]:
        cnt = (FP >= .5).sum(1) >= kk; sk = srt[:, kk - 1]
        print(f'>= {kk:2d} frame cheat: F1 A {f1_score(yh[kh], cnt[kh], average="macro"):.3f} | %pos normal {100 * cnt[kh & (yh == 0)].mean():.1f} | AUC skor k-terbesar {roc_auc_score(yh[kh], sk[kh]):.3f}')
    mean = FP.mean(1)
    print(f'rata-rata 30 frame: AUC A {roc_auc_score(yh[kh], mean[kh]):.3f} | F1 terbaik di ambang OOF {max(f1_score(yh[kh], mean[kh] >= t, average="macro") for t in np.arange(.1, .9, .05)):.3f}')


if __name__ == '__main__':
    main()
