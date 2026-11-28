"""E33: skrining arsitektur/training di atas fitur E26 (pose+body+rtmw+gaze), label video MIL (sama dgn E26).
Opsi (JSON argv[1], default = E26 persis):
  noise   : sigma noise gaussian (x std fitur train) saat training
  tscale  : time-warp, panjang jendela acak [30*(1-t), 30*(1+t)] di-resample ke 30 frame
  gdrop   : peluang mengganti 1 kelompok fitur (pose/body/rtmw/gaze) dengan rata-rata train (modality dropout)
  ema     : decay EMA bobot (0 = mati)
  inst    : 1 = loss cheat per klip top-r (bukan rata-rata logit)
  kind    : conv | tcn (dilated multi-skala) | tf (transformer 2 lapis)
  seed0/nseed : seed
Prediksi tetap per sequence secara independen."""
import sys, os, time, json, copy
sys.path.append(r'E:\Dataslayer2.0')
import numpy as np, pandas as pd, torch, torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from src.utils import *
from src.seq_utils import FeatStore, SeqNet, box_features

dev = os.environ.get('DEV', 'cuda'); FRAC, W_BEH = 0.3, 1.0
import os
SFX = os.environ.get('SFX', '')                       # '_s1' = fitur dari semua 30 frame (FAQ #66)
FEATS = os.environ['FEATS'].split(',') if os.environ.get('FEATS') else [f + SFX for f in ['feat_pose', 'feat_body', 'feat_rtmw', 'feat_gaze']]
SAVE = os.environ.get('SAVE')                         # folder untuk menyimpan bobot .pt per (seed, fold)
CFG = dict(kind='conv', hid=128, drop=0.3, use_box=True, lr=1e-3, wd=1e-2, epochs=20, n_vid=32, K=8, steps=60,
           noise=0.0, tscale=0.0, gdrop=0.0, ema=0.0, inst=0, seed0=None, nseed=3, seeds=None, motion=0, pbs=2048, tag='', cam='', notest=0, aug=0, subj=None, adv=0.0, boxaug=0, bgneg=0.0, sdrop=0.0, bgk=0, hn=0.0, rank=0.0, rtfm=0.0, rtm=1.0, smooth=0.0, sparse=0.0, ivl=0.0, ivbeh=0, ivpos=0, ivpad=0, ivthr=0.5, ms=0.0, msa=0.1, msl='', scl=0.0, sct=0.1, full=0)
OVR = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
CFG.update(OVR)
videos = pd.read_csv(PROCESSED_DIR / 'videos.csv').merge(pd.read_csv(PROCESSED_DIR / 'feat_dinov2s' / 'video_offsets.csv')[['video_id', 'offset']], on='video_id')
clips = pd.read_csv(PROCESSED_DIR / 'clips.csv')
store = FeatStore([PROCESSED_DIR / f for f in FEATS], box_dir=PROCESSED_DIR / ('feat_pose' + SFX), device=dev)
off_map = videos.set_index('video_id').offset
FSTD = store.F.float().std(0); FMEAN = store.F.float().mean(0)
GROUPS = [(0, 49), (49, 63), (63, 86), (86, 97)] if not os.environ.get('FEATS') else []
AR = torch.arange(CLIP_LEN, device=dev)
FLOWD = int(os.environ.get('FLOWD', 0))   # E45: D dimensi terakhir = flow; frame pertama klip = salinan frame kedua (sama dengan test)


TAYLOR = int(os.environ.get('TAYLOR', 0))  # E47: tambah selisih fitur flow antar-frame (Taylor orde 2 = percepatan)
# E48: anotasi interval manual teman (awal+akhir aksi cheat, per video) -> porsi frame klip yang ada di dalam interval
IVF = {}
for _ln in open(os.environ.get('IVFILE', r'E:\Dataslayer2.0\anotasi_teman\cheat_intervals_compact.txt')):   # E51: IVFILE = versi anotasi lain
    if _ln.startswith('#') or not _ln.strip(): continue
    _v, _, _, _s = _ln.split(); _n = int(videos.set_index('video_id').n_frame['s' + _v]); _cv = np.zeros(_n + 1)
    for _a in _s.split(';'):
        _a0, _a1 = map(int, _a.split('-')); _cv[max(0, _a0 - CFG['ivpad']):min(_a1 + CFG['ivpad'], _n - 1) + 1] = 1   # E50: ivpad = perlebar interval (frame), FAQ #63.2/#72.3
    IVF['s' + _v] = np.convolve(_cv[:_n], np.ones(CLIP_LEN) / CLIP_LEN, 'valid')   # indeks = frame awal klip


def fixflow(x):
    if FLOWD:
        x[:, 0, -FLOWD:] = x[:, 1, -FLOWD:]
        if TAYLOR:
            d = x[:, 1:, -FLOWD:] - x[:, :-1, -FLOWD:]; d = torch.cat([d[:, 1:2], d], 1); d[:, 1] = d[:, 2]   # frame 0-1 tanpa info valid -> salin frame 2
            x = torch.cat([x, d], -1)
    return x


from exp36_models import GCNNet, HMNet
from exp39_aug import kp_aug


def motion(x):
    """Selisih antar-frame DI DALAM klip 30 frame (frame pertama = 0)."""
    d = torch.zeros_like(x); d[:, 1:] = x[:, 1:] - x[:, :-1]
    return d if CFG['motion'] == 1 else torch.cat([x, d], -1)


def make_model():
    if CFG['kind'] == 'gcn': return GCNNet(CFG['drop'])
    if CFG['kind'] == 'hm': return HMNet(CFG['drop'])
    m = TempNet((store.dim + (FLOWD if TAYLOR else 0)) * (2 if CFG['motion'] == 2 else 1), CFG['kind'], CFG['hid'], CFG['drop'], use_box=CFG['use_box'])
    if CFG['adv']:   # E40: kepala adversarial (gradient reversal) untuk kamera & subjek -> fitur tidak membawa identitas setup/orang
        m.adv_cam = nn.Linear(2 * CFG['hid'], 2); m.adv_sub = nn.Linear(2 * CFG['hid'], 27)
    if CFG['scl'] > 0:   # E64: kepala proyeksi kontrastif (hanya dipakai di loss, tidak dipakai saat prediksi)
        m.proj_c = nn.Sequential(nn.Linear(2 * CFG['hid'], 128), nn.GELU(), nn.Linear(128, 64))
    return m


def mixstyle(h, training):
    """E63 MixStyle (Zhou dkk. ICLR 2021) pada sumbu waktu: rata-rata & std temporal per channel tiap klip
    dicampur dengan klip lain di batch (video lain) -> 'gaya' khas subjek/kamera diacak, pola gerak tetap.
    Hanya saat training; saat inferensi tidak berbuat apa-apa."""
    if not training or CFG['ms'] <= 0 or torch.rand(1).item() > CFG['ms']: return h
    B = h.shape[0]
    mu = h.mean(1, keepdim=True); sig = (h.var(1, keepdim=True) + 1e-6).sqrt()
    hn = (h - mu.detach()) / sig.detach()
    lam = torch.distributions.Beta(CFG['msa'], CFG['msa']).sample((B, 1, 1)).to(h.device)
    perm = torch.randperm(B, device=h.device)
    mu2 = lam * mu + (1 - lam) * mu[perm]; sig2 = lam * sig + (1 - lam) * sig[perm]
    return hn * sig2.detach() + mu2.detach()


def supcon(z, lab, sub, T):
    """Supervised contrastive (Khosla 2020). Positif = perilaku sama & subjek beda (bukan klip dari orang yang sama),
    jadi model tidak bisa menyatukan klip lewat identitas orang. Pasangan sulit (mis. Peeking vs Looking_Around) otomatis jadi negatif."""
    n = len(z)
    if n < 4: return z.sum() * 0
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    s = (z @ z.T / T).masked_fill(eye, -1e4)
    pos = (lab[:, None] == lab[None]) & (sub[:, None] != sub[None])
    neg_same_sub = (lab[:, None] == lab[None]) & (sub[:, None] == sub[None]) & ~eye   # klip sama orang & perilaku: dikeluarkan dari penyebut
    s = s.masked_fill(neg_same_sub, -1e4)
    logp = s - s.logsumexp(1, keepdim=True); cnt = pos.sum(1); m = cnt > 0
    if not m.any(): return z.sum() * 0
    return -((logp * pos).sum(1)[m] / cnt[m]).mean()


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -g


class TempNet(SeqNet):
    """SeqNet dengan blok temporal alternatif; input & kepala sama."""
    def __init__(self, in_dim, kind, hid, drop, use_box=True):
        super().__init__(in_dim, 'conv', hid, drop, use_box=use_box)
        d = hid + (16 if use_box else 0); self.k2 = kind
        if kind == 'tcn':
            self.br = nn.ModuleList([nn.Sequential(nn.Conv1d(d, hid // 2, 3, padding=dl, dilation=dl), nn.GELU()) for dl in (1, 2, 4, 8)])
            self.mix = nn.Sequential(nn.Dropout(drop), nn.Conv1d(2 * hid, hid, 1), nn.GELU())
        elif kind == 'tf':
            self.proj = nn.Linear(d, hid); self.pos = nn.Parameter(torch.zeros(1, CLIP_LEN, hid))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(hid, 4, 2 * hid, drop, batch_first=True, activation='gelu', norm_first=True), 2)

    def forward(self, x, b):
        if self.k2 == 'conv':
            h = self.inp(x)
            if CFG['msl'] == 'inp': h = mixstyle(h, self.training)
            if self.use_box: h = torch.cat([h, self.box(box_features(b))], -1)
            h = self.temporal(h.transpose(1, 2)).transpose(1, 2)
            if CFG['msl'] == 'tmp': h = mixstyle(h, self.training)
            z = self.drop(torch.cat([h.mean(1), h.amax(1)], -1)); self.z = z
            return self.head_bin(z), self.head_beh(z)
        h = self.inp(x)
        if self.use_box: h = torch.cat([h, self.box(box_features(b))], -1)
        if self.k2 == 'tcn':
            t = h.transpose(1, 2); h = self.mix(torch.cat([br(t) for br in self.br], 1)).transpose(1, 2)
        else:
            h = self.enc(self.proj(h) + self.pos)
        z = self.drop(torch.cat([h.mean(1), h.amax(1)], -1))
        return self.head_bin(z), self.head_beh(z)


def clip_prob(lb, lh):
    lb, lh = lb.float(), lh.float()
    return 0.5 * torch.sigmoid(lb[:, 1] - lb[:, 0]) + 0.5 * lh.softmax(1)[:, 4:].sum(1)


@torch.no_grad()
def predict(model, x, b, bs=None):
    model.eval(); bs = bs or CFG['pbs']; out = []
    for i in range(0, len(x), bs):
        xi = fixflow(x[i:i + bs].float())
        if CFG['motion']: xi = motion(xi)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=CFG['kind'] in ('hm', 'gcn')):
            out.append(clip_prob(*model(xi, b[i:i + bs])))
    return torch.cat(out).float().cpu().numpy()


def get_train(off, nfr, st, rng):
    """off/nfr/st: (nv, K) offset video, n_frame, titik awal klip 30 frame."""
    if CFG['tscale'] > 0:
        t = CFG['tscale']; L = np.round(CLIP_LEN * (1 + rng.uniform(-t, t, st.shape))).astype(int)
        L = np.clip(np.minimum(L, nfr), 2, None); s = np.minimum(st, nfr - L)
        idx = s[..., None] + np.round(np.linspace(0, 1, CLIP_LEN)[None, None] * (L[..., None] - 1)).astype(int)
        idx = torch.as_tensor((off[..., None] + idx).reshape(-1, CLIP_LEN), device=dev)
    else:
        idx = torch.as_tensor((off + st).ravel(), device=dev)[:, None] + AR
    x, b = store.F[idx].float(), store.B[idx]; x = fixflow(x)
    if CFG['noise'] > 0: x = x + CFG['noise'] * FSTD * torch.randn_like(x)
    if CFG['boxaug']:   # E40: geser/skala kotak per klip (meniru posisi kamera beda setup)
        n = len(b); s_ = 0.85 + 0.3 * torch.rand(n, 1, 1, device=dev); d_ = (torch.rand(n, 1, 2, device=dev) - .5) * 0.12
        b = (b - 0.5) * s_ + 0.5 + d_.repeat(1, 1, 2)
    if CFG['sdrop'] > 0:   # E40: buang info statis (rata-rata klip) -> model bertumpu pada dinamika (ide T-Mask)
        msk = torch.rand(len(x), 1, 1, device=dev) < CFG['sdrop']
        x = torch.where(msk, x - x.mean(1, keepdim=True) + FMEAN, x)
    if CFG['aug']: x, b = kp_aug(x, b, 'kpj' if 'kpj' in FEATS[0] else 'kpb', CFG['aug'] == 2)   # E39: aug=1 affine, 2 affine+flip
    if CFG['motion']: x = motion(x)
    if CFG['gdrop'] > 0:
        for g0, g1 in GROUPS:
            m = torch.rand(len(x), device=dev) < CFG['gdrop'] / len(GROUPS)
            x[m, :, g0:g1] = FMEAN[g0:g1]
    return x, b


def train_fold(fold, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr = videos[(videos.fold != fold) & ((videos.camera == CFG['cam']) if CFG['cam'] else True)].reset_index(drop=True)
    if CFG['subj']: tr = tr[tr.subject.isin(CFG['subj'])].reset_index(drop=True)   # latih hanya subjek tertentu (uji lintas setup)   # cam: latih hanya 1 kamera (uji lintas kamera)
    model = make_model().to(dev)
    ema = copy.deepcopy(model).eval() if CFG['ema'] else None
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, CFG['lr'], total_steps=CFG['epochs'] * CFG['steps'], pct_start=0.1)
    K, nv = CFG['K'], CFG['n_vid']; r = max(1, int(round(K * FRAC)))
    for ep in range(CFG['epochs']):
        model.train()
        for s in range(CFG['steps']):
            vi = rng.choice(len(tr), nv, replace=False)
            nfr = tr.n_frame.values[vi]; n = nfr - CLIP_LEN + 1
            st = ((np.arange(K)[None] + rng.random((nv, K))) / K * n[:, None]).astype(int)
            x, b = get_train(np.repeat(tr.offset.values[vi][:, None], K, 1), np.repeat(nfr[:, None], K, 1), st, rng)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=CFG['kind'] in ('hm', 'gcn')):
                lb, lh = model(x, b)
            lb, lh = lb.float(), lh.float()
            sc = (lb[:, 1] - lb[:, 0]).view(nv, K)
            y = torch.as_tensor(tr.label.values[vi], device=dev).float()
            yb = torch.as_tensor(tr.behavior_idx.values[vi], device=dev)
            top, ti = sc.topk(r, 1)
            l_norm = Fn.binary_cross_entropy_with_logits(sc[y == 0], torch.zeros_like(sc[y == 0]))
            if CFG['inst']: l_cheat = Fn.binary_cross_entropy_with_logits(top[y == 1], torch.ones_like(top[y == 1]))
            else: l_cheat = Fn.binary_cross_entropy_with_logits(top[y == 1].mean(1), torch.ones_like(y[y == 1]))
            lhv = lh.view(nv, K, -1)
            ln = Fn.cross_entropy(lhv[y == 0].flatten(0, 1), yb[y == 0].repeat_interleave(K), label_smoothing=0.1)
            sel = lhv[y == 1].gather(1, ti[y == 1][..., None].expand(-1, -1, lhv.shape[-1]))
            lc = Fn.cross_entropy(sel.flatten(0, 1), yb[y == 1].repeat_interleave(r), label_smoothing=0.1)
            loss = l_norm + l_cheat + W_BEH * (ln + lc)
            if CFG['ivl'] > 0:     # E48: supervisi per klip dari interval manual (hanya video cheat beranotasi di fold train)
                fr = np.full((nv, K), np.nan)
                for j, v_ in enumerate(tr.video_id.values[vi]):
                    if v_ in IVF: fr[j] = IVF[v_][np.minimum(st[j], len(IVF[v_]) - 1)]
                ok = torch.as_tensor(~np.isnan(fr), device=dev)
                if CFG['ivpos']:   # E49: interval hanya untuk positif (klip >=50% di dalam interval -> cheat); klip lain tidak didorong ke normal
                    ok = ok & torch.as_tensor(np.nan_to_num(fr) >= CFG['ivthr'], device=dev); fr = np.where(np.nan_to_num(fr) >= CFG['ivthr'], 1.0, fr)
                if ok.any():
                    ft = torch.as_tensor(np.nan_to_num(fr), device=dev).float()
                    loss = loss + CFG['ivl'] * Fn.binary_cross_entropy_with_logits(sc[ok], ft[ok])
                    if CFG['ivbeh']:   # kepala perilaku: di dalam interval = perilakunya, di luar = Writing_Answers (idx 0)
                        yk = yb[:, None].expand(-1, K)
                        m_in, m_out = ok & (ft >= .8), ok & (ft <= .2)
                        tgt = torch.where(m_in, yk, torch.zeros_like(yk)); mm = m_in | m_out
                        if mm.any(): loss = loss + CFG['ivl'] * Fn.cross_entropy(lhv[mm], tgt[mm], label_smoothing=0.1)
            if CFG['bgneg'] > 0:   # E40 (ide BaS-Net): klip skor terendah di video cheat = latar (menulis) -> dorong ke normal
                bot = sc[y == 1].topk(CFG['bgk'] or r, 1, largest=False)[0]   # bgk: jumlah klip latar (default r)
                loss = loss + CFG['bgneg'] * Fn.binary_cross_entropy_with_logits(bot, torch.zeros_like(bot))
            if CFG['hn'] > 0:      # E44: hard negative -> klip skor tertinggi di video normal diberi bobot ekstra
                loss = loss + CFG['hn'] * Fn.binary_cross_entropy_with_logits(top[y == 0], torch.zeros_like(top[y == 0]))
            if CFG['rank'] > 0:    # E44 (Sultani 2018 / MTN-KMIL): margin rata-rata top-r video cheat vs top-r video normal
                loss = loss + CFG['rank'] * Fn.relu(1 - top[y == 1].mean(1)[:, None] + top[y == 0].mean(1)[None]).mean()
            if CFG['rtfm'] > 0:    # E44 (RTFM, Tian 2021): margin besar-fitur top-k (rtm = margin relatif thd rata-rata besar fitur)
                mag = model.z.float().norm(dim=-1).view(nv, K); mt = mag.topk(r, 1)[0].mean(1); ref = mag.detach().mean()
                loss = loss + CFG['rtfm'] * Fn.relu(CFG['rtm'] - (mt[y == 1].mean() - mt[y == 0].mean()) / ref)
            if CFG['smooth'] > 0 or CFG['sparse'] > 0:   # E44 (Sultani 2018): kehalusan & kejarangan skor di video cheat (klip urut waktu)
                pc = torch.sigmoid(sc[y == 1])
                loss = loss + CFG['smooth'] * (pc[:, 1:] - pc[:, :-1]).pow(2).sum(1).mean() + CFG['sparse'] * pc.sum(1).mean()
            if CFG['adv']:
                zr = _GRL.apply(model.z.float())
                yc = torch.as_tensor((tr.camera.values[vi] == 'side').astype(int), device=dev).repeat_interleave(K)
                ys = torch.as_tensor(tr.subject.values[vi], device=dev).repeat_interleave(K)
                loss = loss + CFG['adv'] * (Fn.cross_entropy(model.adv_cam(zr), yc) + Fn.cross_entropy(model.adv_sub(zr), ys))
            if CFG['scl'] > 0:     # E64 SupCon: klip perilaku sama dari SUBJEK LAIN ditarik mendekat, perilaku beda didorong menjauh
                frc = np.full((nv, K), np.nan)
                for j, v_ in enumerate(tr.video_id.values[vi]):
                    if v_ in IVF: frc[j] = IVF[v_][np.minimum(st[j], len(IVF[v_]) - 1)]
                ok = ((y == 0)[:, None].expand(-1, K) | torch.as_tensor(np.nan_to_num(frc) >= .8, device=dev)).reshape(-1)   # cheat: hanya klip di dalam interval
                lab = yb.repeat_interleave(K)[ok]; sub = torch.as_tensor(tr.subject.values[vi], device=dev).repeat_interleave(K)[ok]
                loss = loss + CFG['scl'] * supcon(Fn.normalize(model.proj_c(model.z.float()[ok]), dim=1), lab, sub, CFG['sct'])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()): pe.lerp_(pm, 1 - CFG['ema'])
    return ema if ema is not None else model


t0 = time.time()
SEEDS = tuple(CFG['seeds']) if CFG['seeds'] else (42, 7, 2024) if CFG['seed0'] is None else tuple(range(CFG['seed0'], CFG['seed0'] + CFG['nseed']))
oof = np.zeros((len(SEEDS), len(clips))); test = np.zeros((len(SEEDS), len(store.Ft)))
for si, seed in enumerate(SEEDS):
    if CFG['full']:   # E66: latih 1 model di SEMUA 26 subjek (setelan & jumlah langkah sama), hanya prediksi test; tanpa OOF
        m = train_fold(-1, seed)
        if SAVE: os.makedirs(SAVE, exist_ok=True); torch.save(m.state_dict(), f'{SAVE}/seed{seed}_full.pt')
        torch.cuda.empty_cache(); test[si] = predict(m, store.Ft.float(), store.Bt); continue
    for f in range(5):
        m = train_fold(f, seed + f)
        if SAVE: os.makedirs(SAVE, exist_ok=True); torch.save(m.state_dict(), f'{SAVE}/seed{seed}_fold{f}.pt')
        va = (clips.fold == f).values
        torch.cuda.empty_cache()
        x, b = store.train_seq(clips.video_id[va].map(off_map).values + clips.start[va].values)
        oof[si, va] = predict(m, x, b)
        if not CFG['notest']: test[si] += predict(m, store.Ft.float(), store.Bt) / 5
tag = CFG['tag'] or 'e33_' + SFX.strip('_') + ('_' if SFX else '') + ('_'.join(f'{k}{len(v)}' if isinstance(v, list) else f'{k}{v}' for k, v in OVR.items()) or 'base')
ev = (clips.start % 30 == 0).values; c = clips[ev].assign(p=oof.mean(0)[ev])
if CFG['full']: np.save(MODELS_DIR / f'{tag}_testseed.npy', test); print(f'{tag}: full selesai | {time.time() - t0:.0f}s'); sys.exit()
v = c.groupby('video_id').agg(y=('label', 'first'), top=('p', lambda s: np.sort(s.values)[-max(1, int(len(s) * FRAC)):].mean()))
print(f'{tag}: AUC video OOF {roc_auc_score(v.y, v.top):.4f} | {time.time() - t0:.0f}s', flush=True)   # tanpa statistik test (FAQ #67)
np.save(MODELS_DIR / f'{tag}_oofseed.npy', oof); np.save(MODELS_DIR / f'{tag}_testseed.npy', test)
