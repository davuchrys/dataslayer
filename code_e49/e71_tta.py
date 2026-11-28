"""E71: TTA per sequence untuk E55 w2 (bobot tersimpan, tanpa training ulang). 5 seed pertama, OOF train saja.
Varian: noise fitur kecil (x8), time-warp 0,9/1,1, gabungan. Dinilai F1 macro pada %pos OOF = tanpa-TTA (adil) + AUC."""
import os, sys, json
SD = [42, 7, 2024, 100, 101]
sys.argv = [sys.argv[0], json.dumps({'bgneg': 0.5, 'ivl': 2.0, 'ivpos': 1, 'seeds': SD})]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp33_arch.py'), encoding='utf-8').read().split('\nt0 = time.time()')[0])
def warp(x, s):
    T = x.shape[1]; ctr = (T - 1) / 2; idx = torch.clamp(torch.round(ctr + (torch.arange(T, device=x.device) - ctr) * s), 0, T - 1).long()
    return x[:, idx]
@torch.no_grad()
def pred(model, x, b, tf, bs=2048):
    model.eval(); out = []
    for i in range(0, len(x), bs):
        xi = tf(x[i:i + bs].float(), b[i:i + bs]); out.append(clip_prob(*model(fixflow(xi[0]), xi[1])))
    return torch.cat(out).float().cpu().numpy()
g = torch.Generator(device=dev).manual_seed(0)
def noise(sig):
    return lambda x, b: (x + sig * FSTD.to(x.device) * torch.randn(x.shape, device=x.device, generator=g), b)
V = {'asli': [lambda x, b: (x, b)],
     'noise0.05x8': [noise(.05)] * 8,
     'noise0.1x8': [noise(.1)] * 8,
     'warp0.9+1.1': [lambda x, b: (x, b), lambda x, b: (warp(x, .9), warp(b, .9)), lambda x, b: (warp(x, 1.1), warp(b, 1.1))],
     'reverse': [lambda x, b: (x, b), lambda x, b: (x.flip(1), b.flip(1))]}
O = {k: np.zeros(len(clips)) for k in V}
R = 'E:/Dataslayer2.0/models/e55_w2_15seed_weights/'
for seed in SD:
    for f in range(5):
        m = make_model().to(dev); m.load_state_dict(torch.load(f'{R}seed{seed}_fold{f}.pt', map_location=dev)); va = (clips.fold == f).values
        x, b = store.train_seq(clips.video_id[va].map(off_map).values + clips.start[va].values)
        for k, tfs in V.items(): O[k][va] += np.mean([pred(m, x, b, t) for t in tfs], 0) / len(SD)
np.save('E:/Dataslayer2.0/models/e71_tta_oof.npy', np.stack([O[k] for k in V]))
print('selesai', list(V))
