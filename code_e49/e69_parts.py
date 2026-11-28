"""E69: ekstrak keluaran 2 kepala (biner + 8 perilaku) dari bobot E55 w2 (75 model fold) dan full-data (E66+E67 w2b, 30 model).
Tanpa training ulang. Untuk menguji di OOF: bobot campuran kepala (sekarang tetap 0,5/0,5) dan ambang per perilaku-terprediksi.
Output: models/e69_parts_{oof,test_fold,test_full}.npy, bentuk (seed, n, 9) = [sigmoid biner, softmax 8 perilaku]."""
import os, sys, json
SD = [42, 7, 2024, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
sys.argv = [sys.argv[0], json.dumps({'bgneg': 0.5, 'ivl': 2.0, 'ivpos': 1, 'seeds': SD})]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp33_arch.py'), encoding='utf-8').read()
exec(src.split('\nt0 = time.time()')[0])
@torch.no_grad()
def parts(model, x, b, bs=2048):
    model.eval(); out = []
    for i in range(0, len(x), bs):
        xi = fixflow(x[i:i + bs].float())
        if CFG['motion']: xi = motion(xi)
        lb, lh = model(xi, b[i:i + bs]); lb, lh = lb.float(), lh.float()
        out.append(torch.cat([torch.sigmoid(lb[:, 1] - lb[:, 0])[:, None], lh.softmax(1)], 1))
    return torch.cat(out).cpu().numpy()
def load(p):
    m = make_model().to(dev); m.load_state_dict(torch.load(p, map_location=dev)); return m
R = 'E:/Dataslayer2.0/models/'
oof = np.zeros((len(SD), len(clips), 9), np.float32); tf = np.zeros((len(SD), len(store.Ft), 9), np.float32)
for si, seed in enumerate(SD):
    for f in range(5):
        m = load(f'{R}e55_w2_15seed_weights/seed{seed}_fold{f}.pt'); va = (clips.fold == f).values
        x, b = store.train_seq(clips.video_id[va].map(off_map).values + clips.start[va].values)
        oof[si, va] = parts(m, x, b); tf[si] += parts(m, store.Ft.float(), store.Bt) / 5
    print('fold seed', seed, flush=True)
full = []
for d in ('e66_full_w2_15seed_weights', 'e67_full_w2b_weights'):
    for fn in sorted(os.listdir(R + d)): full.append(parts(load(R + d + '/' + fn), store.Ft.float(), store.Bt))
np.save(R + 'e69_parts_oof.npy', oof); np.save(R + 'e69_parts_test_fold.npy', tf); np.save(R + 'e69_parts_test_full.npy', np.stack(full))
# cek: campuran 0,5/0,5 harus sama dengan prediksi E55 w2 yang tersimpan
ref = np.load(R + 'e55_w2_s1_seeds15_oofseed.npy').mean(0); rec = (0.5 * oof[..., 0] + 0.5 * oof[..., 5:].sum(-1)).mean(0)
print('maks selisih vs oofseed E55 w2:', float(np.abs(ref - rec).max()), '| model full:', len(full))
