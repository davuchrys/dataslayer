"""E59: gabung E55 w2 (MIL) + DINOv2-B (E54) / model per-frame lain. Bobot dipilih hanya dari OOF train (GroupKFold per subjek)."""
import os, sys; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
vo = pd.read_csv(PROCESSED_DIR / 'feat_dinov2s' / 'video_offsets.csv'); off = vo.set_index('video_id').offset
idx = np.stack([off[v] + c.start.values[i] + np.arange(30) for i, v in enumerate(c.video_id.values)])
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
T = {'dinob': 'e54_dinov2b_reg', 'dino': 'e54_dinov2s', 'yolo': 'e53_yolo26scls', 'rf58': 'e58_rfdetr', 'rf': 'e54_rfdetr'}
M = {k: np.load(MODELS_DIR / f'{t}_oofframe.npy')[idx].mean(1) for k, t in T.items()}
ev = lambda F: (f1_score(yh[kh], F[kh] >= .5, average='macro'), roc_auc_score(yh[kh], F[kh]), f1_score(yB[kB], F[kB] >= .5, average='macro'), 100 * (F[kh & (yh == 0)] >= .5).mean())
def pr(n, F):
    e = ev(F); pf = [f1_score(yh[kh & (c.fold.values == f)], F[kh & (c.fold.values == f)] >= .5, average='macro') for f in range(5)]
    print(f'{n:30s} F1 A {e[0]:.4f} | AUC {e[1]:.4f} | F1 B {e[2]:.4f} | %pos normal {e[3]:.1f} | per fold ' + ' '.join(f'{x:.3f}' for x in pf))
print('korelasi dinob vs E55 w2:', round(np.corrcoef(M['dinob'], W)[0, 1], 3), '| dino vs w2:', round(np.corrcoef(M['dino'], W)[0, 1], 3), '| dinob vs dino:', round(np.corrcoef(M['dinob'], M['dino'])[0, 1], 3))
pr('E55 w2', W)
for a in [.1, .15, .2, .3]: pr(f'w2 + dinob {a}', (1 - a) * W + a * M['dinob'])
for a in [.1, .2]: pr(f'w2 + dino {a}', (1 - a) * W + a * M['dino'])
for ks in [('dinob', 'dino'), ('dinob', 'yolo'), ('dinob', 'dino', 'yolo'), ('dinob', 'rf58')]:
    for a in [.1, .2, .3]: pr(f'w2 + {a}*mean({"+".join(ks)})', (1 - a) * W + a * np.mean([M[k] for k in ks], 0))
