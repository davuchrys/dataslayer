"""Uji OOF: blend E55 w2 (MIL) dengan model per-frame (rata-rata 30 frame). Bobot dipilih hanya dari OOF train."""
import os, sys; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
vo = pd.read_csv(PROCESSED_DIR / 'feat_dinov2s' / 'video_offsets.csv'); off = vo.set_index('video_id').offset
idx = np.stack([off[v] + c.start.values[i] + np.arange(30) for i, v in enumerate(c.video_id.values)])
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
from scipy.stats import rankdata
for fr in ['e54_dinov2s', 'e54_rfdetr', 'e53_yolo26scls', 'e54_detr']:
    P = np.load(MODELS_DIR / f'{fr}_oofframe.npy')[idx]; M = P.mean(1)
    print(fr, 'AUC frame-mean', round(roc_auc_score(yh[kh], M[kh]), 4), '| korelasi dgn w2', round(np.corrcoef(W[kh], M[kh])[0, 1], 3))
    for a in [0, .1, .2, .3, .4]:
        F = (1 - a) * W + a * M
        print(f'  a={a:.1f} F1 A {f1_score(yh[kh], F[kh] >= .5, average="macro"):.4f} | AUC A {roc_auc_score(yh[kh], F[kh]):.4f} | F1 B {f1_score(yB[kB], F[kB] >= .5, average="macro"):.4f} | %pos normal {100*(F[kh&(yh==0)]>=.5).mean():.1f}')
