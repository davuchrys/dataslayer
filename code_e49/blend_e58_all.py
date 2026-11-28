"""Cek OOF: E55 w2 + model per-frame E58 (yolo26, detr, deim). Hanya OOF train, tanpa membuat CSV."""
import os, sys; exec(open('blend_frame3.py', encoding='utf-8').read().split("print('korelasi")[0].replace("'rf': 'e54_rfdetr'}", "'rf': 'e54_rfdetr', 'y58': 'e58_yolo26', 'detr58': 'e58_detr', 'deim58': 'e58_deim'}"))
print('korelasi dengan w2:', {k: round(np.corrcoef(M[k], W)[0, 1], 3) for k in ['dinob', 'y58', 'detr58', 'deim58']})
pr('E55 w2', W)
pr('w2 + dinob 0.15 (LB 0.8314)', .85 * W + .15 * M['dinob'])
pr('w2 + dinob 0.2 (LB 0.8217)', .8 * W + .2 * M['dinob'])
for k in ['y58', 'detr58', 'deim58']:
    pr(f'{k} sendiri', M[k])
    for a in [.1, .15, .2]: pr(f'w2 + {k} {a}', (1 - a) * W + a * M[k])
