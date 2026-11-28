"""Bandingkan varian E62 dengan E55 w2 pada seed yang sama (OOF train saja) + rincian per perilaku.
Pakai: e62_eval.py <tag1> [tag2 ...]   (tag = nama prefiks npy di models/, mis. e62_sw_s1_seeds3)"""
import os, sys
SRC = open('blend_frame3.py', encoding='utf-8').read(); exec(SRC[:SRC.index("T = {")])
BASE = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy'); BT = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_testseed.npy')
ref = BT.mean(0) >= .5
beh = c.behavior.values
def row(n, O, T):
    F = O.mean(0); p = F >= .5; t = T.mean(0) >= .5
    f1 = f1_score(yh[kh], p[kh], average='macro'); auc = roc_auc_score(yh[kh], F[kh]); fb = f1_score(yB[kB], p[kB], average='macro')
    seeds = [f1_score(yh[kh], o[kh] >= .5, average='macro') for o in O]
    per = {b: 100 * p[kh & (beh == b) & (yh == y)].mean() for b, y in [('Using_Smartwatch', 1), ('Checking_Smartwatch', 0), ('Repeated_Peeking', 1), ('Looking_Around', 0), ('Reading_Hidden_Notes', 1)]}
    print(f'{n:26s} F1 A {f1:.4f} (seed min {min(seeds):.3f}) | AUC {auc:.4f} | F1 B {fb:.4f} | %pos normal {100 * p[kh & (yh == 0)].mean():4.1f} | '
          f'UseSW {per["Using_Smartwatch"]:.1f} ChkSW-FP {per["Checking_Smartwatch"]:.1f} Peek {per["Repeated_Peeking"]:.1f} LookA-FP {per["Looking_Around"]:.1f} RHN {per["Reading_Hidden_Notes"]:.1f} | '
          f'test pos {t.sum()} 0->1 {(~ref & t).sum()} 1->0 {(ref & ~t).sum()}')
for tag in sys.argv[1:]:
    O = np.load(MODELS_DIR / f'{tag}_oofseed.npy'); T = np.load(MODELS_DIR / f'{tag}_testseed.npy'); k = len(O)
    row(f'E55 w2 ({k} seed sama)', BASE[:k], BT[:k]); row(tag, O, T)
