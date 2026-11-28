"""E70b: zona ragu w2, dinilai dengan label interval v2 (B2) supaya tidak bias ke model yang dilatih anotasi v1.
Lalu simulasi blend terbatas: di zona ragu skor = (1-a)*w2 + a*M, di luar zona tetap w2. Per fold dilaporkan."""
import os, glob, re
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
iv2 = {}
for ln in open(r'E:\Dataslayer2.0\anotasi_teman\cheat_intervals_compact_v2.txt'):
    if ln.startswith('#') or not ln.strip(): continue
    v, _, _, s_ = ln.split(); iv2['s' + v] = [tuple(map(int, a.split('-'))) for a in s_.split(';')]
fr2 = np.array([sum(max(0, min(x.start + 30, e + 1) - max(x.start, s0)) for s0, e in iv2[x.video_id]) / 30 if x.video_id in iv2 else np.nan for x in c.itertuples()])
in2 = c.video_id.isin(iv2).values | (c.label.values == 0)
y2 = ((c.label.values == 1) & (np.nan_to_num(fr2) >= .5)).astype(int)
k2 = ev & in2 & ~((c.label.values == 1) & (np.nan_to_num(fr2) >= .2) & (np.nan_to_num(fr2) <= .8))
print(f'label B2 (interval v2): klip {k2.sum()} cheat {y2[k2].mean():.3f} | subjek {c[k2].subject.nunique()}')
fold = c.fold.values
L = lambda t: np.load(MODELS_DIR / f'{t}_oofseed.npy').mean(0)
W = L('e55_w2_s1_seeds15')
C = ['e48_ivbeh_s1_seeds15', 'e48_iv_s1_seeds15', 'e64_scl0.3_s1_seeds3', 'e36_gcn', 'e56_w3_s1_seeds15', 'e51_ivpos26_s1_seeds15', 'e56_w2lud_s1_seeds15', 'e49_ivpos_s1_seeds15']
band = np.abs(W - .5) < .2
print(f'zona ragu: AUC B2 w2 {roc_auc_score(y2[band & k2], W[band & k2]):.3f}')
for k in C: print(f'   {k:28s} AUC B2 zona {roc_auc_score(y2[band & k2], L(k)[band & k2]):.3f} | AUC A zona {roc_auc_score(yh[band & kh], L(k)[band & kh]):.3f}')
def f1s(F):
    return f1_score(yh[kh], F[kh] >= .5, average='macro'), f1_score(y2[k2], F[k2] >= .5, average='macro')
b0 = f1s(W); print(f'\nw2: F1 A {b0[0]:.4f} | F1 B2 {b0[1]:.4f}')
for k in C[:4]:
    M = L(k)
    for a in (.3, .5):
        F = np.where(band, (1 - a) * W + a * M, W); r = f1s(F)
        wins = sum(f1_score(y2[k2 & (fold == f)], F[k2 & (fold == f)] >= .5, average='macro') > f1_score(y2[k2 & (fold == f)], W[k2 & (fold == f)] >= .5, average='macro') for f in range(5))
        print(f'  zona: {1-a}*w2 + {a}*{k:24s} F1 A {r[0]:.4f} ({r[0]-b0[0]:+.4f}) | F1 B2 {r[1]:.4f} ({r[1]-b0[1]:+.4f}) | fold B2 menang {wins}/5')

print('\n--- adil: ambang disetel supaya %pos OOF (semua klip evaluasi) = w2@0,5; + efek ke test (basis E66 mix) ---')
LT = lambda t: np.load(MODELS_DIR / f'{t}_testseed.npy').mean(0)
fp = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_testseed.npy').mean(0); fu = np.load(MODELS_DIR / 'e66_full_w2_s1_seeds15_testseed.npy').mean(0)
WT = .5 * fp + .5 * fu; ref = WT >= .5
def fair(F):
    o = []
    for yy, kk in ((yh, kh), (y2, k2)):
        t = np.quantile(F[kk], 1 - (W[kk] >= .5).mean()); o += [f1_score(yy[kk], F[kk] >= t, average='macro')]
    return o
r0 = fair(W); print(f'w2: F1 A {r0[0]:.4f} | F1 B2 {r0[1]:.4f} | test pos {ref.sum()}')
for k in ['e48_ivbeh_s1_seeds15', 'e48_iv_s1_seeds15', 'e36_gcn']:
    M, MT = L(k), LT(k)
    for a in (.3, .5):
        F = np.where(band, (1 - a) * W + a * M, W); r = fair(F)
        FT = np.where(np.abs(WT - .5) < .2, (1 - a) * WT + a * MT, WT); p = FT >= .5
        print(f'  zona {a}*{k:24s} F1 A {r[0]:.4f} ({r[0]-r0[0]:+.4f}) | F1 B2 {r[1]:.4f} ({r[1]-r0[1]:+.4f}) | %pos OOF@0.5 {100*(F[kh]>=.5).mean():.1f} vs {100*(W[kh]>=.5).mean():.1f} | test pos {p.sum()} 0->1 {(~ref&p).sum()} 1->0 {(ref&~p).sum()}')
