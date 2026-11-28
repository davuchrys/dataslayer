"""E47 (SEA-RAFT) + E48 (label interval) vs E45/E40, 3 seed sama. Hanya OOF train, ambang 0,5.
Label A = onset lama (cmp5: yh/kh). Label B = interval manual teman (20 subjek beranotasi)."""
import os, sys; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cmp5.py'), encoding='utf-8').read().split('R = {}')[0])
beh = c.behavior.values; ev = (c.start % 30 == 0).values
iv = {}
for ln in open(r'E:\Dataslayer2.0\anotasi_teman\cheat_intervals_compact.txt'):
    if ln.startswith('#') or not ln.strip(): continue
    v, _, _, s_ = ln.split(); iv['s' + v] = [tuple(map(int, a.split('-'))) for a in s_.split(';')]
fr = np.array([sum(max(0, min(x.start + 30, e + 1) - max(x.start, s0)) for s0, e in iv[x.video_id]) / 30 if x.video_id in iv else np.nan for x in c.itertuples()])
subs = {int(k[1:3]) for k in iv}; inS = c.subject.isin(subs).values
yB = ((c.label.values == 1) & (np.nan_to_num(fr) >= .5)).astype(int)
kB = ev & inS & ~((c.label.values == 1) & (np.nan_to_num(fr) >= .2) & (np.nan_to_num(fr) <= .8))
after_end = np.array([x.video_id in iv and x.start >= iv[x.video_id][-1][1] - 15 for x in c.itertuples()]) & ev
tags = ['full40_bgneg', 'full45_e34flow', 'full47_flow2t0', 'full47_flow2t1', 'full48_iv', 'full48_ivbeh'] + sys.argv[1:]
R = {}
for t in tags:
    p = MODELS_DIR / f'{t}_oofseed.npy'
    if not p.exists(): continue
    S_ = np.load(p); F = S_.mean(0); pos = kh & (yh == 1); posB = kB & (yB == 1)
    R[t] = {'F1 A': f1_score(yh[kh], F[kh] >= .5, average='macro'), 'F1 proxy': f1_score(yp[kp], F[kp] >= .5, average='macro'),
            'AUC A': roc_auc_score(yh[kh], F[kh]), 'F1 B': f1_score(yB[kB], F[kB] >= .5, average='macro'), 'AUC B': roc_auc_score(yB[kB], F[kB]),
            '%pos normal': 100 * (F[kh & (yh == 0)] >= .5).mean(),
            'recB RHN': 100 * (F[posB & (beh == 'Reading_Hidden_Notes')] >= .5).mean(), 'recB Peek': 100 * (F[posB & (beh == 'Repeated_Peeking')] >= .5).mean(),
            '%pos sesudah akhir': 100 * (F[after_end] >= .5).mean(),
            'F1 A seed min': min(f1_score(yh[kh], s[kh] >= .5, average='macro') for s in S_)}
print(pd.DataFrame(R).T.round(3).to_string())
SB = {16, 20, 21, 22, 23, 25, 26}; isB = c.subject.isin(SB).values
L = lambda t: np.load(MODELS_DIR / f'{t}_oofseed.npy').mean(0)
f = lambda o, k: f1_score(yh[kh & k], o[kh & k] >= .5, average='macro')
print('\nlintas setup (latih subjek setup A saja, nilai di setup B, label A)')
for n, a, b in [('bgneg', 'full40_bgneg', 'setA40_bgneg'), ('E45 DIS', 'full45_e34flow', 'setA45_e34flow'), ('E47 t0', 'full47_flow2t0', 'setA47_flow2t0'), ('E47 t1', 'full47_flow2t1', 'setA47_flow2t1'), ('E48 iv', 'full48_iv', 'setA48_iv'), ('E48 ivbeh', 'full48_ivbeh', 'setA48_ivbeh')]:
    if not (MODELS_DIR / f'{b}_oofseed.npy').exists(): continue
    F, A = L(a), L(b); print(f'{n:8s} B biasa {f(F, isB):.3f} | B lintas {f(A, isB):.3f} | AUC B lintas {roc_auc_score(yh[kh & isB], A[kh & isB]):.3f}')
