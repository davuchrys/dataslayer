import os, sys; exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
F = np.load(MODELS_DIR / 'e49_ivpos_s1_seeds15_oofseed.npy').mean(0); P = F >= .5
m = kB & (c.label.values == 1)
d = pd.DataFrame({'beh': beh, 'cam': c.camera.values, 'fr': fr, 'p': P, 'F': F})[m]
d['zona'] = np.select([d.fr >= .8, d.fr <= .2], ['dalam interval (>=80%)', 'luar interval (<=20%)'], 'transisi')
print(d.groupby(['beh', 'zona']).apply(lambda x: pd.Series({'n': len(x), '%pred cheat': round(100 * x.p.mean(), 1), 'median prob': round(x.F.median(), 3)}), include_groups=False).to_string())
# FN label A yang ada di subjek beranotasi: berapa yang di luar interval
pa = kh & (yh == 1) & ~P & inS
print('\nFN label A di subjek beranotasi:', pa.sum(), '| di dalam interval >=50%:', int((pa & (np.nan_to_num(fr) >= .5)).sum()), '| luar <50%:', int((pa & (np.nan_to_num(fr) < .5)).sum()))
for b in ['Reading_Hidden_Notes', 'Repeated_Peeking']:
    q = pa & (beh == b); print(b, 'FN', q.sum(), 'dalam>=50%', int((q & (np.nan_to_num(fr) >= .5)).sum()))
