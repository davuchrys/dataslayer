import os
os.chdir(r'E:\Dataslayer2.0\code_e49')
SRC = open('blend_frame3.py', encoding='utf-8').read(); exec(SRC[:SRC.index("T = {")])
print(list(c.columns)[:20])
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0)
bcol = [x for x in c.columns if 'beh' in x.lower() or 'perilaku' in x.lower()][0]
d = pd.DataFrame({'beh': c[bcol].values, 'cam': c['camera'].values if 'camera' in c else '', 'y': yh, 'k': kh, 'p': W >= .5})
d = d[d.k]
g = d.groupby(['beh', 'y']).agg(n=('p', 'size'), pos=('p', 'mean')).reset_index()
g['pos'] = (100 * g.pos).round(1); print(g.to_string())
