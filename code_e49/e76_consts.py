"""Konstanta blend final E76 dari OOF TRAIN saja: mean/std logit conv & r21d (z-score), bobot a, ambang (FPR normal OOF = conv@0,5).
Juga menulis CSV dari prediksi test yang tersimpan, untuk dibandingkan dengan notebook final.
python e76_consts.py <a> <tag1,tag2,...> <nama_csv>"""
import os, sys, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))
A_, TAGS, NAME = float(sys.argv[1]), sys.argv[2], sys.argv[3]
os.environ['RTAGS'] = TAGS
src = open('e76_combine.py', encoding='utf-8').read().split("print(f'FPR normal")[0]
exec(src)
lgW, lgR = lg(W), lg(R)
C = dict(a=A_, seeds=TAGS.split(','), mW=float(lgW.mean()), sW=float(lgW.std()), mR=float(lgR.mean()), sR=float(lgR.std()))
F = (1 - A_) * Wz + A_ * Rz; C['thr'] = float(np.quantile(F[nA], 1 - fpr))
FT = (1 - A_) * WTz + A_ * RTz
show(f'a={A_} {TAGS}', F, FT, save=NAME)
json.dump(C, open(f'../submissions/{NAME}_konstanta.json', 'w'), indent=1); print(C)
