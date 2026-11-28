"""Tulis CSV kandidat E65 dari models/e65_greedy_{pool}_{oof,test}.npy. Ambang = kuantil OOF supaya %pos normal OOF sama dengan E55 w2 (tanpa melihat test)."""
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('eval_e47.py', encoding='utf-8').read().split('tags = [')[0])
W = np.load(MODELS_DIR / 'e55_w2_s1_seeds15_oofseed.npy').mean(0); tgt = (W[kh & (yh == 0)] >= .5).mean()
ids = pd.read_csv(PROCESSED_DIR / 'test.csv'); col = 'id' if 'id' in ids else ids.columns[0]
ss = pd.read_csv(r'E:\Dataslayer2.0\data\sample_submission.csv')
ref = pd.read_csv(r'E:\Dataslayer2.0\submissions\e55_w2_26subjek_15seed_thr0.5_LB0.8472.csv').set_index('id').label
for pool in ('semua', 'mil'):
    FO, FT = np.load(MODELS_DIR / f'e65_greedy_{pool}_oof.npy'), np.load(MODELS_DIR / f'e65_greedy_{pool}_test.npy')
    thr = float(np.quantile(FO[kh & (yh == 0)], 1 - tgt))
    sub = ss[['id']].merge(pd.DataFrame({'id': ids[col].values, 'label': (FT >= thr).astype(int)}), on='id', how='left')
    assert len(sub) == 1515 and sub.label.notna().all()
    out = rf'E:\Dataslayer2.0\submissions\e65_greedy_{pool}_thr{thr:.3f}.csv'; sub.to_csv(out, index=False)
    print(out, 'thr', round(thr, 4), 'pos', int(sub.label.sum()), 'beda vs w2 LB', int((sub.set_index('id').label != ref).sum()))
