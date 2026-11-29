"""Buat final_e76/final_e76_inferensi.ipynb dari notebook E66 (bagian sama dipertahankan, bagian model diganti).
python e76_make_nb.py <konstanta.json> <nama CSV referensi di submissions/>"""
import json, sys, shutil, copy
from pathlib import Path
R = Path(r'E:\Dataslayer2.0'); K, REF = Path(sys.argv[1]), sys.argv[2]
C = json.load(open(K)); shutil.copy(K, R / 'final_e76' / 'code' / 'e76_blend.json')
nb = json.load(open(R / 'final_e66' / 'final_e66_inferensi.ipynb', encoding='utf-8'))
cells = nb['cells']
def md(s): return {'cell_type': 'markdown', 'metadata': {}, 'source': s}
def code(s): return {'cell_type': 'code', 'metadata': {}, 'source': s, 'outputs': [], 'execution_count': None}
ns = len(C['seeds'])
intro = ''.join(cells[0]['source'])
intro = intro.split('**Alur:**')[0].replace('# Notebook Final — Model E66 mix: E55 w2 (5 fold) + E55 w2 full-data (Data Slayer 4.0 MLC)',
        f'# Notebook Final — Model E76: E66 mix (geometri+gerak) + R(2+1)D crop tangan (Data Slayer 4.0 MLC)\n\n'
        f'Notebook ini menghasilkan ulang submission **E76** (`{REF}`). Ada dua cabang:\n\n'
        f'**Cabang A — E66 mix** (public LB 0,8512 sendirian), dijelaskan di bawah.\n\n'
        f'**Cabang B — R(2+1)D-18 crop tangan/meja.** Model video pretrained Kinetics-400 yang di-fine-tune end-to-end pada crop daerah pergelangan dan tangan '
        f'(box dari keypoint RTMW sequence itu sendiri). Cabang ini melihat tampilan tangan (jam tangan, kertas catatan) yang tidak tertangkap keypoint. '
        f'Di OOF ia lebih kuat dari cabang A pada pasangan sulit Using vs Checking Smartwatch (AUC 0,899 vs 0,887) dan Reading Hidden Notes vs Writing (0,922 vs 0,842). '
        f'{ns} seed × (5 fold + 1 full-data).\n\n'
        f'**Gabungan:** logit tiap cabang di-z-score dengan mean/std OOF **train**, lalu (1−a)·z(A) + a·z(B) dengan a = {C["a"]}. '
        f'Ambang ditetapkan dari OOF train agar tingkat false positive klip normal sama dengan cabang A @ 0,5. Semua konstanta (`code/e76_blend.json`) dihitung dari OOF train, bukan dari test.\n\n'
        f'---\n\n### Cabang A (E66 mix)\n\n') + '**Alur:**' + intro.split('**Alur:**')[1]
intro = intro.replace('6. **75 model SeqNet fold**', '6. **75 model SeqNet fold**').replace(
    '| Lisensi | Ultralytics AGPL-3.0', '| Cabang B (R(2+1)D) | bobot pretrained Kinetics-400 (torchvision, BSD-3) di-fine-tune di data train; crop dari keypoint sequence itu sendiri; prediksi per sequence |\n| Lisensi | torchvision BSD-3, Ultralytics AGPL-3.0')
intro = intro.replace('6. **75 model SeqNet fold** (1D-CNN, 15 seed × 5 fold) + **15 model SeqNet full-data** → 0,5 × rata-rata fold + 0,5 × rata-rata full → label = prob ≥ 0,5.',
    '6. **75 model SeqNet fold** (1D-CNN, 15 seed × 5 fold) + **15 model SeqNet full-data** → 0,5 × rata-rata fold + 0,5 × rata-rata full.\n'
    '7. **Cabang B:** crop tangan 128 px (box median 30 frame) → 15 frame → R(2+1)D-18 (rata-rata asli + flip) → per seed 0,5 × rata-rata 5 fold + 0,5 × full.\n'
    '8. Gabungan z-logit → label = skor ≥ ambang OOF.')
cfg = ''.join(cells[2]['source'])
cfg = cfg.replace("CODE_DIR     = Path('/kaggle/input/e66-code/code')            # isi folder final_e66/code",
                  "CODE_DIR     = Path('/kaggle/input/e76-code/code')            # isi folder final_e76/code")
cfg = cfg.replace("    PRETRAINED   = Path('/kaggle/input/e34-pretrained')",
                  "    HAND_DIRS    = [Path('/kaggle/input/e76-hand-weights') / s for s in " + repr([s + '_weights' for s in C['seeds']]) + "]\n    PRETRAINED   = Path('/kaggle/input/e34-pretrained')")
cfg = cfg.replace("    CODE_DIR     = ROOT / 'final_e66' / 'code'", "    CODE_DIR     = ROOT / 'final_e76' / 'code'")
cfg = cfg.replace("    PRETRAINED   = ROOT / 'models' / 'pretrained'",
                  "    HAND_DIRS    = [ROOT / 'models' / (s + '_weights') for s in " + repr(C['seeds']) + "]\n    PRETRAINED   = ROOT / 'models' / 'pretrained'")
cfg = cfg.replace("    OUT_DIR      = ROOT / 'final_e66'", "    OUT_DIR      = ROOT / 'final_e76'")
cfg = cfg.replace("for p in [CODE_DIR, WEIGHTS_DIR, PRETRAINED, GAZELLE_REPO, TEST_DIR, SAMPLE_SUB]:", "for p in [CODE_DIR, WEIGHTS_DIR, FULL_DIR, *HAND_DIRS, PRETRAINED, GAZELLE_REPO, TEST_DIR, SAMPLE_SUB]:")
assert 'HAND_DIRS' in cfg and 'final_e76' in cfg
lib = ''.join(cells[4]['source']) + "\nimport torchvision; print('torchvision', torchvision.__version__)"
load_md = md('## 3. Muat model\n\n`E76Predictor` (`e76_pipeline.py`) = `E49Predictor` (YOLO11s-pose, RTMW-x, Gaze-LLE, 75 + 15 SeqNet; sama dengan notebook E66) ditambah `HandR21D` (`e76_hand.py`): '
             f'{ns} seed × (5 fold + 1 full) bobot R(2+1)D-18. Konstanta gabungan dibaca dari `code/e76_blend.json`.')
load = code("import json\nfrom e76_pipeline import E76Predictor\nfrom e49_pipeline import IN_DIM\n"
            "pred = E76Predictor(WEIGHTS_DIR, PRETRAINED, GAZELLE_REPO, FULL_DIR, HAND_DIRS)\n"
            "BL = json.load(open(CODE_DIR / 'e76_blend.json'))\n"
            "print('SeqNet fold:', len(pred.models), '| full:', len(pred.full), '| R(2+1)D seed:', len(pred.hand.seeds), '| konstanta:', BL)")
run = code("sub = pd.read_csv(SAMPLE_SUB)\npc = np.zeros(len(sub)); ph = np.zeros(len(sub)); t0 = time.time()\n"
           "for i, sid in enumerate(sub.id):\n    pc[i], ph[i] = pred.predict2(TEST_DIR / sid)\n"
           "    if (i + 1) % 100 == 0 or i + 1 == len(sub):\n        el = time.time() - t0\n"
           "        print(f'{i + 1}/{len(sub)} | {el / 60:.1f} menit | sisa ±{el / (i + 1) * (len(sub) - i - 1) / 60:.0f} menit', flush=True)")
wr_md = md('## 5. Gabungkan dan tulis submission\n\nSkor = (1−a)·(logit(pA)−mA)/sA + a·(logit(pB)−mB)/sB. Mean/std dan ambang dihitung dari OOF **train** (`code/training/e76_combine.py`, `e76_consts.py`), bukan dari test.')
wr = code("lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))\n"
          "score = (1 - BL['a']) * (lg(pc) - BL['mW']) / BL['sW'] + BL['a'] * (lg(ph) - BL['mR']) / BL['sR']\n"
          "out = pd.DataFrame({'id': sub.id, 'label': (score >= BL['thr']).astype(int)})\n"
          "assert len(out) == len(sub) and list(out.id) == list(sub.id) and set(out.label) <= {0, 1}\n"
          "out.to_csv(OUT_DIR / 'submission.csv', index=False)\n"
          "pd.DataFrame({'id': sub.id, 'prob_A_e66': pc, 'prob_B_r21d': ph, 'skor': score}).to_csv(OUT_DIR / 'e76_test_probs.csv', index=False)\n"
          "print('submission.csv ditulis:', len(out), 'baris')")
chk = ''.join(cells[12]['source']).replace("Path('/kaggle/input/e66-code')", "Path('/kaggle/input/e76-code')").replace("'e66_mix_w2-5fold+full_thr0.5_LB0.8512.csv'", repr(REF))
tr = ''.join(cells[13]['source']) + (
    '\n\n### Cabang B: R(2+1)D crop tangan (E76)\n\n'
    '- Crop: `code/training/e76_crops.py` (box sama dengan `e76_hand.py`; train: median jendela 30 frame berpusat, test: median 30 frame sequence).\n'
    '- Label klip dari **anotasi interval v2 tim** (`code/training/cheat_intervals_compact_v2.txt`): video normal → 0; klip video cheat dengan ≥ 50 % frame di interval → 1, ≤ 20 % → 0, sisanya tidak dipakai. Ditambah kepala 8 perilaku (bobot 0,3).\n'
    '- Augmentasi: crop/skala acak, flip, warna, grayscale, geser waktu ±6 frame. AdamW (1e-4 backbone, 1e-3 kepala), 4 epoch, batch 12, AMP.\n'
    '```\n'
    + ''.join(f'SEED={s.split("_s")[-1] if "_s" in s else 42} TAG={s} python e76_video.py 0,1,2,3,4 && SEED={s.split("_s")[-1] if "_s" in s else 42} TAG={s} python e76_video.py full\n' for s in C['seeds'])
    + '```\n- Konstanta gabungan: `python e76_consts.py ' + f'{C["a"]} {",".join(C["seeds"])} <nama>' + '` (OOF train saja).')
new = [md(intro), cells[1], code(cfg), cells[3], code(lib), load_md, load, cells[7], run, wr_md, wr, cells[11], code(chk), md(tr), cells[14]]
for c in new:
    if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
nb['cells'] = new
json.dump(nb, open(R / 'final_e76' / 'final_e76_inferensi.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('notebook ditulis,', len(new), 'sel')
