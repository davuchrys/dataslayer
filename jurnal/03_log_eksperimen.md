# Log Eksperimen

Target minimal: **macro-F1 ≥ 0,76** (CV GroupKFold per subjek). Selama di bawah target, upgrade dari model terbaik saat ini.

| ID | Tanggal | Notebook | Model / perubahan | CV macro-F1 | Public LB | Catatan |
|---|---|---|---|---|---|---|
| E1 | 16 Nov | 03_baseline_efficientnet | EfficientNet-B0 fine-tune penuh, frame utuh 224×384, 1 frame acak per klip, rata-rata 8 frame | ±0,51–0,58 (fold 0, epoch 1–3; dihentikan) | — | Loss train turun cepat (1,23 → 0,16) tapi F1 validasi ≈ acak. Model menghafal penampilan subjek. ±2 menit per epoch di RTX 4050, jadi 5 fold ±1,5–2 jam. **Dihentikan** dan diganti pendekatan backbone beku + fitur sekali ekstrak. |
| E2 | 16 Nov | 04_crop_fitur | Crop orang (YOLOv8n) + DINOv2 ViT-S/14 beku, mean+std per klip → regresi logistik | 0,5812 (thr 0,5) / 0,5821 | — | Crop benar (badan, tangan, meja masuk). Fitur statis belum cukup. |
| E3–E5 | 16 Nov | 05_model_temporal | Fitur DINOv2 + model temporal: MSD 0,585 · 1D-CNN+8 perilaku 0,574 · BiGRU 0,571 · BiGRU+8 perilaku 0,570. Final MSD × 3 seed | 0,5828 (thr 0,55) | — (tidak di-upload) | Tingkat video pun cuma 0,59 → masalah di **fitur**, bukan noise label. Peeking benar 40%, Using_Smartwatch 48%. Kotak orang sedikit membantu (+0,006). |
| E6 | 16 Nov | 06_fitur_pose | Fitur pose YOLO11s-pose (49 fitur/frame, tiap 2 frame + interpolasi) + 1D-CNN + 8 perilaku, 3 seed. Pembanding: pose_gru_beh 0,616 · pose_gru 0,606 · pose_msd 0,593 · pose+DINOv2 0,577 | **0,6234** (1 seed 0,628) | — (belum) | Naik +0,04 dari E5. Tingkat video **0,733**. DINOv2 malah merusak (menghafal identitas). Terlemah: Reading_Hidden_Notes 46%, Repeated_Peeking 47%. |
| E7 | 16 Nov | 07_fitur_tangan | Crop 2 tangan (dari keypoint) + DINOv2 beku. Tangan saja 0,604 · pose+tangan 0,587 · pose saja 0,629 | 0,6238 (pose, 3 seed, noise 0,05) | — | Fitur tangan **tidak membantu**; pose tetap terbaik. |
| E8 | 16 Nov | 08_struktur_test | Model E6 + pasca-proses struktur test: 96 rantai → 12 grup orang+kamera (ARI validasi 1,0) → top-4 per grup = cheat. Simulasi OOF: per sequence 0,620 · rata-rata rantai 0,735 · top-8 per orang 0,754 · **top-4 per orang+kamera 0,803** | **0,8034** (simulasi) | **0,6566** | File: `e8_e6_pose_conv_beh_D.csv`. Dipakai dengan asumsi boleh; menunggu jawaban panitia. |
| E9 | 16 Nov | (skrip) | Model E6 + penugasan 8 perilaku per grup (Hungarian) | 0,879 (simulasi) | — | Normalisasi fitur per grup merusak (0,72–0,75). |
| E10 | 16 Nov | (skrip, akan jadi notebook 09) | Model **tingkat video**: pose + 1D-CNN/BiGRU pada jendela panjang 240–390 frame (8–13 detik), video test disusun dari rantai. Ensemble 6 model. Tanpa grup 0,870 · + Hungarian 8 perilaku **0,966** | **0,9658** (simulasi) | (menunggu upload) | Akurasi 8 perilaku 95%. File: `e10_ens_H.csv` (dan `e10_ens_bebas.csv` tanpa asumsi grup). |

## Pelajaran

- **E1:** fine-tune penuh pada 26 subjek terlalu mudah overfit ke identitas orang. Butuh:
  1. Crop orang supaya model fokus ke tubuh/tangan, bukan latar dan skala.
  2. Backbone beku (paper #3, #4) supaya tidak menghafal subjek.
  3. Model temporal di atas fitur per frame, untuk pola gerakan dan klip yang ambigu.

- **E2-probe (04_crop_fitur):** crop YOLO + DINOv2-S beku, mean+std per klip, regresi logistik C=0,01 -> OOF F1 0,5812 (thr 0,5) / 0,5821 (thr 0,56). Fitur statis per klip belum cukup; lanjut ke model temporal (05).
- **E3–E5:** model temporal di atas fitur tampilan global tidak menolong (semua ±0,57–0,585). Upgrade berikutnya: **fitur pose** (keypoint kepala & tangan) di notebook 06.
- **E6:** fitur pose (tidak bergantung identitas) > fitur tampilan. Skor video 0,73 vs klip 0,62 → konteks lebih panjang sangat membantu.
- **Struktur test:** 1.515 sequence = potongan berurutan dari **96 video** (urutan id diacak, tapi ujung-ujung frame nyambung). Pemakaiannya menunggu konfirmasi panitia.
- **Jawaban panitia (16 Nov, 21.17):** memanfaatkan kemiripan antar-sequence test **tidak diperbolehkan** → E8, E9, E10 dibatalkan (file dipindah ke `submissions/_dilarang_panitia/`, submission E8 di Kaggle tidak akan dipilih). Pretrained (Hugging Face, YOLO) dan GPU cloud **boleh**; VLM **tidak boleh**. Model sah terbaik saat ini: E6 per sequence (CV 0,623).

## 16–17 Nov 2026 (malam) — E11–E13
| Kode | Metode | CV / indikator | Catatan |
|---|---|---|---|
| E11 | DINOv2 ViT-B/14-reg beku (full frame / crop) + LR 8 kelas per sequence | F1 0,55 (full), 0,58 (crop) | Tidak lebih baik dari DINOv2-S crop (0,59). Skor 0,7507 tim lain berasal dari grouping test (dilarang #27). |
| E12 | Ensemble pose + E2 + DINOv2-S + ViT-B crop, threshold untuk prior test ~15% | AUC 0,70, F1@prior 0,646 | Kenaikan kecil dari ensemble. |
| E13 | **Multiple Instance Learning** (CHEESE, arXiv 2402.06107) pada pose: video cheat = kantong berisi sebagian klip cheat, video normal = semua klip normal; top-r (r=2 dari 8 klip) | AUC video 0,91; klip >0,5: 9,7% di video normal, 36,7% di video cheat; **test 16% cheat pada threshold 0,5** | Dugaan: label test per momen (bukan per video). Prediksi tetap per sequence (legal). File: `submissions/e13_mil_pose_thr0.5.csv` → **LB 0,7540** (17 Nov, legal) |

Pelajaran: file tim lain yang hanya 11% cheat (sub_clip_state) tidak mungkin mencapai macro-F1 0,75 bila test ~50% cheat → label test kemungkinan per momen. Ini menjelaskan LB rendah model per-video kita (prediksi 33–50% cheat).

### 17 Nov — E16–E19 (Sub-Pseudo-Label + proxy aturan fase)
- Proxy baru "aturan fase": label klip = video cheat DAN mulai ≥ 7.5 dtk (klip 6.5–7.5 dtk dibuang). E13 di proxy = 0.766 (LB 0.754) → proxy cukup nyambung.
- E16 SPL (MLP pose, label lunak = skor OOF guru MIL^0.5): proxy 0.786.
- E18 SeqNet dilatih langsung pakai label fase: 0.753 (lebih jelek).
- MIL DINOv2-S: AUC video 0.77 (jelek). MIL pose+obj YOLO: 0.909 (tidak lebih baik).
- **E19 = rata-rata(SPL pose p0.5, MIL f0.1), thr 0.45**: proxy 0.80, menang di 5/5 fold vs E13; test cheat 15.5%, beda 49 baris dari E13. File `submissions/e19_spl05_milf01_thr0.45.csv`.
- E20: DINOv2-B beku (crop+full, mean+std) + LR 8 kelas dengan label fase, lam 0.1 → proxy 0.775 sendirian.
- **E21 = 0.6·rata(SPL p0.5, MIL f0.1) + 0.4·E20, thr 0.45** → proxy 0.817 (E13 0.766), menang 5/5 fold. File `submissions/e21_pose_vis_blend_thr0.45.csv`.
- **E21 LB 0,7291** (turun dari 0,7540). Proxy fase (0,817) meleset untuk selisih kecil. Temuan: di train, klip cheat menurut aturan fase = 24,6%; model memprediksi 20–23% positif di OOF tetapi hanya 13,5–16% di test. E21 (13,5% positif) < E13 (16%). Dugaan: model kurang yakin di test (resolusi/kamera beda) → uji E13 dengan threshold lebih rendah (`e22_e13_thr0.3.csv`, 22% positif).

## 17 Nov 2026 (malam): E25 ranking + E26 RTMW/Gaze-LLE
- E24: ekstraksi RTMW-x (133 titik: wajah 68, jari 2×21) + Gaze-LLE (dinov2_vitb14_inout) untuk frame yang sama dengan YOLO pose (tiap 2 frame). Test 14 mnt, train 65 mnt.
- E26: fitur `feat_rtmw` (23 dim: yaw/pitch/roll wajah, posisi & buka-genggam tangan, jarak 2 tangan, kecepatan) dan `feat_gaze` (11 dim: titik pandang relatif kepala, inout, puncak/entropi heatmap, kecepatan). 9 kombinasi MIL f0.3 (3 seed × 5 fold).
- Terbaik: **pose + body(garis A) + rtmw + gaze**: proxy AUC 0.8624, macro-F1 0.8104, 5/5 fold naik, 18.5% positif test → **LB 0.8213** (naik dari E13 0.7540). File `submissions/F1/01_tertinggi_mil_pose-body-rtmw-gaze_f0.3_F10.8104.csv`.
- Beda dengan E21 (LB 0.7291): tanpa DINOv2 (fitur tampilan), tanpa SPL, satu model MIL saja, positif 18.5% vs 13.5%; 103 baris beda (90 baris E26=cheat, E21=normal).
- Ranking lengkap: `submissions/AUC|F1/_ringkasan.csv` (skrip scratchpad exp25_rank_all.py, exp25_folders.py, exp26_rtmw_gaze_feat.py).
- **18 Nov: E26 epoch 30** (proxy macro-F1 0.8108, beda 37 baris dari E26) → **LB 0.7998** (turun 0.0215 dari 0.8213). Pelajaran: perubahan puluhan baris bisa menggeser public LB ±0.02; selisih proxy < 0.007 (variasi seed) tidak bisa dipakai memilih model.

## E29 — Varian B: semua frame (19 Nov)
- Ekstraksi ulang YOLO pose + RTMW + Gaze-LLE di frame ganjil (`exp29_odd_extract.py`), digabung dengan frame genap lama → semua frame (ST=1). Fitur di `feat_*_s1`.
- Latih persis setelan E26 (frac 0.3, beh 1.0, 3 seed). Label lama (video).
- Proxy fase: F1 0.8054 | AUC 0.8597 | fold [0.828 0.817 0.764 0.793 0.819] | test positif 297 | beda dari file LB 0.8213: 30 baris.
- Pembanding: E26 3 seed 0.8104 (seed beruntung), E26 10 seed 0.8043. Selisih masih dalam noise (<0.007).
- **LB publik: 0.8092** (E26 0.8213). Turun 0.012 dengan 30 baris beda — masih dalam rentang ayunan LB (±0.02). Kesimpulan: semua frame dengan label lama tidak membantu; fitur `_s1` disimpan untuk varian D (anotasi).

## Analisis kesalahan E26 per perilaku (19 Nov, OOF proxy fase)
- 6248 klip dinilai, 841 salah: **FN 568** (cheat terlewat) vs FP 273.
- Salah terbanyak: Reading_Hidden_Notes 32% (FN 228), Repeated_Peeking 29% (FN 208), Using_Smartwatch 16% (FN 110), Looking_Around 12% (FP 100), Checking_Smartwatch 8% (FP 61). Looking_Under_the_Desk hanya 5%.
- Skor rata2 video cheat per detik: 0.1 (0–6 s) → puncak 0.81 (detik 9) → turun ke ~0.45 (detik 14–17). Error video cheat detik ≥13: 51%.
  Dua kemungkinan: perilaku curang memang berhenti/jarang di akhir (label proxy salah) ATAU model gagal. Anotasi manual yang bisa memastikan.
- 23 video cheat hampir seluruhnya terlewat (skor <0.3), mayoritas kamera front, Reading_Hidden_Notes & Repeated_Peeking.

## E30 — Label anotasi manusia (onset) dari teman (19 Nov)
- Anotasi: 182 pasangan, hanya detik MULAI (tanpa selesai), onset median 8,2 s; side = start + lag/30. File: `anotasi_teman/human_annotations_handoff/`.
- Label klip: after = clip(start/30 + 1 − onset, 0, 1); cheat_fase = video cheat & after ≥ 0.5; klip 0.2 ≤ after ≤ 0.8 dibuang (boundary). Sebelum onset → perilaku "Writing" (idx 0) untuk kepala 8 perilaku.
- Setelan persis E26 (fitur, arsitektur, 3 seed, fold subjek kita). MODE=phase (supervisi per klip saja) / both (MIL + fase). Skrip `exp30_human.py`, evaluasi `exp30_eval.py`.

| Model | F1 manusia @0.5 | AUC manusia | F1 proxy lama | test positif | beda dari 0.8213 |
|---|---|---|---|---|---|
| E26 MIL (LB 0.8213) | 0.7910 | 0.8480 | 0.8104 | 281 | 0 |
| B semua frame MIL (LB 0.8092) | 0.7869 | 0.8458 | 0.8054 | 297 | 30 |
| C fase (genap) | 0.8004 | **0.8828** | 0.7972 | 250 | 123 |
| C MIL+fase (genap) | 0.7962 | 0.8777 | 0.8055 | 248 | 65 |
| D fase (semua frame) | 0.7945 | 0.8801 | 0.7931 | 252 | 127 |
| D MIL+fase (semua frame) | 0.7917 | 0.8755 | 0.8014 | 261 | 64 |

- AUC naik +0.035 (di atas noise). F1@0.5 naik tipis (+0.004 s/d +0.009). Threshold terbaik model fase cenderung 0.55–0.6 (nested-CV F1: C fase 0.8028, C MIL+fase 0.8047 vs E26 0.7880).
- Catatan: model fase dilatih ke definisi label yang sama dengan evaluasinya → sebagian keunggulan by construction. Semua frame (D) tidak lebih baik dari genap (C).

### E30/E31 lanjutan — varian + 10 seed + ensemble (label manusia)
- 3 seed: semua varian fase AUC 0.875–0.887 (E26 0.848). Fitur peek/gzreg, hid256, epoch30, K16: beda antar-varian ≤0.01 (noise).
- 10 seed baru (100–109) mengonfirmasi: fase+peek AUC 0.8895 F1 0.8054; fase 0.8884/0.8040; MIL+fase 0.8794/0.7997.
- Ensemble 13 seed (e31_*): **ens 4 varian fase** F1 0.8090 AUC 0.8891 proxy-lama 0.8088 (beda 104 baris dari 0.8213); **fase+peek + MIL+fase** F1 0.8068 AUC 0.8882 proxy-lama 0.8112 (beda 90).
- CSV disiapkan (thr 0.5, belum diupload): `submissions/e31_anotasi_ens4fase_13seed_thr0.5.csv` (241 positif), `submissions/e31_anotasi_fasepeek+MILfase_13seed_thr0.5.csv` (233 positif).
- **LB: fasepeek+MILfase 13 seed = 0.7671** (turun 0.054 dari E26 0.8213). 90 baris beda: 69 cheat→normal, 21 normal→cheat (positif 281→233). Label anotasi/proxy tidak sejalan dengan label test; ens4fase (241 positif, arah sama) tidak diupload.

### Blend E26 + VideoMAE (teman, Daifullah) — LB 0.7819 (19 Nov)
- File: sub_e26_video_singleprob_blend.csv. Dibanding E26: positif 281 -> 239; 56 baris 1->0, 14 baris 0->1 (70 berubah).
- Baris 1->0 punya prob E26 median 0.64, ada yang sampai 0.95, jadi blend membatalkan prediksi cheat yang yakin.
- Polanya sama dengan E31 (LB 0.7671, positif 233): dari 56 baris 1->0, 36 juga diubah 1->0 oleh E31.
- Dua kali mengurangi positif E26, dua kali LB turun ~0.04. Indikasi: baris positif E26 sebagian besar benar. Mengurangi positif merugikan.

### E32 — fitur interaksi pandang-tangan (geometri, dari cache RTMW/Gaze-LLE) di bawah MIL E26 (19 Nov)
- feat_inter (14 dim): jarak titik pandang ke tiap tangan, heatmap di posisi tangan, sudut siku, pergelangan vs pinggul, massa heatmap bawah/kiri/kanan/luar badan, kecepatan. feat_inter12 = tanpa massa kiri/kanan (bergeser train 0.29 vs test 0.46).
- Proxy F1: E26 0.8104 | +inter14 0.8051 | +inter12 0.7993. Label manusia: 0.7910 / 0.7868 / 0.7825. AUC video 0.9448 / 0.9399.
- Positif test: 281 -> 256 / 267 (arah mengurangi positif, yang dua kali merugikan LB).
- Kesimpulan: tidak membantu, tidak diupload. Crop+DINOv2 tidak diulang (E7/E11/E21 sudah gagal).

### E33 — skrining arsitektur/training di atas fitur E26 (label video MIL), 3 seed per varian (19 Nov)
- Riset: augmentasi time-series (noise, time-warp), modality dropout, EMA, loss MIL per-instance (top-k CE), TCN dilated multi-skala, Transformer 2 lapis.
- Proxy F1 (ensemble 3 seed) | rata2 per seed | label manusia: base 0.8104 | 0.8052±0.0015 | 0.7910; **base seed lain (100–102) 0.8001** | 0.7972 | 0.7814;
  noise0.1 0.8075 | tscale0.2 0.8067 | gdrop0.3 0.8054 | ema0.99 0.8100 | inst1 0.8004 | tcn 0.8030 | tf 0.7979.
- **Setelan yang sama dengan seed lain turun 0.010.** Semua varian berada di dalam rentang noise seed itu → tidak ada yang menang. Seed E26 (42/7/2024) termasuk beruntung di proxy.
- Penilaian hanya dari OOF train (tanpa statistik prediksi test, sesuai FAQ #67).

### E34 — semua frame (fitur _s1, sesuai FAQ #66) + setelan E26, 15 seed (19 Nov)
- Seed 42,7,2024 + 100–111; 75 bobot di models/e34_s1_15seed_weights/. 3 seed pertama identik dgn E29 (max |d| 3e-8).
- Proxy F1: E26 (genap, 3 seed) 0.8104 | E29 (semua frame, 3 seed) 0.8054 | **E34 (semua frame, 15 seed) 0.8013**; label manusia 0.7910 / 0.7869 / 0.7824.
- Per seed 0.7973±0.0035; ensemble 3 seed acak 0.8007±0.0024 (0.793–0.807) → E29 termasuk seed beruntung. Ambang datar (0.45–0.55 ≈ 0.801), 0.5 dipertahankan.
- CSV: submissions/e34_mil_semuaframe_15seed_thr0.5.csv (belum diupload).
- **LB E34 = 0.8234** (19 Nov) — tertinggi, di atas E26 0.8213, dan memakai semua 30 frame (aman FAQ #66). OOF lebih rendah dari E26/E29 tapi LB lebih tinggi → rata-rata 15 seed menstabilkan. Dokumentasi: jurnal/08_model_e34.md.

## E35–E36 (19–20 Nov) — penghalusan fitur & multi-stream keypoint (riset MiGA/PoseC3D/GCN)
Semua pemilihan dari OOF train (FAQ #67); semua 30 frame; normalisasi keypoint per frame (pusat tengah bahu, skala lebar bahu).
| Varian (OOF, macro-F1 proxy / manusia / AUC manusia) | sendiri | + E34 (rata-rata) |
|---|---|---|
| E34 15 seed (acuan) | 0,8013 / 0,7824 / 0,845 | – |
| E35 smoothing k3 / k5 (5 seed) | 0,8021 / 0,8036 | noise |
| E36 joint (65 titik RTMW × x,y,conf; conv, 5 seed) | 0,7964 / 0,7820 / 0,840 | 0,8101 / 0,7947 / 0,859 |
| E36 bone (68 ruas; conv, 5 seed) | 0,7989 / 0,7882 / 0,859 | 0,8164 / 0,8025 / 0,872 |
| E36 motion joint / bone | 0,667 / 0,631 | turun |
| E36 GCN (ST-GCN + adjacency dipelajari, 3 seed, bf16) | 0,7955 / 0,7834 / 0,846 | 0,8157 / 0,8002 / 0,870 |
| E36 heatmap 3D-CNN ala PoseC3D (3 seed) | 0,7397 / 0,7338 / 0,810 | 0,8024 / 0,7871 |
| **E34 + joint + bone + GCN (rata-rata sama bobot)** | **0,8273 / 0,8133 / 0,880** | naik di 5/5 fold |
Ambang datar 0,4–0,5 → 0,5. CSV kandidat: `submissions/e36_blend_e34-joint-bone-gcn_thr0.5.csv` (belum diupload).
Fallback usul Moreno (klip pose jelek → DINOv2 MIL): turun (0,800 → 0,757). Error tidak menumpuk di klip pose jelek.
Opsi 100DOH hand-object: bobot di Google Drive 404, Hands23 server tidak merespons → diganti YOLO26x deteksi objek (E38).

## E37–E38 (20 Nov) — YOLO26x-pose & YOLO26x deteksi objek (5 seed, OOF train saja)
| Varian | proxy / manusia / AUC manusia | dalam ensemble E34+joint+bone+GCN |
|---|---|---|
| E34 5 seed (acuan pasangan) | 0,8010 / 0,7822 / 0,845 | – |
| E37: pose & body dari YOLO26x-pose (ganti YOLO11s), RTMW/gaze tetap | 0,8053 / 0,7861 / 0,845 | +y26: 0,8289 / 0,8131 (sama) |
| E38: + 9 fitur objek YOLO26x (buku/HP/remote: conf, jarak ke tangan, luas) | 0,8026 / 0,7901 / 0,852 | +obj26: 0,8249 / 0,8108 (turun) |
Sinyal objek di train: "buku" paling sering di Writing_Answers (kertas jawaban), HP sedikit lebih sering di Reading_Hidden_Notes (0,05 vs ~0,025) → lemah.
Kesimpulan: keduanya dalam noise; ensemble terbaik tetap E34 + joint + bone + GCN.
Catatan: bobot .pt E36 (joint/bone/GCN) belum disimpan (SAVE tidak di-set) → perlu dilatih ulang dengan SAVE untuk notebook final.

## E36b (20 Nov) — latih ulang dengan bobot tersimpan + tambah seed
- joint 15 seed (`models/e36_joint_15seed_weights/`, 75 .pt), bone 15 seed (`e36_bone_15seed_weights/`, 75), GCN 6 seed (`e36_gcn_6seed_weights/`, 30). E34 tetap 75 .pt.
- OOF ensemble E34 + joint15 + bone15 + GCN6 (rata-rata sama bobot): proxy 0,8272 · manusia 0,8129 · AUC manusia 0,878. Per fold 0,842 / 0,841 / 0,780 / 0,803 / 0,866. Ambang 0,5.
- Reproduksi: 255 bobot dimuat ulang → prediksi test identik (selisih maks ~1e-6, 0 label beda). Skrip `verify_e36.py`.
- CSV kandidat: `submissions/e36b_blend_e34-joint15-bone15-gcn6_thr0.5.csv`; probabilitas: `models/e36b_blend4_test_probs.csv`.
- **LB (20 Nov): 0,7968**, turun dari E34 0,8234 (−0,027), padahal OOF naik +0,026 (proxy) / +0,031 (manusia). Kenaikan OOF dari aliran keypoint mentah (joint/bone/GCN) **tidak terbawa ke test**. E34 tetap terbaik; E36b tidak dipilih sebagai final.

## E39 (20 Nov) — uji lintas kamera (diagnosis kenapa E36b turun di LB)
- Cek resolusi: frame train sudah di-resize 640×360 JPG q95 (notebook 02), sama dengan test → bukan penyebab.
- Temuan kepatuhan: `exp24` (RTMW frame genap) mengisi kotak orang yang hilang dari frame sebelumnya tanpa batas sequence. Di train 0 kejadian. Notebook final wajib pakai pengisian di dalam sequence (seperti `exp29`).
- Setup: `exp33_arch.py` opsi `cam` → latih hanya 1 kamera (subjek fold validasi tetap terpisah), nilai OOF di kamera sama vs kamera lain. E34/joint/bone 3 seed, GCN 2 seed. Skrip `eval_cam.py`.

| Aliran | F1 manusia kamera sama | F1 manusia kamera lain | AUC manusia kamera lain |
|---|---|---|---|
| E34 | 0,782 | **0,490** | 0,599 |
| bone | 0,773 | 0,330 | 0,598 |
| joint | 0,778 | 0,239 | 0,524 |
| GCN | 0,766 | 0,242 | 0,537 |
| E34+bone | 0,798 | 0,455 | 0,597 |
| E34+joint+bone | 0,799 | 0,347 | 0,592 |
| E34+joint+bone+GCN (=E36b) | **0,801** | 0,280 | 0,606 |

Kesimpulan: aliran keypoint mentah menaikkan skor di kamera yang sama, tapi jauh lebih rapuh saat sudut kamera berubah. Urutan "kamera lain" (E34 > E36b) searah dengan LB (0,8234 > 0,7968), sedangkan OOF biasa berlawanan. AUC lintas kamera E36b (0,606) setara E34 (0,599), jadi pada blend yang ambruk terutama kalibrasi di ambang 0,5; joint/GCN sendiri juga turun AUC-nya (0,52–0,54).

## E39b (20 Nov) — augmentasi untuk ketahanan sudut kamera (3 seed; OOF biasa + lintas kamera)
- joint/bone: aug1 = rotasi ±15°, skala 0,8–1,2, skala horizontal 0,6–1,15, shear ±0,2 (per klip); aug2 = aug1 + flip kiri-kanan (titik/ruas kiri↔kanan ditukar). `exp39_aug.py`.
- E34: noise 0,1 / time-warp 0,2 / modality dropout 0,3 / gabungan.

| Varian | OOF proxy | OOF manusia | Lintas kamera (manusia) | AUC lintas |
|---|---|---|---|---|
| E34 | 0,805 | 0,787 | 0,490 | 0,599 |
| E34 noise / tscale / gdrop / gabungan | 0,807 / 0,806 / 0,800 / 0,802 | 0,788 / 0,788 / 0,782 / 0,783 | 0,490 / 0,485 / 0,480 / 0,495 | 0,594 / 0,595 / 0,623 / 0,635 |
| joint → aug1 / aug2 | 0,804 → 0,802 / 0,780 | 0,791 → 0,790 / 0,770 | 0,239 → 0,261 / 0,250 | 0,524 → 0,465 / 0,496 |
| bone → aug1 / aug2 | 0,799 → 0,788 / 0,773 | 0,789 → 0,778 / 0,761 | 0,330 → 0,352 / **0,453** | 0,598 → 0,626 / 0,595 |
| E34 + bone | 0,818 | 0,805 | 0,455 | 0,597 |
| **E34 + bone aug1** | 0,817 | 0,802 | **0,485** | 0,605 |
| E34 + bone aug2 | 0,811 | 0,796 | 0,488 | 0,600 |
| E34 + joint aug1 + bone aug1 | 0,820 | 0,806 | 0,352 | 0,585 |

Kesimpulan: augmentasi E34 tidak mengubah apa-apa (noise). Joint tetap rapuh walau diaugmentasi → buang. Bone + flip paling tahan kamera tapi OOF turun. E34 + bone aug1 satu-satunya yang naik di OOF (+0,015 manusia) tanpa turun di lintas kamera (0,485 vs 0,490, dalam noise).

## Notebook final E34 (20 Nov) — uji jalan penuh
- `final_e34/final_e34_inferensi.ipynb` + `final_e34/code/` (e34_pipeline.py, e34_features.py ST=1, src/). Semua sel dijalankan berurutan di laptop (RTX 4050): **45 menit** untuk 1.515 sequence, 75 model.
- Dibanding CSV E34 asli: **2 label beda dari 1.515** (prob asli 0,4875/0,4871 → 0,5003/0,5017); selisih prob rata-rata 0,002, maks 0,085. Penyebab: angka fp16 YOLO/Gaze-LLE dengan komposisi batch berbeda (ekstraksi asli membatch lintas sequence; tiap gambar tetap diproses sendiri).
- Output: `final_e34/submission.csv`, `final_e34/e34_test_probs.csv`. Untuk Kaggle offline perlu cache torch hub (DINOv2) → TORCH_HOME.

## E39c (20 Nov) — kandidat E34 (15 seed) + bone aug1 (15 seed)
- bone aug1 15 seed, bobot `models/e39_boneaug1_15seed_weights/` (75 .pt). Blend rata-rata sama bobot dengan E34 (75 .pt).
- OOF: proxy 0,8182 · manusia 0,8033 · AUC manusia 0,873 (E34: 0,8013 / 0,7824 / 0,845). Naik di 5/5 fold (manusia 0,814/0,823/0,783/0,766/0,827 vs E34 0,810/0,778/0,767/0,755/0,796). Ambang 0,5 (kurva datar 0,45–0,5).
- Lintas kamera (3 seed, E39b): 0,485 vs E34 0,490 → setara.
- Reproduksi dari bobot: selisih maks 6,5e-7, 0 label beda. CSV: `submissions/e39c_blend_e34-boneaug1-15seed_thr0.5.csv`.
- Opsi b: `submissions/e34_notebookfinal_perseq_thr0.5.csv` (output notebook final E34, 2/1515 label beda dari E34 asli).
- **LB E39c: 0,8008** (E34: 0,8234) → turun 0,023, padahal OOF +0,021 dan lintas kamera setara. Saringan lintas kamera (3 seed) tidak cukup memprediksi LB untuk kasus ini (selisih 0,005 di lintas kamera ≈ noise). Kesimpulan sementara: semua penambahan aliran keypoint mentah (E36b, E39c) naik di OOF tapi turun di LB; E34 tetap kandidat utama.
- **LB notebook final E34 (opsi b): 0,8210** (E34 asli 0,8234) → turun 0,0024 dari 2 label yang berbalik 0→1 (prob 0,487 → 0,500/0,502, efek numerik fp16 + komposisi batch). Skala: ~1 label ≈ 0,001 LB. Notebook dijalankan di GPU lain (mis. Kaggle T4) bisa membalik label dekat 0,5 lagi.

## E40–E42 (20–21 Nov): uji metode lain, hanya OOF train (detail di jurnal 09 bagian C)
F1 manusia OOF / lintas setup (latih subjek A, nilai subjek B {16,20,21,22,23,25,26}), ambang 0,5.
- E40 (3 seed, di atas fitur E34): base 0,787 / 0,769 · adv0,1 0,786 / 0,763 · adv0,5 rusak 0,509 · boxaug 0,784 / 0,758 · **bgneg 0,790 / 0,770** · sdrop 0,767 / 0,745 · semua 0,777 / 0,750. bgneg naik tipis, masih dalam noise.
- E42 V-JEPA 2.1 ViT-B beku (MIT) + kepala MIL (3 seed): 0,646 / 0,516. Probe: kamera 100%, perilaku 22% → fitur didominasi pemandangan. Blend 0,2 dengan E34 tidak berubah.
- E41 PoseC3D SlowOnly pretrained K400 (pyskl, Apache-2.0), heatmap joint R32, 10 epoch, 1 seed: 0,659 / 0,552 (E34 seed pertama 0,777 / 0,766). Blend 0,2 tidak membantu. Setelan dikecilkan (kaki kosong, normalisasi badan atas), belum vonis umum. Rerun 21 Nov: tanpa pretrain 0,637, limb pretrained 0,656 (full saja).
- Lintas setup juga tidak meramal LB: E36b terbaik di lintas setup (0,795) tapi LB terendah (0,7968).
- Kesimpulan: tidak ada yang mengalahkan E34. Belum ada yang diupload.

## E43 (21 Nov): bgneg 0,5 di setelan E34 persis (15 seed 42,7,2024,100–111 × 5 fold)
- `exp33_arch.py` SFX=_s1 `{"bgneg":0.5,"seeds":[...15]}`, bobot `models/e43_bgneg_15seed_weights/` (75 .pt), prediksi `models/e43_bgneg_s1_seeds15_*seed.npy`.
- OOF (vs E34 15 seed): manusia 0,7885 vs 0,7824 · proxy 0,8057 vs 0,8013 · AUC 0,846 vs 0,845 · normal→positif 7,6% vs 8,5%. Per fold: 0,810/0,790/0,785/0,752/0,802 vs 0,810/0,778/0,767/0,755/0,797 (naik 3, sama 1, turun tipis 1).
- CSV: `submissions/e43_bgneg_e34setelan_15seed_thr0.5_LB0.8283.csv` (ambang 0,5 tetap; 22/1515 label beda dari E34). Penulis CSV (`write_csv.py`) diverifikasi mereproduksi CSV E34 asli (0 beda).
- **LB E43: 0,8283** (E34 0,8234) → naik 0,0049. Terbaik sejauh ini; OOF dan LB searah kali ini.

## E44–E45 (21 Nov), detail di jurnal 10 bagian 4
- E44 varian loss WSVAD di atas bgneg (bobot, bgk, hard neg, rank, RTFM, smooth, sparse): F1 manusia 0,787–0,794, semua dalam noise.
- E45 gerak padat (optical flow DIS OpenCV per wilayah tubuh, 60 dim) + fitur E34 + bgneg (3 seed): F1 manusia 0,798 vs 0,790, AUC 0,855 vs 0,847, recall Reading_Hidden_Notes 42,3% vs 39,0%. Lintas setup 0,769 vs 0,770 (datar). Flow saja 0,617. Belum ada CSV (dilatih notest).

## E46 (21 Nov): fitur E34 + gerak padat (feat_flow_s1) + bgneg 0,5, setelan E34 (15 seed × 5 fold)
- Env: SFX=_s1 FLOWD=60 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1. Bobot `models/e46_flow_bgneg_15seed_weights/` (75 .pt).
- OOF: manusia 0,7989 (E43 0,7885, E34 0,7824) · proxy 0,8137 · AUC 0,861 (0,846) · normal→positif 6,8% (7,6%). Naik di 5/5 fold vs E43 (0,823/0,805/0,785/0,771/0,806 vs 0,810/0,790/0,785/0,752/0,802).
- Lintas setup (3 seed, E45): 0,769 vs 0,770 → datar.
- CSV: `submissions/e46_flow_bgneg_e34setelan_15seed_thr0.5_LB0.8275.csv`, 37/1515 label beda dari E43.
- **LB E46: 0,8275** (E43 0,8283) → selisih −0,0008 (< 1 label public). OOF +0,010 tapi LB setara; lintas setup (datar) kali ini searah LB.

## E47 (21 Nov): gerak padat v2, SEA-RAFT M (BSD-3) pada crop 360×320 + wilayah mata (72 dim), 3 seed
- `exp47_searaft_extract.py` → `processed/feat_flow2_s1/` (ekstraksi 155 menit train + 28 menit test, semua 30 frame test per sequence).
- OOF (vs E45 DIS 0,798): t0 0,789 · Taylor orde 2 0,791 (recall naik, normal→positif 9,1%). Lintas setup 0,765/0,768 vs 0,769. **Tidak membantu**; DIS tetap dipakai.

## E48 (21 Nov): label INTERVAL manual teman (awal+akhir aksi, 160 video cheat, subjek 1–17,19,20,22) di atas setelan E46, 3 seed
- File: `anotasi_teman/cheat_intervals_compact.txt` (disalin dari cheat_intervals.json teman; dikonfirmasi user: dibuat manual). Awal interval cocok onset lama (median selisih <0,4 s).
- `exp33_arch.py` opsi `ivl` (BCE per klip ke porsi frame di dalam interval, hanya video beranotasi di fold train; MIL lama tetap) dan `ivbeh` (kepala perilaku: dalam interval = perilaku, luar = Writing).
- OOF label onset (A): E45 0,798 → **iv 0,819**, ivbeh 0,813 · proxy 0,812 → 0,822/0,814 · AUC 0,855 → 0,879/0,881 · normal→positif 7,0% → 5,6%/5,3% · seed terburuk 0,808/0,809.
- Label interval (B, 20 subjek): 0,814 → 0,840/0,849.
- Naik di 5/5 fold; subjek TANPA anotasi interval (18,21,23–26): 0,781 → 0,816/0,822.
- Lintas setup (latih setup A, nilai setup B): 0,769 → **0,805 / 0,808** (pertama kali lintas setup naik jelas).
- Belum ada CSV (notest). Menunggu keputusan user untuk 15 seed.

## E48 final (22 Nov 00:01): 15 seed × 5 fold, setelan E46 + label interval
- Bobot `models/e48_iv_15seed_weights/`, `models/e48_ivbeh_15seed_weights/` (75 .pt masing-masing); prediksi `models/e48_{iv,ivbeh}_s1_seeds15_*seed.npy`.
- OOF label onset: iv **0,817**, ivbeh 0,815 (E46 0,799, E43 0,788) · proxy 0,819/0,815 · AUC 0,880/0,882 · label interval 0,840/0,848 · normal→positif 5,5%/5,2%.
- Per fold iv 0,828/0,825/0,816/0,791/0,824; ivbeh 0,821/0,823/0,813/0,786/0,830 (keduanya naik 5/5 fold vs E46 dan E43).
- CSV: `submissions/e48_iv_interval_e46setelan_15seed_thr0.5.csv` (beda 75 label vs E43, 56 vs E46), `submissions/e48_ivbeh_interval_e46setelan_15seed_thr0.5.csv` (90 vs E43, 69 vs E46); iv vs ivbeh beda 23.
- **LB E48 iv: 0,8143** (E43 0,8283) → turun 0,014, berlawanan dengan OOF (+0,029 vs E43). Bootstrap OOF (n=455): P(iv kalah ≥0,014 dari E43) = 0,3% → bukan noise sampel biasa; definisi label kita ≠ label panitia.
- Catatan penting: semua label evaluasi OOF (onset, interval) berasal dari anotasi yang sama yang dipakai untuk melatih E48 → evaluasinya melingkar. Ini kali ketiga model yang dilatih dengan anotasi (E30/E31 onset, E48 interval) naik di OOF tetapi turun di LB.

## E49 (22 Nov 01:54): interval hanya untuk positif (opsi `ivpos`), setelan E46, 15 seed × 5 fold
- Alasan: E48 turun di LB; FAQ #63.2/#72.3 → gerakan transisi/menyimpan contekan bisa tetap cheat, jadi klip di luar interval TIDAK didorong ke normal. Hanya klip ≥50% di dalam interval → target 1. MIL lama tetap.
- OOF label onset 0,797 (E46 0,799, E43 0,788, E48 iv 0,817) · proxy 0,809 · AUC 0,878 · label interval 0,794 · normal→positif 9,8% (E46 6,8%) · sesudah akhir ditebak cheat 47% (E43 42%, E48 39%) · recall RHN/Peek (label interval) 72,5%/74,5%.
- Per fold 0,816/0,799/0,775/0,781/0,812.
- Bobot `models/e49_ivpos_15seed_weights/`. CSV `submissions/e49_ivpos_interval_e46setelan_15seed_thr0.5.csv` (beda 78 vs E43, 55 vs E46, 37 vs E48 iv).
- **LB E49: 0,8395** → TERBAIK (E43 0,8283, +0,0112; E48 iv 0,8143). Arah berlawanan dari E48 (lebih banyak positif) → naik; sejalan FAQ #63.2/#72.3.

## E50 (22 Nov 20:08): varian label interval di atas E49 (15 seed × 5 fold, setelan E46 + ivpos)
- Opsi baru `exp33_arch.py` (code_e49): `ivpad` (interval diperlebar N frame di awal/akhir, FAQ #63.2/#72.3), `ivthr` (batas porsi klip di dalam interval, default 0,5).
- Varian: pad15 (±0,5 dtk), pad30 (±1 dtk), thr03 (≥30 % → cheat), w2 (bobot loss interval 2,0). Bobot `models/e50_{n}_15seed_weights/`.
- OOF (label onset A / AUC A / label interval B / normal→positif / recall interval RHN, Peek):
  - E49: 0,797 / 0,878 / 0,794 / 9,8 % / 72,5 %, 74,5 %
  - pad15: 0,790 / 0,880 / 0,782 / 10,7 % / 70,8 %, 73,9 %
  - pad30: 0,784 / 0,877 / 0,769 / 11,7 % / 69,6 %, 72,1 %
  - thr03: 0,796 / 0,881 / 0,791 / 10,1 % / 71,3 %, 75,8 %
  - w2: 0,794 / 0,878 / 0,782 / 11,1 % / **74,9 %, 78,8 %**
- Catatan: label OOF berasal dari anotasi yang sama (melingkar) dan lebih sempit dari definisi panitia, jadi turunnya F1 OOF di varian "lebih banyak positif" belum tentu berarti turun di LB (pola E48/E49).
- CSV `submissions/e50_{pad15,pad30,thr03,w2}_interval_e49setelan_15seed_thr0.5.csv`. Beda label vs E49: 20 / 31 / 10 / 15 (perubahan kecil → efek LB maksimal sekitar ±0,01–0,02).

## E53 — klasifikasi per frame, fine-tune YOLO26s-cls (23 Nov)
- Ide user: setiap frame diklasifikasi cheat/normal; sequence dianggap cheat kalau ≥ k frame cheat.
- Model: `yolo26s-cls.pt` (pretrained ImageNet, AGPL-3.0, fine-tune). Head diganti Linear(1280→1). Input 320×192, 4 epoch, AdamW 3e-4, AMP.
- Label frame: video normal = 0, frame di dalam interval anotasi = 1, sisanya diabaikan. GroupKFold per subjek.
- Data training per fold: subsample tiap frame ke-4 (normal) dan tiap frame ke-2 (positif), sekitar 28–32 ribu frame. Sekitar 9 menit per fold.
- AUC frame per fold: 0,772 / 0,774 / 0,682 / 0,782 / 0,699. Pembanding DINOv2 beku: 0,714 / 0,856 / 0,852 / 0,789 / 0,636.
- F1 sequence (label A) per aturan: ≥1 frame 0,589 (38,8 % normal → positif), ≥3 0,595, ≥10 0,602, ≥15 0,609. Rata-rata 30 frame dengan ambang OOF terbaik: 0,624 (AUC 0,697).
- Kesimpulan: jauh di bawah E49 (0,797) dan sedikit di bawah DINOv2 beku (E52, 0,615–0,663). Loss train turun ke 0,003, jadi model menghafal tampilan subjek/latar dan tidak menangkap aksinya. Satu frame tunggal tidak cukup untuk membedakan pasangan perilaku yang mirip. Tidak diupload.
- Bobot `models/e53_yolo26scls_fold{0-4}.pt`, OOF `models/e53_yolo26scls_oofframe.npy`, test `models/e53_yolo26scls_testframe.npy`.

## E51 — E49 ivpos dengan anotasi 26 subjek (23 Nov)
- Anotasi manual 48 video baru (subjek 18, 21, 23–26) dikerjakan user sendiri dengan alat yang sama. Total 208 entri; cek otomatis lolos dan 160 entri lama tidak berubah.
- Setelan identik dengan E49 (15 seed, bgneg 0,5, ivpos), hanya `IVFILE=anotasi_teman/cheat_intervals_compact_v2.txt`. Waktu training 23 menit.
- OOF label A: **F1 0,801** (E49 0,797), AUC 0,880 (0,878), normal→positif 9,9 % (9,8 %), recall RHN/Peek 71,9 % / 77,0 % (72,5 % / 74,5 %).
  - 6 subjek baru: 0,802 → 0,802.
  - 20 subjek lama: 0,796 → 0,800.
- CSV `submissions/e51_ivpos_26subjek_15seed_thr0.5.csv`, beda 28 label vs E49 (LB 0,8395). Kenaikan OOF kecil (di bawah noise LB), keputusan lewat LB.
- **LB E51: 0,8455** (23 Nov) → TERBAIK BARU (E49 0,8395, +0,006). Anotasi 6 subjek tambahan membantu; arah OOF (+0,004) dan LB searah. CSV diganti nama `submissions/e51_ivpos_26subjek_15seed_thr0.5_LB0.8455.csv`.
- Notebook final dipindah ke E51: `final_e51/final_e51_inferensi.ipynb` (kode sama dengan final_e49, bobot `models/e51_ivpos26_15seed_weights`, anotasi 208 entri). Run ulang penuh menunggu GPU kosong.

## E55 (23 Nov 20:43): varian label E50 di atas E51 (anotasi 26 subjek)
- w2 (`ivl` 2,0) dan thr03 (`ivthr` 0,3), setelan lain identik E51. Skrip `code_e49/run_e55.sh`, log `logs_e55.txt`.
- **E55 w2** (selesai 21:32, 48 mnt karena berbagi GPU dengan E54): OOF label A F1 0,795 (E51 0,801), AUC 0,880 (sama), F1 label B 0,782 (0,797), normal→positif 11,7 % (9,9 %), recall RHN/Peek **77,8 % / 78,8 %** (71,9 % / 77,0 %), F1 seed min 0,767 (0,780). Pola sama dengan E50 w2 di atas E49: recall naik, F1 OOF turun sedikit. CSV `submissions/e55_w2_26subjek_15seed_thr0.5.csv`, beda 25 label vs E51.
- **E55 thr03** (selesai 22:17): OOF label A F1 0,799 (E51 0,801), AUC 0,882 (0,880), F1 B 0,795 (0,797), normal→positif 10,1 % (9,9 %), recall RHN/Peek 71,3 % / 77,0 %, F1 seed min 0,780 (sama). Praktis setara E51. CSV `submissions/e55_thr03_26subjek_15seed_thr0.5.csv`, beda 11 label vs E51.
- **LB (23 Nov): E55 w2 = 0,8472 → TERBAIK BARU** (E51 0,8455, +0,0017 ≈ 1–2 label public); **E55 thr03 = 0,8380** (−0,0075). Pola sama dengan E49: bobot interval lebih besar (lebih banyak positif) naik di LB walau OOF turun sedikit; thr03 tidak membantu.
- Notebook final dipindah ke E55 w2: `final_e55/final_e55_inferensi.ipynb` (bobot `models/e55_w2_15seed_weights`, `ivl` 2,0). Run ulang penuh menunggu GPU kosong.

## E56 (23 Nov 22:21): lanjut arah E55 w2
- a) **w3**: `ivl` 3,0 (arah bobot interval lebih besar, yang naik di LB dua kali: E49, E55 w2).
- b) **w2lud**: w2 + awal interval Looking_Under_the_Desk dimajukan 15 frame (0,5 dtk), sesuai FAQ #82 (Under Desk cheat sejak mulai menunduk). File turunan otomatis `anotasi_teman/cheat_intervals_compact_v2_ludawal15.txt` (52 video LUD diubah, perilaku lain tetap). Perilaku RHN sengaja tidak diperlebar (FAQ Day 13: merogoh tanpa membaca = normal).
- Skrip `code_e49/run_e56.sh`, log `logs_e56.txt`.
- **E56 w3** (selesai 23:10): OOF F1 A 0,792 (E55 w2 0,795; E51 0,801), AUC 0,879, normal→positif 12,4 %, recall RHN/Peek 80,1 % / 80,0 %, F1 seed min 0,760. Lanjutan tren: recall naik, F1 OOF turun. CSV `submissions/e56_w3_26subjek_15seed_thr0.5.csv`, beda 16 label vs E55 w2.
- **E56 w2lud** (selesai 23:56): OOF F1 A 0,794 (E55 w2 0,795), AUC 0,879, normal→positif 11,8 %, recall RHN/Peek sama dengan w2, F1 seed min 0,767. Praktis setara E55 w2. CSV `submissions/e56_w2lud_26subjek_15seed_thr0.5.csv`, beda 9 label vs E55 w2.
- **LB (24 Nov pagi): E56 w3 = 0,8330** (−0,014 dari E55 w2) → bobot interval 3 terlalu besar; puncak di `ivl` 2. **E56 w2lud = 0,8472** (persis sama dengan E55 w2): 9 label yang berbeda tidak mengubah skor public (berada di bagian private, atau saling meniadakan). Final tetap E55 w2; w2lud setara di public dan sesuai FAQ #82.

## E57 (24 Nov pagi): blend MIL E55 w2 + model per-frame (ide user, jalur 13_klasifikasi_per_frame)
- Blend antar model MIL teratas (E51, E55 w2, E56 w2lud, w3; bobot sama) hanya mengubah 4–12 label, F1 OOF 0,793–0,799 → tidak dipakai (`code_e49/blend56.py`).
- Blend (1−a)·E55 w2 + a·rata-rata 30 frame model per-frame, a dipilih dari OOF train (`code_e49/blend_frame.py`). Korelasi per-frame vs w2 rendah (0,29–0,40) → saling melengkapi.
  - DINOv2-S fine-tune: a=0,1 F1 A 0,7977 / **AUC 0,8844** (w2 0,7946 / 0,8798); a=0,2 F1 A **0,7988** / AUC 0,8825 / F1 B 0,7902; a=0,4 turun.
  - RF-DETR, YOLO26, DETR: kenaikan lebih kecil atau AUC turun.
- CSV: `submissions/e57_w2_dinov2s10_thr0.5.csv` (beda 17 label vs E55 w2) dan `e57_w2_dinov2s20_thr0.5.csv` (beda 37). Inferensi tetap per sequence: tiap frame dari 30 frame sequence diprediksi model DINOv2-S (5 fold, dirata-rata), dirata-rata 30 frame, lalu digabung dengan prob MIL sequence yang sama.
- E57b (`code_e49/blend_frame2.py`): gabungan beberapa model per-frame. Terbaik OOF: w2 + 0,2·mean(DINOv2-S, YOLO26) F1 A 0,8009 / AUC 0,8844 / F1 B 0,7938 (CSV `e57_w2_dino_yolo20_thr0.5.csv`, beda 36 vs E55 w2); w2 + 0,3·mean(DINOv2-S, RF-DETR, YOLO26) F1 A 0,8004 / F1 B 0,7990 (CSV `e57_w2_dino_rf_yolo30_thr0.5.csv`, beda 57).
- Stacking regresi logistik (CV per subjek) F1 A 0,808 / F1 B 0,828 tetapi menekan positif ke 5 % normal→positif (dari 11,7 %), arah yang selalu turun di LB (E48, E31) → tidak dibuat CSV.

## E59 (25 Nov pagi): blend E55 w2 + DINOv2-B per-frame (bobot dipilih dari OOF train)
- Korelasi DINOv2-B (rata-rata 30 frame) dengan E55 w2: 0,44.
- OOF F1 A / AUC / %pos normal:
  - E55 w2: 0,7946 / 0,8798 / 11,7
  - +0,15 dinob: 0,8018 / 0,8883 / 10,5
  - **+0,2 dinob: 0,8046 / 0,8884 / 10,1**, naik di 5/5 fold
  - +0,3 dinob: 0,8066 / 0,8877 / 9,4
- Recall cheat turun sedikit, 73,3 → 72,4 % (a = 0,2). Kenaikan F1 datang dari berkurangnya positif palsu.
- Varian ambang 0,456, dipilih dari OOF supaya %pos OOF sama dengan E55 w2: F1 A 0,7985, recall 73,9 %.
- CSV:
  - `submissions/e59_w2_dinob20_thr0.5.csv` (beda 42 vs E55 w2)
  - `e59_w2_dinob20_thr0.456.csv` (44)
  - `e59_w2_dinob15_thr0.5.csv` (32)
- **LB (25 Nov pagi):** dinob20 thr0.5 = **0,8217** (−0,0255 dari E55 w2); dinob20 thr0.456 = **0,8431** (−0,0041). Keduanya turun.
  - Mengurangi positif menurunkan LB lagi (pola E48/E31).
  - Walaupun jumlah positif disamakan, sinyal DINOv2-B tetap menurunkan LB.
  - Kenaikan OOF dari model per-frame (tampilan gambar) tidak terbawa ke test. Ini cocok dengan FAQ Day 14: test berisi 6 subjek baru.
  - Final tetap E55 w2.
- **LB (25 Nov malam):** dinob15 thr0.5 = **0,8314** (−0,0158 dari E55 w2). Di thr 0.5 hasilnya turun teratur seiring bobot naik: a=0 → 0,8472, a=0,15 → 0,8314, a=0,20 → 0,8217.
- Jumlah positif hampir sama (w2 334, dinob15 332, dinob20 332). Jadi penurunan bukan karena jumlah positif, tapi karena baris yang ditukar. Dibanding w2, dinob15 mengubah 15 baris 0→1 dan 17 baris 1→0; dinob20 thr0.5 mengubah 20 baris 0→1 dan 22 baris 1→0. dinob20 thr0.456 (354 positif) hanya mengubah 12 baris 1→0 dan 32 baris 0→1, dan skornya lebih baik (0,8431). Dugaan: perubahan 1→0 dari DINOv2-B sebagian besar membuang cheat yang benar. Kesimpulan: per-frame DINOv2-B tidak dipakai di final.

## E60 (26 Nov pagi): blend E55 w2 + kombinasi model per-frame E54/E58 (OOF train saja)

- Skrip: `code_e49/blend_e58_combo.py`. Dicoba 57 kombinasi × 4 bobot (0,1/0,15/0,2/0,3), rata-rata prob 30 frame. Hasil:

  | Blend | OOF F1 A |
  |---|---|
  | w2 saja | 0,7946 |
  | terbaik keseluruhan: 0,3·mean(dinob+dino) | 0,8055 |
  | terbaik tanpa dinob: 0,2·mean(dino+detr58) | 0,7980 |

- Catatan: memilih yang terbaik dari 228 kombinasi rawan bias seleksi. Kenaikan OOF sekitar +0,01 sebelumnya juga tidak bertahan di LB (dinob: OOF +0,007 sampai +0,010, LB −0,016 sampai −0,026).
- CSV dibuat untuk dipilih user. Perubahan dihitung terhadap w2 (334 positif):
  - `e59_w2_dino_detr5820_thr0.5.csv`: 344 positif, 0→1 22, 1→0 12.
  - `e59_w2_dinob_dino30_thr0.5.csv`: 329 positif, 0→1 29, 1→0 34.
- **LB (26 Nov pagi):** A `dino+detr58 0,2` = **0,8299**, turun 0,0173 dari w2. Dugaan "cuma perubahan 1→0 yang merusak" ternyata salah: A hanya mengubah 12 baris 1→0 tapi tetap turun. Dalam tiga uji LB, semua blend model per-frame di thr 0.5 turun 0,016–0,026, meskipun OOF naik. **Jalur blend per-frame ditutup.** Final tetap E55 w2.

## E61 (26 Nov pagi): riset arah kenaikan — ensemble varian MIL, sapuan ambang, kesalahan per perilaku (OOF saja)

- Skrip: `code_e49/e61_mil_ens.py` dan `code_e49/e61_per_perilaku.py`.
- **LB vs jumlah positif test, model MIL:**

  | Positif test | Model | LB |
  |---|---|---|
  | 266 | E48 | 0,8143 |
  | 268 | E46 | 0,8275 |
  | 285 | E43 | 0,8283 |
  | 295 | E49 | 0,8395 |
  | 304 | thr03 | 0,8380 |
  | 309 | E51 | 0,8455 |
  | **333–334** | **w2 / w2lud** | **0,8472** |
  | 348 | w3 | 0,8330 |

  Puncaknya sekitar 334 positif. F1 OOF label A justru lebih suka positif yang sedikit (E48 0,817 tertinggi), jadi F1 OOF tidak meramal LB. w3 hanya menambah 15 baris 0→1 dibanding w2, tapi turun 0,014. Jadi menurunkan ambang w2 (thr 0,48 → +12 positif) kemungkinan juga turun.
- **Ensemble varian MIL:**

  | Ensemble | OOF F1 | Positif test | 1→0 vs w2 |
  |---|---|---|---|
  | w2+E51 | 0,7986 | 322 | 12 |
  | w2+w2lud+E51 | 0,7968 | 325 | 9 |
  | w2+E51+E49 | 0,7989 | 307 | 28 |

  Perubahannya kecil (≤ 28 baris).
- **Kesalahan per perilaku, E55 w2 OOF label A:**
  - Recall cheat: LUD 96,4%, Using_SW 78,4%, RHN 61,6%, **Peeking 57,2%**.
  - False positive normal: **Checking_SW 15,7%, Looking_Around 14,7%**, LUD-sebelum-onset 11,0%, Using_SW-sebelum-onset 13,0%, Writing 9,9%, Thinking 8,4%.
  - Kelemahan utama ada di dua pasangan sulit: Peeking ↔ Looking_Around dan Using ↔ Checking Smartwatch, plus RHN.

## E62 (26 Nov): fitur khusus pasangan sulit di atas E55 w2 (3 seed 42/7/2024, OOF train saja)

- `feat_sw62_s1` (5 dim, `code_e49/e62_sw_feat.py`): jarak ujung jari ke pergelangan tangan lain (FAQ #72.2). Cek train: persentil-10 Using_SW 0,09 vs Checking 0,25.
- `feat_pk62_s1` (6 dim, `code_e49/e62_peek_feat.py`): titik pandang relatif bahu/pinggul (FAQ #73.4).
- Evaluasi `code_e49/e62_eval.py`, dibandingkan dengan w2 pada seed yang sama:

  | Varian | F1 A | AUC | Recall UseSW | FP ChkSW | Recall Peek | FP LookA | Positif test |
  |---|---|---|---|---|---|---|---|
  | w2 | 0,7967 | 0,8797 | 77,2 | 15,5 | 57,5 | 14,1 | 333 |
  | +sw | 0,7975 | 0,8733 | 78,4 | 14,2 | 49,3 | 13,6 | 339 |
  | +pk | 0,7995 | 0,8757 | 77,8 | 14,7 | 56,4 | 13,7 | 313 |
  | +sw+pk | 0,8029 | 0,8785 | 77,8 | 13,5 | 50,7 | 12,8 | 302 |

- Kesimpulan: AUC tidak naik di varian mana pun, jadi daya pisah tidak bertambah. F1 OOF naik hanya karena positif berkurang (302–313), dan pola ini sebelumnya selalu turun di LB (E48, E43, E46). Recall Peeking malah turun. **Tidak dilanjutkan ke 15 seed, tidak ada CSV.**

## E63 (26 Nov): MixStyle temporal di atas E55 w2 (3 seed 42/7/2024, OOF train saja)

- MixStyle (Zhou dkk., ICLR 2021) di `code_e49/exp33_arch.py`: statistik mean/std per channel sepanjang waktu dicampur antar-sampel dalam batch (p 0,5). Tujuannya mengurangi gaya per subjek. Default mati.
- Hasil dibandingkan dengan w2 pada seed yang sama (`code_e49/e62_eval.py`):

  | Varian | F1 A | AUC | Recall UseSW | FP ChkSW | Recall Peek | FP LookA | Positif test |
  |---|---|---|---|---|---|---|---|
  | w2 | 0,7967 | 0,8797 | 77,2 | 15,5 | 57,5 | 14,1 | 333 |
  | ms setelah input, α 0,1 | 0,7902 | 0,8606 | 76,9 | 16,3 | 52,0 | 14,3 | 291 |
  | ms setelah blok temporal, α 0,1 | 0,7655 | 0,8600 | 79,6 | 20,6 | 57,7 | 21,4 | 357 |
  | ms setelah input, α 0,3 | 0,7923 | 0,8624 | 75,1 | 12,6 | 47,4 | 13,0 | 283 |

- Kesimpulan: AUC turun sekitar 0,02 di semua varian, positif test bergeser jauh (283–357), dan recall Peeking turun. Dugaan: mean/std sepanjang waktu ikut membawa sinyal perilaku (besar gerakan), jadi mencampurnya merusak informasi kelas. **Tidak dilanjutkan.**

## E64 (26 Nov): SupCon lintas subjek dan kombinasinya dengan MixStyle/fitur E62 (3 seed 42/7/2024, OOF train saja)

- SupCon (Khosla dkk., 2020) di `code_e49/exp33_arch.py`. Pasangan positif = perilaku sama dari subjek berbeda; pasangan dari subjek yang sama dibuang. Klip cheat hanya dipakai kalau ≥ 80% isinya berada di dalam interval anotasi manual tim (`cheat_intervals_compact_v2.txt`).

  | Varian | F1 A | AUC | Recall UseSW | FP ChkSW | Recall Peek | FP LookA | Positif test |
  |---|---|---|---|---|---|---|---|
  | w2 | 0,7967 | 0,8797 | 77,2 | 15,5 | 57,5 | 14,1 | 333 |
  | SupCon 0,1 | 0,7968 | 0,8800 | 77,5 | 15,2 | 56,9 | 14,1 | 335 |
  | SupCon 0,3 | 0,7978 | 0,8809 | 78,1 | 15,2 | 57,5 | 14,3 | 339 |
  | MixStyle + SupCon 0,1 | 0,7909 | 0,8609 | 77,2 | 14,3 | 50,1 | 13,7 | 288 |
  | MixStyle + SupCon 0,1 + fitur sw/pk | 0,7856 | 0,8569 | 77,2 | 13,1 | 44,2 | 14,3 | 294 |

- Kesimpulan: SupCon aman tapi kenaikannya (AUC +0,001) masih dalam noise 3 seed. Kombinasi dengan MixStyle ikut turun seperti di E63. **Tidak dilanjutkan.**

## E65 (26 Nov): gabung E55 w2 dengan semua model lama (OOF train saja; `code_e49/e65_blend_all.py`, CSV `code_e49/e65_write.py`)

- Kandidat diambil dari semua prediksi `models/*_oofseed.npy` + `*_testseed.npy`. Yang dibuang: `cam_*`/`setA*` (set latih berbeda), `full*` (prediksi test pipeline lama, 0 positif), dan E63.
- Pool "semua" berisi 43 model, termasuk aliran keypoint mentah E36/E39. Pool "mil" berisi 31 model, khusus keluarga MIL geometri+flow.
- Dua metode:
  - blend berpasangan `(1−a)·w2 + a·M`;
  - seleksi greedy Caruana dengan penggantian (kriteria AUC OOF label A). Dinilai **nested**: seleksi dilakukan di 4 fold, lalu dinilai di fold ke-5.
- Ambang kandidat dipilih dari OOF supaya %pos normal OOF sama dengan w2 (11,7%). Ambang ini tidak memakai data test.

  | Kandidat | F1 A | AUC | AUC nested | Positif test | Beda vs w2 |
  |---|---|---|---|---|---|
  | w2 | 0,7946 | 0,8798 | – | 334 | – |
  | w2 + 0,3·GCN6 (berpasangan, thr 0,5) | 0,8108 | 0,8929 | – | 307 | 49 |
  | greedy "semua" thr 0,5 | 0,8243 | 0,9031 | 0,8991 | 243 | 97 |
  | **greedy "semua" thr 0,287** | 0,8040 | 0,9031 | 0,8991 | 336 | 66 |
  | greedy "mil" thr 0,5 | 0,8154 | 0,8878 | 0,8859 | 277 | 61 |
  | **greedy "mil" thr 0,350** | 0,7938 | 0,8878 | 0,8859 | 327 | 37 |

- Isi greedy "semua": w2 ×1, boneaug1 ×1, GCN ×1, bone ×1, E48 ivbeh ×3. Isi greedy "mil": w2 ×1, E50 pad30 ×3, E48 ivbeh ×6, E62 swpk ×2. Bobot w2 di kedua ensemble kecil (8–17%).
- Peringatan dari riwayat LB:
  - Aliran keypoint mentah naik di OOF tapi turun di LB (E36b −0,027, E39c −0,023).
  - Blend yang jumlah positifnya disamakan pun masih turun (E59 thr 0,456: −0,004).
  - E48 ivbeh sendiri hanya punya 253 positif test.
- CSV: `submissions/e65_greedy_semua_thr0.287.csv` (336 positif) dan `submissions/e65_greedy_mil_thr0.350.csv` (327 positif). Belum diupload; user yang memutuskan.
- **LB (26 Nov sore): greedy "semua" thr 0,287 = 0,8400**, turun 0,0072 dari w2, padahal AUC OOF +0,023 (nested +0,019) dan jumlah positif sudah pas (336). Ini blend keenam dengan w2 yang turun di LB (E59 ×3, E60, E65). Artinya kenaikan AUC OOF dari model lain, termasuk yang dinilai nested dan dikalibrasi ulang ambangnya, tidak terbawa ke 6 subjek test. Kandidat B (`e65_greedy_mil_thr0.350.csv`) berisi E48 ivbeh (LB sendiri 0,8143) dengan bobot besar, jadi kemungkinan besar juga turun. **Jalur blend ditutup. Final tetap E55 w2.**

## E66 (26 Nov sore): resep E55 w2 dilatih di semua 26 subjek (full-data refit)

- Opsi `full=1` di `code_e49/exp33_arch.py`: satu model per seed dilatih di semua 416 video. Setelan dan jumlah langkah sama dengan w2. Tidak ada OOF karena semua subjek dipakai latih. Model w2 per fold hanya melihat sekitar 21 subjek; test berisi 6 subjek baru.
- Bukti dari OOF (learning curve, 3 seed): kalau tiap fold hanya dilatih dengan sekitar 17 subjek (21 subjek terpilih acak), F1 A 0,7967 → 0,7909, AUC 0,8797 → 0,8726, F1 B 0,7878 → 0,7766. Jadi menambah subjek memang menaikkan skor. Riwayat LB searah: E49 (anotasi 20 subjek) 0,8395 → E51 (26 subjek) 0,8455.
- 15 seed, 147 detik, bobot di `models/e66_full_w2_15seed_weights/`. Korelasi prob test dengan w2 0,996.
- CSV:
  - `submissions/e66_full_w2_15seed_thr0.5.csv`: 337 positif, beda 21 label vs w2 (12 baris 0→1, 9 baris 1→0).
  - `submissions/e66_mix_w2-5fold+full_thr0.5.csv`: 334 positif, beda 12.
- **LB (27 Nov): `e66_mix_w2-5fold+full` = 0,8512**, naik 0,0040 dari w2. Ini skor tertinggi baru dan perubahan level training ketiga berturut-turut yang naik di LB (E51 dapat lebih banyak subjek beranotasi, E55 menaikkan bobot interval, E66 dapat lebih banyak subjek per model). Paket final baru ada di `final_e66/` (notebook + `code/e49_pipeline.py` dengan `full_dir`). CSV dengan nama skor: `submissions/e66_mix_w2-5fold+full_thr0.5_LB0.8512.csv`.

## E68 — cek OOF blend E55 w2 + fusion Moreno (satu tim), 27 Nov
- OOF Moreno (`streams_loso_sequence_annotated_only.json`, LOSO, unit sequence stride 30, 20 subjek beranotasi) dipetakan ke klip kita: window ke-k = start 30k. 2503/2503 baris cocok; 2400 klip evaluasi label A. Label y Moreno vs label A kita setuju 0,8379.
- Skor di klip yang sama (z-score dari OOF train). F1 = macro, ambang menyamakan %pos normal dengan w2@0,5:

| model | AUC | F1 macro | AUC Repeated_Peeking |
|---|---|---|---|
| E55 w2 (kita) | 0,8762 | 0,8112 | 0,795 |
| Moreno fusion+gaze_gazelle@r0.1 | 0,8093 | 0,7379 | 0,754 |
| 0,8·w2 + 0,2·Moreno | 0,8798 | 0,8130 | 0,808 |
| 0,9·w2 + 0,1·Moreno | 0,8790 | 0,8134 | 0,803 |

- Naik ~+0,003 AUC / +0,002 F1, dan hanya 11/20 subjek yang naik → selevel noise, mirip blend E59/E65 yang turun di LB. Prob test Moreno belum ada (CSV-nya label saja). Skrip: `code_e49/e68_moreno_oof.py`.
- Notebook final E66 dijalankan ulang (22:14): 5 label beda dari CSV LB 0,8512, semuanya prob 0,503–0,517 (efek fp16). OUT_DIR lokal diperbaiki ke `final_e66` (sebelumnya menimpa `final_e55/submission.csv`).

## E67 — varian full-data tambahan (27 Nov, selesai 22:22, ~2,5 menit per 15 seed)
- `e67_full_w2b` (w2, seed 200–214), `e67_full_e51` (ivl 1.0), `e67_full_lud` (IVFILE ludawal15). Tanpa OOF → hanya diagnostik test, ambang 0,5. Skrip `code_e49/e67_write.py`.

| kandidat | pos test | 0→1 vs E66 mix | 1→0 vs E66 mix |
|---|---|---|---|
| cek ulang E66 mix (LB 0,8512) | 334 | 0 | 0 |
| full w2 30 seed saja | 338 | 4 | 0 |
| 0,5·fold75 + 0,5·full w2 30 | 337 | 4 | 1 |
| 0,5·fold75 + 0,5·rata(full w2 30, full e51, full lud) | 330 | 0 | 4 |
| (info) full e51 saja | 314 | 3 | 23 |
| (info) full lud saja | 341 | 11 | 4 |

- Semua kandidat hanya beda ≤5 label dari E66 mix → efek LB sangat kecil.

## E69 — memakai 2 kepala E55 w2 secara berbeda (27 Nov malam, tanpa training ulang)
- `code_e49/e69_parts.py`: keluaran kepala biner + 8 perilaku dari 75 bobot fold E55 w2 + 30 bobot full (E66, E67 w2b). Rekonstruksi 0,5/0,5 cocok dengan oofseed (selisih maks 2e-7). File `models/e69_parts_*.npy`.
- `code_e49/e69_eval.py`, OOF:
  - Pada ambang 0,5, campuran 0 biner/1 perilaku dan ambang per perilaku-terprediksi (nested) tampak naik (F1 B 0,7816 → 0,8042 / 0,8215).
  - Tapi saat %pos OOF disamakan dengan w2: semuanya ≤ w2 (F1 A 0,7890–0,7946, AUC turun). Kenaikannya hanya efek menaikkan ambang (lebih sedikit positif). Ini bertentangan dengan LB, yang puncaknya di ~334 positif. **Ditutup.**
- Bedah error w2 (OOF):
  - Label A: kehilangan terbesar FN Repeated_Peeking (158/369) dan Reading_Hidden_Notes (138/359), terutama di akhir video.
  - Label B: FP dominan (586 vs FN 81). Rinciannya: video normal yang mirip (Checking_SW 96, Looking_Around 89), lalu bagian luar interval di video cheat (LUD 109; 126 FP berada ≤30 frame dari batas interval).

## E70–E71 — riset blend/mix lanjutan (27 Nov malam, OOF train saja, tanpa training ulang)
- Label evaluasi baru **B2** = interval v2 (26 subjek, 6147 klip, cheat 15,5 %). Label B lama (interval v1) bias ke model yang dilatih anotasi v1 (E48).
- **E70 blend terbatas di zona ragu w2** (|p−0,5| < 0,2; model lain hanya mengubah klip di zona itu). `code_e49/e70_band.py`, `e70_band2.py`.
  - Pada ambang 0,5: E48 ivbeh/iv/GCN tampak +0,011–0,017 F1 A dan +0,021–0,032 F1 B2, menang 5/5 fold.
  - Dengan %pos OOF disamakan: tinggal +0,001–0,006 → efek "lebih sedikit positif". Di test, positif turun ke 287–310 (LB puncak ~334). **Ditutup.**
- **E71 TTA per sequence** (5 seed, bobot E55 w2; `code_e49/e71_tta.py`, `e71_eval.py`): noise fitur ×8, time-warp 0,9/1,1 = sama persis dengan tanpa TTA; time-reverse turun (F1 A 0,7938 → 0,7899). **Ditutup.**
- Pelajaran: setiap "kenaikan" F1 OOF dari blend/ambang harus dicek pada %pos yang sama. F1 OOF selalu suka positif lebih sedikit, sedangkan LB tidak.

## E72 — blend E66 mix + fusion_3world Moreno (skor kontinu, 27 Nov 23:2x)
- File Moreno disimpan di `_untrusted_teman/moreno_scores_20261127/`: `oof_scores.csv` (5707 window LOSO, 368 video, 26 subjek) dan `test_scores.csv` (1515).
  - Skor test Moreno > 0,359 cocok 100 % dengan `fusion_3world.csv` (LB 0,7432 untuk ridge lama; 3world belum pernah diunggah sendiri?).
  - Skala OOF konsisten: 17,6 % di atas ambangnya vs 16,7 % di test.
- Skrip `code_e49/e72_moreno3w.py`. 5706 baris cocok ke klip kita. Dinilai adil (%pos OOF sama dengan w2@0,5):

| | F1 A | AUC A | F1 B2 | AUC B2 | subjek AUC B2 naik |
|---|---|---|---|---|---|
| w2 | 0,7855 | 0,8813 | 0,7706 | 0,9405 | — |
| Moreno 3world | 0,7267 | 0,8091 | 0,7235 | 0,8839 | — |
| 0,9 w2 + 0,1 M | 0,7850 | 0,8842 | 0,7725 | 0,9445 | 18/26 |
| 0,8 w2 + 0,2 M | 0,7855 | 0,8854 | 0,7737 | 0,9469 | 16/26 |
| 0,7 w2 + 0,3 M | 0,7850 | 0,8847 | 0,7768 | 0,9478 | 15/26 |

- AUC B2 RHN 0,884 → 0,901, Peeking 0,890 → 0,908 (a = 0,2).
- Test (basis E66 mix, ambang dari OOF):

| a | positif | 0→1 | 1→0 |
|---|---|---|---|
| 0,1 | 345 | 14 | 3 |
| 0,2 | 347 | 22 | 9 |
| 0,3 | 354 | 35 | 15 |

- CSV: `submissions/e72_e66mix+moreno3w_a{0.1,0.2,0.3}_thr*.csv`.
- **LB (27 Nov malam): e72 a0.1 = 0,8472**, turun −0,0040 dari E66 mix (0,8512). Hanya 17 label berubah (14 0→1, 3 1→0), positif 345. Ini blend lintas-keluarga ketujuh yang turun di LB. Jalur blend dengan Moreno ditutup; final tetap E66 mix.

## E73–E74 — metrik yang meramal LB, dan fitur appearance sebagai input MIL (27 Nov 23:xx)
- **E73** (`code_e49/e73_lbcorr.py`, `e73_tpr.py`), 9 model MIL dengan skor LB.
  - Spearman LB vs F1 OOF: −0,26 (A) dan −0,53 (B2). vs recall cheat: +0,65. vs jumlah positif test: +0,73.
  - Pada FPR normal yang sama dengan w2 (11,7 %), semua model dan blend MIL setara (recall A 0,720–0,737). Selisih LB antar mereka terutama karena titik operasi dan noise sampel public (30 %).
- **E74** (`code_e49/e74_pca.py`, `run_e74.sh`, `e74_eval.py`): resep w2 + DINOv2 per frame (hand / full, PCA32 fit di train) sebagai input MIL, 3 seed.
  - AUC A turun drastis: w2 0,8797 → hand 0,7988 / dino 0,7679 / both 0,8222. Recall A 0,73 → 0,46–0,57.
  - Kemungkinan model menghafal identitas subjek lewat appearance. **Ditutup.**

## E75 — Arsitektur lain (TCN, Transformer) di atas fitur w2, digabung dengan conv (28 Nov, 00:30)
- Resep w2 persis (fitur pose/body/rtmw/gaze/flow, interval v2, bgneg 0,5, ivl 2), 15 seed × 5 fold + 15 seed full. Test tiap arsitektur = 0,5 fold + 0,5 full (gaya E66).
- AUC video OOF: TCN 0,9484, TF 0,9392 (conv w2 ±0,95).
- Klip (label A / B2), ambang = FPR normal OOF sama dengan w2@0,5:
  | model | AUC A | recall A | F1 A | F1 B2 | test pos |
  |---|---|---|---|---|---|
  | conv (E66) | 0,8798 | 0,7329 | 0,7946 | 0,7909 | 335 |
  | tcn | 0,8776 | 0,7210 | 0,7901 | 0,7900 | 326 |
  | tf | 0,8726 | 0,7280 | 0,7928 | 0,7870 | 333 |
  | conv+tcn | 0,8797 | 0,7266 | 0,7922 | 0,7914 | 326 |
  | conv+tf | 0,8795 | 0,7336 | 0,7949 | 0,7878 | 348 |
  | conv+tcn+tf | 0,8798 | 0,7385 | 0,7967 | 0,7910 | 350 |
- Kesimpulan: semua dalam noise (sesuai E73: model MIL pada FPR sama ekuivalen). conv+tcn+tf paling baik tipis (recall A +0,006, F1 A +0,002, fold naik 3/5), keluarga fitur sama sehingga risiko lintas kamera tidak bertambah.
- CSV: `submissions/e75_mix_conv+tcn+tf_thr0.487.csv` (350 pos), `..._thr0.500.csv` (343 pos), `e75_mix_conv+tcn_thr0.498.csv`, `e75_mix_conv+tf_thr0.508.csv`, `e75_mix_tcn+tf_thr0.497.csv`. Skrip: `code_e49/run_e75.sh`, `e75_combine.py`, `e75_f1.py`.
- **LB (28 Nov pagi): `e75_mix_conv+tcn+tf_thr0.500.csv` = 0,8416** (−0,0096 dari E66 0,8512). 343 positif, 31 baris beda dari E66. OOF naik tipis (F1 A +0,002, recall +0,006) tetapi LB turun: kenaikan OOF sekecil ini tidak bisa dipercaya, bahkan untuk keluarga fitur yang sama. Jalur arsitektur lain ditutup.

## E76 (28 Nov): fine-tune end-to-end R(2+1)D-18 (Kinetics-400) pada crop tangan/meja, digabung dengan conv E66
- Crop (`code_e49/e76_crops.py`): box dari keypoint RTMW (pergelangan + 42 titik tangan, tanpa siku agar wajah tidak ikut), sisi = 1,25 x bbox (min 0,8 x lebar bahu), median 30 frame (test: median per sequence sendiri). 128 px, `processed/crop76/`.
- Training (`code_e49/e76_video.py`): 15 frame (stride 2), 112 px, label klip dari interval v2 (>= 0,5 cheat, <= 0,2 normal), kepala 8 perilaku 0,3; augmentasi crop/skala, flip, warna, grayscale, geser waktu +-6; AdamW 1e-4/1e-3, 4 epoch, seed 42, 5 fold + full. AUC klip v2 per fold 0,875/0,898/0,878/0,842/0,900.
- Pasangan sulit (OOF label A, AUC): UseSW vs ChkSW r21d 0,899 vs conv 0,887; RHN vs Writing 0,922 vs 0,842; Peek vs LookA 0,516 vs 0,769 (crop tidak memuat kepala). Korelasi dengan conv 0,67.
- Blend z-logit (statistik OOF train), ambang = FPR normal OOF conv@0,5 (`e76_combine.py`):
  | | AUC A | AUC B2 | recall A | F1 A | F1 B2 | fold naik | test pos | 0->1 / 1->0 |
  |---|---|---|---|---|---|---|---|---|
  | conv E66 | 0,8798 | 0,9354 | 0,7329 | 0,7946 | 0,7909 | - | 335 | - |
  | r21d | 0,8407 | 0,8952 | 0,6881 | 0,7775 | 0,7699 | 1/5 | 330 | 91/95 |
  | a=0,2 | 0,8934 | 0,9471 | 0,7420 | 0,7980 | 0,7970 | 4/5 | 346 | 26/14 |
  | a=0,3 | 0,8968 | 0,9502 | 0,7566 | 0,8035 | 0,8010 | 5/5 | 349 | 35/20 |
  | a=0,5 | 0,8950 | 0,9491 | 0,7664 | 0,8071 | 0,7984 | 5/5 | 351 | 57/40 |
- AUC A per fold naik 5/5 (a=0,3): +0,008 / +0,016 / +0,025 / +0,024 / +0,011. Ini kenaikan AUC pertama yang nyata sejak E55 (E75 +0,000).
- CSV: `submissions/e76_conv+r21d_a0.2.csv`, `e76_conv+r21d_a0.3.csv`. Seed kedua (7) sedang dilatih (`logs_e76_s7.txt`).
- Seed 7 (12:00) mereplikasi: r21d AUC A 0,8359, blend a=0,3 AUC A 0,8944 (fold naik 5/5). Versi 2 seed (42+7, `RTAGS=e76_r21d,e76_r21d_s7`): r21d AUC A 0,8448; blend a=0,2 AUC 0,8931 / recall 0,7483 / F1 A 0,8004 / 5/5 / 349 pos; a=0,3 AUC 0,8965 / recall 0,7538 / F1 A 0,8025 / 4/5 / 347 pos (35 0->1, 22 1->0). CSV `submissions/e76_conv+r21d_2seed_a{0.2,0.3}.csv`.
- **LB (29 Nov pagi): `e76_conv+r21d_2seed_a0.3.csv` = 0,8621** (+0,0109 dari E66 0,8512) — **skor tertinggi baru**, blend lintas keluarga pertama yang naik di LB. Bedanya dengan 8 blend yang turun: AUC OOF naik nyata (+0,017, 5/5 fold), bukan sekadar geser titik operasi. Paket final dipindah ke `final_e76/` (konstanta `code/e76_blend.json` = a 0,3, seed 42+7, ambang z 0,3488).
