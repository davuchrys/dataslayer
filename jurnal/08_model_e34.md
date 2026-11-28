# Model E34 — model terbaik saat ini (LB publik 0,8234)

Dicatat 19 Nov 2026. Dokumen ini menjelaskan model yang dipakai dan cara kerjanya, supaya bisa diteruskan tim (notebook final, laporan, presentasi).

## Ringkasan

| | |
|---|---|
| Nama | E34: MIL 1D-CNN, semua frame, 15 seed |
| Skor Kaggle (public) | **0,8234** (`submissions/e34_mil_semuaframe_15seed_thr0.5.csv`) |
| Skor OOF (CV 5 fold per subjek) | macro-F1 0,801 (label bantu ≥7,5 dtk) · 0,782 (label anotasi manual onset) |
| Input | 30 frame per sequence test, **semua frame dipakai** (FAQ #66) |
| Fitur | geometri saja (pose, garis badan, wajah/tangan/jari, arah pandang) — tanpa fitur tampilan piksel |
| Label training | label video bawaan (cheat/normal) + 8 perilaku dari nama file (FAQ #32), tanpa label per detik |
| Prediksi | setiap sequence diprediksi sendiri (FAQ #27/#38/#42), ambang 0,5 |

Riwayat singkat model sejenis:

| Model | Frame | Seed | OOF | LB publik |
|---|---|---|---|---|
| E26 | genap saja (0,2,…,28) + interpolasi | 3 | 0,810 | 0,8213 |
| E29 | semua 30 frame | 3 | 0,805 | 0,8092 |
| **E34** | semua 30 frame | **15** | 0,801 | **0,8234** |

E26 berisiko melanggar FAQ #66 (detektor hanya di frame genap), jadi sudah ditanyakan ke panitia. E34 aman.

## 1. Data dan pembagian validasi

- Train: 26 subjek × 8 perilaku × 2 kamera (front/side) = 416 video, 30 fps. Frame disimpan 640×360 JPEG (sama dengan resolusi test).
- Label: 4 perilaku normal (0 Writing_Answers, 1 Thinking, 2 Looking_Around, 3 Checking_Smartwatch) dan 4 perilaku cheat (4 Looking_Under_the_Desk, 5 Reading_Hidden_Notes, 6 Repeated_Peeking, 7 Using_Smartwatch). Indeks 4–7 = cheat (`src/utils.py`).
- Validasi: **GroupKFold 5 fold per subjek** (`processed/videos.csv` kolom `fold`). Satu subjek tidak pernah ada di train dan validasi sekaligus.
- Klip validasi: jendela 30 frame, geser 15 frame (`processed/clips.csv`).

## 2. Ekstraksi fitur per frame (model pretrained beku, FAQ #14/#26/#56)

Untuk **setiap** frame (30 frame per sequence test; semua frame video train):

1. **YOLO11s-pose** (Ultralytics, bobot COCO): kotak orang + 17 keypoint tubuh. Diambil orang dengan confidence tertinggi.
   Kotak yang hilang diisi dari frame terdekat **di dalam sequence/video yang sama** (dalam data kita tidak ada yang hilang: 0 di train dan test).
2. **RTMW-x** (rtmlib, ONNX, 133 titik whole-body): wajah 68 titik, 2 × 21 titik jari, diberi kotak orang dari langkah 1.
3. **Gaze-LLE** (`gazelle_dinov2_vitb14_inout`, github.com/fkryan/gazelle): kotak kepala dibuat dari titik wajah RTMW → heatmap titik pandang 64×64, titik pandang, skor in/out frame.

Skrip: `exp24_extract_rtmw_gaze.py` (frame genap) + `exp29_odd_extract.py` (frame ganjil, digabung → `processed/*_raw_s1.npz`).

## 3. Fitur (97 dimensi per frame + kotak)

| Kelompok | Dim | Isi | Folder |
|---|---|---|---|
| Pose | 49 | 13 keypoint tubuh atas relatif tengah bahu, dibagi lebar bahu (26) + confidence (13) + arah kepala yaw/pitch, jarak antar-pergelangan & ke hidung, tinggi pergelangan relatif bahu, sudut siku (10) | `feat_pose_s1` |
| Garis badan | 14 | garis pinggul→bahu: kemiringan badan, posisi hidung relatif garis, kemiringan bahu, kecepatan titik kepala/tangan | `feat_body_s1` |
| RTMW | 23 | yaw/pitch/roll wajah, posisi tiap tangan relatif hidung & bahu, tangan terbuka/menggenggam, jarak 2 tangan, kecepatan kepala & tangan | `feat_rtmw_s1` |
| Gaze | 11 | titik pandang relatif kepala (arah & jarak), in/out, puncak & entropi heatmap, kecepatan | `feat_gaze_s1` |
| Kotak | 4 → 10 | kotak orang ternormalisasi, selisih ke rata-rata klip, titik pusat | `feat_pose_s1/*_boxes.npy` |

Semua fitur geometri dinormalisasi ke ukuran badan/wajah, sehingga tidak terpengaruh baju, wajah, latar, atau zoom kamera. Fitur tampilan (DINOv2) sudah dicoba dan merusak skor LB (E21: 0,729).
Kode fungsi fitur: `handoff_e26/code/e26_features.py` (sama persis; untuk semua frame `ST = 1`).

## 4. Arsitektur model (SeqNet, `src/seq_utils.py`)

```
input (30 frame × 97) → LayerNorm → Dropout 0.3 → Linear 128 → GELU
kotak (30 × 10) → Linear 16 → GELU          → digabung (144)
Conv1d(144→128, k5) → GELU → Dropout → Conv1d(128→128, k5) → GELU
pooling: mean + max sepanjang waktu (256)
→ kepala biner (2 kelas)  dan  kepala 8 perilaku
P(cheat) = 0,5 · sigmoid(logit_cheat − logit_normal) + 0,5 · Σ softmax(8 perilaku)[cheat]
```

## 5. Cara melatih: Multiple Instance Learning (MIL)

Video cheat kebanyakan berisi orang yang terlihat normal; aksi curangnya hanya sebagian. Label per detik tidak ada, jadi dipakai MIL (ide dari CHEESE, arXiv 2402.06107):

- Setiap langkah: ambil 32 video train, dari tiap video ambil **K = 8 klip** 30 frame yang tersebar merata (posisi acak di tiap seperdelapan video).
- Video **normal**: kedelapan klip harus diprediksi normal.
- Video **cheat**: hanya **r = 2 klip paling mencurigakan** (top 30%) yang dipaksa cheat; sisanya dibiarkan.
- Kepala 8 perilaku: klip video normal → perilaku normalnya; 2 klip teratas video cheat → perilaku cheat-nya (label smoothing 0,1).
- Loss = BCE normal + BCE cheat (rata-rata top-2) + 1,0 × (CE perilaku).
- Optimizer AdamW (lr 1e-3, weight decay 1e-2), OneCycleLR, 20 epoch × 60 langkah.

## 6. Ensemble dan prediksi

- 15 seed (42, 7, 2024, 100–111) × 5 fold = **75 model**. Fold f dari seed s memakai seed `s + f`.
- Prediksi test = rata-rata probabilitas 75 model, label = `P ≥ 0,5`. Ambang dari OOF (datar di 0,45–0,55), bukan dari test.
- Bobot: `models/e34_s1_15seed_weights/seed{s}_fold{f}.pt` (75 file).

## 7. Kepatuhan aturan

| Aturan | Status |
|---|---|
| #27/#38/#42 prediksi per sequence independen | ya — fitur, pengisian kotak, dan model per sequence; tidak ada penggabungan antar-sequence |
| #66 semua 30 frame dipakai | ya |
| #12/#42.2 pseudo-label test | tidak dipakai |
| #13/#35/#67 transductive / statistik test | tidak dipakai; ambang & pemilihan model hanya dari OOF train |
| #26.3/#45 VLM | tidak dipakai |
| #14/#56 pretrained beku (YOLO, RTMW, Gaze-LLE) | boleh, dipakai sebagai ekstraktor fitur |
| #32 label 8 perilaku dari nama file | boleh, dipakai sebagai label bantu |

## 8. Yang sudah dicoba dan tidak membantu

| Percobaan | Hasil |
|---|---|
| DINOv2 (fitur tampilan), crop tangan | OOF/proxy tinggi tapi LB jatuh (E21 0,729) |
| Label fase dari anotasi manual onset (E30/E31) | AUC label anotasi naik, LB turun ke 0,7671 |
| Blend dengan VideoMAE | LB 0,7819 |
| Fitur interaksi pandang–tangan (E32) | tidak naik |
| Augmentasi (noise, time-warp, modality dropout), EMA, loss MIL per-klip, TCN, Transformer (E33) | semua dalam rentang noise seed (±0,01) |
| Epoch 30 | LB 0,7998 |

Pelajaran: selisih OOF di bawah ±0,01 adalah noise seed; menambah seed menstabilkan hasil.

## 9. Lokasi file

| Isi | Lokasi |
|---|---|
| Submission | `submissions/e34_mil_semuaframe_15seed_thr0.5.csv` |
| Bobot 75 model | `models/e34_s1_15seed_weights/` |
| OOF per seed / test per seed | `models/e33_s1_seeds15_oofseed.npy`, `models/e33_s1_seeds15_testseed.npy` |
| Skrip training | `exp33_arch.py` dengan `SFX=_s1`, argumen `{"seeds":[42,7,2024,100,...,111]}` |
| Kode fitur & inferensi per sequence (versi frame genap) | `handoff_e26/code/` |

## 10. Yang masih perlu dikerjakan

- Notebook final berbahasa Indonesia yang menghasilkan ulang CSV ini (ekstraksi semua frame → fitur → 75 model), batas Kaggle 12 jam (#54).
- `handoff_e26/code/predict_one.py` masih memakai frame genap: perlu diubah ke `ST = 1`.
- Bagian notebook `01_eda` yang menganalisis data test harus dihapus dari paket final (#67).
- Menunggu jawaban panitia soal frame genap (#66).
