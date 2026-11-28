# Model terbaik kita: E55 w2 (LB public 0,8472)

Ditulis 24 Nov 2026 untuk anggota tim. Isinya alur model dari data mentah sampai CSV submission, alasan setiap bagian, dan lokasi kodenya.

## Ringkasan

| | |
|---|---|
| Nama | E55 w2: MIL 1D-CNN di atas fitur pose/wajah/tangan/pandangan/gerak, label interval manual (bobot 2), 15 seed × 5 fold |
| Skor Kaggle (public) | **0,8472** (`submissions/e55_w2_26subjek_15seed_thr0.5_LB0.8472.csv`) |
| Skor OOF train | macro-F1 0,795, AUC 0,880 (GroupKFold 5 fold per subjek) |
| Inti cara kerja | Dua tahap (FAQ Day 14 membolehkan). Tahap 1: model pretrained beku mengubah tiap frame menjadi angka (keypoint, arah pandang, gerak). Tahap 2: model kecil yang kita latih sendiri membaca 30 frame angka itu, lalu memutuskan cheat atau normal. |
| Ukuran model tahap 2 | sekitar 200 ribu parameter, < 15 detik per fold di RTX 4050 |
| Ensemble | 75 model (15 seed × 5 fold), probabilitas dirata-rata, ambang 0,5 |

## 1. Perjalanan skor

| Model | Yang ditambahkan | OOF F1 | LB public |
|---|---|---|---|
| E34 | dasar: MIL 1D-CNN, fitur geometri, semua 30 frame | 0,782 | 0,8234 |
| E43 | + loss bgneg | 0,789 | 0,8283 |
| E46 | + gerak padat (optical flow DIS) | 0,799 | 0,8275 |
| E49 | + label interval manual (positif saja), 20 subjek | 0,797 | 0,8395 |
| E51 | anotasi interval diperluas ke 26 subjek | 0,801 | 0,8455 |
| **E55 w2** | bobot loss interval 1 → **2** | 0,795 | **0,8472** |

Varian yang dicoba di sekitar E55 w2:

| Varian | Hasil LB |
|---|---|
| bobot interval 3 (E56 w3) | 0,8330, turun. Puncaknya di bobot 2. |
| awal interval Looking_Under_the_Desk dimajukan 0,5 detik (E56 w2lud) | 0,8472, sama persis |
| ambang porsi interval 0,3 (E55 thr03) | 0,8380, turun |

## 2. Data dan validasi

- **Train:** 26 subjek × 8 perilaku × 2 kamera (front/side) = 416 video, 30 fps.
- **Test:** 1.515 sequence × 30 frame JPEG 640×360. Menurut FAQ Day 14, isinya 6 subjek baru yang tidak ada di train.
- **Resolusi frame train:** semua frame train diperkecil ke 640×360 JPEG, sama dengan format test (FAQ #73).
- **Perilaku:**
  - 4 normal: Writing_Answers, Thinking, Looking_Around, Checking_Smartwatch.
  - 4 cheat: Looking_Under_the_Desk, Reading_Hidden_Notes, Repeated_Peeking, Using_Smartwatch.
- **Validasi:** GroupKFold 5 fold per subjek. Satu subjek tidak pernah muncul di train dan validasi sekaligus. Ini meniru kondisi test, yang berisi subjek baru.
- **Klip train:** klip 30 frame diambil dari video train. Semua pemilihan model dan ambang hanya memakai skor OOF train dan LB, tidak memakai statistik data test (FAQ #67).

## 3. Tahap 1: ekstraksi fitur per frame

Ekstraksi dijalankan di **setiap** frame: semua frame video train dan ke-30 frame tiap sequence test. Tidak ada frame yang dilewati atau diinterpolasi (FAQ #66/#70). Setiap sequence test diproses sendiri-sendiri.

**Model pretrained beku** (hanya ekstraktor fitur, tanpa prediksi zero-shot; FAQ #14.1/#26/#59):

| Model | Fungsi |
|---|---|
| YOLO11s-pose (Ultralytics, COCO) | kotak orang + 17 keypoint badan |
| RTMW-x (rtmlib, 133 titik whole-body) | 68 titik wajah, 2 × 21 titik jari |
| Gaze-LLE (`gazelle_dinov2_vitb14_inout`) | arah dan titik pandang |

**Fitur per frame: 157 angka + kotak orang (10)**

- **Geometri: 97 dim.** Semua dinormalisasi terhadap ukuran badan atau wajah, jadi tidak bergantung pada jarak atau zoom kamera.
  - pose badan: 49
  - garis badan: 14
  - wajah dan tangan dari RTMW: 23
  - pandangan: 11
- **Gerak padat: 60 dim.**
  - Optical flow DIS dari OpenCV antara frame t−1 dan t. Metodenya klasik, tanpa bobot pretrained.
  - Dihitung di 5 wilayah: kepala, tangan kiri, tangan kanan, badan, bagian bawah.
  - Tiap wilayah menghasilkan 12 angka: rata-rata dan persentil 90 besar gerak, rata-rata dx/dy, dan histogram arah 8 bin.
  - Frame pertama tiap sequence diisi salinan frame kedua. Di training, klip juga diperlakukan sama.

## 4. Tahap 2: arsitektur SeqNet (`src/seq_utils.py`)

```
fitur (30 frame × 157) → LayerNorm → Dropout 0,3 → Linear 128 → GELU
kotak orang (30 × 10)  → Linear 16 → GELU                    → digabung (144)
Conv1d(144→128, k5) → GELU → Dropout → Conv1d(128→128, k5) → GELU
pooling mean + max sepanjang waktu (256)
→ kepala biner (cheat/normal)  +  kepala 8 perilaku
P(cheat) = 0,5 · sigmoid(logit_cheat − logit_normal) + 0,5 · Σ softmax(8 perilaku)[4 perilaku cheat]
```

Kepala 8 perilaku memakai nama perilaku di nama file sebagai label bantu (FAQ #32). Dengan begitu, model belajar membedakan pasangan yang mirip, misalnya Checking vs Using Smartwatch dan Looking_Around vs Repeated_Peeking.

## 5. Cara melatih

Setiap langkah training mengambil 32 video. Dari tiap video diambil 8 klip 30 frame yang tersebar merata. Loss-nya terdiri dari 3 bagian:

1. **MIL (multiple instance learning).**
   - Label bawaan hanya per video, padahal label test per sequence mengikuti perilaku dominan dalam 30 frame (FAQ #33/#44).
   - Semua klip video normal didorong ke normal.
   - Di video cheat, hanya 2 klip dengan skor tertinggi yang didorong ke cheat.
2. **bgneg (bobot 0,5).** Di video cheat, 2 klip dengan skor terendah didorong ke normal. Alasannya, bagian itu biasanya hanya peserta yang sedang menulis (FAQ #36.2).
3. **Label interval manual, positif saja, bobot 2.** Bagian ini yang paling menaikkan skor.
   - Anggota tim menandai manual awal dan akhir setiap aksi cheat di **208 video cheat (26 subjek)**.
   - Anotasi dibuat tanpa AI/VLM (FAQ #45) dan tidak mengubah label bawaan (FAQ #30/#47).
   - File anotasi: `anotasi_teman/cheat_intervals_compact_v2.txt`.
   - Klip yang **≥ 50 % frame-nya ada di dalam interval** diberi target cheat (BCE, bobot 2,0).
   - Klip di luar interval **tidak** diberi target dari anotasi. Klip itu tetap hanya diatur oleh MIL dan bgneg.

Optimizer AdamW (lr 1e-3, weight decay 1e-2), OneCycleLR, 20 epoch × 60 langkah.

## 6. Kenapa skornya naik

- **Interval manual memberi tahu model di mana aksi cheat terjadi.** Tanpa interval, MIL harus menebak sendiri dua klip mana yang cheat. Dengan interval, semua klip yang berisi aksi dilatih sebagai cheat. Recall perilaku sulit di OOF naik (diukur dengan label interval):

  | Perilaku | Recall tanpa interval (E46) | Recall E55 w2 |
  |---|---|---|
  | Reading_Hidden_Notes | ~56 % | 77,8 % |
  | Repeated_Peeking | ~67 % | 78,8 % |

- **"Positif saja" adalah kuncinya.**
  - Versi yang juga mendorong klip di luar interval ke normal (E48) turun di LB ke 0,8143, padahal OOF-nya paling tinggi.
  - Menurut panitia, gerakan awal/akhir dan menyimpan contekan masih bisa dihitung cheat (FAQ #63.2/#72.3). Interval kita lebih sempit dari definisi itu.
- **Pola yang konsisten dari LB:** perubahan yang membuat model lebih sering menebak cheat cenderung menaikkan LB. Perubahan yang mengurangi positif menurunkan LB. Ada batasnya: bobot 3 sudah terlalu banyak.
- **Anotasi 6 subjek tambahan** (E49 → E51) menaikkan LB +0,006.

**Catatan kejujuran:**
- Selisih 0,0017 antara E55 w2 dan E51 kira-kira setara 1–2 label di bagian public. Ini masih di dalam noise.
- Skor OOF dengan label anotasi bersifat agak melingkar, karena labelnya berasal dari anotasi yang sama dengan yang dipakai melatih. Karena itu, keputusan akhir selalu dicek lewat LB.

## 7. Yang sudah dicoba dan tidak membantu

| Percobaan | Hasil |
|---|---|
| Keypoint mentah / GCN | OOF naik, LB turun (0,7968 / 0,8008) |
| PoseC3D, V-JEPA 2.1 beku | F1 OOF 0,64–0,66 |
| Blend dengan VideoMAE | LB 0,7819, turun |
| Varian loss WSVAD (RTFM, ranking, smooth, sparse) | dalam noise |
| Optical flow SEA-RAFT (pretrained) | tidak lebih baik dari DIS |
| Label interval dua arah (luar interval → normal) | LB 0,8143, turun |
| Klasifikasi per frame (DINOv2-S, RF-DETR, DETR, DEIM, YOLO26-cls) | F1 OOF 0,57–0,66 sendirian. Model cenderung menghafal tampilan subjek/latar. Dipakai paling banyak sebagai tambahan 10–20 % ke model utama; versi resolusi asli tiap model sedang dilatih (E58). |

## 8. Kepatuhan aturan

| Aturan | Status |
|---|---|
| #27/#38/#42 tiap sequence diprediksi independen | ya; fitur, flow, dan model dihitung per sequence |
| #66/#70 seluruh 30 frame diproses langsung | ya, termasuk pose, RTMW, gaze, dan flow |
| #11/#48/#45 anotasi manual train, tanpa AI/VLM | ya |
| #30/#47 proses anotasi dicantumkan di notebook | ya, di notebook final bagian anotasi |
| #12/#42.2 pseudo-label | tidak dipakai |
| #13/#38.1/#67 transductive / analisis test | tidak dipakai |
| #26.3 VLM | tidak dipakai |
| Day 14: two-stage pipeline | diperbolehkan |

## 9. Lokasi file dan cara menjalankan

| Isi | Lokasi |
|---|---|
| Notebook final (inferensi) | `final_e55/final_e55_inferensi.ipynb` (+ `final_e55/code/`) |
| Bobot 75 model | `models/e55_w2_15seed_weights/seed{s}_fold{f}.pt` |
| Anotasi interval | `anotasi_teman/cheat_intervals_compact_v2.txt` (208 video) |
| Kode training | `code_e49/exp33_arch.py`, skrip `code_e49/run_e55.sh` |
| Gerak padat | `code_e49/exp45_flow_extract.py` |
| Fitur tersimpan | `processed/feat_{pose,body,rtmw,gaze,flow}_s1/` |

Perintah training:

```
SFX=_s1 FLOWD=60 TAYLOR=0 \
FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1 \
IVFILE=anotasi_teman/cheat_intervals_compact_v2.txt \
SAVE=models/e55_w2_15seed_weights \
python code_e49/exp33_arch.py '{"bgneg":0.5,"ivl":2.0,"ivpos":1,"seeds":[42,7,2024,100,101,102,103,104,105,106,107,108,109,110,111],"tag":"e55_w2_s1_seeds15"}'
```

Untuk membuat CSV: `python code_e49/write_csv.py e55_w2_s1_seeds15 <out.csv>`.

Notebook final menjalankan seluruh alur test, yaitu ekstraksi fitur 30 frame per sequence, lalu 75 model, lalu CSV. Waktunya sekitar 55 menit di RTX 4050.
