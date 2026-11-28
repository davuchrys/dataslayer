# Model E49: model terbaik saat ini (LB publik 0,8395)

Dicatat 22 Nov 2026. Dokumen ini menjelaskan metode, model yang dipakai, dan apa yang membuat skornya naik. Tujuannya supaya tim bisa meneruskan ke notebook final, laporan, dan presentasi. Dasar pipeline sama dengan E34, jadi detail yang tidak berubah ada di `jurnal/08_model_e34.md`.

## Ringkasan

| | |
|---|---|
| Nama | E49: MIL 1D-CNN + gerak padat + bgneg + label interval (positif saja), 15 seed |
| Skor Kaggle (public) | **0,8395** (`submissions/e49_ivpos_interval_e46setelan_15seed_thr0.5_LB0.8395.csv`) |
| Input | 30 frame per sequence test, semua frame diproses langsung termasuk saat ekstraksi fitur (FAQ #66/#70) |
| Fitur | geometri tubuh/wajah/tangan/pandangan (97 dim) + gerak padat per wilayah tubuh (60 dim) + kotak orang |
| Label training | label video bawaan + 8 perilaku dari nama file (FAQ #32) + interval aksi cheat yang dianotasi manual oleh anggota tim (FAQ #11/#14.2/#48) |
| Prediksi | setiap sequence diprediksi sendiri (FAQ #27/#38/#42), threshold tetap 0,5 |
| Ensemble | 15 seed × 5 fold = 75 model, probabilitas dirata-rata |

## Perjalanan skor

| Model | Perubahan dari model sebelumnya | OOF F1 (label onset) | LB publik |
|---|---|---|---|
| E34 | dasar: MIL 1D-CNN, fitur geometri, semua frame, 15 seed | 0,782 | 0,8234 |
| E43 | + loss bgneg (klip skor terendah di video cheat didorong ke normal) | 0,789 | 0,8283 |
| E46 | + gerak padat (optical flow DIS per wilayah tubuh) | 0,799 | 0,8275 |
| E48 iv | + label interval: dalam interval → cheat, **luar interval → normal** | 0,817 | 0,8143 ↓ |
| **E49** | + label interval: **dalam interval → cheat saja** | 0,797 | **0,8395** ↑ |

## 1. Data dan validasi

- Train: 26 subjek × 8 perilaku × 2 kamera = 416 video, 30 fps. Frame disimpan 640×360 JPEG (FAQ #73).
- 4 perilaku normal (Writing_Answers, Thinking, Looking_Around, Checking_Smartwatch) dan 4 perilaku cheat (Looking_Under_the_Desk, Reading_Hidden_Notes, Repeated_Peeking, Using_Smartwatch).
- Validasi: GroupKFold 5 fold per subjek. Satu subjek tidak pernah muncul di train dan validasi sekaligus.

## 2. Ekstraksi fitur per frame

Ekstraksi dilakukan di **setiap** frame: 30 frame per sequence test dan semua frame video train. Sequence test diproses sendiri-sendiri.

**Model pretrained beku yang dipakai sebagai ekstraktor fitur** (FAQ #14.1/#26/#56/#59). Tidak ada prediksi zero-shot.

| Model | Fungsi | Output |
|---|---|---|
| YOLO11s-pose (Ultralytics, bobot COCO) | kotak orang + 17 keypoint tubuh | `feat_pose_s1`, kotak |
| RTMW-x (rtmlib, 133 titik whole-body) | 68 titik wajah, 2 × 21 titik jari | `feat_rtmw_s1` |
| Gaze-LLE (`gazelle_dinov2_vitb14_inout`) | arah dan titik pandang | `feat_gaze_s1` |

**Fitur geometri (97 dim, sama dengan E34):**
- pose: 49 dim
- garis badan: 14 dim
- RTMW (wajah dan tangan): 23 dim
- gaze: 11 dim

Semua dinormalisasi ke ukuran badan atau wajah. Rinciannya ada di `jurnal/08_model_e34.md` bagian 3.

**Gerak padat (60 dim, baru sejak E46)**, dari `code_e49/exp45_flow_extract.py`:
- **Cara menghitung:** optical flow **DIS** (OpenCV, metode klasik tanpa bobot pretrained) antara frame t−1 dan t.
- **Lima wilayah per frame**, dibentuk dari kotak orang dan titik RTMW pada frame yang sama: kepala, tangan kiri, tangan kanan, badan (kotak orang), dan bagian bawah (pinggul ke bawah).
- **12 angka per wilayah:** rata-rata dan persentil 90 besar gerak, rata-rata dx dan dy, serta histogram arah 8 bin yang dibobot besar gerak.
- **Normalisasi:** semua besaran dibagi lebar bahu, jadi tidak tergantung jarak atau zoom kamera.
- **Frame pertama:** frame pertama tiap sequence tidak punya frame sebelumnya, jadi diisi salinan frame kedua. Di training, frame pertama tiap klip juga diganti dengan cara yang sama, supaya kondisinya sama persis dengan test.
- **Waktu proses:** sekitar 17 menit untuk train dan 4 menit untuk test (CPU, 4 proses).

## 3. Arsitektur (SeqNet / TempNet, `src/seq_utils.py`)

```
input (30 frame × 157 dim: 97 geometri + 60 gerak padat) → LayerNorm → Dropout 0,3 → Linear 128 → GELU
kotak orang (30 × 10) → Linear 16 → GELU                                → digabung (144)
Conv1d(144→128, k5) → GELU → Dropout → Conv1d(128→128, k5) → GELU
pooling mean + max sepanjang waktu (256)
→ kepala biner (cheat/normal)  dan  kepala 8 perilaku
P(cheat) = 0,5 · sigmoid(logit_cheat − logit_normal) + 0,5 · Σ softmax(8 perilaku)[4 perilaku cheat]
```

Model ini kecil, sekitar 200 ribu parameter, dan dilatih dari nol di atas fitur. Satu model butuh kurang dari 15 detik per fold di RTX 4050.

## 4. Cara melatih

Setiap langkah training mengambil 32 video, dan dari tiap video diambil K = 8 klip 30 frame yang tersebar merata. Komponen loss-nya:

1. **MIL dasar (sejak E13/E26):**
   - Semua klip video normal didorong ke normal.
   - Di video cheat, hanya r = 2 klip dengan skor tertinggi yang didorong ke cheat.
   - Kepala 8 perilaku belajar dari klip-klip yang sama.
2. **bgneg (sejak E43, ide BaS-Net):** di video cheat, 2 klip dengan skor terendah didorong ke normal dengan bobot 0,5. Alasannya, bagian itu biasanya hanya peserta yang sedang menulis.
3. **Label interval, positif saja (E49, opsi `ivl=1.0, ivpos=1`):**
   - Anggota tim menandai secara manual awal dan akhir setiap aksi cheat di 160 video cheat (subjek 1–17, 19, 20, 22). Front dan side dianotasi terpisah. File: `anotasi_teman/cheat_intervals_compact.txt`.
   - Klip yang **minimal 50% frame-nya ada di dalam interval** diberi target cheat (BCE, bobot 1,0).
   - Klip di luar interval **tidak diberi target apa pun dari anotasi**. Klip itu hanya diatur oleh MIL dan bgneg seperti biasa.
   - Video tanpa anotasi interval (subjek 18, 21, 23–26) tetap dilatih dengan MIL saja.
   - Anotasi hanya dipakai di fold train, tidak pernah di fold validasi.

Optimizer AdamW (lr 1e-3, weight decay 1e-2), OneCycleLR, 20 epoch × 60 langkah.

## 5. Ensemble dan prediksi

- Seed 42, 7, 2024, dan 100–111 (15 seed) × 5 fold = 75 model. Fold f dari seed s memakai seed `s + f`.
- Prediksi test = rata-rata probabilitas 75 model, label = `P ≥ 0,5`.
- Threshold 0,5 tetap dan tidak dicari dari test (FAQ #35/#67).

## 6. Apa yang membuat skornya naik

**Kenaikan dari E46 (0,8275) ke E49 (0,8395) datang dari label interval yang dipakai hanya sebagai contoh positif.**

1. **Memberi tahu model di mana aksi cheat terjadi.**
   - Tanpa anotasi, MIL harus menebak sendiri dua klip mana di video cheat yang benar-benar cheat. Kadang tebakannya salah, dan klip cheat lain tidak pernah dilatih sebagai cheat.
   - Dengan interval, semua klip yang berisi aksi cheat dilatih sebagai cheat.
   - Hasilnya, recall perilaku sulit di OOF naik. Reading_Hidden_Notes naik dari 56% ke 72,5%, dan Repeated_Peeking dari 67% ke 74,5% (diukur dengan label interval). AUC naik dari 0,861 ke 0,878.
2. **Tidak mendorong apa pun ke normal.** Ini kuncinya. Varian E48 juga mendorong klip di luar interval ke normal, dan LB-nya turun ke 0,8143, padahal OOF-nya terlihat paling tinggi. Penjelasan yang paling cocok ada di FAQ panitia:
   - FAQ #63.2: gerakan awal dan akhir aksi dihitung cheat kalau sudah mengarah ke tindakan curang.
   - FAQ #72.3: menyimpan kembali contekan masih bisa berlabel cheat.
   - Interval anotasi kita lebih sempit dari definisi panitia. Kalau momen transisi itu dilatih sebagai normal, model kehilangan positif yang menurut panitia cheat.
3. **Pola yang sama berulang di riwayat kita.** Semua perubahan yang membuat model lebih jarang menebak cheat menurunkan LB:
   - E31 (label fase): 0,7671.
   - Blend VideoMAE: 0,7819.
   - E48: 0,8143.

   Sebaliknya, E49 lebih sering menebak cheat. Di OOF, tebakan cheat di video normal naik dari 6,8% ke 9,8%, dan tebakan cheat sesudah aksi selesai naik dari 42% ke 47%. E49 juga naik di LB.

Komponen sebelumnya juga tetap menyumbang:
- **bgneg:** mengurangi tebakan cheat yang salah di semua 8 perilaku (E34 → E43: +0,0049 LB).
- **Gerak padat:** menambah informasi gerak tangan dan kepala yang tidak tertangkap keypoint saja. Di LB pengaruhnya netral (E46 ≈ E43), tapi fitur ini menjadi dasar E49.

**Catatan kejujuran:**
- Noise public LB untuk satu model sekitar ±0,023 (bootstrap OOF), dan E49 beda 78 label dari E43. Jadi kenaikan +0,0112 belum pasti seluruhnya nyata.
- Evaluasi OOF dengan label anotasi bersifat melingkar, karena label evaluasinya berasal dari anotasi yang sama dengan yang dipakai melatih model. Karena itu, pembuktiannya hanya lewat LB.
- Arah kenaikan ini konsisten dengan FAQ panitia dan dengan pola LB sebelumnya.

## 7. Yang sudah dicoba dan tidak membantu (sejak E34)

| Percobaan | Hasil |
|---|---|
| E36b/E39c keypoint mentah (joint/bone/GCN) | OOF naik, LB turun (0,7968 / 0,8008) |
| E40 adversarial kamera/subjek, augmentasi kotak, static drop | dalam noise |
| E41/E42 PoseC3D, V-JEPA 2.1 beku | F1 0,64–0,66, jauh di bawah |
| E44 varian loss WSVAD (RTFM, ranking, smooth, sparse, hard negative) | dalam noise |
| E47 gerak padat SEA-RAFT (pretrained) + wilayah mata + Taylor orde 2 | tidak lebih baik dari DIS |
| E48 label interval dua arah (luar interval → normal) | LB 0,8143 (turun) |

## 8. Kepatuhan aturan

| Aturan | Status |
|---|---|
| #27/#38/#42 prediksi per sequence independen | ya, karena fitur, flow, dan model dihitung per sequence |
| #66/#70 semua 30 frame diproses langsung | ya, termasuk pose, RTMW, gaze, dan flow |
| #11/#14.2/#48 anotasi manual train | ya, interval dibuat manual oleh anggota tim tanpa AI/VLM (#45) |
| #30/#47/#52 anotasi bisa diperiksa dan dicantumkan di notebook | **perlu dimasukkan ke notebook final** (file interval + kode yang mengubahnya jadi target) |
| #12/#42.2 pseudo-label test | tidak dipakai |
| #13/#38.1/#68 transductive / analisis test | tidak dipakai; threshold dan pemilihan model hanya dari train dan LB |
| #26.3 VLM | tidak dipakai |
| #14.1/#56/#59 pretrained beku sebagai ekstraktor fitur | ya (YOLO, RTMW, Gaze-LLE); DIS tidak memakai bobot |

## 9. Lokasi file

| Isi | Lokasi |
|---|---|
| Submission | `submissions/e49_ivpos_interval_e46setelan_15seed_thr0.5_LB0.8395.csv` |
| Bobot 75 model | `models/e49_ivpos_15seed_weights/seed{s}_fold{f}.pt` |
| OOF / test per seed | `models/e49_ivpos_s1_seeds15_oofseed.npy`, `models/e49_ivpos_s1_seeds15_testseed.npy` |
| Anotasi interval | `anotasi_teman/cheat_intervals_compact.txt` |
| Fitur | `processed/feat_{pose,body,rtmw,gaze,flow}_s1/` |
| Kode (salinan dari scratchpad) | `code_e49/`: `exp33_arch.py` (training), `exp45_flow_extract.py` (gerak padat), `write_csv.py`, `eval_e47.py` |

Perintah training:

```
SFX=_s1 FLOWD=60 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1 \
SAVE=models/e49_ivpos_15seed_weights \
python code_e49/exp33_arch.py '{"bgneg":0.5,"ivl":1.0,"ivpos":1,"seeds":[42,7,2024,100,101,102,103,104,105,106,107,108,109,110,111],"tag":"e49_ivpos_s1_seeds15"}'
```

Lalu `python code_e49/write_csv.py e49_ivpos_s1_seeds15 <out.csv>`.

## 10. Yang masih perlu dikerjakan

- Notebook final sudah dipindah ke E49 (22 Nov), di `final_e49/final_e49_inferensi.ipynb`:
  - `code/e49_flow.py`: gerak padat DIS per sequence, kodenya sama dengan `exp45_flow_extract.py`.
  - `code/e49_pipeline.py`: input 157 dim, 75 bobot E49.
  - `code/training/`: kode training, kode ekstraksi, dan file anotasi interval (#47).
  - Bagian 7 notebook menjelaskan proses anotasi manual dan cara pemakaiannya.
- Cek di 5 sequence (0, 1, 500, 1000, 1514): bobot cocok persis (probabilitas dari fitur tersimpan sama dengan hasil training). Probabilitas pipeline berbeda < 0,003, berasal dari angka GPU detektor seperti di E34. Fitur gerak berbeda rata-rata 1e-4.
- Cek hasil notebook penuh terhadap CSV LB 0,8395 (22 Nov, lokal RTX 4050, 55,7 menit): 5 dari 1.515 label berbeda, semuanya dengan prob 0,488–0,513. Positif 19,3 % vs 19,5 %. Selisih prob terhadap run training: rata-rata 0,002, maksimum 0,135 di satu sequence (detektor GPU).
- Keputusan submission final (pilih di Kaggle) tetap di tim. Kandidat valid: E49 (0,8395), E43 (0,8283), E46 (0,8275), E34 (0,8234).
