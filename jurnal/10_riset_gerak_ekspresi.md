# 10 — Riset model video untuk deteksi gerakan dan ekspresi (21 Nov 2026)

Konteks: E43 (E34 + bgneg) LB 0,8283. Recall terendah ada di Reading_Hidden_Notes (±40%) dan Repeated_Peeking (±47%). Salah tebak cheat pada klip normal ±7,6% (OOF train).

Topik yang sudah ada di jurnal 04/09 tidak diulang: pose, GCN, PoseC3D, V-JEPA, MiGA, Drive&Act, CMI.

Batasan tetap berlaku:
- Pretrained hanya untuk ekstraksi fitur atau fine-tune (#8/#14).
- Lisensi harus OSI tanpa larangan komersial (6c).
- Semua 30 frame diproses (#66/#70).
- Prediksi per sequence.
- Tanpa analisis data test (#67).

## 1. Temuan per bidang

### 1a. Gerak padat (optical flow dan turunannya)

**Juara 1 MiGA 2025 (MM-Gesture, iMiGUE, gerakan mikro orang duduk)**
- Akurasi 73,2%.
- Memakai 6 aliran: joint, limb, RGB, Taylor video, optical flow, dan depth, lalu di-ensemble.
- Optical flow dan Taylor video adalah aliran "gerak murni" yang belum pernah kita coba.

**Taylor Videos (ICML 2024)**
- Frame diganti dengan tiga kanal: perpindahan, kecepatan, dan percepatan (selisih frame orde 1–2).
- Menurut paper, getaran kamera teredam dan gerak dominan tetap tertangkap.
- Akurasinya setara optical flow, dan naik lagi kalau digabung.
- Tanpa model pretrained, jadi murah.

**SEA-RAFT (ECCV 2024, BSD-3)**
- Optical flow pretrained yang cepat, dengan varian kecil.
- Alternatif tanpa unduhan: Farneback atau DIS dari OpenCV. Keduanya klasik, tidak pretrained, dan 100% aman terhadap FAQ.

**Relevansi untuk kita**
- Menulis punya gerak tangan kecil yang berulang. Membaca contekan cenderung tangan diam dan kepala menunduk.
- Titik jari RTMW di resolusi 640×360 kemungkinan terlalu kasar untuk gerak sekecil itu. Flow padat di kotak tangan/kepala bisa menangkapnya tanpa fitur tampilan.
- Hipotesis ini **belum diuji**. Cara mengujinya: hitung flow di kotak tangan dan kepala dari train saja.

**Risiko**
- Flow juga membawa sedikit info pemandangan, misalnya tepi meja.
- Pengalaman E21 (DINOv2) menunjukkan fitur tampilan menghafal setup. Flow yang dirangkum per wilayah tubuh (besar, arah, periodisitas) lebih aman daripada peta flow mentah.

### 1b. Ekspresi wajah dan gerak mikro wajah

**Micro-expression spotting (MEGC, ICLR 2024 MDMO, SW-MRO 2024)**
- Pipeline umum: wajah disejajarkan lewat landmark, gerak kepala dibuang, lalu optical flow per blok wajah.
- Dirancang untuk wajah resolusi tinggi dari depan. Wajah di test 640×360 kecil, jadi kemungkinan tidak terbaca.

**OpenFace 3.0 (2025)**
- Bisa landmark, action unit, gaze, dan emosi.
- Lisensinya "untuk riset". OpenFace 2.x memerlukan lisensi komersial terpisah. ⚠️ Kemungkinan tidak lolos 6c.

**Deteksi kebohongan dari video (Springer NCA 2024, GenLie 2026)**
- Ekspresi wajah > arah pandang > pose kepala.
- Pada orang duduk, gerak badan/tangan jarang. Kepala dan pandangan lebih informatif.
- Ini sejalan dengan fitur kita (RTMW yaw/pitch/roll + Gaze-LLE).

**Catatan dataset**
- Delapan kelas kita dibedakan oleh aksi (melihat ke bawah meja, membaca, mengintip, jam tangan), bukan oleh emosi.
- Kelas "Thinking" mungkin punya ekspresi khas, tetapi itu kelas normal yang salah tebaknya sudah rendah (2,6%).
- Ekspresi kemungkinan bukan sumber kenaikan besar.

### 1c. Kepala dan mata

**Proctoring dengan MediaPipe (AutoOEP 2025, ProctorGuard, dll.)**
- Pose kepala dari landmark ditambah posisi iris, dengan ambang buatan tangan. Akurasi ±90% di data kustom (split acak, tidak sebanding).
- MediaPipe Face Mesh beserta iris berlisensi Apache-2.0.
- Iris di wajah kecil 640×360 kemungkinan tidak stabil. Perlu dicek di train dulu.

**6DRepNet (MIT menurut metadata, perlu dicek di repo)**
- Pose kepala dari crop wajah. Lebih tahan sudut ekstrem daripada pose dari landmark.
- Kita sudah punya yaw/pitch/roll dari 68 titik RTMW, jadi tambahannya mungkin kecil.

### 1d. Tangan memegang benda

**100DOH hand-object detector (CVPR 2020)**
- Mendeteksi kontak tangan: tidak ada, diri sendiri, benda portabel, atau benda tetap.
- Bisa membedakan "tangan memegang kertas/HP" dari "tangan menulis di meja".
- Lisensi belum terbaca dari hasil pencarian; perlu dicek LICENSE repo sebelum dipakai.

### 1e. Weakly-supervised (lanjutan bgneg)

| Metode | Ide |
|---|---|
| RTFM (ICCV 2021) | Margin besar fitur top-k antara video cheat dan normal |
| Sultani (CVPR 2018) | Kehalusan dan kejarangan skor |
| MTN-KMIL | Margin ranking top-k |
| CoLA (CVPR 2021) | Kontras klip mudah dan sulit |
| UR-DMU (AAAI 2023) | Memori prototipe normal/abnormal; dilaporkan alarm palsu lebih rendah dari RTFM |

Varian murah dari tabel ini sedang diuji sebagai E44 (OOF train, 3 seed).

## 2. Ringkasan kandidat (urut biaya)

| Kandidat | Target kelemahan | Lisensi / FAQ | Biaya | Status |
|---|---|---|---|---|
| Variasi loss WSVAD (E44) | salah tebak cheat pada normal | tanpa model baru ✅ | sangat rendah | berjalan |
| Fitur gerak padat per wilayah tubuh (Farneback/DIS OpenCV, Taylor orde 1–2) | Reading_Hidden_Notes vs Writing, Peeking | OpenCV ✅, tanpa pretrained | rendah–sedang (ekstraksi ulang 30 frame, train + test) | belum |
| SEA-RAFT flow | sama, lebih akurat | BSD-3 ✅ (cek LICENSE), perlu izin unduh | sedang | belum |
| Kontak tangan–benda (100DOH) | Reading_Hidden_Notes, Using_Smartwatch | lisensi belum dicek | sedang | belum |
| Iris MediaPipe / 6DRepNet | Peeking | Apache / MIT (cek) | sedang | belum; kemungkinan tambahan kecil |
| Ekspresi / AU (OpenFace) | – | ⚠️ lisensi riset | – | tidak disarankan |

## 3. Realisme target 0,9

- Dari 0,8283 ke 0,9 butuh +0,07.
- Semua perubahan sejauh ini menggeser LB ±0,005–0,02.
- Tidak ada paper dengan split per subjek yang menunjukkan lompatan sebesar itu dari satu ide.
- Sumber kenaikan yang paling mungkin adalah **sinyal baru** untuk dua kelas ber-recall rendah (gerak tangan halus, kontak tangan–benda), bukan mengutak-atik model yang sama.

## Sumber

- MM-Gesture (MiGA 2025): https://arxiv.org/abs/2507.08344
- Taylor Videos (ICML 2024): https://arxiv.org/abs/2402.03019
- SEA-RAFT: https://arxiv.org/abs/2405.14793
- Micro-expression spotting:
  - ICLR 2024 MDMO: https://proceedings.iclr.cc/paper_files/paper/2024/file/e0cfde0ff720fa9674bb976e7f1b99d4-Paper-Conference.pdf
  - SW-MRO: https://export.arxiv.org/pdf/2407.20799
- OpenFace 3.0: https://arxiv.org/abs/2506.02891
- Deteksi kebohongan:
  - Springer NCA 2024: https://link.springer.com/article/10.1007/s00521-024-09811-x
  - arXiv 2307.06625: https://arxiv.org/abs/2307.06625
  - GenLie 2026: https://arxiv.org/html/2603.16935v1
- Proctoring:
  - AutoOEP: https://arxiv.org/html/2509.10887v1
  - arXiv 2402.12179: https://arxiv.org/pdf/2402.12179v1.pdf
- 6DRepNet: https://arxiv.org/pdf/2202.12555v2.pdf
- 100DOH: https://github.com/ddshan/hand_object_detector
- Weakly-supervised:
  - RTFM: https://arxiv.org/abs/2101.10030
  - UR-DMU: https://arxiv.org/pdf/2302.05160
  - Sultani 2018: https://arxiv.org/abs/1801.04264
  - CoLA: https://arxiv.org/abs/2103.16392

## 4. Hasil uji (21 Nov, OOF train saja, 3 seed 42/7/2024, ambang 0,5)

### E44: varian loss (semua + bgneg 0,5 kecuali base)

| Varian | F1 manusia | AUC | Normal ditebak cheat | Recall RHN | Recall Peek |
|---|---|---|---|---|---|
| base | 0,787 | 0,846 | 8,1% | 40,1% | 48,0% |
| bgneg 0,5 | 0,790 | 0,847 | 7,1% | 39,0% | 45,8% |
| bgneg 0,25 / 1 / 2 | 0,791 / 0,791 / 0,794 | 0,849 / 0,845 / 0,845 | 7,1 / 6,6 / 5,9% | 38,4 / 36,8 / 35,9% | 46,6 / 44,7 / 45,0% |
| bgk 3 / 4 | 0,790 / 0,787 | 0,847 | 6,9 / 6,5% | 37,9 / 38,2% | 45,8 / 45,3% |
| hard negative | 0,790 | 0,846 | 6,5% | 37,9% | 43,9% |
| rank | 0,791 | 0,848 | 7,1% | 39,6% | 45,0% |
| RTFM | 0,791 | 0,843 | 7,9% | 41,8% | 47,4% |
| smooth | 0,792 | 0,853 | 7,4% | 40,1% | 46,9% |
| sparse | 0,790 | 0,846 | 6,9% | 37,3% | 45,5% |

- Semua varian dalam noise.
- Bobot bgneg lebih besar menukar recall dengan presisi.
- Loss tidak menambah informasi.

### E45: gerak padat per wilayah tubuh (DIS OpenCV, 60 dimensi), `exp45_flow_extract.py`, fitur di `processed/feat_flow_s1/`

| | F1 manusia | F1 proxy | AUC | Normal ditebak cheat | Recall RHN | Recall Peek | F1 seed terendah |
|---|---|---|---|---|---|---|---|
| bgneg (E34 fitur) | 0,790 | 0,808 | 0,847 | 7,1% | 39,0% | 45,8% | 0,784 |
| **E34 fitur + flow** | **0,798** | **0,812** | **0,855** | 7,0% | **42,3%** | 46,9% | **0,789** |
| flow saja | 0,617 | 0,641 | 0,710 | 8,9% | 23,1% | 20,3% | 0,601 |

**Lintas setup (latih A, nilai B)**

| | B biasa | B lintas | AUC B lintas |
|---|---|---|---|
| bgneg | 0,780 | 0,770 | 0,857 |
| E34 + flow | 0,795 | 0,769 | 0,859 |

**Per perilaku**
- Kenaikan terbesar: Reading_Hidden_Notes positif +3,3 poin, Using_Smartwatch positif +1,5, Repeated_Peeking positif +1,1.
- Salah tebak pada normal tidak berubah.

**Catatan**
- Ekstraksi: 16,9 menit untuk train, 3,7 menit untuk test.
- Flow sendirian lemah, tetapi menambah informasi ke E34.
- Lintas setup datar. Pola yang sama dengan E39c (OOF naik, lintas setara → LB turun), jadi LB belum bisa ditebak.

## 5. Riset lanjutan setelah LB E46 (21 Nov malam)

### 5a. Seberapa bising LB (`noise_lb.py`, bootstrap dari OOF train, tanpa data test)

| Ukuran sampel | SD F1 satu model | E43 − E34 | P(E43 > E34) | E46 − E43 | P(E46 > E43) |
|---|---|---|---|---|---|
| 455 (≈ public 30%) | 0,023 | +0,006 ± 0,007 | 0,82 | +0,010 ± 0,009 | 0,86 |
| 1.060 (≈ private 70%) | 0,014 | +0,006 ± 0,004 | 0,94 | +0,010 ± 0,006 | 0,95 |

- Kalau OOF mewakili test, E46 tetap kalah dari E43 di public ±14% dari waktu. Hasil LB 0,8275 vs 0,8283 masih konsisten dengan E46 lebih baik.
- Angka ini **meremehkan** noise, karena klip OOF saling berkorelasi (subjek dan klip tumpang tindih) dan test bisa beda distribusi.
- Selisih public LB < 0,01 tidak bisa membedakan model.

### 5b. Batas metrik OOF: detik selesai aksi

- Profil waktu (jurnal 09 A5): recall Reading_Hidden_Notes turun dari 87% (0–2 detik setelah onset) ke 8% (5–6 detik).
- Label manusia kita = "setelah onset = cheat selamanya" (hanya onset yang dianotasi).
- Kalau aktor sudah berhenti membaca, klip itu berlabel normal di test (#33/#72). Dalam kasus itu model benar dan metrik OOF yang salah.
- Hanya anotasi detik **selesai** (manusia, #42) yang bisa memastikan. Ini juga menentukan apakah recall RHN memang masih bisa dinaikkan.

### 5c. Blend E43 + E46

- F1 manusia 0,7968 (E46 sendiri 0,7989). Tidak menambah.

### 5d. Lisensi yang dicek

| Repo | Lisensi | Catatan |
|---|---|---|
| ddshan/hand_object_detector (100DOH) | MIT ✅ | Bobot di Google Drive. Model "+ego" memakai data Epic-Kitchens/EGTEA (syarat data asli) → pakai versi 100K saja. Butuh faster-rcnn.pytorch lama (kompilasi CUDA), sulit di Windows |
| ddshan/hand_detector.d2 | MIT ✅ | Hanya deteksi tangan, tanpa status kontak. Butuh detectron2 |
| princeton-vl/SEA-RAFT | BSD-3 ✅ | Bobot di Google Drive / HF `MemorySlices/Tartan-C-T-TSKH-spring540x960-M` |
