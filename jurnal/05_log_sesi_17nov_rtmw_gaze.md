# Log Sesi 17 November 2026: RTMW + Gaze-LLE → LB 0,8213

Ringkasan diskusi dan eksperimen tanggal 17 Nov 2026 (sore–malam) untuk anggota tim.
Semua angka "proxy" adalah CV di train (GroupKFold per subjek); "LB" adalah skor public leaderboard Kaggle (30% data test).

---

## 1. Model tertinggi saat ini

| | |
|---|---|
| **Nama** | E26: MIL pose + garis badan + RTMW + Gaze-LLE |
| **File submission** | `submissions/F1/01_tertinggi_mil_pose-body-rtmw-gaze_f0.3_F10.8104.csv` |
| **Public LB** | **0,8213** (sebelumnya terbaik: E13 = 0,7540) |
| **Proxy CV** | AUC 0,8624 · macro-F1 0,8104 · naik di 5/5 fold dibanding E13 |
| **Macro-F1 per fold** | 0,833 / 0,832 / 0,765 / 0,795 / 0,822 |
| **% diprediksi cheat di test** | 18,5% (281 dari 1.515) |
| **Threshold** | 0,5 |
| **Status aturan** | Legal (lihat bagian 5) |

### Cara kerja singkat
1. **Deteksi orang + pose badan**: YOLO11s-pose (17 titik), tiap 2 frame, diinterpolasi ke semua frame → `feat_pose` (49 dim).
2. **Garis badan + gerak** (`feat_body`, 14 dim): garis tengah pinggul→bahu, kemiringan badan, posisi kepala relatif garis, dan kecepatan gerak hidung/bahu/pergelangan.
3. **RTMW-x** (133 titik: badan, 68 titik wajah, 2×21 titik jari) pada kotak orang dari YOLO → `feat_rtmw` (23 dim):
   - arah kepala (yaw kiri/kanan, pitch atas/bawah, roll) dari titik wajah,
   - posisi tiap tangan relatif hidung/bahu, tangan terbuka/menggenggam, jarak dua tangan,
   - kecepatan kepala dan tangan.
4. **Gaze-LLE** (titik pandang dari kotak kepala hasil RTMW) → `feat_gaze` (11 dim): arah dan jarak titik pandang relatif kepala, skor in/out frame, ketajaman heatmap, kecepatan pindah pandangan.
5. **Model**: SeqNet 1D-CNN (hid 128) dengan **Multiple Instance Learning** (frac 0,3: 30% klip teratas di video cheat dianggap cheat, semua klip video normal = normal), kepala biner + kepala 8 perilaku. 3 seed × 5 fold, prediksi test = rata-rata.

### Skrip (scratchpad, akan dipindah ke notebook final)
- `exp24_extract_rtmw_gaze.py`: ekstraksi RTMW + Gaze-LLE → `processed/rtmw_gaze_{train,test}_raw.npz` (test 14 menit, train 65 menit di RTX 4050).
- `exp26_rtmw_gaze_feat.py`: bangun `processed/feat_rtmw`, `processed/feat_gaze`.
- `exp23_body_feat.py`: bangun `processed/feat_body`.
- `exp13_mil.py 0.3 1.0 feat_pose,feat_body,feat_rtmw,feat_gaze`: latih model, simpan `models/e13_mil_..._{oof,test}.npy`.
- `exp25_rank_all.py`, `exp25_folders.py`: ranking semua model + isi folder `submissions/AUC` dan `submissions/F1`.

### Bobot pretrained yang dipakai
| Model | Sumber | Lisensi |
|---|---|---|
| YOLO11s-pose | Ultralytics | AGPL-3.0 |
| RTMW-x (`models/pretrained/rtmw_x/end2end.onnx`) | OpenMMLab / rtmlib | Apache-2.0 |
| Gaze-LLE `gazelle_dinov2_vitb14_inout` | github.com/fkryan/gazelle | MIT |
| DINOv2 ViT-B/14 (backbone Gaze-LLE) | Meta | Apache-2.0 |

---

## 2. Perbandingan fitur: sendiri vs digabung

Semua MIL f0,3, 3 seed × 5 fold. E13 (pose saja) = AUC 0,8149, macro-F1 0,7662, LB 0,7540.

| Fitur | AUC | Macro-F1 | Fold naik vs E13 | % cheat test | Beda baris dari E13 |
|---|---|---|---|---|---|
| gaze saja | 0,6210 | 0,5921 | 0/5 | 10,0 | 283 |
| rtmw saja | 0,8272 | 0,7828 | 4/5 | 20,3 | 153 |
| rtmw + gaze (tanpa YOLO) | 0,8337 | 0,7976 | 4/5 | 20,5 | 148 |
| pose + gaze | 0,8291 | 0,7791 | 3/5 | 16,5 | 45 |
| pose + rtmw | 0,8543 | 0,7905 | 4/5 | 18,5 | 81 |
| pose + rtmw + gaze | 0,8560 | 0,8049 | 5/5 | 19,8 | 95 |
| pose + body + gaze | 0,8453 | 0,7906 | 4/5 | 16,6 | 59 |
| pose + body + rtmw | 0,8568 | 0,8018 | 5/5 | 17,7 | 79 |
| **pose + body + rtmw + gaze** | **0,8624** | **0,8104** | **5/5** | 18,5 | 84 |

### Skor rata-rata per perilaku (detik ≥ 8)
Untuk perilaku cheat, makin tinggi makin baik. Untuk perilaku normal, makin rendah makin baik.

| Perilaku | E13 | pose+body | rtmw | gaze | **pose+body+rtmw+gaze** |
|---|---|---|---|---|---|
| Looking Under the Desk (cheat) | 0,827 | 0,852 | 0,867 | 0,486 | **0,892** |
| Using Smartwatch (cheat) | 0,652 | 0,673 | 0,653 | 0,383 | **0,701** |
| Reading Hidden Notes (cheat) | 0,414 | **0,462** | 0,398 | 0,365 | 0,442 |
| Repeated Peeking (cheat) | **0,529** | 0,519 | 0,476 | 0,293 | 0,494 |
| Looking Around (normal) | 0,312 | 0,301 | 0,322 | 0,288 | **0,258** |
| Checking Smartwatch (normal) | 0,212 | 0,216 | 0,188 | 0,311 | **0,175** |
| Writing Answers (normal) | 0,181 | 0,169 | 0,140 | 0,305 | **0,117** |
| Thinking (normal) | 0,094 | 0,096 | 0,101 | 0,281 | **0,077** |

**Temuan:**
- RTMW paling membantu, terutama untuk desk dan smartwatch, dan menekan prediksi palsu di perilaku normal.
- Gaze lemah kalau dipakai sendiri, tapi menambah sedikit kalau digabung.
- **Peeking masih titik lemah**: semua model baru sedikit di bawah E13.

---

## 3. Kenapa E26 (LB 0,8213) jauh di atas E21 (LB 0,7291)?

| | E21 | E26 |
|---|---|---|
| Fitur | Pose YOLO + **DINOv2** (vektor tampilan gambar) | Pose + garis badan + RTMW + Gaze (geometri saja, tanpa piksel) |
| Cara latih | Gabungan SPL (pseudo-label) + MIL + regresi logistik DINOv2 | Satu model MIL |
| Threshold / % cheat test | 0,45 / 13,5% | 0,5 / 18,5% |
| Proxy macro-F1 | 0,817 | 0,810 |
| LB | 0,7291 | **0,8213** |

- Proxy keduanya hampir sama, tapi LB beda jauh, jadi perbedaannya ada di generalisasi ke test.
- Dugaan (belum dibuktikan): fitur tampilan DINOv2 terpengaruh baju/wajah/latar/zoom kamera. Orang dan framing kamera di test berbeda dari train. Fitur geometri sudah dinormalisasi ke ukuran badan/wajah, jadi lebih tahan beda orang.
- E26 menandai lebih banyak cheat: dari 103 baris yang berbeda, 90 baris E26 = cheat sementara E21 = normal.
- **Pelajaran: proxy terlalu optimis untuk model berbasis DINOv2.** Hati-hati memilih model DINOv2 hanya karena proxy-nya tinggi.

---

## 4. Ranking kandidat untuk upload berikutnya

Folder `submissions/AUC/` dan `submissions/F1/` berisi 10 CSV teratas per metrik. Nomor 01 = tertinggi, sisanya "biasa". Detail lengkap (AUC, macro-F1, F1 per fold, % positif, beda baris, sumber fitur) ada di `_ringkasan.csv` di tiap folder.

Aturan isi folder (keputusan tim):
- Model yang **sudah punya skor Kaggle tidak dimasukkan lagi** (fokus mengembangkan yang baru).
- Model SPL/pseudo-label tidak dimasukkan (FAQ #12).

Dua kandidat terdekat yang dibahas:

| | AUC tertinggi | F1 kedua |
|---|---|---|
| Model | Garis A 50% + DINOv2 50% | pose + rtmw + gaze |
| Proxy AUC / macro-F1 | 0,8771 / 0,7998 | 0,8560 / 0,8049 |
| % cheat test | 14,1% | 19,8% |
| Beda dari file LB 0,8213 | 92 baris | 41 baris |
| Catatan | Ada DINOv2 → berisiko seperti E21 | Mirip model 0,8213; menguji apakah garis badan membantu |

---

## 5. Cek aturan untuk E26

| Aturan | Status |
|---|---|
| Data eksternal dilarang | Aman: hanya bobot pretrained (panitia: pretrained weight BOLEH) |
| VLM dilarang (#25.3) | Aman: RTMW & Gaze-LLE bukan model bahasa |
| Prediksi zero-shot dilarang (#8) | Aman: RTMW/Gaze hanya ekstraktor fitur; label diprediksi model MIL yang dilatih label train |
| Pseudo-labeling dilarang (#12) | Aman: tanpa SPL, test tidak dipakai untuk latih |
| Transductive inference dilarang (#13) | Aman: tidak ada statistik test yang dipakai |
| Tiap sequence diprediksi sendiri (#27) | Aman: fitur kecepatan/interpolasi per sequence. Catatan: kode ekstraksi mengisi kotak orang yang hilang dari frame sebelumnya (bisa lintas sequence secara kode), tapi sudah dicek **0 dari 22.725 frame test kotaknya hilang**, jadi tidak ada yang terbawa. Di notebook final pengisian dibatasi per sequence. |
| Lisensi OSI, boleh komersial (6c) | Aman: Apache-2.0 / MIT / AGPL-3.0 |
| Dataset berisi wajah, tidak dibagikan | Aman: diproses lokal |

Opsional: konfirmasi ke panitia bahwa bobot pretrained Gaze-LLE (dilatih di GazeFollow) dan RTMW boleh dipakai.

**Jangan pilih sebagai final:** E8 (0,6566) dan submission Adif 0,7507, karena keduanya memakai pengelompokan sequence test (melanggar FAQ #27).

---

## 6. Ide pengembangan berikutnya (belum diputuskan)

**Murah (menit):**
1. Ensemble 3 varian E26 teratas dan/atau tambah seed (3 → 5–10).
2. Setel ulang hyperparameter untuk fitur baru (frac 0,1/0,2/0,4, hid 256).
3. Threshold: siapkan versi 0,45 / 0,55. Hasil `e22_e13_thr0.3` (22% positif) bisa jadi petunjuk arah.

**Menengah:**
4. **Fitur khusus peeking** (titik lemah): kepala noleh jauh (|yaw| besar), kepala tenang (kecepatan yaw kecil, beda dengan tolah-toleh), dan titik pandang ke samping, bukan ke meja sendiri.
5. Fitur gaze per wilayah (bawah/meja, kiri, kanan, depan) dari heatmap 16×16.

**Mahal, potensi besar:**
6. **Anotasi manual start/end cheat di train** (boleh, FAQ #11).
   - Label sekarang memakai aturan kasar "≥ 7,5 detik = cheat".
   - Rencana: alat kecil di viewer (tombol S = mulai, E = selesai, simpan ke `jurnal/anotasi_train.csv`), hanya untuk 208 video cheat, sekitar 2–2,5 jam kalau dikerjakan sendiri, atau sekitar 45 menit per orang kalau dibagi 3.
   - Perlu patokan bersama per perilaku.
   - Manfaat: label latih lebih tepat dan proxy evaluasi lebih jujur.
7. RTMW/Gaze di semua frame (bukan tiap 2 frame), sekitar 2 jam ekstraksi.

---

## 7. Riwayat LB (legal)

| Submission | Public LB | Catatan |
|---|---|---|
| E13 MIL pose | 0,7540 | |
| E21 SPL + MIL + DINOv2 | 0,7291 | Ada SPL (berisiko FAQ #12) |
| **E26 MIL pose+body+rtmw+gaze** | **0,8213** | Terbaik, 17 Nov 2026 |
| `e22_e13_thr0.3` | (menunggu) | E13 dengan threshold 0,3 |
