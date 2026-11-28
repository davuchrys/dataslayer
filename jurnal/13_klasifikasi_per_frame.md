# Klasifikasi per frame: mencoba model satu per satu

Dicatat 23 Nov 2026, atas permintaan user.

## Ide user (dicatat apa adanya)

> "coba modelnya satu per satu deim 1, yolo26, rf, detr, dan dinov2.5. salah satu keynya kita klasifikasi. folder tes cuma ada 30 frame dan didalamnya kita harus mengklasifikasi 1 foto apakah itu cheat atau nggak. kalo ada lebih dari 1 itu cheat, bisa jadi secara sequence itu cheat"

Intinya:
- Setiap sequence test berisi 30 frame.
- Setiap frame (foto) diklasifikasi sendiri-sendiri: cheat atau normal.
- Kalau ada frame yang cheat (lebih dari 1), sequence itu bisa dianggap cheat.
- Model yang dicoba satu per satu: **DEIM v1, YOLO26, RF-DETR, DETR, DINOv2(.5)**.

## Protokol yang sama untuk semua model

- **Label frame**:
  - video normal = 0;
  - frame di dalam interval anotasi manual = 1;
  - frame video cheat di luar interval = diabaikan.
- **Split**: GroupKFold 5 fold per subjek. Skor hanya dari OOF train.
- **Training**:
  - fine-tune backbone pretrained, lalu head diganti Linear(→1);
  - input 320×192;
  - subsample tiap frame ke-4 (normal) dan tiap frame ke-2 (positif).
- **Aturan sequence** yang dibandingkan:
  - ≥ k frame berprob ≥ 0,5 (k = 1, 2, 3, 5, 10, 15);
  - skor k-terbesar;
  - rata-rata 30 frame.
- **Pembanding**: E49 macro-F1 OOF 0,797 (LB 0,8395).
- **Kepatuhan aturan**:
  - Test: tiap frame diprediksi sendiri, tanpa info antar-sequence.
  - Pretrained hanya untuk fine-tune (FAQ #8/#14/#26).
  - Lisensi harus OSI.
- Untuk detektor (DEIM, RF-DETR, DETR), yang dipakai backbone/encoder-nya sebagai pengklasifikasi frame. Tidak ada anotasi kotak objek.

## Status

| # | Model | Lisensi | Status | F1 OOF terbaik |
|---|---|---|---|---|
| E52 | DINOv2-S beku + MLP | Apache-2.0 | selesai | 0,663 |
| E53 | YOLO26s-cls fine-tune | AGPL-3.0 | selesai | 0,624 (rata-rata 30 frame); ≥ 1 frame 0,589 |
| E54 | DINOv2-S fine-tune (`dinov2s`) | Apache-2.0 | selesai 24 Nov 04:52 | 0,663 (rata-rata 30 frame); ≥ 1 frame 0,643 |
| E54 | DINOv2-B dengan registers (`dinov2b_reg`, varian besar; "dinov2.5" ternyata maksud user = DINOv2) | Apache-2.0 | antre | – |
| E54 | DETR ResNet-50 (`detr`; encoder + decoder di-pool) | Apache-2.0 | selesai 24 Nov 01:36 | 0,608 (≥ 15 frame / rata-rata 30 frame); ≥ 1 frame 0,592 |
| E54 | RF-DETR Small (`rfdetr` 1.12.1; encoder DINOv2 windowed + projector) | Apache-2.0 | selesai 24 Nov 03:08 | 0,628 (rata-rata 30 frame); ≥ 1 frame 0,617 |
| E54 | DEIM v1 S (`deim`; backbone HGNetv2-B0 dari checkpoint COCO, 41,9 MB) | Apache-2.0 | selesai 23 Nov 20:5x | 0,567 (rata-rata 30 frame); ≥ 1 frame 0,542 |

Catatan: DINOv3 memakai lisensi khusus Meta (bukan OSI), jadi tidak dipakai.

## Hasil E53 (YOLO26s-cls)

- AUC frame per fold: 0,772 / 0,774 / 0,682 / 0,782 / 0,699.
- F1 sequence:
  - ≥ 1 frame: 0,589 (38,8 % normal → positif);
  - ≥ 15 frame: 0,609;
  - rata-rata 30 frame: 0,624.
- Loss train turun ke 0,003: model menghafal subjek/latar.

Skrip: `code_e49/e54_frame_backbone.py <backbone>`, antrean `code_e49/run_e54_queue.sh`. Anotasi = 20 subjek (sama dengan E53) supaya perbandingan adil.

## Catatan 23 Nov 19:36: run DINOv2-S versi 1 dibuang (bug skrip)
- Normalisasi ImageNet tidak terpasang di transform. LR 1e-4 dengan fp16 membuat fine-tune ViT tidak stabil: loss fold 2 naik 0,60 → 0,90.
- AUC frame fold 0–2: 0,671 / 0,632 / 0,404. Bukan hasil yang sah, log ada di `logs_e54_dinov2s_v1_rusak.txt`.
- Perbaikan v2:
  - normalisasi ImageNet (kecuali DEIM, yang memang tanpa normalisasi);
  - bf16;
  - LR backbone 2e-5 (DEIM 2e-4, ViT-B 1e-5), head 1e-3;
  - clip grad 1,0.
- Antrean v2: DEIM → DETR → RF-DETR → DINOv2-S → DINOv2-B, mulai 19:36.

## Hasil E54 DEIM v1 S (v2, 23 Nov)
- AUC frame per fold: 0,734 / 0,759 / 0,653 / 0,719 / 0,497.
- F1 sequence: ≥ 1 frame 0,542 (46,0 % normal → positif); ≥ 15 frame 0,555; rata-rata 30 frame 0,567 (AUC 0,644).
- Lebih rendah dari YOLO26 (0,589–0,624) dan DINOv2 beku (0,615–0,663). Loss train turun ke 0,005: menghafal latar/subjek, sama seperti E53.

## Hasil E54 DETR ResNet-50 (v2, 24 Nov)
- AUC frame per fold: 0,746 / 0,747 / 0,738 / 0,784 / 0,609.
- F1 sequence: ≥ 1 frame 0,592 (36,0 % normal → positif); ≥ 15 frame 0,608; rata-rata 30 frame 0,608 (AUC 0,681).
- Lebih baik dari DEIM (0,542–0,567), setara YOLO26 (0,589–0,624), masih jauh di bawah E49/E51 (0,797/0,801).

## Hasil E54 RF-DETR Small (v2, 24 Nov)
- AUC frame per fold: 0,786 / 0,808 / 0,779 / 0,737 / 0,580.
- F1 sequence: ≥ 1 frame 0,617 (32,0 % normal → positif); ≥ 15 frame 0,627; rata-rata 30 frame 0,628 (AUC 0,708).
- Terbaik di antara detektor (DEIM, DETR) dan sedikit di atas YOLO26; masih jauh di bawah E51 (0,801).

## Hasil E54 DINOv2-S fine-tune (v2, 24 Nov)
- AUC frame per fold: 0,791 / 0,798 / 0,830 / 0,799 / 0,690 (tertinggi di semua fold di antara model per-frame).
- F1 sequence: ≥ 1 frame 0,643 (28,7 % normal → positif); ≥ 15 frame 0,658; rata-rata 30 frame 0,663 (AUC 0,744).
- Terbaik di jalur per-frame, setara DINOv2 beku (E52 0,615–0,663); masih jauh di bawah E51 (0,801).
- DINOv2-B (registers) mulai 04:52; fold 0 makan ~1 j 43 m → seluruh 5 fold ~9 jam.

## 24 Nov: masukan user, alur jangan disamakan (E58)
- User: "jangan memakai alur yang sama untuk setiap model untuk comparison, tapi lebih baik memakai alur yang sesuai dan yang dimana model itu bagus".
- Masalah utama E54: semua input diperkecil ke 320×192 / 336×196, padahal resolusi pretraining RF-DETR Small 512, DEIM-S 640, DETR sisi pendek 800, DINOv2 224→518. Sumber frame 640×360 sudah sama dengan resolusi asli test (tidak di-upscale).
- DINOv2-B (registers) dibiarkan selesai (pilihan user). Fold 0 AUC frame **0,859**, tertinggi di fold 0 (DINOv2-S 0,791).
- E58 (`code_e49/e58_frame_native.py`, antrean `run_e58_queue.sh`, mulai otomatis setelah DINOv2-B):
  - RF-DETR 640×352 (batch 16 × akumulasi 2);
  - DINOv2-S 448×252;
  - DEIM 640×352;
  - DETR 640×360 (batch 8 × akumulasi 4).
  - Crop augmentasi lebih ringan untuk detektor (scale 0,9–1,0). Anotasi 26 subjek (v2).
  - Uji CPU: keempat backbone jalan di resolusi tersebut.
- 24 Nov 08:30: YOLO26s-cls ditambahkan ke E58 (`e58_frame_native.py yolo26`):
  - 640×352, sesuai resolusi asli YOLO 640, stride 32;
  - input 0–1 tanpa normalisasi ImageNet (cara Ultralytics);
  - LR 3e-4, batch 32, crop scale 0,9–1,0.
  - Antrean terpisah `run_e58b_queue.sh` mulai otomatis setelah E58 (4 model) selesai. Uji CPU OK (5,4 M parameter).
- 24 Nov 13:28: bug memori diperbaiki di E54/E58. State optimizer fold sebelumnya tidak dibuang, sehingga VRAM luber ±2,4 GB ke RAM bersama. Epoch fold 1 jadi 2.700 dtk (fold 0: 1.550 dtk), dan prediksi OOF makan 73 mnt.
  - Perbaikan: `del opt, sch` + `empty_cache` setelah training tiap fold, batch prediksi 32, opsi `START_FOLD`.
  - DINOv2-B dilanjutkan dari fold 2 lewat `run_chain_e54b_e58.sh`.
  - Prediksi OOF sekarang ~5 mnt.
  - Crash pertama (13:34) terjadi karena antrean E58 lama ikut jalan bersamaan. Antrean dibersihkan, lalu restart 13:35.
- DINOv2-B AUC frame per fold: 0,859 / 0,852 / 0,817 / 0,809 / (fold 4 jalan). DINOv2-S: 0,791 / 0,798 / 0,830 / 0,799 / 0,690.
  - Epoch fold 4 melambat lagi (~4.500 dtk). Saat itu VRAM luber ~1 GB, kemungkinan karena aplikasi lain ikut memakai GPU.

## Hasil E54 DINOv2-B registers (selesai 25 Nov 00:05)
- AUC frame per fold: 0,859 / 0,852 / 0,817 / 0,809 / 0,706. Tertinggi di 4 dari 5 fold.
- F1 sequence: ≥ 1 frame 0,677 (23,8 % normal → positif), ≥ 15 frame 0,698, rata-rata 30 frame **0,700** (AUC 0,777). Ini model per-frame terbaik; DINOv2-S 0,663.

## Hasil E58 RF-DETR 640×352 (25 Nov 06:19)
- AUC frame per fold: 0,793 / 0,826 / 0,730 / 0,732 / 0,755.
- F1 sequence: ≥ 1 frame 0,536 (52,9 % normal → positif), rata-rata 30 frame 0,617 (AUC 0,728).
- **Tidak lebih baik dari E54 320×192** (0,617–0,628). Resolusi asli tidak membantu RF-DETR. Catatan: E58 memakai anotasi 26 subjek, E54 20 subjek. Satu fold ~66 mnt.

## Hasil E58 DINOv2-S 448×252 (25 Nov 09:59)
- AUC frame per fold: 0,869 / 0,865 / 0,761 / **0,546** / 0,767. Fold 3 tidak stabil.
- F1 sequence: ≥ 1 frame 0,552 (50,1 % normal → positif), rata-rata 30 frame 0,634 (AUC 0,735).
- **Lebih rendah dari E54 336×196** (0,643–0,663). Resolusi lebih besar tidak membantu. Satu fold ~40 mnt.
- Catatan: di E58 kedua model (RF-DETR, DINOv2-S) memprediksi ~50 % klip normal sebagai positif pada aturan ≥ 1 frame. Ada dua kemungkinan penyebab: (a) positif training lebih banyak karena anotasi 26 subjek (13 rb vs 9 rb), (b) resolusi lebih besar membuat model lebih mudah menghafal latar. Tidak dibuat CSV.

### DETR E58 640×360 — 25 Nov (parsial)

- AUC per fold: 0,782 / 0,834 / 0,803 / 0,796. Fold 0–2 lebih tinggi daripada E54 (0,746 / 0,747 / 0,738). Fold 3 E54 belum dibandingkan.
- Fold 4 crash di tengah (error 1455). OOF fold 0–3 tersimpan di `models/e58_detr_oofframe.npy`. Fold 4 bisa dilanjutkan dengan `START_FOLD=4` (~1,7 jam).
- YOLO26 E58 juga crash saat mulai (1455), jadi harus diulang. DEIM diulang dengan NW=2 mulai 20:25.
- Penyebab memori penuh: sejak boot 10:30, ada proses `rundll32` yatim yang muncul tiap ~13 detik (sekitar 2.640 proses, ~4 GB commit, naik ~0,4 GB/jam). Pemicunya bukan training. Atas keputusan user, proses ini dibiarkan.

### DEIM & DETR E58 lengkap — 26 Nov dini hari

Setelah layanan NVIDIA yang bocor dinonaktifkan, fold 4 dilanjutkan memakai `START_FOLD` (`run_e58_tuntas.sh`, NW=2).

| Model | AUC per fold | AUC rata-rata-30 sequence | F1 terbaik (ambang OOF) |
|---|---|---|---|
| DEIM E54 | .734/.759/.653/.719/.497 | 0,644 | 0,567 |
| DEIM E58 640×352 | .742/.741/.716/.761/.714 | 0,696 | 0,601 |
| DETR E54 | .746/.747/.738/–/– | 0,681 | 0,608 |
| DETR E58 640×360 | .782/.834/.803/.796/.700 | 0,731 | 0,613 |

- Resolusi native menaikkan AUC sequence DEIM dan DETR (+0,05). Kenaikan F1-nya kecil (+0,005 sampai +0,034).
- Keduanya masih jauh di bawah DINOv2-B (0,700) dan E55 w2 MIL (OOF ~0,79).
- Pada aturan ≥1 frame, kedua model masih memprediksi lebih dari 50% klip normal sebagai positif.

### YOLO26 E58 + kesimpulan E58 — 26 Nov pagi

- YOLO26s-cls E58 640×352: AUC per fold .841/.791/.787/.763/.750; AUC rata-rata-30 0,762; F1 terbaik 0,661 (E53: 0,589–0,624). Ini model E58 terbaik, tapi masih di bawah DINOv2-B E54 (0,700).
- Blend OOF dengan E55 w2 (`code_e49/blend_e58_all.py`, macro-F1 A di thr 0.5): w2 = 0,7946. Bobot 0,1/0,15/0,2:
  - +y58 → 0,7927 / 0,7911 / 0,7896
  - +detr58 → 0,7948 / 0,7942 / 0,7905
  - +deim58 → 0,7910 / 0,7916 / 0,7884

  Tidak ada yang naik di OOF, padahal DINOv2-B yang naik di OOF (0,8046) pun turun di LB. **Tidak ada CSV yang dibuat dari E58.**
- Kesimpulan E58: resolusi native sedikit membantu model per-frame sendirian (DEIM, DETR, YOLO26), tapi tidak menambah apa-apa ke E55 w2. Jalur per-frame ditutup.
