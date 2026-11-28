# 04 — Riset model lanjutan + pemahaman dataset (17 Nov 2026)

## A. Pemahaman dataset (dari analisis data train)

**Struktur waktu tiap video (±16 detik, 30 fps):**
- Detik 0–7: **semua** video (normal maupun cheat) berisi orang sedang menulis.
- Mulai sekitar detik 7–8: perilaku yang sebenarnya muncul, termasuk di video normal (Thinking, Looking_Around, dan Checking_Smartwatch juga berubah pola di detik 7–8).
- Akibatnya, model tidak cukup hanya membedakan "menulis vs tidak menulis". Model harus bisa membedakan **pasangan perilaku yang mirip** setelah detik 7.

**Skor cheat model (rata-rata OOF) per perilaku setelah detik 8:**

| Perilaku | Pola sinyal | Kesulitan |
|---|---|---|
| Looking_Under_the_Desk | Tinggi dan stabil (~0,8) sampai akhir | Mudah |
| Using_Smartwatch | Puncak di detik 9–11 (0,8), lalu turun ke 0,3 | Sedang. Akhir video mirip menulis lagi |
| Repeated_Peeking | Naik-turun (0,35–0,63), sesuai sifatnya yang berulang | Sedang |
| Reading_Hidden_Notes | Puncak di detik 8–9 (0,6), lalu turun ke ~0,2 | **Sulit**. Setelah membaca, terlihat seperti menulis |
| Looking_Around (normal) | ~0,2–0,28 | Paling mirip Repeated_Peeking |
| Checking_Smartwatch (normal) | ~0,2 | Mirip Using_Smartwatch |

**Kamera dan domain:**
- Train terdiri dari front 208 dan side 208 video. Test campuran, ~51% side (dari klasifikasi kamera dengan akurasi validasi 100%).
- Resolusi train dan test sama (640×360), kecerahannya sama, dan test sedikit kurang tajam. Domain shift kecil.
- Frame test **mirip tetapi bukan duplikat** frame train (cos maks 0,979, sedangkan frame berurutan di video yang sama 0,997).

**Prevalensi:**
- Menurut aturan fase, sekitar 24,6% klip train adalah cheat.
- Model kita memprediksi 20–23% positif di OOF, tetapi hanya 13,5–16% di test.
- Di LB, prediksi dengan lebih sedikit positif mendapat skor lebih rendah (E21 13,5% → 0,729; E13 16% → 0,754).
- Hipotesis: model kurang yakin di test. Diuji dengan `e22_e13_thr0.3.csv`.

**Implikasi:** sinyal cheat di paruh akhir video (khususnya Reading_Hidden_Notes dan Using_Smartwatch) memudar. Kalau label test = cheat sampai akhir video, sebagian klip cheat memang hampir tidak bisa dibedakan dari menulis secara per sequence. Fitur yang menangkap **konteks yang tetap terlihat** (kertas di meja, posisi tangan dekat jam, arah kepala) jadi kunci.

## B. Kandidat model (dicek legalitas: FAQ + rules 6c "open source tanpa batas pemakaian komersial")

| Kandidat | Kelebihan | Kekurangan | Lisensi / status | Prioritas |
|---|---|---|---|---|
| **RTMW / RTMPose whole-body** (133 titik: badan + 2×21 jari + wajah) lewat `rtmlib` | Ada jari (jam, kertas) dan wajah (arah kepala/pandangan). Ringan dan real-time. Pose kita sekarang cuma 17 titik | Ekstraksi ulang ±1–2 jam. Titik jari bisa noisy di 640×360 | Apache-2.0 (mmpose/rtmlib) ✅ | **1** |
| DINOv2 ViT-B/L beku (sudah dipakai) | Fitur umum kuat. Sudah ada di pipeline | Rentan menghafal identitas. Gagal di LB saat diblend (E21) | Apache-2.0 ✅ | sudah |
| DINOv3 ViT-S/B | Fitur lebih padat dan bagus untuk tugas pixel. Paper 2026 menunjukkan readout beku dengan DINOv3 sangat hemat data | Lisensi custom "DINOv3 License" (bukan OSI). Ada sumber yang menyebutnya non-commercial | ⚠️ berisiko terhadap rules 6c | 3 (tanya panitia dulu) |
| VideoMAE / VideoMAE V2 (Kinetics) | Model video kuat, cocok untuk aksi | Bobot resmi CC-BY-NC 4.0 (non-commercial) | ❌ melanggar rules 6c | tidak |
| V-JEPA 2 | Probe beku kuat (SSv2 77%) | Lisensi bobot belum jelas, model besar (ViT-L/g) untuk 6 GB | ⚠️ belum jelas | 4 |
| X3D / R(2+1)D / MViT-v2-S (torchvision/PyTorchVideo, Kinetics) | Lisensi aman. Bisa fine-tune di 6 GB (X3D-S, R(2+1)D-18) | Kinetics berisi aksi kasar, kurang peka gerakan halus tangan | BSD/Apache ✅ | 2 |
| YOLO deteksi objek (HP, buku) | Paper 2026 two-stage object-centric: crop orang memberi +0,28 F1 dibanding frame penuh | Deteksi HP/buku di data kita jarang dan lemah (E14) | AGPL ✅ | sudah, lemah |
| VLM / CLIP zero-shot | — | Dilarang (FAQ #25.3, #8) | ❌ | tidak |

## C. Pelajaran dari literatur

- **Object-centric crop** (YOLOv8n → crop orang → RexNet-150): F1 0,63 → 0,91 di dataset gambar (arXiv 2604.16234). Kita sudah crop. Fine-tune penuh CNN pada crop belum dicoba secara serius.
- **Fusi skeleton + RGB** (SSRT, IEEE Access 2023): +9,9% dibanding modal tunggal pada interaksi tangan-objek halus. HandFormer (ECCV 2024): pose tangan resolusi waktu tinggi + RGB jarang. Ini mendukung RTMW (jari) + crop tangan/RGB.
- **MIL** (CHEESE) dan **Sub-Pseudo-Label** sudah dipakai dan memberi kenaikan di CV.
- **Ensemble:** late fusion bisa membantu, tetapi E21 membuktikan bahwa kenaikan di proxy tidak menjamin kenaikan di LB. Setiap kandidat harus dicek dengan prevalensi prediksi di test.

## D. Rencana eksperimen (urut)

1. Uji hipotesis kalibrasi: `e22_e13_thr0.3.csv` (22% positif).
2. RTMW whole-body → fitur jari + arah kepala → MIL/SPL pose v2.
3. Fine-tune ringan R(2+1)D-18 / X3D-S pada crop orang dengan label fase.
4. Ensemble dengan bobot dipilih dari CV, lalu cek prevalensi test sebelum upload.

## Sumber
- https://arxiv.org/html/2604.16234v1 (two-stage object-centric exam cheating, FJCAI 2026)
- https://arxiv.org/abs/2407.08634 (RTMW whole-body pose)
- https://ai.meta.com/blog/dinov3-self-supervised-vision-model/ (DINOv3)
- https://github.com/mcg-nju/videomae (lisensi CC-BY-NC)
- https://arxiv.org/pdf/2506.09985 (V-JEPA 2)
- https://arxiv.org/pdf/2605.19137 (frozen image foundation models, data-efficient)
- https://doaj.org/article/45d382aa7aaf4b5b867ca67e259e81d9 (SSRT skeleton+RGB fusion)
- https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01025.pdf (HandFormer)

## E. EdgeCrafter (Intellindust-AI-Lab, TMLR 2026) — dicek 17 Nov
- Isi: ViT kecil hasil distilasi DINOv3 khusus per tugas. Ada ECDet (deteksi, COCO AP 51,7–57,9), ECSeg (segmentasi), dan ECPose (pose 17 titik COCO, AP 68,9–74,8, ukuran S–X).
- **Lisensi "EdgeCrafter License": hanya Non-Commercial, berlaku untuk kode DAN bobot.** Ini melanggar Kaggle Foundational Rules 6c (open source wajib berlisensi OSI tanpa batas pemakaian komersial). → **Tidak dipakai.**
- Ide yang bisa diambil secara legal:
  1. Pose yang lebih akurat memberi fitur lebih baik. Kita pakai YOLO11s-pose (COCO AP ~59). Alternatif legal: YOLO11l/x-pose (AGPL, AP ~67–70) atau RTMPose/RTMW (Apache-2.0, ada jari dan wajah).
  2. Distilasi per tugas: backbone besar dijadikan guru untuk model kecil. Ini sejalan dengan Sub-Pseudo-Label yang sudah kita pakai.
- Sumber: https://github.com/Intellindust-AI-Lab/EdgeCrafter (LICENSE.md)

## F. DEIMv2 (Intellindust-AI-Lab, "Real-Time Object Detection Meets DINOv3", arXiv 2509.20787) — dicek 17 Nov
- Isi: detektor objek real-time (turunan DETR/DEIM) dengan backbone DINOv3 S/S+ atau ViT-Tiny hasil distilasi DINOv3. Ada 8 ukuran (X sampai Atto). Hanya **deteksi objek** COCO, tidak ada pose.
- Riwayat lisensi (commit LICENSE): Apache-2.0 (Sep 2025) → GPL-3.0 → **"DEIMv2 License" Non-Commercial (24 Agu 2026)**, berlaku untuk kode dan bobot. Backbone-nya juga memakai bobot DINOv3 dengan lisensi Meta sendiri.
- Versi lama berlisensi Apache memang ada, tetapi bobot yang dibagikan sekarang mengikuti lisensi baru dan bergantung pada DINOv3. Terlalu berisiko terhadap rules 6c.
- Manfaat untuk kita juga kecil: masalah deteksi HP/kertas di E14 bukan kualitas detektor, tetapi objeknya kecil, jarang terlihat, dan tidak lebih sering muncul di video cheat.
- **Keputusan: tidak dipakai.**

## G. RF-DETR, SAM 3, Grounding DINO — dicek 17 Nov
| Model | Fungsi | Lisensi (rules 6c) | FAQ (#8 zero-shot, #25.3 VLM) | Keputusan |
|---|---|---|---|---|
| RF-DETR (Roboflow) | Deteksi + segmentasi kelas COCO, backbone DINOv2 | Deteksi N/S/M/L dan semua Seg: Apache-2.0 ✅. XL/2XL/Atto/Femto/Pico: Platform Model License ❌ | Aman (detektor biasa, pretrained COCO) | Boleh, tetapi perannya sama dengan YOLO E14 (sinyal objek lemah) → prioritas rendah |
| SAM 3 (Meta, Nov 2025) | Segmentasi dengan prompt teks ("phone", "paper") | "SAM License" custom, bukan OSI ⚠️. Bobot gated | Prompt teks = model visi-bahasa, deteksi zero-shot → ❌ FAQ #25.3 | Tidak dipakai |
| Grounding DINO (IDEA-Research) | Deteksi open-vocabulary dengan teks (BERT + Swin) | Apache-2.0 ✅ (versi NVIDIA beda lisensi) | Model visi-bahasa, zero-shot → ⚠️ abu-abu, kemungkinan kena #25.3 | Hanya kalau panitia mengizinkan secara tertulis |

## H. Analisis visual + pose per detik (17 Nov, viewer CheatingDetection + 26 subject)
Viewer PySide6 dari repo tim (MorenoCLR, anggota tim) dijalankan lokal; decoder ffmpeg diganti OpenCV; venv terpisah `_viewer_venv`.
Data: YOLO11s-pose 17 titik, median per detik di 26 subject (`jurnal/_pose_per_detik.csv`). Fitur: `head` = tinggi hidung di atas bahu, `wdist` = jarak 2 pergelangan, `wlow` = pergelangan terendah relatif bahu (semua dibagi lebar bahu).

**Penurunan jarak 2 pergelangan >30% di detik 8–12 dibanding detik 3–6 (persen subject):**

| Perilaku | front | side |
|---|---|---|
| Using_Smartwatch (cheat) | 88% | 73% |
| Looking_Under_the_Desk (cheat) | 85% | 19% |
| Checking_Smartwatch (normal) | 12% | 15% |
| Writing / Thinking / Looking_Around | 0–4% | 4–27% |

**Temuan per perilaku:**
- **Using_Smartwatch:** tangan menyatu (satu tangan memegang atau mengetik di jam) dari **detik 8 sampai 12–13** (median), lalu kembali menulis. Checking_Smartwatch hanya melirik sebentar. Kesimpulan: **gaze tidak perlu.** Jarak antar-pergelangan (pose COCO) sudah jadi sinyal kuat. Jari dari RTMW hanya penghalus.
- **Looking_Under_the_Desk (front):** kepala turun drastis (head 0,2 → ~0) dari detik 11 sampai akhir, dan tangan menyatu. **Bertahan sampai akhir video.**
- **Reading_Hidden_Notes:** kepala turun bertahap (front 0,2 → 0,08; side 1,0 → 0,4) dan tetap rendah sampai akhir. Tangan sempat ke pangkuan di detik 8–10 (terlihat di viewer). Sinyalnya lebih lemah, tetapi tidak hilang.
- **Repeated_Peeking vs Looking_Around:** pasangan paling sulit. Kepala keduanya naik di detik 8 (0,48). Bedanya, Peeking **naik lagi** di detik 12–13 (lirikan berulang), sedangkan Looking_Around turun pelan-pelan. Butuh konteks lebih dari 1 detik, padahal per sequence cuma 1 detik. Arah lirikan (ke samping vs ke atas) bisa jadi pembeda, dan di sinilah gaze/yaw kepala berguna.
- Aksi cheat **singkat untuk smartwatch (±5 detik)** tetapi **bertahan untuk desk/notes**. Ini cocok dengan pola skor OOF model.

**Implikasi:**
- Label train "cheat = semua detik ≥ 7,5" salah untuk Using_Smartwatch sesudah detik 13. Anotasi manual start/end (FAQ #11) bisa membersihkan label ini, dan ini legal.
- Prioritas fitur baru: arah lirikan/yaw untuk pasangan peeking. Jari RTMW opsional.

## I. Uji hipotesis Repeated_Peeking vs Looking_Around (fokus cara menoleh, tanpa tangan) — 17 Nov
Hipotesis user: Peeking menoleh ke **satu arah**, cukup lama, lebih dari 2 kali, lalu langsung menulis lagi. Looking_Around lebih ke tolah-toleh.
Yaw kepala dihitung dari posisi hidung relatif titik tengah bahu (YOLO 17 titik). Data per video ada di `jurnal/_lirikan_per_video.csv`.

**Tingkat video (kamera depan): hipotesis TERBUKTI.**

| | Looking_Around | Repeated_Peeking |
|---|---|---|
| Lama rata-rata tiap lirikan | 0,97 detik | **1,93 detik** |
| Porsi lirikan ke arah yang sama | 67% | **100%** |
| Video dengan ≥2 lirikan dan ≥80% satu arah | 8% | **81%** |

**Tingkat klip 1 detik (yang dipakai di test): belum terlihat dari pose.**
- AUC yaw / gerak yaw / tinggi kepala ≈ 0,48–0,55 di depan.
- Di samping, visibilitas telinga/mata ≈ 0,64–0,66.
- Penyebab: pola "berulang dan satu arah" baru terlihat dalam rentang beberapa detik. Selain itu, hidung + bahu di resolusi 640×360 terlalu kasar untuk mengukur arah kepala.

**Langkah berikutnya:** ukur arah kepala dan arah pandang yang lebih presisi di dalam 1 detik:
- yaw dan pitch kepala dari titik wajah RTMW (68 titik);
- titik pandang dari Gaze-LLE (meja/kertas teman di samping-bawah vs atas/jauh);
- seberapa stabil arah pandang dalam 1 detik (menahan pandangan vs menyapu).

## J. Garis badan + gerak badan (ide user, 17 Nov)
Garis acuan = sumbu badan dari titik tengah pinggul ke titik tengah bahu (YOLO 17 titik). Fitur dihitung per klip 1 detik:
- kemiringan badan (`lean`),
- jarak hidung tegak lurus dari garis badan (`head_off`),
- posisi kepala sepanjang garis (`head_up`),
- kemiringan bahu,
- gerak badan atas (`gerak`, rata-rata perpindahan titik per frame dibagi panjang badan),
- rentang posisi hidung dalam 1 detik (`nose_range`).

Hasil per fitur ada di `jurnal/_garis_badan_per_detik.csv`.

**AUC terbaik per pasangan (detik ≥ 8, 1 detik):**
- **Desk:** `nose_range` 0,73 (front) / 0,81 (side). Badan miring di samping 0,75.
- **Notes:** gerak 0,71 / 0,74, rentang badan miring 0,71.
- **Smartwatch:** jarak kepala dari garis badan 0,69 (front). Kolom lain lemah, karena sinyal utamanya jarak pergelangan (bagian H).
- **Peeking vs Looking_Around:** tetap lemah, 0,52–0,62.
- **Semua cheat vs sisanya:** gerak / `nose_range` 0,69–0,73. Ini **sinyal kuat yang belum dibuat eksplisit di model.**

**Train vs test:**
- `nose_range` median test 0,018. Angka ini setara train detik < 8 (0,017), bukan detik ≥ 8 (0,038–0,053).
- Beda piksel antar-frame train 0,98 vs test 0,95, jadi frame rate sama.
- Kesimpulan: tidak ada domain shift gerak. Test didominasi segmen tenang (menulis), sesuai prevalensi cheat test ±11–16%.

## H. Riset lanjutan target 0,9 — paper & lomba dengan data mirip (19 Nov)

Tidak ada lomba publik atau dataset publik yang sama (nama kelas seperti `Looking_Under_the_Desk` tidak ditemukan di mana pun). Dataset kemungkinan dibuat panitia. Analog terdekat:

| Sumber | Data | Metode | Catatan untuk kita |
|---|---|---|---|
| Paper deteksi cheating (CAN-YOLOv8, STEAM-Exam, COPYNet, arXiv 2604.16234) | gambar ujian | deteksi objek/perilaku per gambar (YOLO), crop orang | split acak, bukan per subjek → angka tidak sebanding. Sinyal objek sudah dicoba (E14), lemah |
| IEEE "Intelligent Anti-cheating Model" 2022 | video ujian | pose per frame + LSTM | train 94% → test 75%: pola sama dengan kita (generalisasi antar-orang sulit) |
| Cheatomaly (Frontiers 2026) | 94 video | ViT + weakly supervised ranking | setara MIL kita |
| Kaggle GISLR (landmark → kelas isyarat) | koordinat MediaPipe | 1D CNN/Transformer + augmentasi berat + ensemble banyak model; juara 2: koordinat dijadikan "gambar" lalu EfficientNet-B0 | resep kita sudah sama; augmentasi E33 tidak membantu |
| MiGA Challenge IJCAI 2024/2025 (iMiGUE, gerakan mikro orang duduk, badan atas) | video wawancara | juara 1: 6 aliran (joint, limb/tulang, RGB, optical flow) dengan PoseConv3D + Video Swin, ensemble berbobot | paling mirip tugas kita. Ide legal: multi-stream joint/bone/motion |
| PoseC3D (CVPR 2022) | skeleton | koordinat dirender jadi heatmap 3D → 3D-CNN; lebih tahan noise pose daripada GCN | relevan karena fitur semua-frame kita ber-jitter |
| 100DOH hand-object detector (CVPR 2020) | gambar tangan | Faster R-CNN, status kontak tangan: none/self/other/portable/stationary | sinyal baru "tangan memegang benda" (kertas/HP). Lisensi & bobot belum dicek |
| WVAD MIL (RTFM, top-k, AIS) | video anomali | MIL top-k | sudah kita pakai |

Kandidat eksperimen (semua per sequence, 30 frame, pemilihan hanya dari OOF):
1. Multi-stream ala MiGA: model terpisah untuk joint, bone (vektor antar-sendi), motion (selisih frame) dari keypoint RTMW mentah → ensemble. Murah.
2. ST-GCN / CTR-GCN di keypoint mentah (arsitektur beda keluarga → diversitas ensemble).
3. Heatmap ala PoseC3D yang dirender dari koordinat (bukan piksel). Usaha sedang.
4. Fitur kontak tangan-objek 100DOH. Perlu cek lisensi + izin download; risiko objek kecil di 640×360.
Tidak ada bukti di literatur bahwa lompatan ke 0,9 realistis dengan split per subjek.

Sumber: https://link.springer.com/article/10.1007/s10791-025-09747-3 · https://dl.acm.org/doi/10.1145/3708394.3708417 · https://ieeexplore.ieee.org/document/9993953/citations · https://pmc.ncbi.nlm.nih.gov/articles/PMC13201167/ · https://github.com/ffs333/2nd_place_GISLR · https://arxiv.org/html/2507.08344v1 · https://arxiv.org/abs/2104.13586 · https://github.com/ddshan/hand_object_detector · https://arxiv.org/pdf/2006.06669 · https://arxiv.org/pdf/2101.10030v1
