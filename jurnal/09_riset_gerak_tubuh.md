# 09 — Riset lanjutan: dataset, validasi, dan metode pergerakan tubuh (20 Nov 2026)

Semua analisis data di sini hanya memakai **train** (OOF) dan skor LB yang sudah tercatat. Tidak ada analisis data test (FAQ #67/#68).

## A. Temuan dari data train

### A1. OOF biasa tidak bisa dipakai untuk memilih model

Ada 7 submission yang punya prediksi OOF dan skor LB. Di antara ketujuhnya, F1 manusia (OOF) berkorelasi **terbalik** dengan LB (Spearman −0,89).

| Model | LB | F1 manusia OOF | AUC manusia | % positif di klip normal train |
|---|---|---|---|---|
| E34 | 0,8234 | 0,782 | 0,845 | 8,3 |
| E26 | 0,8213 | 0,791 | 0,848 | 6,7 |
| E29 | 0,8092 | 0,787 | 0,846 | 7,9 |
| E39c | 0,8008 | 0,803 | 0,873 | 4,5 |
| E26ep30 | 0,7998 | 0,792 | 0,843 | 6,6 |
| E36b | 0,7968 | 0,813 | 0,878 | 4,4 |
| E31 | 0,7671 | 0,807 | 0,888 | 7,4 |

Catatan:
- Hanya 7 titik, dan LB berayun ±0,02. Meski begitu, 3 model dengan OOF tertinggi (E31, E36b, E39c) semuanya turun di LB.
- Skrip: scratchpad `ana_r1.py`.

### A2. Lintas kamera bukan gambaran kondisi test

Saat dilatih di 1 kamera dan dinilai di kamera lain, semua model menandai cheat terlalu banyak. Klip normal yang ditebak cheat:
- E34: 50%
- E39c: 56%
- bone: 84%
- E36b: 90%

Test memakai 2 kamera yang sama dengan train, jadi uji ini terlalu ekstrem. Skrip: `ana_r2.py`.

### A3. Train berisi dua setup rekaman

- Metadata waktu rekam di file MOV sudah dikosongkan (semua 1904-01-01), jadi tidak bisa dipakai.
- Posisi dan ukuran kotak orang di detik 0–7 (fase menulis) membelah subjek menjadi dua kelompok:
  - **setup A:** 19 subjek;
  - **setup B:** subjek 16, 20, 21, 22, 23, 25, 26.
- Ciri setup B: orang lebih ke kanan dan lebih tinggi di kamera depan, lebih rendah dan lebih pendek di kamera samping.
- Sebaran antar-subjek 2–3× lebih besar daripada sebaran di dalam subjek.
- Skrip: `ana_setup.py`. Data: `setup_subjek.csv`.

Test hanya berisi 6 orang (FAQ #33: diambil dari video utuh). Bisa jadi mereka direkam di sesi lain lagi. Ini dugaan dan tidak dicek ke data test.

### A4. Validasi lintas setup (dilatih di setup A saja, dinilai di 7 subjek B yang tidak pernah dilihat)

Semua angka macro-F1 label manusia, 3 seed.

| Model | B: OOF biasa (B ikut dilatih) | B: lintas setup | Selisih |
|---|---|---|---|
| E34 | 0,768 | **0,769** | 0,00 |
| bone | 0,782 | 0,743 | −0,04 |
| bone aug1 | 0,773 | 0,735 | −0,04 |
| E34 + bone aug1 (= E39c) | 0,803 | 0,773 | −0,03 |
| E34 + bone | 0,805 | 0,773 | −0,03 |
| joint | 0,808 | 0,771 | −0,04 |
| GCN (2 seed) | 0,752 | 0,757 | +0,005 |
| E36b (E34 + joint + bone + GCN) | 0,808 | **0,795** | −0,01 |

Catatan E36b: tertinggi di lintas setup, tetapi LB-nya terendah (0,7968). Jadi validasi lintas setup juga **belum** meramal urutan LB.

Membaca tabelnya:
- E34 (fitur geometri buatan tangan) tidak bergantung pada pernah melihat setup yang sama.
- Aliran keypoint mentah kehilangan sekitar 0,04 di setup baru. Keunggulan E39c atas E34 menyusut dari +0,035 menjadi +0,004 (noise).
- Arahnya cocok dengan LB, tetapi besarnya belum. Di LB, E39c −0,023 di bawah E34.
- Skrip: `run_setup.sh`, `eval_setup.py` (opsi `subj` di `exp33_arch.py`).

### A5. Profil waktu E34 setelah onset (detik mulai dari anotasi teman)

Persentase klip yang ditebak cheat:

| Perilaku | 0–2 dtk | 2–3 dtk | 3–4 dtk | 4–5 dtk | 5–6 dtk | 6–8 dtk |
|---|---|---|---|---|---|---|
| Using_Smartwatch | 96 | 90 | 81 | 54 | 44 | 34 |
| Reading_Hidden_Notes | 87 | 58 | 25 | 25 | 8 | 9 |
| Repeated_Peeking | 83 → 48 | 33 | 40 | 40 | 46 | 52 |
| Looking_Under_the_Desk | 98 | 96 | 100 | 92 | 92 | 91 |

Catatan:
- Sisa video setelah onset sekitar 7,5 detik.
- Label test = perilaku dominan dalam 30 frame (#33, #50.3, #72). Jadi bagian akhir video bisa berlabel normal kalau aksinya sudah selesai.
- Detik **selesai** aksi belum pernah dianotasi. Itu bisa menjadi salah satu alasan metrik OOF kita tidak sejalan dengan LB.

## B. Riset pergerakan tubuh (bukan khusus menyontek)

Dataset luar **tidak boleh** dipakai untuk melatih (FAQ #5). Yang boleh hanya bobot pretrained (FAQ #6/#10/#34) dengan lisensi OSI tanpa larangan komersial (rules 6c). Prediksi zero-shot dilarang (#8).

### B1. Bidang yang mirip tugas kita

**Gerakan mikro orang duduk: MiGA Challenge IJCAI 2025 (iMiGUE, konferensi pers; SMG)**
- Juara 1 (MM-Gesture, 73,2%) memakai keypoint badan atas, tangan, dan wajah yang dibersihkan, plus multimodal.
- Juara 3 memakai PoseC3D dengan skeleton diperluas ke 41 titik (tambahan titik wajah).
- Pelajaran: titik wajah dan tangan penting. Itu sejalan dengan RTMW kita.

**Pemantauan pengemudi (Drive&Act, 6 kamera, orang duduk, aksi tangan)**
- Semua paper melaporkan penurunan besar saat sudut kamera berbeda.
- T-Mask (ITSC 2025) menekan token yang statis dan memusatkan model pada dinamika, sehingga lebih tahan sudut kamera.
- C²UDA memakai domain adaptation, tetapi itu butuh data target (test). **Tidak boleh** (#13/#35).

**Kaggle CMI 2025 (deteksi perilaku tangan ke tubuh dari sensor)**
- Solusi emas memakai loss bantu untuk **perilaku dan orientasi**, EMA, model terpisah per modalitas, dan fitur turunan (jerk, kecepatan sudut).
- Mereka juga menyeimbangkan prediksi per subjek. Di kita itu **tidak boleh** karena test harus diprediksi per sequence.
- Pelajaran: loss bantu "orientasi" setara dengan kamera/setup di data kita.

**Skeleton action recognition, protokol cross-setup NTU-120**
- Literatur memakai pembagian per setup kamera untuk mengukur generalisasi.
- Ini sama dengan validasi A4.

### B2. Kandidat model dan metode

| Kandidat | Ide | Lisensi | Kepatuhan | Biaya | Bukti / risiko |
|---|---|---|---|---|---|
| **PoseC3D / ST-GCN++ pretrained (pyskl)**, Kinetics-400 skeleton (HRNet COCO-17) | Fine-tune model gerak yang sudah belajar dari ±300 ribu klip aksi manusia ke 17 titik YOLO kita (format sama, COCO-17). Representasi gerak dari banyak orang dan setup bisa lebih tahan subjek/setup baru dibanding melatih dari nol di 26 subjek | pyskl Apache-2.0 ✅; Kinetics diizinkan FAQ #10 | Fine-tune ✅ | Sedang: pasang pyskl/mmcv, unduh bobot (perlu izin unduh) | PoseC3D dilaporkan lebih tahan lintas dataset daripada GCN. Heatmap 3D-CNN dari nol (E36) lemah (0,74), tetapi itu tanpa pretrained. **Dicek di README pyskl:** bobot `slowonly_r50_346_k400` dan `slowonly_r50_463_k400` (joint + limb, HRNet 2D) ada. pyskl sendiri sudah memakai resep "pretrain K400 → fine-tune" untuk dataset kecil (HMDB51 69,4%, UCF101 86,9%). Input berupa heatmap yang dirender dari koordinat, jadi tanpa piksel RGB dan tanpa wajah. ST-GCN++ hanya tersedia versi NTU (⚠️ lisensi data) |
| Versi NTU-120 (PoseC3D/CTR-GCN) | Sama, data aksi dalam ruangan | Kode Apache. Dataset NTU berlisensi riset non-komersial | ⚠️ bobot turunan data non-komersial, abu-abu terhadap 6c | Sedang | Lebih mirip setting kita (dalam ruangan, banyak setup kamera) |
| MotionBERT | Encoder gerak pretrained (H36M/AMASS), fine-tune aksi NTU 97% | Repo Apache-2.0 | ⚠️ data pretrain AMASS/H36M non-komersial; input 3D/2D H36M-17 | Sedang–tinggi | Belum ada bukti di data kecil |
| V-JEPA 2 (Meta) | Encoder video beku + probe, kuat untuk gerak (SSv2 77%) | MIT ✅ | Ekstraksi fitur ✅, 30 frame utuh bisa | Tinggi (ViT-L di 6 GB, ekstraksi lama) | Fitur tampilan (DINOv2, VideoMAE teman) sebelumnya **turun di LB** (E21, blend 0,7819). Risiko menghafal subjek/setup |
| **Pelatihan adversarial domain (DANN) dengan label setup/kamera train** | Kepala bantu yang memprediksi setup (A/B) dan kamera, dengan gradient reversal, supaya fitur tidak membawa informasi setup | Tanpa model baru | Hanya label train ✅ (bukan adaptasi ke test) | Rendah: modifikasi `exp33_arch.py` | Dipakai di skeleton lintas view (domain-invariant features). Bisa dinilai langsung dengan validasi A4 |
| Augmentasi tingkat setup | Geser/skala kotak dan titik agar meniru beda posisi kamera A↔B (dari sebaran train) | — | ✅ | Rendah | Augmentasi E39b membantu lintas kamera, tetapi E34 tidak berubah |
| Anotasi detik **selesai** aksi (pekerjaan teman) | Label train lebih dekat ke definisi test (#72) | — | Manual ✅ (#11/#45) | Waktu manusia | E31 (label onset tanpa selesai) turun di LB. Detik selesai belum pernah dicoba |
| Deep ensemble lebih banyak seed | Paling tahan pergeseran data menurut benchmark Ovadia (NeurIPS 2019). Temperature scaling dari validasi biasa sering memburuk saat data bergeser | — | ✅ | Rendah | E34 15 seed > 3 seed di LB, cocok |
| Weakly-supervised localization (BaS-Net, ACM-Net) | Menekan klip "konteks" di sekitar batas aksi pada MIL | — | ✅ | Sedang | Relevan untuk akhir aksi (A5) |

### B3. Usulan cara menilai kandidat berikutnya (pilihan untuk user)

- **Validasi lintas setup (A4) sebagai saringan utama, bukan OOF biasa.** Validasi ini memenuhi aturan karena hanya memakai train.
- Satu kandidat hanya layak di-upload kalau tidak turun di lintas setup.
- Kelemahan: setup B hanya 7 subjek, jadi noise-nya besar. Perlu ≥ 3 seed.

## C. Hasil uji semua metode (20–21 Nov 2026, hanya OOF train, ambang 0,5)

"B biasa" = subjek setup B, B ikut dilatih. "B lintas" = latih setup A saja, nilai di B.

### C1. E40: metode robust di atas fitur E34 (3 seed; `exp33_arch.py` opsi `adv/boxaug/bgneg/sdrop`)

| Varian | F1 manusia | F1 proxy | AUC | %pos normal | B biasa | B lintas |
|---|---|---|---|---|---|---|
| base | 0,787 | 0,805 | 0,846 | 8,1 | 0,768 | 0,769 |
| adv 0,1 (GRL kamera + subjek) | 0,786 | 0,804 | 0,849 | 7,9 | 0,764 | 0,763 |
| adv 0,5 | 0,509 | 0,495 | 0,701 | 0,0 | 0,504 | 0,536 |
| boxaug (geser/skala kotak) | 0,784 | 0,803 | 0,843 | 8,2 | 0,763 | 0,758 |
| **bgneg 0,5 (ala BaS-Net)** | **0,790** | **0,808** | 0,847 | 7,1 | **0,780** | **0,770** |
| sdrop 0,3 (ala T-Mask) | 0,767 | 0,787 | 0,844 | 11,4 | 0,754 | 0,745 |
| semua digabung | 0,777 | 0,795 | 0,850 | 9,1 | 0,759 | 0,750 |

- Hanya bgneg yang naik di semua kolom, tetapi kecil (+0,003 F1 manusia). Masih dalam noise 3 seed.
- adv 0,5 runtuh (semua ditebak normal). sdrop dan gabungan turun.

### C2. E42: V-JEPA 2.1 ViT-B beku (MIT), klip 30 frame utuh 384×224, kepala MIL 1D-CNN (3 seed)

| | F1 manusia | AUC | %pos normal | B biasa | B lintas |
|---|---|---|---|---|---|
| V-JEPA | 0,646 | 0,711 | 21,2 | 0,594 | **0,516** |
| E34 + V-JEPA (bobot 0,2) | 0,787 | 0,846 | 8,0 | 0,763 | 0,772 |

- Probe linear (GroupKFold subjek): kamera 100% tertebak, 8 perilaku hanya 22% (acak 12,5%). Fitur didominasi pemandangan, sama dengan pola DINOv2 lama (E2/E11).
- Lintas setup ≈ acak. Blend dengan E34 tidak mengubah apa pun.
- File: `processed/feat_vjepa21b/`, skrip `exp42_vjepa_extract.py`, `exp42_head.py`, `vjepa_load.py`; kode resmi di `third_party/vjepa2/`.

### C3. E41: PoseC3D SlowOnly-R50 pretrained K400 (pyskl, Apache-2.0), heatmap joint dari keypoint RTMW (1 seed)

Pembanding juga seed pertama saja.

| | F1 manusia | F1 proxy | AUC | %pos normal | B biasa | B lintas |
|---|---|---|---|---|---|---|
| E34 base | 0,777 | 0,797 | 0,843 | 9,5 | 0,758 | 0,766 |
| joint 1D-CNN | 0,772 | 0,782 | 0,827 | 8,5 | 0,802 | 0,741 |
| GCN | 0,763 | 0,776 | 0,822 | 11,1 | 0,751 | 0,757 |
| PoseC3D joint pretrained | 0,659 | 0,669 | 0,764 | 25,4 | 0,657 | 0,552 |
| PoseC3D joint tanpa pretrain | 0,637 | 0,646 | 0,739 | 27,9 | 0,648 | – |
| PoseC3D limb pretrained | 0,656 | 0,665 | 0,736 | 24,0 | 0,679 | – |
| E34 + PoseC3D (bobot 0,2) | 0,778 | 0,796 | 0,848 | 9,4 | 0,759 | 0,760 |

- Konfigurasi dikecilkan supaya muat di VRAM 6 GB: heatmap 32×32 (pretrain 56), 10 epoch, 4 klip/video, LR backbone 0,1×.
- Titik kaki (13–16) kosong. Koordinat dinormalisasi bahu (badan atas), beda dengan crop seluruh badan saat pretrain.
- Jadi ini **belum** vonis untuk PoseC3D secara umum, hanya untuk setelan ini.
- Run tanpa pretrain dan limb dijalankan ulang 21 Nov pagi (hanya setelan full, tanpa lintas setup). Pretrain membantu sedikit (+0,02 F1). Limb ≈ joint. Ketiganya jauh di bawah E34, dan kurva ambangnya naik terus sampai 0,7 (model terlalu sering menebak cheat, ±25% normal jadi positif).
- Skrip: `exp41_p3d.py`, `exp41_arch.py`. Bobot di `pretrained/posec3d_k400/`.
- Catatan teknis: di atas ~3 GB VRAM per langkah, kecepatan latih anjlok ±10×.

### C4. Ringkasan

- Tidak ada metode baru yang mengalahkan E34 di OOF maupun lintas setup secara meyakinkan.
- Model berbasis tampilan (V-JEPA) dan heatmap pretrained (PoseC3D, setelan kecil) jauh di bawah fitur geometri E34, terutama di lintas setup.
- Kandidat kecil yang tersisa: bgneg. Kenaikannya masih dalam noise.

## Sumber

Lintas setup / view:
- https://arxiv.org/pdf/2209.00065
- https://arxiv.org/html/2410.23641v1
- https://arxiv.org/pdf/2111.11250

Gerakan mikro:
- https://arxiv.org/abs/2506.12848
- https://web3.arxiv.org/pdf/2507.08344
- https://arxiv.org/pdf/2606.11645

Pengemudi:
- https://arxiv.org/html/2508.16207v1
- https://arxiv.org/html/2511.12196v1
- https://arxiv.org/pdf/2407.15605

CMI 2025:
- https://speakerdeck.com/rist/cmi-detect-behavior-with-sensor-data

Skeleton pretrained:
- https://arxiv.org/pdf/2205.09443
- https://www.github.com/kennymckormick/pyskl
- https://arxiv.org/pdf/2104.13586
- https://www.github.com/Walter0807/MotionBERT

SSL skeleton:
- https://arxiv.org/pdf/2209.02399
- https://arxiv.org/pdf/2409.10473

V-JEPA 2:
- https://arxiv.org/pdf/2506.09985
- github facebookresearch/vjepa2 (README: MIT)

WTAL:
- https://arxiv.org/pdf/1911.09963
- https://arxiv.org/pdf/2104.02967

Kalibrasi saat data bergeser:
- https://research.google/blog/can-you-trust-your-models-uncertainty/

Lisensi dicek lewat GitHub API (20 Nov): pyskl Apache-2.0, MotionBERT Apache-2.0, vjepa2 MIT, mmaction2 Apache-2.0, CTR-GCN tidak ada lisensi jelas.
