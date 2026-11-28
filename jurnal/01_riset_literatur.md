# Jurnal Riset Literatur — Data Slayer 4.0 MLC

**Tanggal:** 16 November 2026
**Kompetisi:** [Data Slayer 4.0 — Exam Cheating Detection](https://www.kaggle.com/competitions/data-slayer-4)
**Metrik:** F1-Macro (rata-rata F1 kelas normal dan cheat)

---

## 1. Ringkasan dataset (dari halaman Kaggle)

| Aspek | Isi |
|---|---|
| Jenis data | Video `.mov` (train) dan frame `.jpg` (test), hasil render simulasi 3D ruang ujian |
| Ukuran | 45.867 file, 6,88 GB |
| Label | `0 = normal`, `1 = cheat` (klasifikasi biner) |
| Train | 26 subjek × 16 video (2 kategori × 4 perilaku × 2 sudut kamera) = ~416 video |
| Test | 1.515 sequence (`test_seq_00001` dst.), masing-masing **30 frame (1 detik, 30 FPS), 1280×720, satu sudut kamera** |
| Sudut kamera | Front dan Side |

**Perilaku per kelas**

| Normal (0) | Cheat (1) |
|---|---|
| Writing Answers | Looking Under the Desk |
| Thinking | Reading Hidden Notes |
| Looking Around | Repeated Peeking |
| Checking Smartwatch | Using Smartwatch |

> **Catatan penting:** ada pasangan perilaku yang mirip secara visual:
> - *Checking Smartwatch* (normal) vs *Using Smartwatch* (cheat)
> - *Looking Around* (normal) vs *Repeated Peeking* (cheat)
>
> Perbedaannya kemungkinan ada di **durasi dan pola gerakan**, bukan di satu frame. Ini alasan kuat untuk memakai model yang melihat **urutan frame (temporal)**, bukan hanya gambar tunggal.

## 2. Aturan yang membatasi metode

Dari tab *Rules* kompetisi:
- **Dilarang menggunakan data di luar kompetisi / data eksternal.**
- Tools, library, dan algoritma bebas, selama tidak melanggar aturan.
- Dataset berisi **wajah manusia (data sensitif)**: dilarang dibagikan atau diunggah ulang ke platform publik.
- Dilarang memprediksi secara manual.

⚠️ **Perlu ditanyakan ke panitia:** apakah **bobot pretrained** (misalnya ImageNet, Kinetics, atau model pose seperti YOLOv8-pose/MediaPipe) dihitung sebagai "data eksternal"? Hampir semua metode di literatur memakai pretrained. Kalau dilarang, kita harus train dari nol, dan strategi modelnya berubah total.

## 3. Asal dataset

Pencarian di Google Scholar, arXiv, Papers with Code, dan Kaggle **tidak menemukan dataset publik** dengan kombinasi 8 perilaku, 2 sudut kamera, dan avatar 3D yang sama. Kesimpulan sementara: **dataset ini kemungkinan dibuat sendiri oleh panitia** (render 3D, mirip pipeline Unity/Mixamo).

Akibatnya, **belum ada jurnal yang memakai dataset ini persis**. Riset di bawah memakai paper dengan **tugas paling mirip** (deteksi kecurangan ujian dari kamera), lalu diurutkan berdasarkan F1 / macro-F1.

## 4. Jurnal terkait, diurutkan dari F1 tertinggi

| # | Paper | Data | Model terbaik | Skor | Jenis input |
|---|---|---|---|---|---|
| 1 | **A Two-Stage, Object-Centric Deep Learning Framework for Robust Exam Cheating Detection** (FJCAI 2026, [arXiv 2604.16234](https://arxiv.org/html/2604.16234v1)) | 273.897 gambar ruang ujian (10 sumber Roboflow), biner | YOLOv8n (deteksi orang) → crop → **RexNet-150** | **Macro-F1 0,94**, F1 cheat 0,91, akurasi 95,16% | Gambar tunggal |
| 2 | **Multimodal Transformer Framework for Real-Time Cheating Detection** (SN Computer Science 2025, [Springer](https://link.springer.com/article/10.1007/s42979-025-04718-3)) | 24 sesi ujian, 5 perilaku, evaluasi *subject-independent* | Transformer dengan cross-modal attention + temporal encoding | Macro-F1 0,94, AUROC 0,97 *(dari ringkasan pencarian, full text belum terbaca)* | Video + multimodal |
| 3 | **Deep Learning Models for Detecting Cheating in Online Exams** (Essahraui dkk., CMC 2025, [DOI 10.32604/cmc.2025.067359](https://doi.org/10.32604/cmc.2025.067359)) | OEP (24 subjek, webcam) | **ResNet50** | F1 91,75%, akurasi 93,87% | Frame |
| | | | ResNet50-CBAM | F1 91,28% | |
| | | | EfficientNet-B0 | F1 90,93% | |
| | | | ConvNeXt | F1 90,21% | |
| | | | Swin Transformer | F1 81,29% (paling rendah) | |
| 4 | **Cheatomaly** (Frontiers in Big Data 2026, [link](https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2026.1817120/full)) | 94 video ujian | ViT-Base (frozen) + MLP + Multiple Instance Learning | Video PR-AUC 0,956 (tidak melaporkan F1) | Video |
| 5 | **A Video-based Detector for Suspicious Activity in Examination with OpenPose** (DLI 2023, [arXiv 2307.11413](https://arxiv.org/pdf/2307.11413)) | 16 siswa, 10.000 frame | OpenPose (titik pergelangan tangan, siku, bahu, leher) + CNN | Belum dicatat | Pose / kerangka tubuh |
| 6 | Hybrid YOLOv12 + CNN / Bi-GRU / CNN-LSTM (CMC 2026, [sciopen](https://www.sciopen.com/article/10.32604/cmc.2025.070948)) | — | Detector + model sekuens | Melaporkan macro-F1, angka belum dibaca | Video |

**PDF tersimpan di [papers/](papers/)** dengan nomor yang sama dengan tabel: #1, #3, #4, #5. Paper #2 berbayar (Springer), dan PDF #6 belum diunduh.

**Hati-hati membandingkan angka:** setiap paper memakai dataset yang berbeda (kebanyakan foto atau webcam asli), jadi skor di atas **tidak bisa langsung dibandingkan** dengan dataset kita. Yang kita ambil adalah **metode dan pelajarannya**.

## 5. Pelajaran dari literatur

1. **Crop orangnya dulu, baru diklasifikasi.** Di paper #1, crop orang menaikkan akurasi +16,6 poin dan F1 cheat dari 0,63 menjadi 0,91 dibanding memakai seluruh frame. Gambar test kita 1280×720 dengan satu orang di tengah ruangan, jadi crop kemungkinan besar membantu.
2. **CNN ukuran sedang sering mengalahkan model besar.** Di paper #3, ResNet50 dan EfficientNet-B0 mengungguli Swin Transformer. Dengan data hanya ~416 video, model kecil-menengah lebih aman dari overfitting.
3. **Model satu frame gagal pada gerakan singkat.** Paper #1 dan #4 sama-sama menyebut *false positive* pada gerakan normal (misalnya bertopang dagu) dan *false negative* pada lirikan singkat. Ini persis masalah pasangan perilaku yang mirip di dataset kita, jadi butuh model temporal.
4. **Evaluasi harus *subject-independent*.** Paper #2 dan #4 membagi data per orang atau per sesi. Kita wajib memakai **GroupKFold per subjek**, karena kalau frame dari subjek yang sama masuk train dan validasi sekaligus, skor validasi akan terlalu optimis.
5. **Fitur pose cocok untuk data render 3D.** Avatar 3D punya kerangka tubuh yang bersih, jadi titik pose (kepala, tangan, pergelangan) bisa sangat informatif, terutama untuk *Looking Under the Desk* dan *Using Smartwatch*.

## 6. Kandidat model untuk dicoba

Diurutkan dari yang paling murah hingga paling berat:

| Prioritas | Pendekatan | Dasar | Kebutuhan GPU |
|---|---|---|---|
| 1 | **Baseline frame:** EfficientNet-B0 / ResNet50 per frame, rata-ratakan prediksi 30 frame | Paper #1, #3 | Rendah, bisa di laptop atau Kaggle |
| 2 | **Crop orang + CNN:** deteksi orang, crop, lalu EfficientNet / RexNet | Paper #1 | Rendah–sedang |
| 3 | **CNN + temporal:** fitur CNN per frame → GRU/LSTM atau Transformer kecil | Paper #2, #6 | Sedang |
| 4 | **Pose + sekuens:** titik pose per frame → GRU / 1D-CNN / ST-GCN | Paper #5 | Rendah (pose dihitung sekali) |
| 5 | **Model video 3D:** X3D, R(2+1)D, VideoMAE | Literatur *action recognition* umum (belum ada paper cheating yang memakainya) | Tinggi, perlu sewa GPU |
| 6 | **Ensemble** model terbaik dari 1–5 | — | — |

Prioritas 4 dan 5 bergantung pada jawaban panitia soal pretrained.

## 7. Langkah berikutnya

- [ ] Tanyakan ke panitia soal bobot pretrained dan GPU cloud.
- [ ] EDA: cek struktur folder train, durasi video, apakah test bisa dikenali sudut kameranya, dan distribusi label.
- [ ] Ekstrak frame dari video train menjadi potongan 30 frame, supaya formatnya sama dengan test.
- [ ] Buat validasi GroupKFold per subjek.
- [ ] Jalankan baseline prioritas 1, lalu submission pertama.
- [ ] Baca full text paper #2 dan #6 untuk angka macro-F1 dan detail arsitekturnya.
