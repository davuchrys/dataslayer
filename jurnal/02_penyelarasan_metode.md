# Penyelarasan Metode dengan Paper

**Tanggal:** 16 November 2026
**Tujuan:** setiap keputusan di notebook harus punya dasar dari paper. Kalau berbeda dari paper, alasannya harus dicatat. Dokumen ini jadi bahan bagian "Metodologi" di notebook dan technical report.

---

## 1. Fakta data kita (hasil cek langsung)

| Aspek | Train | Test |
|---|---|---|
| Bentuk | 416 video `.MOV` | 1.515 sequence × 30 frame `.jpg` |
| Resolusi | 1280 × 720 | **640 × 360** ⚠️ (deskripsi Kaggle menulis 1280×720) |
| FPS | 29,97–30 | 30 (1 detik per sequence) |
| Durasi | 13,6–18,6 detik (rata-rata 16 detik) | 1 detik |
| Label | Per video (normal/cheat + nama perilaku + sudut kamera) | Tidak ada |
| Subjek | 26 | Tidak diketahui (kemungkinan subjek berbeda) |

**Konsekuensi:**
- Train harus **dipotong menjadi klip 30 frame** supaya sama dengan test. Satu video 16 detik bisa menghasilkan sekitar 16 klip tanpa tumpang tindih, atau lebih banyak kalau digeser per beberapa frame. Totalnya sekitar 6.600 klip atau lebih.
- Frame train harus **di-resize ke 640×360** dulu, supaya kualitas gambarnya sama dengan test.
- Tidak semua detik dalam video "cheat" pasti berisi gerakan curang (bisa ada jeda diam). Ini masalah yang sama dengan paper #4 (label per video, bukan per frame).

## 2. Tabel penyelarasan

| Keputusan | Yang dilakukan paper | Yang kita lakukan | Alasan |
|---|---|---|---|
| **Pembagian data** | #1: acak 80/10/10. #3: 70/20/10. #4: **split per grup** supaya tidak bocor. | **GroupKFold per subjek** (5 fold) | Ikut #4. Klip dari subjek yang sama sangat mirip, jadi split acak membuat skor validasi terlalu optimis. Test kemungkinan berisi subjek baru. |
| **Crop orang** | #1: YOLOv8n → crop "person" → 224×224. Naik +0,28 F1. | Uji dua versi: frame penuh vs crop orang | Ikut #1. Tapi #1 juga mencatat crop terlalu ketat bisa membuang bukti di meja (catatan, smartwatch), jadi crop kita diperlebar untuk mencakup meja dan tangan. |
| **Ukuran input** | #1, #3, #4: 224×224 | 224×224 untuk baseline, nanti coba 288/320 | Standar semua paper. Dinaikkan nanti karena objek kecil (smartwatch, catatan). |
| **Backbone gambar** | #1: RexNet-150 > EfficientNet-B0 > ResNet-18. #3: ResNet50 ≈ EfficientNet-B0 > ConvNeXt > Swin. | Mulai **EfficientNet-B0**, lalu ResNet50 dan RexNet-150 | Ketiganya terbukti di #1 dan #3. Swin paling buruk di #3, jadi tidak diprioritaskan. |
| **Pretrained** | Semua paper memakai ImageNet. #4 memakai ViT ImageNet-21k. | Menunggu jawaban panitia | Rules melarang data eksternal. Kalau pretrained dilarang, harus train dari nol (model kecil, augmentasi kuat). |
| **Freeze backbone** | #3 dan #4: backbone dibekukan, hanya head yang dilatih. #1: fine-tune penuh. | Tahap 1: freeze (cepat, anti-overfit). Tahap 2: fine-tune penuh dengan LR kecil. | Data kita kecil (26 subjek), mirip kondisi #4 yang sengaja freeze untuk mencegah overfit. |
| **Hyperparameter awal** | #1: Adam, LR 3e-4, batch 16, 10 epoch, cross-entropy. #4: Adam, LR 1e-4. | Adam/AdamW, LR 3e-4, batch 16, 10–15 epoch, cross-entropy | Ikut #1 sebagai titik awal. |
| **Early stopping** | #1: val loss naik setelah epoch 3, checkpoint terbaik diambil di epoch 8 berdasarkan **F1 validasi**. | Simpan checkpoint dengan **macro-F1 validasi** tertinggi | Metrik lomba adalah F1-Macro, jadi kriteria pilih model juga F1-Macro, bukan loss. |
| **Augmentasi** | #1: tidak ada. | Ringan: flip horizontal, color jitter, sedikit crop/scale | #1 bekerja dengan 270 ribu gambar, sementara data kita jauh lebih kecil, jadi butuh augmentasi. Flip juga membantu karena ada dua sudut kamera. |
| **Informasi temporal** | #1 (keterbatasan): model satu frame salah pada gerakan singkat dan menyarankan memakai frame berurutan. #4: agregasi per segmen (mean, std, selisih antar-frame) + Top-K. #5: durasi gerakan menentukan curang atau tidak. | Tahap 1: rata-rata prediksi 30 frame. Tahap 2: fitur per frame → **mean + std + selisih (MSD) ala #4**, lalu GRU/Transformer kecil. | Pasangan *Checking* vs *Using Smartwatch* dan *Looking Around* vs *Repeated Peeking* hampir pasti dibedakan oleh durasi dan pola gerakan, sesuai temuan #1 dan #5. |
| **Fitur pose** | #5: OpenPose (pergelangan tangan, siku, bahu, leher) → sudut lengan, dan durasi sudut di atas ambang. | Opsional: pose per frame → sudut kepala/lengan → model sekuens | Avatar 3D punya pose yang bersih. Butuh model pose pretrained, jadi menunggu jawaban panitia. |
| **Label tambahan** | #1 (future work): klasifikasi multi-kelas per jenis kecurangan. | Latih **8 kelas perilaku**, lalu petakan ke biner (normal/cheat) | Nama file memberi label perilaku gratis. Model jadi belajar membedakan pasangan yang mirip secara eksplisit. |
| **Metrik** | #1: macro avg F1 0,94. #3: F1 biner. | **F1-Macro** di validasi, plus confusion matrix per perilaku | Sesuai metrik lomba. |
| **Threshold** | Tidak dibahas. | Cari threshold probabilitas terbaik untuk F1-Macro di validasi | F1-Macro sensitif terhadap threshold. Ini perbaikan murah. |
| **Seed** | #1: seed 2024. #4: seed 42. | Seed tetap di semua tahap | Wajib menurut guidebook. |

## 3. Perbedaan penting antara kita dan paper

1. **Koreksi hasil EDA:** data kita ternyata **rekaman orang asli** di ruang kelas yang sama, bukan render 3D. Orang di test berbeda dengan orang di train, dan framing kamera test bervariasi (ada yang lebih dekat). Model mudah *overfit* ke penampilan subjek, jadi split per subjek dan crop orang sangat penting. Detail ada di `notebooks/01_eda.ipynb`.
2. **Satu orang per frame.** Masalah multi-orang di paper #1 dan #5 tidak ada di data kita, sehingga crop orang lebih sederhana.
3. **Test hanya 1 detik.** Konteks waktunya pendek, jadi gerakan yang lebih panjang dari 1 detik hanya terlihat sebagian.
4. **Resolusi test lebih rendah (640×360).** Objek kecil seperti smartwatch jadi semakin sulit terlihat.

## 4. Urutan eksperimen (sudah diselaraskan)

| # | Eksperimen | Dasar paper |
|---|---|---|
| E1 | EfficientNet-B0, frame penuh, rata-rata 30 frame | #3 |
| E2 | E1 + crop orang yang diperlebar | #1 |
| E3 | E2 dengan RexNet-150 / ResNet50 | #1, #3 |
| E4 | E2 + 8 kelas perilaku → biner | #1 (future work) |
| E5 | Fitur per frame → MSD / GRU | #4, #5 |
| E6 | Ensemble terbaik + tuning threshold | — |
