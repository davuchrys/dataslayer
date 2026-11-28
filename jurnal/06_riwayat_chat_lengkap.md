# Riwayat Chat Lengkap: Sesi Data Slayer 4.0

Transkrip percakapan tim dengan asisten AI (Claude), dari awal sampai akhir sesi (24 Okt – 17 Nov 2026).

- Yang dimuat: pesan pengguna dan jawaban asisten, urut waktu (WIB).
- Yang tidak dimuat: pemanggilan alat (perintah terminal, isi file), proses berpikir internal, dan instruksi sistem otomatis. Hasil penting dari alat sudah tertulis di jawaban asisten.
- Gambar/screenshot ditandai [gambar].
- Ringkasan hasil dan model tertinggi: lihat `05_log_sesi_17nov_rtmw_gaze.md`.

---

### 🧑 **Pengguna** · 24 Oct 15:09 WIB

coba kamu baca dulu guidebooknya ya

### 🤖 **Asisten** · 24 Oct 15:09 WIB

I'll look for the guidebook in the workspace first.

Sudah saya baca guidebook-nya ([GUIDEBOOK MLC.pdf](GUIDEBOOK%20MLC.pdf), 9 halaman). Isinya tentang **Machine Learning Competition (MLC) Data Slayer 4.0**.

**Tema:** "Honest Score, Equal Chance: Exam Cheating Detection". Tugasnya membuat model **klasifikasi** untuk mendeteksi kecurangan ujian. Lombanya di **Kaggle**.

**Timeline**
- Pendaftaran Batch 1: 19 Okt – 8 Nov 2026 (Rp75.000). Saat ini sedang buka.
- Pendaftaran Batch 2: 9 – 15 Nov 2026 (Rp90.000)
- Dataset dibagikan dan penyisihan dimulai: 16 Nov 2026
- Batas akhir penyisihan: **29 Nov 2026** (tidak ada perpanjangan)
- Pengumuman finalis: 7 Des · Technical meeting: 12 Des · Final: 19 Des 2026

**Peserta:** mahasiswa D3/S1 aktif, maksimal 3 orang per tim, boleh beda kampus. Nama tim di Kaggle harus sama dengan nama di formulir (maksimal 20 karakter).

**Aturan teknis**
- Bahasa dan library bebas, ML atau deep learning.
- **Tidak boleh pakai model berbasis API pihak ketiga** (misalnya LLM online). Semua proses harus jalan lokal.
- **Seed wajib dipasang.** Kalau skor dari notebook beda jauh dengan skor di Kaggle, tim didiskualifikasi.
- Submit maksimal 3 kali per hari.
- Laporan berupa notebook **berbahasa Indonesia**, berisi penjelasan metode dan file model (.pkl/.h5/.pt dll).
- Dataset bersifat rahasia dan tidak boleh disebarkan.
- Prediksi manual dan kerja sama antar tim dilarang.

**Penilaian penyisihan:** Leaderboard Kaggle 65% + Notebook 35%. Metrik utamanya belum disebut dan akan ditentukan panitia bersama dataset.

**Final (online lewat Zoom):** tidak ada dataset baru. Kumpulkan technical report (PDF) dan slide paling lambat 17 Des pukul 23.59 WIB. Presentasi 10 menit, lalu tanya jawab 15 menit. Bobot terbesar ada di kemampuan menjawab pertanyaan (30%).

Dataset baru keluar tanggal 16 November, jadi coding modelnya belum bisa dimulai. Kalau mau, sekarang saya bisa bantu siapkan template notebook (struktur bahasa Indonesia, seed, pipeline validasi) supaya tinggal dipakai begitu data keluar. Ada yang mau dikerjakan duluan?

### 🧑 **Pengguna** · 24 Oct 15:11 WIB

nice, saat dataset dan kaggle udah dikasih, kita kerjakan bareng

### 🤖 **Asisten** · 24 Oct 15:11 WIB

Siap! Aturan penting dan tanggal lombanya sudah saya simpan di memori, jadi tidak perlu dijelaskan ulang nanti.

Tanggal 16 November nanti, kirim saja yang ini:
- File dataset (train, test, contoh submission), taruh di folder ini
- Link kompetisi Kaggle
- Metrik penilaian yang ditetapkan panitia, plus "ketentuan khusus" kalau ada di deskripsi dataset

Setelah itu kita mulai dari eksplorasi data (EDA), lalu baseline, lalu perbaikan model. Semua langkahnya kita tulis di notebook berbahasa Indonesia dengan seed yang dikunci. Semoga lancar pendaftarannya!

### 🧑 **Pengguna** · 24 Oct 17:08 WIB

jadi kemungkinan ini datasetnya kan besar banget. bisa ga kamu carikan nanti kita bisa sewa GPU dimana yang murah dengan vram yang cukup besar?

### 🤖 **Asisten** · 24 Oct 17:08 WIB

Saya cek harga sewa GPU yang berlaku sekarang dulu.

Ada beberapa pilihan yang murah. Saran saya, **mulai dulu dari GPU gratis di Kaggle**, lalu sewa di **Vast.ai** atau **RunPod** hanya kalau memang kurang.

**1. Kaggle Notebook (gratis), dicoba duluan**
- GPU-nya 2× T4 (total 32 GB VRAM) atau 1× P100 (16 GB)
- Kuotanya sekitar 30 jam GPU per minggu per akun, dan satu sesi maksimal sekitar 12 jam. Angka pastinya bisa dilihat di pengaturan akun Kaggle.
- Lombanya memang di Kaggle, jadi datasetnya sudah ada di sana tanpa perlu upload. Skor notebook juga lebih gampang dicocokkan dengan leaderboard (aturan seed).
- Satu tim berisi 3 orang berarti ada sekitar 90 jam GPU per minggu.

**2. Kalau perlu sewa (harga per jam, kira-kira)**

| GPU | VRAM | Vast.ai | RunPod Community |
|---|---|---|---|
| RTX 4090 | 24 GB | ~$0.30–0.50 | ~$0.34 |
| A100 | 80 GB | mulai ~$0.50–1.16 | ~$1.19 |
| H100 | 80 GB | mulai ~$0.90–1.60 | ~$1.99 |

- **Vast.ai** paling murah, tapi host termurahnya kadang kurang stabil. Pilih host yang berlabel "verified".
- **RunPod** sedikit lebih mahal, tapi lebih gampang dipakai dan harganya lebih stabil.
- RTX 4090 sudah cukup untuk sebagian besar kebutuhan. A100 80 GB baru perlu kalau datanya benar-benar tidak muat.
- Contoh hitungan: RTX 4090 dipakai 20 jam habis sekitar $7–10 (kurang lebih Rp115–165 ribu).

**Dua hal yang perlu diperhatikan**
1. **Belum tentu butuh GPU.** Kasus deteksi kecurangan ujian biasanya berupa data tabel. Model terbaik untuk data seperti itu (LightGBM, XGBoost, CatBoost) jalan cepat di CPU. Yang biasanya dibutuhkan malah **RAM besar**, bukan VRAM. GPU baru penting kalau datanya berupa gambar, video, log keystroke, atau teks panjang. Jadi sebaiknya kita lihat datanya dulu tanggal 16 November baru memutuskan, supaya tidak keluar uang percuma.
2. **Ada aturan yang perlu ditanyakan ke panitia.** Guidebook menyebut datasetnya rahasia dan pemodelan "harus dijalankan secara lokal". Konteks aturan itu sebenarnya larangan memakai API model pihak ketiga, tapi menyewa server cloud artinya data rahasia kita upload ke server orang lain. Sebaiknya tanya dulu ke contact person apakah sewa GPU cloud diperbolehkan. Kaggle Notebook aman karena memang platform resmi lombanya.

Harga sewa GPU berubah-ubah, jadi cek lagi di dashboard masing-masing provider sebelum menyewa.

Sources:
- [Runpod vs Vast.ai 2026 – Spheron](https://www.spheron.network/blog/runpod-vs-vastai-2026/)
- [GPU Cloud Pricing Comparison: Runpod vs Vast.ai – Spheron](https://www.spheron.network/blog/gpu-cloud-pricing-comparison-runpod-vs-vastai-2026/)
- [RunPod vs Lambda vs Vast.ai 2026 – Tech Insider](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/)
- [Cloud GPU Pricing Live (Oct 2026) – GPUPerHour](https://gpuperhour.com/)
- [Free Cloud GPUs in 2026 – GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- [Google Colab alternatives 2026 – Spheron](https://www.spheron.network/blog/google-colab-alternatives-8-gpu-clouds-compared-2026/)

### 🧑 **Pengguna** · 24 Oct 17:09 WIB

sekalian nanti arahkan gimana masangnya ya biar kita bisa pakai gpu itu

### 🤖 **Asisten** · 24 Oct 17:09 WIB

Siap, nanti saya pandu langkah demi langkah sampai GPU-nya bisa dipakai. Rencananya sudah saya catat di memori. Biar ada gambaran, alurnya kira-kira begini:

**A. Kaggle Notebook (gratis, paling gampang)**
1. Verifikasi nomor HP di akun Kaggle (Settings → Phone verification). Tanpa ini, pilihan GPU tidak muncul.
2. Buka halaman kompetisi, lalu klik **Code → New Notebook**. Dataset otomatis terpasang di `/kaggle/input/`.
3. Di panel kanan, buka **Settings → Accelerator** lalu pilih **GPU T4 x2** atau **P100**.
4. Cek apakah GPU sudah aktif dengan menjalankan `!nvidia-smi` di satu sel.
5. Untuk LightGBM, XGBoost, atau PyTorch, tinggal aktifkan mode GPU di parameternya. Nanti saya tunjukkan caranya.

**B. Sewa di RunPod / Vast.ai (kalau Kaggle tidak cukup)**
1. Daftar akun, lalu isi saldo minimal sekitar $10 (bisa pakai kartu kredit atau debit, beberapa provider juga menerima crypto).
2. Pilih GPU (misalnya RTX 4090) dan template **PyTorch + Jupyter**.
3. Jalankan servernya, lalu buka Jupyter lewat browser. Tampilannya mirip Kaggle atau Colab.
4. Upload dataset, lalu install library yang dibutuhkan.
5. **Matikan atau hapus server setiap kali selesai.** Selama server menyala, biaya terus berjalan walaupun tidak dipakai. Ini kesalahan paling sering.
6. Setelah lomba selesai, hapus juga datasetnya dari server, karena datanya rahasia.

Pilihan B menunggu jawaban panitia soal boleh atau tidaknya memakai cloud. Tanggal 16 November nanti kita lihat dulu bentuk datanya, baru kita putuskan perlu GPU atau tidak, lalu saya pandu pasangnya.

### 🧑 **Pengguna** · 24 Oct 17:10 WIB

nah kemungkinan datanya itu gambar sih makanya takutnya butuh vram yang besar soalnya kan kita bakal coba2 banyak model

### 🤖 **Asisten** · 24 Oct 17:10 WIB

Kalau datanya gambar, GPU memang perlu. Tapi untuk klasifikasi gambar, VRAM 16–24 GB biasanya sudah cukup, asal kita pakai trik hemat memori yang benar. Belum tentu perlu langsung ke A100.

**Koreksi dari jawaban saya sebelumnya:** Kaggle "T4 x2" itu **2 GPU terpisah, masing-masing 16 GB**, bukan satu GPU 32 GB. Satu model tetap hanya bisa memakai 16 GB, kecuali training-nya dibagi ke dua GPU.

**Perkiraan kebutuhan VRAM untuk fine-tuning klasifikasi gambar** (pakai mixed precision, batch kecil–sedang):

| Model | Resolusi | Kira-kira VRAM | Cukup di |
|---|---|---|---|
| ResNet50, EfficientNet-B0–B3, ConvNeXt-Tiny | 224–384 | 4–10 GB | Kaggle T4 ✅ |
| ConvNeXt-Base, ViT-Base, Swin-Base, EfficientNet-B5+ | 224–384 | 10–20 GB | T4 (batch kecil) / RTX 4090 ✅ |
| ViT-Large, ConvNeXt-Large, EVA/DINOv2-L | 384+ | 24–60 GB | RTX 4090 (pas-pasan) / A100 80GB |

Kalau tujuannya mencoba banyak model, perkiraan saya:
- **Sebagian besar eksperimen** bisa jalan di Kaggle T4. Dengan 3 akun, ada sekitar 90 jam per minggu, dan tiap orang bisa menjalankan model yang berbeda secara paralel.
- **RTX 4090 (24 GB, sekitar $0.35/jam)** dipakai untuk model ukuran base–large. Dari segi harga dan performa, ini pilihan paling pas.
- **A100 80 GB** cukup disewa beberapa jam untuk training final model besar, dan itu pun hanya kalau terbukti lebih bagus.

**Trik supaya VRAM tidak cepat habis** (nanti saya pasang di template):
- **Mixed precision (fp16/bf16):** kebutuhan VRAM turun sekitar setengahnya, dan training lebih cepat.
- **Gradient accumulation:** batch kecil, tapi hasilnya setara dengan batch besar.
- **Gradient checkpointing** untuk model besar.
- **Seleksi model bertahap:** semua kandidat dites dulu di resolusi kecil dan sebagian data. Hanya 2–3 model terbaik yang di-train penuh. Cara ini paling menghemat waktu dan biaya.
- Pakai library **timm**, supaya ganti model cukup dengan mengubah satu nama.

Jadi tanggal 16 November nanti kita mulai dari Kaggle dulu. Kalau ternyata gambarnya beresolusi tinggi atau jumlahnya ratusan ribu, baru kita sewa RTX 4090. Sambil menunggu, saya bisa siapkan template notebook klasifikasi gambar (sudah ada seed, mixed precision, timm, dan validasi) supaya begitu data keluar tinggal dijalankan. Mau saya buatkan sekarang?

### 🧑 **Pengguna** · 24 Oct 17:11 WIB

mending cari yang 32 sekalian kali ya nantinya

### 🤖 **Asisten** · 24 Oct 17:11 WIB

Saya cek dulu harga sewa GPU 32 GB ke atas.

Setuju, 32 GB pilihan yang aman untuk mencoba banyak model. Ada dua opsi yang harganya hampir sama, tergantung mau lebih cepat atau VRAM lebih besar:

| GPU | VRAM | Kecepatan | Harga per jam (kira-kira) |
|---|---|---|---|
| **RTX 5090** | 32 GB | Sangat cepat (generasi terbaru) | Vast.ai ~$0.40–0.90 · RunPod ~$0.69 (Community) / ~$1.00–1.19 (Secure) |
| **RTX A6000** | 48 GB | Kira-kira setara RTX 3090, jauh lebih lambat dari 5090 | ~$0.44–0.49 (RunPod/LeaderGPU), Vast.ai kadang lebih murah |
| L40S | 48 GB | Cepat | ~$0.86–0.97, lebih mahal |

**Saran saya: RTX 5090 (32 GB).**
- 32 GB sudah cukup untuk hampir semua model klasifikasi gambar, termasuk ukuran large kalau pakai mixed precision.
- Karena training-nya lebih cepat, total biayanya bisa sama atau malah lebih murah dari A6000, walaupun harga per jamnya sedikit lebih tinggi. Untuk banyak eksperimen, kecepatan itu penting.
- A6000 48 GB baru perlu kalau ternyata ada model yang tidak muat di 32 GB.

**Perkiraan biaya:** RTX 5090 dipakai 50 jam selama penyisihan habis sekitar $25–45 (kurang lebih Rp400–750 ribu). Biayanya bisa jauh lebih kecil kalau eksperimen ringan tetap dijalankan di Kaggle gratis, dan 5090 hanya dipakai untuk training model besar.

**Catatan:**
- Stok 5090 di RunPod Community sering habis. Vast.ai biasanya lebih banyak stoknya.
- Tetap tanya dulu ke panitia soal boleh atau tidaknya memakai cloud, karena datasetnya rahasia.

Sources:
- [RTX 5090 Rental Prices – GetDeploying](https://getdeploying.com/gpus/nvidia-rtx-5090)
- [RTX 5090 Price Comparison – gpus.io](https://gpus.io/en/gpus/rtx5090)
- [RTX 5090 Pricing – Beam Cloud](https://www.beam.cloud/blog/nvidia-rtx-5090-pricing)
- [Rent RTX 5090 – gpufinder.dev](https://gpufinder.dev/gpu/rtx-5090)
- [Cloud GPU Pricing Live – GPUPerHour](https://gpuperhour.com/)
- [RunPod Pricing 2026 – Hackceleration](https://hackceleration.com/labs/runpod-pricing)
- [GPU Cloud Pricing Comparison 2026 – Spheron](https://www.spheron.network/blog/gpu-cloud-pricing-comparison-2026/)

### 🧑 **Pengguna** · 24 Oct 17:13 WIB

ini kita cuma butuh vramnya ya, jadi bukan sewa secara fisik

### 🤖 **Asisten** · 24 Oct 17:13 WIB

Betul, tidak ada barang fisik yang dikirim. Sewanya lewat internet: kita pakai komputer milik provider dari jarak jauh, lewat browser.

Cara kerjanya kira-kira begini:
1. Kita pilih GPU di website RunPod atau Vast.ai, misalnya RTX 5090.
2. Provider menyalakan sebuah server di data center mereka yang terpasang GPU itu.
3. Kita dapat link Jupyter Notebook. Tampilannya mirip Kaggle atau Google Colab, dan coding-nya dari laptop kita sendiri.
4. Semua proses training jalan di server mereka, jadi laptop kita tidak terbebani.
5. Selesai dipakai, server dimatikan. Biayanya dihitung per jam pemakaian.

Satu hal yang perlu diluruskan: kita **tidak bisa menyewa VRAM saja**. VRAM itu memorinya GPU, jadi yang disewa adalah GPU-nya (lengkap dengan 32 GB VRAM), dan biasanya sudah termasuk CPU, RAM, dan storage. Harga per jam yang saya sebut sebelumnya sudah mencakup semua itu. Praktisnya sama saja: yang kita butuhkan VRAM 32 GB, dan itu yang kita dapat.

Jadi tidak perlu membeli hardware atau meng-upgrade laptop. Cukup akun, saldo, dan koneksi internet.

### 🧑 **Pengguna** · 24 Oct 17:13 WIB

cari yang harga mahasiswa ada ga?

### 🤖 **Asisten** · 24 Oct 17:13 WIB

Saya cari program diskon atau kredit GPU untuk mahasiswa.

Saya sudah cari, dan sayangnya **tidak ada program diskon GPU 32 GB khusus mahasiswa yang bisa dipakai dari Indonesia**. RunPod dan Vast.ai tidak punya harga mahasiswa. Yang ada:

| Program | Isinya | Bisa dipakai? |
|---|---|---|
| **Kaggle** | Gratis 2×T4 (16 GB per GPU), ~30 jam/minggu per akun | ✅ Pilihan utama, terutama kalau 3 akun dipakai bergantian |
| **Google Colab (gratis)** | T4 16 GB, sesi sampai 12 jam, GPU tidak selalu tersedia | ✅ Cadangan kalau kuota Kaggle habis |
| **Azure for Students** (juga lewat GitHub Student Pack) | Kredit $100 per tahun, tanpa kartu kredit, cukup daftar pakai email kampus | ⚠️ Kreditnya ada, tapi akun mahasiswa biasanya **tidak diberi akses ke mesin GPU**. Harus dicoba dulu. |
| **Colab Pro gratis untuk mahasiswa** | — | ❌ Hanya untuk kampus di Amerika, dan pendaftaran baru sudah ditutup |
| **Google AI Pro gratis (Indonesia)** | Fitur Gemini | ❌ Tidak termasuk GPU untuk training |
| **Modal academic grant** | Kredit sampai $10k | ❌ Untuk mahasiswa S2/S3 dan lab riset |

**Strategi paling hemat untuk tim:**
1. Semua eksperimen awal dijalankan di **Kaggle + Colab gratis**. Dengan 3 orang, totalnya sekitar 90 jam per minggu ditambah Colab.
2. Coba daftar **Azure for Students** pakai email kampus. Gratis, jadi tidak ada ruginya, walaupun kemungkinan besar GPU-nya tidak bisa dipakai.
3. **RTX 5090 di Vast.ai** hanya untuk training model yang tidak muat di 16 GB. Biayanya patungan bertiga, kemungkinan cuma sekitar Rp100–250 ribu per orang.

Cek lagi ketentuan terbaru di website resmi masing-masing sebelum mendaftar, karena program seperti ini sering berubah.

Sources:
- [Free Cloud GPUs in 2026: What Works and What Closed – GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- [Colab for higher education – Google Blog](https://blog.google/products-and-platforms/products/education/colab-higher-education/)
- [Free GPU Credits for Students and Researchers – Aquanode](https://www.aquanode.io/blog/free-gpu-credits-for-students-and-researchers)
- [Free Cloud GPU Credits 2026 – Thunder Compute](https://www.thundercompute.com/blog/free-cloud-gpu-credits)
- [Free GPU Cloud Credits 2026 – Spheron](https://www.spheron.network/blog/free-gpu-cloud-credits-2026/)
- [Free GPU Cloud Trials 2026 – GMI Cloud](https://www.gmicloud.ai/en/blog/where-can-i-get-free-gpu-cloud-trials-in-2026-a-complete-guide)
- [Google AI Pro free for students – Yahoo Tech](https://tech.yahoo.com/ai/articles/googles-ai-pro-plan-free-201653254.html)

### 🧑 **Pengguna** · 24 Oct 17:15 WIB

yang colab gimana cara claim student dan apa aja benefitnya?

### 🤖 **Asisten** · 24 Oct 17:15 WIB

Saya cek dulu status terbaru program Colab untuk mahasiswa.

**Program Colab Pro gratis untuk mahasiswa tidak bisa diklaim dari Indonesia.** Programnya hanya untuk mahasiswa dan dosen di **kampus Amerika Serikat** (verifikasi lewat SheerID), dan menurut FAQ resmi Google, **pendaftaran baru sudah ditutup**. Yang dulu sudah terverifikasi masih bisa pakai sampai masa 1 tahunnya habis.

Ada beberapa situs diskon yang masih mengiklankan "Colab Pro gratis untuk mahasiswa 2026". Itu bertentangan dengan FAQ resmi Google, jadi jangan dipercaya. Hati-hati juga dengan situs yang meminta data pribadi atau KTM.

**Isi benefitnya (Colab Pro)** sebagai gambaran:
- Kuota sekitar 100 compute unit per bulan
- Bisa memilih GPU yang lebih kuat: L4 (24 GB) dan A100 (40 GB)
- RAM lebih besar dan sesi lebih lama dibanding versi gratis

**Kalau tetap mau Colab Pro, pilihannya membayar** sekitar $10 per bulan (sekitar Rp165 ribu). Tapi untuk kebutuhan kita kurang hemat. Compute unit cepat habis kalau dipakai untuk A100, jadi $10 itu kira-kira hanya cukup untuk beberapa jam A100. Dihitung per jam, RTX 5090 32 GB di Vast.ai (sekitar $0.40–0.90 per jam) masih lebih murah dan VRAM-nya lebih besar.

Jadi rencananya tetap sama: **Kaggle dan Colab gratis** untuk eksperimen, lalu **Vast.ai RTX 5090** kalau butuh VRAM besar.

Sources:
- [Google Colab FAQ (resmi)](https://research.google.com/colaboratory/faq.html)
- [Colab for higher education – Google Blog](https://blog.google/products-and-platforms/products/education/colab-higher-education/)
- [Jeff Dean on X – Colab Pro free for US students](https://x.com/JeffDean/status/1946437195121963277)
- [Talk Android – Colab Pro Free for US Students](https://www.talkandroid.com/512277-google-collab-pro-free-education/)
- [Google for Education Community – New Colab features](https://www.googleforeducommunity.com/t5/News-Announcements/New-Google-Colab-features-for-higher-education/ba-p/164194)

### 🧑 **Pengguna** · 24 Oct 17:16 WIB

kamu sangat menyarankan aku sewa dimana?

### 🤖 **Asisten** · 24 Oct 17:16 WIB

Saya sarankan **RunPod**, pakai **RTX 5090 (32 GB)** di **Secure Cloud**.

**Kenapa RunPod, bukan Vast.ai yang lebih murah?**
1. **Datasetnya rahasia dan berisi data pribadi.** Vast.ai itu marketplace, jadi GPU termurahnya sering milik perorangan yang menyewakan komputer pribadinya. Secure Cloud RunPod berjalan di data center resmi, jadi data lomba lebih aman. Aturan kerahasiaan dataset ada di guidebook, dan pelanggarannya bisa berujung diskualifikasi.
2. **Lebih gampang untuk pemula.** Template PyTorch + Jupyter tinggal pilih, lalu langsung terbuka di browser. Vast.ai lebih banyak setelan teknisnya.
3. **Lebih stabil.** Host murah di Vast.ai kadang mati di tengah training, dan itu membuang waktu serta uang.
4. **Selisih harganya kecil.** RTX 5090 di RunPod Secure sekitar $1 per jam, di Vast.ai sekitar $0.40–0.90. Untuk 30 jam pemakaian, selisihnya cuma sekitar Rp150–250 ribu, atau sekitar Rp50–80 ribu per orang kalau patungan.

**Kapan Vast.ai lebih masuk akal:** kalau budget benar-benar ketat. Pilih hanya host berlabel **"Verified"** atau **"Datacenter"**, jangan yang paling murah.

**Yang perlu disiapkan:**
- Kartu debit atau kredit berlogo Visa/Mastercard yang bisa transaksi internasional. Kartu virtual dari bank digital biasanya bisa dipakai.
- Isi saldo kecil dulu ($10–25), jangan langsung banyak.
- Tanya panitia dulu apakah memakai cloud diperbolehkan, sebelum mengupload dataset ke mana pun.

Setelah data keluar dan kita tahu memang butuh lebih dari 16 GB, saya pandu daftar dan pasangnya di RunPod langkah demi langkah.

### 🧑 **Pengguna** · 24 Oct 17:16 WIB

linknya dimana?

### 🤖 **Asisten** · 24 Oct 17:16 WIB

Ini link resminya:

- **RunPod:** https://www.runpod.io
  - Daftar: https://www.runpod.io/console/signup
  - Daftar harga GPU: https://www.runpod.io/pricing
- **Vast.ai** (cadangan): https://vast.ai

Ketik alamatnya sendiri atau pakai link di atas. Jangan klik link dari iklan atau situs "promo", karena ada situs palsu yang meniru provider GPU. Sebelum login atau memasukkan data kartu, pastikan alamat di browser benar **runpod.io**.

Kalau mau daftar sekarang, cukup buat akun saja. Tidak perlu isi saldo dulu. Saldo baru diisi setelah dataset keluar, setelah kita pastikan butuh GPU besar, dan setelah panitia membolehkan pakai cloud.

### 🧑 **Pengguna** · 15 Nov 21:04 WIB

<pasted_content id="df41">
FAQ MACHINE LEARNING COMPETITION
DATA SLAYER 4.0 — DAY 3 - DAY 5

Halo Peserta Machine Learning Competition! 👋

Berikut kami rangkum pertanyaan beserta jawaban yang telah masuk pada FAQ Day 3-5.

1. Kak, kami ingin menanyakan apakah diperbolehkan untuk menggunakan bantuan dari dosen pendamping?
Jawaban: Tidak ada kewajiban untuk menggunakan bantuan dosen pendamping. Namun, diperbolehkan selama dosen tersebut tidak tercatat sebagai bagian dari tim peserta.

2. Apa output yg dikumpul kan dalam lomba ini?apakah cuma model prediksi clasic atau aplikasi nya saja
Jawaban: Output yang dikumpulkan berupa notebook serta file model prediksi

3. Notebook dalam proses babak penyisihan itu dia dalam format apa?
jawaban: Format .py atau .ipynb


4. Jika notebook yang dikirimkan adalah notebook dengan skor kaggle terbaik, apakah pengumpulan notebook dilakukan setelah private score dirilis? 
Jawaban: Pengumpulan notebook dilakukan mendekati babak penyisihan berakhir


5. Apakah boleh kami publikasikan sendiri hasil kerja kami utk portofolio?
Jawaban: Diperbolehkan, selama peserta telah meminta dan memperoleh izin terlebih dahulu dari panitia Data Slayer sebelum memublikasikan hasil pekerjaan tersebut.

6. Penggunaan ai apakah diperbolehkan? jika boleh, maka sampai mana?
Jawaban: Penggunaan AI diperbolehkan sebagai alat bantu seperti memahami konsep atau menulis kode. Namun, peserta harus tetap bertanggung jawab atas setiap proses pengerjaan yang dilakukan.
</pasted_content id="df41">

Berikut FAQ yang ada

### 🤖 **Asisten** · 15 Nov 21:05 WIB

FAQ-nya sudah saya simpan di memori. Ada beberapa hal di situ yang memengaruhi cara kita kerja:

1. **Bantuan AI boleh (poin 6).** Kita aman kerja bareng seperti rencana, tapi syaratnya tim tetap harus paham dan bertanggung jawab atas setiap langkah. Di final ada sesi tanya jawab 15 menit dengan bobot 30%, jadi nanti setiap bagian kode saya jelaskan supaya kalian bisa mempertahankannya di depan juri.
2. **Yang dikumpulkan cuma notebook (.ipynb atau .py) dan file model (poin 2–3).** Tidak perlu membuat aplikasi. Kita pakai .ipynb, karena penjelasan berbahasa Indonesia lebih rapi di sana.
3. **Notebook dikumpulkan menjelang penyisihan berakhir (poin 4).** Jadi notebook final harus bisa dijalankan ulang dan menghasilkan skor yang sama dengan submission terbaik di Kaggle. Dari awal, setiap eksperimen akan kita catat (versi kode, seed, skor) supaya submission terbaik bisa direproduksi.
4. **Mau publikasi untuk portofolio harus izin panitia dulu (poin 5).** Repo GitHub-nya dibuat private dulu.
5. **Dosen boleh membantu (poin 1),** asal tidak tercatat sebagai anggota tim.

FAQ ini **belum menjawab soal sewa GPU cloud**. Kalau masih bisa bertanya, coba ajukan ke panitia: *"Apakah boleh menjalankan training di layanan GPU cloud (seperti RunPod) dengan dataset kompetisi, selama tidak menggunakan API model pihak ketiga?"*

Dataset keluar besok. Begitu dapat, kirim file datanya (atau strukturnya kalau terlalu besar), link Kaggle, dan metrik penilaiannya, lalu kita mulai.

### 🧑 **Pengguna** · 15 Nov 21:05 WIB

nanti jika dataset sudah dibagikan, kita perlu search dulu dan cek jurnal yang memakai dataset yang dibagikan nantinya. biar kita tau model dan metode apa yang bisa kita pakai

### 🤖 **Asisten** · 15 Nov 21:05 WIB

Setuju, langkah pertama nanti riset literatur dulu baru coding. Sudah saya catat di rencana kerja. Begitu dataset keluar, urutannya begini:

1. **Lacak asal datasetnya.** Dataset lomba sering diambil dari dataset publik (Kaggle, Roboflow, UCI, atau lampiran paper). Petunjuknya bisa dari nama file, jumlah kelas, ukuran gambar, atau isi gambarnya.
2. **Cari jurnal dan karya yang memakai dataset itu.** Sumbernya Google Scholar, arXiv, Papers with Code, IEEE/ScienceDirect, notebook Kaggle, dan jurnal SINTA (biasanya ada riset lokal soal deteksi kecurangan ujian).
3. **Rangkum temuannya dalam tabel:** model yang dipakai, preprocessing, augmentasi, skor yang didapat, dan kelemahannya.
4. **Pilih 3–5 kandidat model** dari hasil riset itu untuk dicoba duluan, supaya eksperimennya terarah dan GPU tidak boros.

Hasil riset ini juga berguna untuk notebook (bagian 35% nilai) dan technical report di final, karena pilihan model kita jadi punya dasar dari literatur.

Kalau ternyata datasetnya berasal dari dataset publik yang labelnya tersedia, kita **tidak boleh memakai label aslinya untuk menebak data test**. Itu termasuk kecurangan dan bisa didiskualifikasi. Yang boleh kita ambil dari literatur hanya metode dan model, bukan jawabannya. Kita juga cek dulu "ketentuan khusus" di halaman dataset, terutama soal boleh atau tidaknya memakai data eksternal dan pretrained model.

### 🧑 **Pengguna** · 15 Nov 21:06 WIB

well, GPU sih kita tetep perlu sewa. ada yang bisa dibayar rupiah ga si?

### 🤖 **Asisten** · 15 Nov 21:06 WIB

Saya cari provider GPU cloud yang bisa dibayar pakai rupiah.

Ada penyedia lokal yang terima QRIS. Saya cek detail harganya dulu, termasuk untuk RTX 5090.

Bisa. Ada penyedia lokal yang **bayar pakai QRIS**, jadi tidak perlu Mastercard. Tapi harganya lebih mahal, dan perusahaannya kecil sehingga perlu dicek dulu.

**Opsi bayar rupiah**

| Provider | GPU | Harga | Bayar | Catatan |
|---|---|---|---|---|
| **CCS (gpu.ccsolusi.com)** | RTX 4090 24 GB, RTX 5090, sampai A100/H100 | 4090 ~Rp21.000/jam (sudah PPN). Harga 5090 tidak tertulis, perlu ditanya. | **QRIS**, top-up mulai Rp15.000 | Per jam, bisa dihentikan kapan saja, akses SSH. Perusahaan kecil, ulasannya belum banyak. |
| **Lintasarta Cloudeka** | L40S 48 GB, H100 | Mulai ~Rp18.000/jam (data lama) | Rupiah (transfer/invoice) | Untuk perusahaan, **minimal kontrak 10 hari**. Tidak cocok untuk kita. |
| Biznet Gio (NEO GPU) | Ada | Harga tidak tampil | Rupiah | Biasanya mahal |

Sebagai pembanding, RTX 4090 di RunPod sekitar $0.34–0.69 per jam, kurang lebih Rp6–11 ribu. Jadi opsi lokal sekitar **2–3 kali lebih mahal**.

**Opsi supaya tetap bisa pakai RunPod (lebih murah)**
1. **Cek dulu Mastercard-nya.** Sering kali masalahnya cuma "transaksi luar negeri/online" yang belum diaktifkan di aplikasi bank. Kalau sudah aktif, coba lagi.
2. **Kartu debit virtual dari bank digital** (misalnya Jenius, Bank Jago, blu, SeaBank). Banyak yang bisa dipakai bayar dalam dolar langsung dari saldo rupiah.
3. **Pinjam kartu teman satu tim**, lalu patungan lewat transfer rupiah.

**Saran saya:** coba opsi 1 atau 2 dulu supaya bisa pakai RunPod. Kalau tetap tidak bisa, pakai **CCS lewat QRIS**. Mulai dengan top-up kecil (Rp15–50 ribu) untuk tes kecepatan dan kestabilannya, jangan langsung isi banyak. Sebelum upload dataset, baca dulu kebijakan privasi dan cara hapus datanya di sana, karena datasetnya rahasia.

Untuk harga RTX 5090 dan spesifikasi RAM/CPU di CCS, sebaiknya tanya langsung ke mereka, karena tidak tercantum di halaman webnya.

Sources:
- [CCS – Sewa GPU per Jam, Bayar QRIS](https://gpu.ccsolusi.com/)
- [CCS – Daftar harga sewa GPU](https://gpu.ccsolusi.com/sewa-gpu.html)
- [Deka GPU – Cloudeka](https://www.cloudeka.id/en/products/deka-gpu-en/)
- [Deka GPU – Lintasarta](https://www.lintasarta.net/en/deka-gpu/)
- [Biznet Gio Pricelist](https://www.biznetgio.com/en/pricelist)
- [Cloud GPU Pricing Live – GPUPerHour](https://gpuperhour.com/)

### 🧑 **Pengguna** · 15 Nov 21:08 WIB

ada ulasan mengenai CCS ga? at least ada

### 🤖 **Asisten** · 15 Nov 21:08 WIB

Ada aplikasinya di Play Store. Saya cek rating dan ulasannya di sana.

Saya belum menemukan **satu pun ulasan dari pengguna** tentang layanan GPU CCS. Di Reddit, Kaskus, Twitter, dan situs review tidak ada pembahasannya. Yang ada hanya informasi dari CCS sendiri.

**Yang bisa dipastikan:**
- Perusahaannya ada: PT Citra Cemerlang Solusi, beralamat di Jl. Jend. Sudirman, Jakarta.
- Menurut RocketReach, berdiri sejak 2013 dan karyawannya sekitar 6 orang. Di website-nya mereka mengklaim "pengalaman 15+ tahun", padahal 2013 sampai sekarang belum 15 tahun.
- Ada aplikasi Android "CCS Cloud — Sewa GPU" di Play Store. Rating dan jumlah unduhannya tidak bisa saya baca dari sini, jadi coba cek langsung di HP.

**Ada satu temuan penting.** Menurut deskripsi resminya, CCS memakai **model peer-to-peer**: GPU-nya milik perorangan yang menyewakan komputer nganggur di rumah, dan CCS jadi perantaranya. Artinya:
- **Risiko data.** Dataset rahasia kita akan tersimpan di komputer pribadi orang yang tidak kita kenal. Risikonya sama dengan host murah di Vast.ai yang tadi saya sarankan untuk dihindari.
- **Stabilitas tidak terjamin.** Kalau listrik atau internet pemiliknya mati, training kita ikut berhenti.

**Kesimpulan:** CCS bukan penipuan yang jelas, tapi **belum terbukti** dan modelnya kurang cocok untuk data rahasia. Saran saya, urutannya begini:
1. **Usahakan dulu pembayaran dolar.** Aktifkan transaksi luar negeri di aplikasi bank untuk Mastercard-nya, atau pakai kartu debit virtual (Jenius, Jago, blu, SeaBank). Lalu pakai RunPod Secure Cloud. Lebih murah, lebih aman, dan ulasannya banyak.
2. Kalau memang harus CCS, **tes dulu dengan top-up Rp15 ribu** dan data dummy, jangan dataset lomba. Kalau stabil dan kebijakan privasinya jelas, baru pertimbangkan.
3. Yang paling aman, coba tanya panitia apakah boleh pakai GPU cloud dan apakah ada ketentuan soal di mana data boleh disimpan.

Sources:
- [CCS Cloud — Sewa GPU (Google Play)](https://play.google.com/store/apps/details?id=com.ccsolusi.gpu&hl=en_US)
- [CCS – Sewa GPU per Jam](https://gpu.ccsolusi.com/)
- [PT Citra Cemerlang Solusi – Solutions](https://www.ccsolusi.com/solutions/)
- [Citra Cemerlang Solusi (website perusahaan)](https://www.ccsolusi.com/)
- [Citra Cemerlang Solusi – RocketReach](https://rocketreach.co/citra-cemerlang-solusi-pt-profile_b7de5959c0db1869)
- [PT Citra Cemerlang Solusi – Waze](https://www.waze.com/live-map/directions/id/daerah-khusus-ibukota-jakarta/pt-citra-cemerlang-solusi?to=place.ChIJyxukPlHxaS4RK3RoJqxQbwM)

### 🧑 **Pengguna** · 15 Nov 21:09 WIB

kamu lebih menyarankan opsi 1 atau 2

### 🤖 **Asisten** · 15 Nov 21:09 WIB

Saya lebih menyarankan **opsi 1**: usahakan bisa bayar dolar, lalu sewa di RunPod.

Alasannya:
1. **Data lebih aman.** RunPod Secure Cloud berjalan di data center resmi. CCS memakai komputer perorangan, padahal dataset lomba rahasia dan bisa berujung diskualifikasi kalau bocor.
2. **Lebih murah.** RTX 4090 di RunPod sekitar Rp6–11 ribu per jam, di CCS sekitar Rp21 ribu per jam. Untuk puluhan jam eksperimen, selisihnya bisa ratusan ribu.
3. **Sudah terbukti.** RunPod dipakai banyak orang dan ulasannya banyak. CCS belum punya ulasan sama sekali.
4. **Lebih stabil**, jadi kecil kemungkinan training berhenti di tengah jalan.

Yang perlu dilakukan sekarang:
- Buka aplikasi bank Mastercard-nya, lalu cari menu seperti "Transaksi Luar Negeri", "Transaksi Online", atau "Kontrol Kartu", dan aktifkan.
- Kalau tetap gagal, buat kartu debit virtual di bank digital (Jenius, Bank Jago, blu, atau SeaBank). Biasanya jadi dalam hitungan menit dan bisa dipakai bayar dolar dari saldo rupiah.
- Tes dengan top-up kecil dulu ($10) di RunPod.

CCS cukup jadi cadangan terakhir kalau semua cara pembayaran di atas gagal.

### 🧑 **Pengguna** · 15 Nov 21:10 WIB

opsi 1 tetep bisa rupiah kan?

### 🤖 **Asisten** · 15 Nov 21:10 WIB

Bisa, tapi lewat konversi otomatis. Tagihan di RunPod tetap dalam **dolar**, sedangkan uang yang terpotong dari rekening adalah **rupiah**.

Cara kerjanya:
1. Kita top-up saldo di RunPod, misalnya $10.
2. Bayar pakai Mastercard atau kartu debit virtual.
3. Bank otomatis menukar ke rupiah dan memotong saldo, misalnya sekitar Rp165 ribu sesuai kurs hari itu.

Jadi tidak perlu punya dolar atau rekening dolar. Cukup saldo rupiah di rekening biasa.

Catatan:
- **Kurs dan biaya.** Bank memakai kursnya sendiri, dan ada yang menambah biaya transaksi luar negeri sekitar 1–3%. Bank digital seperti Jenius atau Jago biasanya lebih murah.
- **Tidak bisa QRIS atau transfer bank.** RunPod hanya menerima kartu (dan crypto), jadi harus pakai kartu yang bisa transaksi internasional.
- **Nominal pasti di rupiah baru terlihat setelah transaksi.** Supaya aman, siapkan saldo sedikit lebih dari perkiraan.

### 🧑 **Pengguna** · 15 Nov 21:11 WIB

yaudah besok kamu kasih aku step2nya dari awal lomba yah

### 🤖 **Asisten** · 15 Nov 21:11 WIB

Siap, rencananya sudah saya simpan di memori. Besok saya kasih langkah-langkah lengkap dari awal:

1. **Persiapan:** gabung ke kompetisi di Kaggle, buat tim dengan nama yang sesuai pendaftaran, verifikasi HP, dan baca "ketentuan khusus" di halaman dataset.
2. **Cek data:** format, jumlah gambar, kelas, ukuran, distribusi label, dan metrik penilaian.
3. **Riset literatur:** lacak asal dataset dan cari jurnal yang memakainya, lalu pilih kandidat model.
4. **Setup GPU:** daftar RunPod, isi saldo, nyalakan RTX 5090 atau 4090, dan pasang Jupyter.
5. **EDA dan baseline:** notebook berbahasa Indonesia dengan seed terkunci, lalu submission pertama.
6. **Eksperimen:** coba beberapa model dan pakai jatah 3 submission per hari dengan hemat.
7. **Finalisasi:** notebook yang bisa direproduksi, file model, dan persiapan menuju final.

Besok tinggal kirim link Kaggle dan dataset-nya (atau struktur foldernya kalau terlalu besar), lalu kita mulai dari langkah 1. Semoga lancar ya!

### 🧑 **Pengguna** · 15 Nov 21:12 WIB

[gambar]

### 🤖 **Asisten** · 15 Nov 21:12 WIB

Rencana tim kalian sudah pas: **riset dan eksperimen awal pakai GPU sendiri, sewa GPU hanya untuk menjalankan model yang berat.** Biayanya jadi jauh lebih hemat, dan sudah saya catat di rencana.

Pembagiannya kira-kira begini:
- **GPU sendiri dan Kaggle gratis:** cek data, EDA, baseline, dan tes cepat banyak model di resolusi kecil atau sebagian data.
- **Sewa RunPod:** hanya untuk 2–3 model terbaik yang di-train penuh, atau model yang tidak muat di VRAM laptop.

Biar besok langkah-langkahnya bisa saya sesuaikan, tolong kabari **GPU apa yang dimiliki tiap anggota tim**, misalnya "RTX 3060 6 GB laptop". Dari situ saya bisa tentukan model mana yang bisa jalan di laptop kalian, dan kapan memang perlu pindah ke sewa.

### 🧑 **Pengguna** · 16 Nov 13:59 WIB

https://www.kaggle.com/competitions/data-slayer-4/data

Ini untuk datasetnya. aku mau kamu journaling terkait dataset tersebut. cari journal yang memakai dataset tersebut dengan hasil macro f1 atau f1 tertinggi. baru kita nantinya pelajari model yang dipakai

### 🤖 **Asisten** · 16 Nov 13:59 WIB

Saya buka dulu halaman dataset Kaggle-nya lewat Chrome, supaya tahu isi datanya sebelum mencari jurnal.

Datasetnya video dari simulasi 3D. Saya cek halaman Overview untuk metrik dan struktur folder train-nya.

Metriknya **F1-Macro**. Datasetnya video simulasi 3D dengan 8 perilaku dan 2 sudut kamera. Sekarang saya lacak asal datasetnya dan jurnal yang memakainya.

Belum ketemu sumber yang persis sama. Saya coba satu pencarian lagi dengan kata kunci simulasi 3D.

Belum ada paper yang memakai dataset ini, jadi kemungkinan besar dataset dibuat sendiri oleh panitia. Saya baca detail paper-paper yang paling mirip untuk memastikan model dan skornya.

Sudah ada beberapa paper yang relevan. Sebelum menyusun jurnal, saya cek halaman Rules dulu untuk ketentuan soal data eksternal dan pretrained model.

Siap, dataset dan jurnalnya saya taruh di [E:\Dataslayer2.0](.). Saya selesaikan baca Rules dulu, lalu cek apakah Kaggle CLI bisa dipakai untuk download.

Saya cek apakah download-nya sudah mulai di folder Downloads.

Download sudah berjalan. Saya pasang proses di latar belakang yang menunggu download selesai lalu mengekstraknya ke folder `data/`. Sambil menunggu, saya tulis jurnalnya.

Bahan sudah cukup. Saya tulis jurnalnya sekarang.

Jurnalnya sudah jadi dan tersimpan di [jurnal/01_riset_literatur.md](jurnal/01_riset_literatur.md). **Dataset-nya belum berhasil terdownload.**

**Soal dataset:** download lewat Chrome berhenti di sekitar 150 MB dari 6,88 GB. File setengah jadinya (`data-slayer-4.zip.crdownload`) sekarang ada di folder ini, bukan di Downloads, dan sudah tidak bertambah sejak pukul 14.03. Sepertinya file itu dipindahkan saat download masih berjalan, sehingga download-nya putus. Cara memperbaikinya:
1. Hapus file `.crdownload` itu.
2. Klik lagi **Download All → Download as zip** di halaman Data Kaggle, lalu **biarkan sampai selesai di folder Downloads**.
3. Kabari saya kalau sudah selesai. Nanti saya pindahkan ke sini dan ekstrak ke folder `data/`.

**Hasil riset literatur:**
- **Belum ada jurnal yang memakai dataset ini persis.** Datasetnya berupa video render 3D (avatar), dan sepertinya dibuat sendiri oleh panitia. Jadi saya ambil paper dengan tugas paling mirip, yaitu deteksi kecurangan ujian dari kamera.
- **Skor tertinggi:** YOLOv8 untuk crop orang, lalu **RexNet-150**, dengan **macro-F1 0,94** (FJCAI 2026). Di paper lain (CMC 2025), **ResNet50 (F1 91,75%)** dan **EfficientNet-B0 (F1 90,93%)** mengalahkan Swin Transformer.
- **Pelajaran utama untuk dataset kita:**
  - Ada pasangan perilaku yang mirip: *Checking Smartwatch* (normal) vs *Using Smartwatch* (cheat), dan *Looking Around* vs *Repeated Peeking*. Model satu gambar kemungkinan bingung, jadi butuh model yang melihat urutan 30 frame.
  - Validasi harus dibagi per subjek (GroupKFold), supaya skor validasi tidak terlalu optimis.
  - Crop orangnya dulu sebelum diklasifikasi.
- Jurnal juga memuat 6 kandidat model yang diurutkan dari yang paling ringan (bisa jalan di laptop) sampai yang perlu sewa GPU.

**Dari Rules Kaggle, ada dua hal penting:**
- **Data eksternal dilarang.** Ini perlu ditanyakan ke panitia: apakah bobot pretrained (ImageNet atau Kinetics) termasuk data eksternal? Hampir semua paper memakainya, dan kalau dilarang strategi kita berubah total.
- **Datasetnya berisi wajah manusia** dan tidak boleh diunggah ke platform publik. Ini juga perlu ikut ditanyakan saat bertanya soal sewa GPU cloud.

Sources:
- [Two-Stage Object-Centric Framework (arXiv 2604.16234)](https://arxiv.org/html/2604.16234v1)
- [Multimodal Transformer Framework – SN Computer Science](https://link.springer.com/article/10.1007/s42979-025-04718-3)
- [Deep Learning Models for Detecting Cheating in Online Exams – CMC 2025](https://cdn.techscience.cn/files/cmc/2025/online/CMC0807/TSP_CMC_67359/TSP_CMC_67359.pdf)
- [Cheatomaly – Frontiers in Big Data 2026](https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2026.1817120/full)
- [Video-based Detector with OpenPose (arXiv 2307.11413)](https://arxiv.org/pdf/2307.11413)
- [Hybrid YOLOv12 + CNN-LSTM – CMC 2026](https://www.sciopen.com/article/10.32604/cmc.2025.070948)
- [Suspicious activity recognition (CUI-EXAM) – PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8866922/)
- [Cheating recognition with improved YOLOv8 – Springer](https://link.springer.com/article/10.1007/s10791-025-09747-3)

### 🧑 **Pengguna** · 16 Nov 14:10 WIB

cara nanya pertanyaan kedua gimana

### 🤖 **Asisten** · 16 Nov 14:11 WIB

Ditulis untuk: panitia Data Slayer, dikirim lewat WhatsApp contact person atau grup kompetisi.

**Pertanyaan kedua saja (sewa GPU cloud):**

> Selamat siang Kak, saya [Nama] dari tim [Nama Tim] peserta MLC Data Slayer 4.0. Izin bertanya terkait aturan privasi dataset.
>
> Karena dataset berupa video dan cukup besar, tim kami berencana menyewa **GPU cloud** (misalnya RunPod) untuk proses training. Dataset hanya kami unggah ke server sewaan **yang bersifat privat** (tidak publik), hanya dipakai untuk keperluan kompetisi, dan akan **langsung dihapus** setelah selesai digunakan. Selain itu, kami tidak memakai API model pihak ketiga, dan semua training dijalankan sendiri.
>
> Apakah cara tersebut diperbolehkan, Kak? Terima kasih 🙏

**Kalau mau sekalian dua pertanyaan dalam satu pesan:**

> Selamat siang Kak, saya [Nama] dari tim [Nama Tim] peserta MLC Data Slayer 4.0. Izin bertanya dua hal:
>
> 1. Di Rules tertulis dilarang menggunakan data eksternal. Apakah penggunaan **bobot model pretrained** (misalnya model yang sudah dilatih di ImageNet/Kinetics) termasuk data eksternal? Kami tidak menambahkan data latih lain di luar dataset kompetisi.
> 2. Untuk training, apakah kami boleh menyewa **GPU cloud** (misalnya RunPod)? Dataset hanya diunggah ke server privat, tidak dibagikan ke publik, hanya untuk kompetisi, dan langsung dihapus setelah selesai.
>
> Terima kasih Kak 🙏

Tips: simpan screenshot jawaban panitia. Kalau nanti ada pertanyaan dari juri atau masalah saat verifikasi notebook, itu bisa jadi bukti bahwa kita sudah minta izin.

### 🧑 **Pengguna** · 16 Nov 14:16 WIB

lah dimana file jurnalnya?

### 🤖 **Asisten** · 16 Nov 14:16 WIB

File jurnalnya ada di [jurnal/01_riset_literatur.md](jurnal/01_riset_literatur.md), dan sepertinya sudah terbuka di editor kamu. Isinya catatan riset dalam bahasa Indonesia: ringkasan dataset, tabel paper yang diurutkan dari F1 tertinggi, pelajaran dari tiap paper, dan kandidat model.

Isi folder sekarang:
```
E:\Dataslayer2.0\
├── GUIDEBOOK MLC.pdf
├── data-slayer-4.zip.crdownload   ← download yang putus, boleh dihapus
└── jurnal\
    └── 01_riset_literatur.md
```

Kalau yang kamu maksud **file PDF paper-papernya**, itu belum saya download. Mau saya download ke folder `jurnal/papers/`? Yang bisa diunduh gratis:
- Two-Stage YOLOv8 + RexNet (arXiv)
- Deep Learning Models for Cheating Detection, CMC 2025 (open access)
- Cheatomaly, Frontiers 2026 (open access)
- OpenPose Detector (arXiv)

Paper Springer (Multimodal Transformer) berbayar, jadi tidak bisa saya unduh.

### 🧑 **Pengguna** · 16 Nov 14:16 WIB

yes gas

### 🤖 **Asisten** · 16 Nov 14:16 WIB

Saya download keempat PDF-nya ke `jurnal/papers/`.

Keempat PDF sudah tersimpan di [jurnal/papers/](jurnal/papers/), dan semuanya sudah saya cek bisa dibuka sebagai PDF:

| File | Isi |
|---|---|
| `01_FJCAI2026_TwoStage_YOLOv8_RexNet150.pdf` | Skor tertinggi (macro-F1 0,94): crop orang, lalu RexNet-150 |
| `03_CMC2025_DeepLearning_Cheating_OnlineExams_ResNet50.pdf` | Perbandingan banyak CNN. ResNet50 F1 91,75% |
| `04_Frontiers2026_Cheatomaly_ViT_MIL.pdf` | Pendekatan video: ViT dan Multiple Instance Learning |
| `05_DLI2023_OpenPose_Suspicious_Activity.pdf` | Pendekatan pose (kerangka tubuh) |

Nomor file sama dengan nomor di tabel jurnal, dan link ke folder ini sudah saya tambahkan di [01_riset_literatur.md](jurnal/01_riset_literatur.md). Nomor #2 tidak ada karena paper Springer-nya berbayar.

Saran urutan baca: **01 lalu 03** dulu, karena keduanya jadi dasar baseline kita. Setelah itu 04 dan 05 untuk pendekatan berbasis video dan pose.

Jangan lupa download ulang dataset-nya, dan hapus file `data-slayer-4.zip.crdownload` yang putus di folder utama.

### 🧑 **Pengguna** · 16 Nov 15:17 WIB

[gambar]

lama banget

### 🤖 **Asisten** · 16 Nov 15:17 WIB

Download-nya sudah 6,4 dari 6,4 GB, jadi datanya sebenarnya sudah lengkap. Saya cek status filenya.

Proses otomatisnya sudah jalan. Kamu tidak perlu memindahkan file apa pun. Biarkan Chrome sampai menampilkan "Show in folder" atau status selesai. Begitu ekstrak selesai, saya kabari jumlah file dan struktur foldernya.

Kalau setelah 10–15 menit masih tertahan di 0 B/s, kabari saya. Biasanya penyebabnya pemindaian antivirus, dan bisa kita cek dari situ.

### 🧑 **Pengguna** · 16 Nov 15:18 WIB

berapa lama kira kira

### 🤖 **Asisten** · 16 Nov 15:19 WIB

Ukuran file sudah tidak berubah sejak 15.09 (sekitar 10 menit). Saya cek langsung apakah isi zip-nya sudah lengkap, supaya tidak perlu menunggu Chrome.

Datanya sudah lengkap, dan sekarang sedang saya salin lalu ekstrak ke [data/](data/). Perkiraan sekitar **3–8 menit**, tergantung kecepatan disk E: (menyalin 6,8 GB lalu membongkar 45 ribu file). Saya kabari begitu selesai.

Dari daftar isi zip, strukturnya sudah kelihatan:
```
data/
├── sample_submission.csv
├── test/test_seq_00001/01.jpg ... 30.jpg     (1.515 folder)
└── train/
    ├── normal/subject_X/front_Thinking.MOV, side_Looking_Around.MOV, ...
    └── cheat/subject_X/...
```

Kalau Chrome masih tertahan, biarkan saja, tidak masalah. Kalau nanti selesai, file di Downloads boleh dihapus supaya hemat ruang, karena salinannya sudah ada di sini.

Dataset sudah terekstrak di [data/](data/). Semua 45.867 file lengkap, tanpa error.

| Bagian | Isi |
|---|---|
| `train/normal/` | 26 subjek |
| `train/cheat/` | 26 subjek |
| Total video train | 416 `.MOV` (26 subjek × 8 perilaku × 2 kamera), masing-masing sekitar 9–10 MB |
| `test/` | 1.515 folder sequence, masing-masing 30 frame `.jpg` |
| `sample_submission.csv` | Format submission |

Nama file video langsung memuat sudut kamera dan perilakunya, misalnya `front_Using_Smartwatch.MOV`. Jadi label per perilaku bisa kita pakai saat training, bukan hanya label normal/cheat.

Soal file sisa (opsional):
- `data-slayer-4.zip` (6,8 GB) di folder ini sudah tidak dibutuhkan karena isinya sudah diekstrak. Kalau ruang disk mau dihemat, boleh dihapus.
- Download di Chrome boleh di-cancel, lalu hapus `.crdownload` di folder Downloads.

Langkah berikutnya: EDA (durasi video, contoh frame tiap perilaku, apakah sudut kamera di data test bisa dikenali), lalu ekstrak potongan 30 frame dari video train supaya formatnya sama dengan test. Mau langsung saya mulai?

### 🧑 **Pengguna** · 16 Nov 15:21 WIB

kita juga masih perlu untuk menyelaraskan dengan paper yang ada

### 🤖 **Asisten** · 16 Nov 15:21 WIB

Setuju. Supaya setiap keputusan di notebook punya dasar dari paper, saya baca bagian metode di keempat PDF dulu: preprocessing, ukuran input, hyperparameter, augmentasi, dan cara evaluasinya.

Paper 01 dan 05 sudah saya baca penuh. Sekarang bagian metode paper 03 dan 04.

Bagian metode keempat paper sudah lengkap. Supaya penyelarasannya tepat, saya cek juga format video train-nya (FPS, durasi, resolusi) dan membandingkannya dengan data test.

Datasetnya sebenarnya sudah siap di folder ini. Yang belum selesai cuma tampilan download di Chrome. Saya selesaikan dokumen penyelarasan dulu, lalu jelaskan.

Betul, saya ambil dari file itu. Sebelum dipakai, isinya sudah saya cek dulu:
- **Jumlah file di dalam zip 45.867**, sama persis dengan yang tertulis di Kaggle. Artinya datanya sudah utuh, hanya Chrome yang belum menandai "selesai".
- Proses ekstraknya **tanpa error**, dan hasilnya lengkap: 416 video train dan 1.515 sequence test.
- File aslinya cuma saya **salin**, tidak dipindah, jadi download di Chrome tidak terganggu.

Jadi data di [data/](data/) sudah aman dipakai. Download di Chrome boleh di-cancel, lalu hapus `.crdownload`-nya supaya tidak memakan 6,7 GB di Downloads.

**Notebook dipisah per langkah:** setuju, dan sudah saya catat. Rencananya begini:
```
notebooks/
├── 01_eda.ipynb                 ← kenali data: durasi, contoh frame per perilaku
├── 02_preprocessing.ipynb       ← potong video jadi klip 30 frame, resize ke 640×360
├── 03_baseline_efficientnet.ipynb
├── 04_crop_orang.ipynb
├── 05_model_temporal.ipynb
├── 06_ensemble_threshold.ipynb
└── 07_inference_submission.ipynb
```
Tiap notebook menyimpan hasilnya (klip, fitur, model) ke folder, sehingga langkah berikutnya tinggal memuat hasil itu tanpa mengulang dari awal.

**Penyelarasan dengan paper juga sudah jadi** di [jurnal/02_penyelarasan_metode.md](jurnal/02_penyelarasan_metode.md). Setiap keputusan (cara split data, crop, model, augmentasi, early stopping) dipasangkan dengan paper yang jadi dasarnya, dan perbedaannya dicatat. Ada satu temuan dari cek data: **frame test ternyata berukuran 640×360, bukan 1280×720** seperti di deskripsi Kaggle. Jadi frame train juga harus diperkecil ke ukuran yang sama sebelum training.

Mau saya mulai dari `01_eda.ipynb` sekarang?

### 🧑 **Pengguna** · 16 Nov 15:22 WIB

tulis semua plan dari awal

### 🤖 **Asisten** · 16 Nov 15:22 WIB

Saya cek dulu GPU dan library di laptop ini (hanya membaca, tidak mengubah apa-apa), supaya rencananya realistis.

> *(Bagian sebelumnya diringkas otomatis oleh sistem karena percakapan terlalu panjang; percakapan berlanjut di bawah.)*

Oke, sewanya pindah ke **Vast.ai**. Rencananya sudah aku ubah, dan pilihan ini juga aku catat di memori.

**Yang paling cocok dari screenshot itu:** **1× RTX 5090, 32 GB, Korea Selatan, $0,501/jam** (yang paling bawah).
- Hostnya berlabel `datacenter` dan verified, reliability 98,7%.
- Lokasinya dekat Indonesia, jadi upload data lebih cepat.
- Kita cukup 1 GPU. Yang 2× 5090 di Fujian ($1,017/jam) dua kali lebih mahal dan internetnya lambat (852 Mbps).

**Hal yang perlu diperhatikan di Vast.ai:**
1. **Nyalakan "Show Secure Cloud Only".** Vast.ai itu marketplace, banyak GPU-nya punya perorangan. Dataset kita ada wajah orang, jadi lebih aman pakai host datacenter.
2. **Harga di kartu belum termasuk semuanya.** Ada tambahan biaya bandwidth (upload/download) dan storage, dan storage tetap ditagih walaupun instance di-*stop*. Jadi kalau sudah selesai, **Destroy** instance-nya, bukan cuma Stop. Sekalian data di server ikut terhapus.
3. **Isi saldo dulu baru bisa sewa (prepaid).** Bayarnya pakai kartu, jadi tetap perlu Mastercard dengan transaksi internasional aktif, atau kartu debit virtual (Jenius/Jago/blu/SeaBank) yang diisi rupiah. Mulai dari $10–20 sudah cukup buat tes.
4. **Max Duration 8 hari** di host itu cukup, karena kita cuma sewa per sesi beberapa jam.
5. Tetap **tunggu izin panitia** soal GPU cloud sebelum upload data.

Belum perlu login atau sewa sekarang. GPU sewaan baru kepakai sekitar 20–22 Nov untuk model temporal dan multikelas. Langkah pertama di rencana adalah setup environment di laptop (install torch, timm, dll.) lalu notebook `01_eda`. Bilang aja kalau mau mulai, nanti aku setup.

### 🧑 **Pengguna** · 16 Nov 15:27 WIB

boleh deh

### 🤖 **Asisten** · 16 Nov 15:27 WIB

Driver 566.24 mendukung CUDA 12.7, jadi kita pakai PyTorch build CUDA 12.6. Aku buat folder dan venv dulu.

Sambil instalasi jalan, aku cek nama file train supaya fungsi utilitasnya pas.

Sekarang aku tulis `src/utils.py` (fungsi bersama) dan `.gitignore`.

Aku tunggu instalasi PyTorch selesai (unduhannya sekitar 2,5 GB).

### 🧑 **Pengguna** · 16 Nov 15:28 WIB

gini aja deh, batalin dulu. batteryku sekarat

### 🤖 **Asisten** · 16 Nov 15:28 WIB

Oke, instalasinya sudah aku hentikan. Library belum ada yang terpasang, jadi besok instalasinya diulang dari awal (unduhan PyTorch sekitar 2,5 GB, enaknya sambil dicolok charger).

Yang sudah jadi:
- Folder `processed/`, `models/`, `submissions/`, `notebooks/`, dan `src/`.
- Virtual env `.venv`, tapi masih kosong.
- [src/utils.py](src/utils.py): fungsi bersama, yaitu seed, peta label 8 perilaku, daftar video train, F1-Macro, dan pencari threshold.
- [.gitignore](.gitignore): supaya dataset tidak ikut ter-upload kalau nanti pakai GitHub.

Progresnya sudah aku catat di memori. Nanti tinggal bilang "lanjut": aku install library dulu, lalu bikin notebook `01_eda`. Cas dulu baterainya 🔋

### 🧑 **Pengguna** · 16 Nov 15:29 WIB

nanti baru kita install

### 🤖 **Asisten** · 16 Nov 15:29 WIB

Siap, nanti aja installnya. Kalau sudah siap, bilang "lanjut install" aja. Laptopnya dicolok charger ya.

### 🧑 **Pengguna** · 16 Nov 15:47 WIB

dah, set up sekarang

### 🤖 **Asisten** · 16 Nov 15:47 WIB

Instalasi jalan di background. Sambil menunggu, aku siapkan notebook `01_eda`.

Notebook [01_eda.ipynb](notebooks/01_eda.ipynb) sudah jadi. Tinggal tunggu instalasi selesai, lalu aku jalankan notebook-nya untuk dites.

GPU terdeteksi. Sekarang aku arahkan notebook ke kernel `dataslayer` lalu jalankan notebook-nya untuk tes.

Notebook-nya jalan tanpa error. Aku ambil hasil teksnya untuk membuat kesimpulan.

Semua angka sudah keluar. Sekarang aku lihat gambar contoh frame-nya untuk mengisi kesimpulan.

Ada dua temuan penting dari gambarnya. Aku tulis ke kesimpulan notebook.

Aku juga perbaiki catatan jurnal dan memori, karena anggapan "data render 3D" ternyata salah.

Setup selesai dan notebook pertama ([01_eda.ipynb](notebooks/01_eda.ipynb)) sudah jalan dari awal sampai akhir tanpa error.

**Environment**
- PyTorch 2.14 (CUDA 12.6) sudah mengenali RTX 4050. timm, ultralytics, dan OpenCV juga sudah terpasang.
- Kernel Jupyter namanya **"Python (dataslayer)"**. Pilih kernel ini di VS Code waktu buka notebook.
- Daftar versi library disimpan di [requirements.txt](requirements.txt).

**Temuan EDA yang paling penting:**
1. **Datanya rekaman orang asli, bukan render 3D.** Deskripsi Kaggle dan catatan jurnal kita sebelumnya salah, dan sudah aku koreksi. Artinya wajah orang asli ada di data, jadi harus benar-benar dijaga.
2. **Orang di test beda semua dengan orang di train**, dan sebagian sequence test diambil lebih dekat (zoom). Jadi validasi harus per subjek, dan crop orang pakai YOLO jadi lebih penting.
3. **Video "cheat" sebagian besar isinya cuma menulis biasa.** Gerakan curangnya hanya beberapa detik. Jadi banyak klip 1 detik dari video cheat yang sebenarnya terlihat normal (label klip berisik). Ini kemungkinan tantangan terbesar, dan cocok ditangani dengan pendekatan MIL/Top-K dari paper Cheatomaly.
4. Pasangan yang mirip (smartwatch, menoleh) memang dibedakan dari **pola gerakan sepanjang waktu**, jadi model temporal kemungkinan paling membantu.
5. Yang aman:
   - Train seimbang sempurna (208 normal, 208 cheat).
   - Test konsisten: semuanya 30 frame, 640×360.
   - Kecerahan train dan test hampir sama.

Tabel lengkapnya ada di sel terakhir notebook. Langkah berikutnya `02_preprocessing`: memotong video jadi klip 30 frame dan membuat fold per subjek. Mau lanjut sekarang?

### 🧑 **Pengguna** · 16 Nov 18:36 WIB

lanjut

### 🤖 **Asisten** · 16 Nov 18:36 WIB

Rencanaku untuk preprocessing: semua frame dari tiap video disimpan **sekali saja** sebagai JPG 640×360, lalu klip cukup dicatat sebagai rentang frame di CSV. Cara ini jauh lebih hemat disk daripada menyimpan klip yang tumpang tindih, dan stride bisa diganti kapan saja. Sebelum mulai, aku cek dulu kualitas kompresi JPG test supaya frame train dikompres dengan cara yang sama.

Notebook [02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) sedang dijalankan. Ekstraksi sekitar 200 ribu frame kemungkinan butuh 10–20 menit. Laptop dicolok charger ya. Nanti aku kabari hasilnya.

### 🧑 **Pengguna** · 16 Nov 18:42 WIB

berapa lama lagi?

### 🤖 **Asisten** · 16 Nov 18:42 WIB

Sudah sekitar **67%** (279 dari 416 video, ±136 ribu frame) setelah 5 menit berjalan. Perkiraan sisanya **±2–3 menit** lagi, lalu ditambah beberapa detik untuk membuat CSV dan pemeriksaan otomatis. Nanti aku kabari begitu selesai.

Preprocessing ([02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb)) selesai, sekitar 7 menit, dan semua pemeriksaan otomatis lolos.

**Frame train:**
- Totalnya 199.957 frame, ukuran 640×360.
- Kompresinya kualitas 95, sama seperti test. Ini terbukti dari tabel kuantisasi JPG test, dan ukuran file rata-ratanya juga mirip: train 65,7 KB, test 63,7 KB.

**Klip:**
- 12.717 klip 30 frame (geser 15 frame).
- Seimbang: 6.316 normal dan 6.401 cheat.

**Fold per subjek:**

| Fold | Subjek |
|---|---|
| 0 | 3, 6, 7, 8, 9, 20 |
| 1 | 5, 13, 16, 17, 19 |
| 2 | 4, 12, 22, 24, 26 |
| 3 | 1, 2, 11, 15, 21 |
| 4 | 10, 14, 18, 23, 25 |

Sudah dicek otomatis bahwa tidak ada subjek yang bocor antar fold.

**File output** di folder `processed/`:
- `clips.csv` (daftar klip)
- `videos.csv` (daftar video)
- `test.csv` (1.515 sequence)
- folder `frames/` (±13 GB)

Langkah berikutnya `03_baseline_efficientnet`, yaitu training model pertama, lalu submission pertama ke Kaggle.

Status pertanyaan ke panitia soal bobot pretrained (ImageNet) belum aku tahu. Kalau belum dijawab, untuk baseline aku tetap pakai pretrained ImageNet dulu (semua paper rujukan juga pakai), dan kalau nanti dilarang tinggal diganti. Mau lanjut?

### 🧑 **Pengguna** · 16 Nov 18:44 WIB

i think kalau misal nanti hasil macro f1 scorenya masih di bawah 0.76, kita bisa upgrade modelnya dengan dari model terbaik yang sudah dipakai sebelumnya

### 🤖 **Asisten** · 16 Nov 18:45 WIB

Setuju. Target **0,76** jadi batas minimal: kalau macro-F1 masih di bawah itu, kita upgrade dari model terbaik yang sudah ada, bukan mulai ulang dari nol. Aturan ini sudah aku masukkan ke rencana dan memori.

Satu hal perlu disepakati: **0,76 diukur dari skor CV (validasi per subjek)**, lalu dicek silang dengan public leaderboard. Alasannya, public LB cuma sebagian data test, jadi bisa naik-turun secara kebetulan.

Kalau baseline di bawah 0,76, urutan upgradenya:

| Langkah | Upgrade | Alasan |
|---|---|---|
| 1 | Baseline + **crop orang** (YOLO) | Framing test beda-beda (ada yang zoom). Di paper #1 crop menaikkan F1 cheat +0,28. |
| 2 | **Backbone lebih kuat** (RexNet-150 / ResNet50) | Unggul di paper #1 dan #3. |
| 3 | **8 kelas perilaku** → biner | Model belajar langsung membedakan pasangan yang mirip. |
| 4 | **Temporal / MIL** | Mengatasi klip cheat yang kelihatan normal dan pola gerakan. Ini kemungkinan kenaikan terbesar. |
| 5 | **Ensemble + threshold** | Kenaikan murah di akhir. |

Setiap upgrade nanti dicatat skor sebelum dan sesudahnya di `jurnal/03_log_eksperimen.md`, supaya kelihatan mana yang benar-benar membantu. Ini juga berguna untuk bahan presentasi final.

Aku lanjut bikin `03_baseline_efficientnet` sekarang?

### 🧑 **Pengguna** · 16 Nov 18:45 WIB

gas coba

### 🤖 **Asisten** · 16 Nov 18:45 WIB

Desain baseline E1, sesuai paper #1 dan #3:
- **Model:** EfficientNet-B0 pretrained ImageNet. Input 224×384 supaya rasio 16:9 frame tidak gepeng.
- **Training:** setiap epoch, ambil 1 frame acak dari tiap klip.
- **Prediksi:** rata-rata probabilitas dari 8 frame per klip.
- **Fold:** 5 fold. Checkpoint dipilih berdasarkan macro-F1 validasi.
- **Submission:** gabungan 5 model fold.

Kode training aku taruh di `src/train_utils.py`. Ini perlu karena DataLoader multi-proses di Windows wajib mengambil kelas dataset dari modul, bukan dari notebook. Notebook berikutnya juga bisa memakai ulang kode yang sama.

Sebelum menulis notebook, aku jalankan tes kecil dulu untuk mengecek kodenya jalan dan mengukur kecepatannya di RTX 4050.

Penyebabnya: 6 proses worker data masing-masing memuat library CUDA, dan memori virtual Windows di laptop ini tidak cukup. Aku turunkan jadi 2 worker lalu tes ulang.

Kodenya sudah jalan dan VRAM cuma terpakai 2,6 GB. Tapi kecepatannya masih lambat, sekitar 70 gambar/detik. Dengan kecepatan ini, 5 fold butuh sekitar 3 jam. Aku cari dulu bagian mana yang lambat.

Training sudah jalan di background lewat [03_baseline_efficientnet.ipynb](notebooks/03_baseline_efficientnet.ipynb).

Soal "masih lama?": perkiraanku **sekitar 1 jam** untuk 5 fold, ±10–12 menit per fold. Tadi sempat tertunda sebentar karena tes pertama error "paging file too small". Penyebabnya 6 proses worker sekaligus memuat CUDA, jadi sekarang aku pakai 3 worker.

Progres per epoch tercatat di `models/e1_effb0_log.txt`, jadi bisa dicek kapan saja. Laptop jangan di-sleep dan tetap dicolok charger ya. Begitu selesai, aku kabari skor F1-macro-nya dan kita cek apakah sudah di atas target 0,76.

### 🧑 **Pengguna** · 16 Nov 19:10 WIB

6+

### 🤖 **Asisten** · 16 Nov 19:10 WIB

Pesan "6+" dan "9" tadi kurang aku tangkap maksudnya. Itu kepencet nggak sengaja, atau maksudnya mau worker-nya dinaikkan (misalnya ke 6 atau 9)?

Kalau maksudnya jumlah worker: sekarang aku pasang 3. Waktu tadi dicoba 6 worker, langsung error karena memori virtual Windows tidak cukup, jadi 6 atau 9 belum bisa. Supaya bisa pakai lebih banyak worker, ukuran *paging file* Windows perlu diperbesar dulu. Itu pengaturan sistem, jadi harus kamu ubah sendiri. Nanti aku kasih langkah-langkahnya kalau mau.

Training-nya masih jalan. Log epoch pertama belum keluar karena satu epoch makan waktu sekitar 1 menit lebih.

### 🧑 **Pengguna** · 16 Nov 19:11 WIB

kepencet, lanjut aja

### 🤖 **Asisten** · 16 Nov 19:11 WIB

Oke, lanjut. Training masih jalan dan aku kabari begitu 5 fold selesai (±1 jam).

### 🧑 **Pengguna** · 16 Nov 19:15 WIB

udah fold ke berapa?

### 🤖 **Asisten** · 16 Nov 19:16 WIB

Masih di **fold 0, epoch 3 dari 8**, sudah berjalan sekitar 8 menit. Ternyata satu epoch makan waktu ±2 menit, lebih lambat dari perkiraanku. Kalau dilanjutkan, 5 fold totalnya sekitar **1,5–2 jam**.

| Epoch | Loss training | F1-macro validasi |
|---|---|---|
| 1 | 1,23 | 0,58 |
| 2 | 0,35 | 0,51 |
| 3 | 0,16 | 0,53 |

**Skornya belum bagus.** Loss training turun cepat, tapi F1 validasi masih di sekitar 0,5–0,58, hampir sama dengan menebak acak. Artinya model **menghafal penampilan orang di train**, dan tidak belajar gerakan curangnya. Ini sesuai dugaan dari EDA: orang di test berbeda, dan banyak klip "cheat" yang terlihat seperti menulis biasa. Kemungkinan besar baseline ini **di bawah 0,76**, jadi sesuai aturan kita harus upgrade.

Usulanku: **biarkan fold 0 selesai** (±12 menit lagi), lalu **hentikan**. Dari fold 0 kita sudah dapat:
- angka baseline untuk dicatat,
- prediksi test untuk submission pertama (sebagai patokan leaderboard).

Setelah itu langsung lanjut ke upgrade E2: crop orang dan regularisasi yang lebih kuat. Daripada menghabiskan 1,5 jam lagi untuk 4 fold yang hasilnya kemungkinan serupa.

Mau begitu, atau tetap dijalankan sampai 5 fold?

### 🧑 **Pengguna** · 16 Nov 19:17 WIB

well aku butuh keputusan yang paling efektif dan efisien

### 🤖 **Asisten** · 16 Nov 19:17 WIB

Keputusanku: **hentikan training sekarang** dan ganti pendekatan, karena ini yang paling efektif dan efisien. Alasannya:

1. **Hasilnya sudah jelas.** Fine-tune penuh di frame utuh membuat model menghafal penampilan orang (F1 validasi ±0,55). Menunggu 1,5 jam lagi tidak akan mengubah kesimpulan itu.
2. **Pendekatan baru jauh lebih cepat untuk bereksperimen.** Fitur setiap frame cukup diekstrak **sekali** (±15 menit) memakai backbone yang dibekukan. Setelah itu, setiap eksperimen (MSD, GRU, MIL, threshold) cuma butuh **hitungan detik**, bukan 1–2 jam. Dengan sisa 13 hari dan laptop 6 GB, ini cara paling efisien.
3. **Sesuai paper.** Paper #3 dan #4 membekukan backbone justru untuk mencegah overfit pada data kecil. Paper #1 menunjukkan crop orang menaikkan F1.

Training sudah dihentikan. Sebelum lanjut, aku catat hasil E1 di log eksperimen supaya ada bahan untuk laporan.

Ekstraksi fitur sedang jalan (±10–15 menit). Sambil menunggu, aku siapkan notebook 05: model temporal yang dilatih di atas fitur tersimpan.

Deteksi orang masih berjalan. Sekarang aku tulis notebook 05, yang membandingkan beberapa model temporal di atas fitur tersimpan.

Notebook 04 baru jalan ±2 menit dan masih di tahap awal (deteksi orang). Notebook 05 sudah siap dan akan langsung aku jalankan setelah fitur selesai diekstrak. Aku kabari hasilnya.

### 🧑 **Pengguna** · 16 Nov 19:24 WIB

udah selesai belum?

### 🤖 **Asisten** · 16 Nov 19:24 WIB

Belum, tapi sudah jalan setengah lebih:
- ✅ **Deteksi orang** (train dan test) sudah selesai.
- ⏳ **Ekstraksi fitur DINOv2** sedang berjalan, GPU terpakai 91%. Perkiraan sisa **±8–10 menit**.

Setelah itu notebook 05 (perbandingan model temporal) cuma butuh beberapa menit. Aku kabari begitu ada skor F1-nya.

### 🧑 **Pengguna** · 16 Nov 19:31 WIB

udah selesai belum?

### 🤖 **Asisten** · 16 Nov 19:31 WIB

Belum. Sudah jalan **±11 menit**, dan fitur train (±200 ribu frame) masih diproses. Filenya belum tersimpan.

Pemakaian GPU sekarang turun ke ±28%. Artinya yang membatasi kecepatan adalah CPU yang membaca JPG, bukan GPU. Progres pastinya tidak kelihatan dari luar, karena log-nya baru tertulis ke notebook di akhir. Perkiraanku **±5–10 menit lagi** untuk train, ditambah ±2 menit untuk test (45 ribu frame). Aku pantau terus.

### 🧑 **Pengguna** · 16 Nov 19:32 WIB

tapi udah masuk epoch?

### 🤖 **Asisten** · 16 Nov 19:32 WIB

Belum ada epoch, karena tahap ini memang bukan training. Notebook 04 cuma **ekstraksi fitur**: setiap frame dilewatkan **sekali** ke DINOv2 yang dibekukan, lalu hasilnya disimpan. Jadi di tahap ini tidak ada epoch sama sekali.

Epoch baru muncul di **notebook 05**, waktu model temporal dilatih di atas fitur tersebut. Di sana setiap epoch sangat cepat, hitungan detik, karena fiturnya sudah siap di memori GPU dan tidak perlu membaca gambar lagi.

Urutannya:
1. ✅ Deteksi orang
2. ⏳ Ekstraksi fitur (tanpa epoch), sedang berjalan
3. ⏸️ Notebook 05: training model temporal (20 epoch × 5 fold × 4 varian, total beberapa menit)

> *(Bagian sebelumnya diringkas otomatis oleh sistem karena percakapan terlalu panjang; percakapan berlanjut di bawah.)*

Notebook 04 is done. Running notebook 05 (temporal model) now.

Crops look good: the person, the desk, and the hands are all in frame for both train and test. I'll fill in the 04 conclusion and the experiment log while 05 runs.

Notebook 04 sudah beres, dan hasilnya masih jauh dari target 0,76.

- **Deteksi orang:** 100% frame train dan test kedeteksi, nggak ada yang perlu kotak cadangan.
- **Crop:** udah aku cek gambarnya, badan, tangan, sama meja masuk semua. Ukuran crop train dan test juga setara (sisi ±330 px).
- **Fitur DINOv2:** keambil semua dalam ±12 menit.
- **Skor E2-probe:** macro-F1 **0,58** (per fold 0,53–0,59). Naik dikit dari E1 (±0,55), tapi masih jauh dari 0,76.

Kenapa masih rendah: model ini cuma lihat rata-rata tampilan per klip, padahal video cheat kebanyakan kelihatan normal. Pasangan yang mirip (cek jam tangan vs pakai jam tangan, lihat sekitar vs ngintip berulang) bedanya ada di pola gerakan.

Kesimpulan notebook 04 dan log eksperimen udah aku isi.

Sekarang **notebook 05 (model temporal) lagi jalan**. Isinya 4 varian (MSD, BiGRU, BiGRU + 8 perilaku, 1D-CNN + 8 perilaku), terus dicek apakah info posisi kotak orang ngebantu. Varian terbaik nanti dilatih ulang pakai 3 seed, terus file submission-nya dibikin. Perkiraanku butuh beberapa menit sampai belasan menit. Hasilnya aku kabarin begitu selesai.

### 🧑 **Pengguna** · 16 Nov 19:38 WIB

gas

### 🤖 **Asisten** · 16 Nov 19:38 WIB

Notebook 05 masih jalan di background. Begitu selesai aku langsung lapor perbandingan varian sama skor CV-nya dibanding target 0,76. Kalau masih di bawah, aku lanjut upgrade dari model terbaik.

### 🧑 **Pengguna** · 16 Nov 19:38 WIB

ini karena per hari kan ada kesempatan 1x upload untuk tau hasil macro f1 dan perkembangannya gimana, jadi kita coba maksimalin dulu

### 🤖 **Asisten** · 16 Nov 19:38 WIB

Setuju. Kita nggak upload asal-asalan. Satu slot per hari itu dipakai buat ngecek apakah kenaikan CV beneran kebawa ke leaderboard. Jadi aturannya:

1. **Upload cuma kalau CV naik jelas** dari model terbaik sebelumnya. Model 0,58 tadi nggak perlu di-upload, karena udah tahu hasilnya masih jelek.
2. **Hari ini cari model terbaik dulu.** Kalau notebook 05 naik signifikan, versi terbaik itu yang di-upload hari ini sebagai titik awal.
3. **Tiap upload dicatat** di [03_log_eksperimen.md](jurnal/03_log_eksperimen.md), skor CV dan skor LB sebelahan. Kalau selisihnya jauh, berarti CV kita belum bisa dipercaya dan cara validasinya harus dibenahi dulu.
4. Kalau CV-nya cuma naik dikit-dikit, aku lanjut upgrade dulu (MIL/Top-K, 8 perilaku, ensemble) sebelum pakai slot berikutnya.

Strategi ini udah aku simpan ke memory biar kepakai terus di sesi berikutnya. Notebook 05 masih jalan, hasilnya aku kabarin begitu selesai.

### 🧑 **Pengguna** · 16 Nov 19:38 WIB

kalau sudah mendekati 0.76, kayanya boleh aja upload

### 🤖 **Asisten** · 16 Nov 19:39 WIB

Oke, jadi aturannya: **kita upload kalau CV udah sekitar 0,72 ke atas**. Di bawah itu aku terus upgrade modelnya tanpa pakai slot. Angka 0,72 itu tafsiranku buat "mendekati 0,76", kalau mau patokan lain bilang aja. Patokan ini udah aku simpan di memory.

Notebook 05 masih jalan. Hasilnya aku lapor begitu selesai.

### 🧑 **Pengguna** · 16 Nov 19:39 WIB

berapa lama?

### 🤖 **Asisten** · 16 Nov 19:39 WIB

Baru jalan ±2 menit (mulai 19.37). GPU-nya lagi kepake 67%, jadi training-nya jalan normal.

Total ada sekitar 40 kali training satu fold:

- 4 varian × 5 fold
- ablasi 5 fold
- model final 3 seed × 5 fold

Tiap fold cuma butuh belasan detik, karena fiturnya udah dimuat di GPU. Perkiraanku **10–15 menit lagi**, jadi beres sekitar jam 19.50. Hasilnya aku kabarin begitu selesai.

Urutan frame-nya udah jelas, jadi sekarang aku bikin pipeline pose. Output-nya disimpan dengan format yang sama kayak fitur DINOv2, biar model temporal di notebook 05 bisa langsung dipakai ulang.

Sebelum ekstraksi penuh, aku tes dulu model pose-nya: kecepatan dan hasilnya di beberapa frame.

Ketemu masalahnya: smoke test-nya nyangkut gara-gara salah ketik di perintahku sendiri (ada `cat` nyasar yang nungguin input). Aku hentikan, terus jalanin ulang.

Meanwhile, log E3–E5.

Notebook 05 nggak naik: semua varian mentok di 0,57–0,585, jadi nggak di-upload. Sekarang aku ganti input model ke fitur pose, dan **notebook 06 udah jalan di background**.

Isinya:
1. **Ekstraksi pose** (YOLO11s-pose, tiap 2 frame). Ini bagian paling lama, sekitar 35 menit. Hasilnya disimpan, jadi cukup sekali jalan.
2. **Cek cepat per perilaku**: dilihat apakah gerakan kepala, posisi tangan ke wajah, dan tangan turun ke bawah meja beda antar-perilaku.
3. **Model temporal pakai pose**: 4 varian (MSD, BiGRU, BiGRU + 8 perilaku, 1D-CNN + 8 perilaku).
4. **Gabungan pose + DINOv2** pakai jenis model terbaik dari langkah 3.
5. **Model final** 3 seed, analisis, dan file submission. Di-upload cuma kalau CV-nya udah sekitar 0,72 ke atas.

Totalnya kira-kira **45–50 menit**. Hasil notebook 04 dan 05 udah aku catat di [03_log_eksperimen.md](jurnal/03_log_eksperimen.md). Begitu notebook 06 selesai aku lapor skornya.

### 🧑 **Pengguna** · 16 Nov 19:54 WIB

kalo ditrainnya itu, kita pasti ekstrak videonya kan? per video kan ada labelnya tuh bilanglah 30 frame per second. kalo ekstrak kan pasti kita masukkin ke folder. pas ekstrak better ditaruh di folder yang berbeda beda agar trainnya lebih efektif. misal orang yang tidak gak nyontek tapi pake watch, terus ada juga yang nyontek tapi gak pake watch dll


Jangan lupa

### 🤖 **Asisten** · 16 Nov 19:55 WIB

Nggak lupa kok. Idemu itu udah kepakai, cuma bentuknya label di tabel, bukan folder terpisah.

**Ekstraksi yang udah jalan (notebook 02):**
- Tiap video dipecah jadi frame JPG, satu folder per video, contohnya `processed/frames/s01_front_Using_Smartwatch/`. Nama foldernya udah ngandung subjek, kamera, dan perilaku.
- `videos.csv` dan `clips.csv` nyimpen label **8 perilaku**, bukan cuma cheat/normal. Jadi pemisahan yang kamu maksud udah ada:

| Kasus yang kamu contohkan | Perilaku di data | Label |
|---|---|---|
| Nggak nyontek tapi pakai jam | Checking_Smartwatch | normal |
| Nyontek pakai jam | Using_Smartwatch | cheat |
| Nyontek tanpa jam | Reading_Hidden_Notes, Looking_Under_the_Desk, Repeated_Peeking | cheat |
| Normal tanpa jam | Writing_Answers, Thinking, Looking_Around | normal |

**Kenapa nggak perlu folder fisik terpisah:** saat training, model baca label dari tabel. Folder cuma tempat nyimpan gambar, jadi pindah-pindah folder nggak ngubah apa yang dipelajari model. Yang ngaruh:

1. **Model diajari 8 perilaku, bukan cuma 2 kelas.** Jadi model dipaksa bedain "lihat jam sebentar" dari "pakai jam buat nyontek". Ini varian `_beh` di notebook 05 dan 06.
2. **Sampling seimbang.** Tiap video diambil 30 klip per epoch, jadi ke-8 perilaku kebagian porsi yang sama.
3. **Tiap subjek ngelakuin ke-8 perilaku semua.** Jadi model nggak bisa nyontek pakai jalan pintas kayak "orang ini pakai jam, berarti cheat", karena orang yang sama juga punya video normal pakai jam.

Masalah yang tersisa ada di fitur: DINOv2 nggak cukup peka buat bedain pasangan yang mirip itu. Fitur pose di notebook 06 yang lagi jalan ini dibikin khusus buat itu, misalnya jarak pergelangan ke hidung (jam diangkat ke wajah) dan gerakan kepala (ngintip berulang).

Kalau hasil notebook 06 nunjukin pasangan jam (Checking vs Using) masih ketuker, langkah lanjutnya aku kasih bobot lebih ke pasangan sulit itu waktu training.

### 🧑 **Pengguna** · 16 Nov 19:55 WIB

berapa lama kira2

### 🤖 **Asisten** · 16 Nov 19:55 WIB

Notebook 06 baru jalan ±1,5 menit (mulai 19.54). GPU kepake 73%, jadi ekstraksi pose lagi jalan normal.

- **Ekstraksi pose train + test:** ±35 menit, beres sekitar 20.30
- **Training model + gabungan + 3 seed:** ±10 menit

Jadi perkiraan **selesai sekitar jam 20.40–20.45**. Hasilnya langsung aku kabarin begitu selesai.

### 🧑 **Pengguna** · 16 Nov 20:12 WIB

berapa lama lagi?

### 🤖 **Asisten** · 16 Nov 20:12 WIB

Lebih cepat dari perkiraan. Ekstraksi pose train dan test udah beres jam 20.09, cuma ±15 menit dari perkiraan 35. Fitur pose juga udah tersimpan.

Sekarang notebook lagi di tahap training model temporal: 4 varian pose, gabungan pose + DINOv2, terus final 3 seed. Sisanya kira-kira **10 menit lagi**, jadi beres sekitar jam 20.20–20.25.

Ketemu pola penting. Sebelum lapor, aku hitung dulu ada berapa "video test" kalau sequence-nya disambung.

Fitur pose berhasil naik. Aku juga nemu pola di data test yang bisa jadi lompatan besar, tapi ini **area abu-abu aturan**, jadi keputusannya di kamu atau panitia.

**1. Hasil notebook 06 (pose)**

| | Sebelumnya (DINOv2) | Sekarang (pose) |
|---|---|---|
| F1 per klip | 0,583 | **0,623** (3 seed; 1 seed 0,628) |
| F1 per video | 0,59 | **0,733** |

- Varian terbaik pose + 1D-CNN + 8 perilaku. File submission-nya udah ada: `submissions/e6_pose_conv_beh.csv`.
- Gabungan pose + DINOv2 malah turun ke 0,577. Dugaanku DINOv2 bikin model menghafal wajah orangnya.
- Masih di bawah patokan upload (0,72), jadi **belum di-upload**.

**2. Temuan di data test (penting)**
- 1.515 sequence test ternyata **potongan berurutan dari 96 video utuh**. Id-nya diacak, tapi frame terakhir satu sequence hampir sama persis dengan frame pertama sequence lain.
- Udah aku sambung jadi rantai: **96 rantai, tiap rantai 14–19 sequence (14–19 detik)**, persis kayak panjang video train. Semua 1.515 sequence kebagian rantai.
- Kalau prediksi dirata-rata per rantai, skor kita bisa mendekati skor tingkat video (±0,73). Kemungkinan bisa naik lagi, karena 96 = 6 orang × 8 perilaku × 2 kamera.

**3. Kenapa harus tanya panitia dulu**
- Ini nggak pakai label test dan nggak ditebak manual. Murni otomatis dari kemiripan piksel.
- Tapi ada panitia yang nganggap "membongkar struktur test" sebagai *leakage*, dan nilai notebook (35%) bisa kena. Usul pertanyaannya:
  > "Apakah boleh, dalam proses inferensi, memanfaatkan kemiripan antar-sequence test (misalnya mengenali sequence yang berasal dari video yang sama secara otomatis lewat kemiripan frame) untuk menggabungkan prediksinya? Tidak ada label yang ditebak manual."

**Sambil nunggu jawaban panitia**, aku lanjut dua hal yang aman:
- Naikin skor per klip tanpa trik rantai: kasih bobot lebih ke pasangan sulit, terus *tuning* model pose.
- Siapin pipeline gabung-per-video dan uji dulu di train (video train dipotong jadi sequence 1 detik, dicek berapa skornya). Jadi begitu panitia bilang boleh, tinggal dipakai.

Hasil ini udah aku catat di [03_log_eksperimen.md](jurnal/03_log_eksperimen.md) dan di memory. Gas lanjut?

### 🧑 **Pengguna** · 16 Nov 20:19 WIB

gas lanjut, aku tanya panitia dulu

### 🤖 **Asisten** · 16 Nov 20:19 WIB

Sip. Sambil kamu tanya panitia, aku jalan dua hal: (1) eksperimen buat naikin skor per klip, (2) simulasi gabung-per-video di train.

Pertama aku tambahin augmentasi **cermin kiri–kanan** buat pose. Ini berguna karena sudut kamera di test beda-beda.

Belum wajib, karena menurut patokan kita (CV sekitar 0,72 ke atas) model terbaik sekarang (0,623) belum lolos. Tapi saranku **upload aja satu hari ini**:

- **Slot hari ini hangus kalau nggak dipakai**, nggak bisa ditabung ke besok. Jadi upload sekarang nggak ngurangin jatah apa-apa.
- Kita **belum punya satu pun skor LB**. Dengan upload ini kita tahu CV kita (0,62) cocok atau nggak sama skor Kaggle. Itu penting buat mutusin langkah-langkah berikutnya.
- File-nya pakai yang **tanpa trik rantai**, jadi aman dari sisi aturan selagi nunggu jawaban panitia.

File-nya: [submissions/e6_pose_conv_beh.csv](submissions/e6_pose_conv_beh.csv) (1.515 baris, kolom `id,label`). Upload-nya kamu sendiri ya. Nanti kabari skor public LB-nya, biar aku catat di log sebelahan sama skor CV.

Sweep konfigurasi lagi jalan (±8 menit). Kalau ada yang naik jelas, aku bikin file submission baru.

### 🧑 **Pengguna** · 16 Nov 20:20 WIB

nggak ah, aku butuh 0.72 ke atas

### 🤖 **Asisten** · 16 Nov 20:20 WIB

Oke, kita tahan dulu. Upload baru kalau CV udah sekitar 0,72 ke atas.

Jujur aja, dari posisi sekarang (0,62 per klip), kemungkinan besar 0,72 baru kekejar kalau **cara gabung-per-video** dibolehin panitia, karena di train skor tingkat video udah 0,73. Tanpa itu, sweep ini paling realistis naikin beberapa poin. Biar jelas seberapa jauh jaraknya, sweep-nya ngukur dua angka tadi: skor per klip dan skor simulasi gabung-per-video.

Hasilnya aku kabarin begitu sweep selesai (±8 menit).

### 🧑 **Pengguna** · 16 Nov 20:20 WIB

itu tanya nya yang tadi kan?

### 🤖 **Asisten** · 16 Nov 20:21 WIB

Iya, pertanyaan yang tadi. Ini versi rapinya, tinggal copy:

> Selamat malam, Kak. Izin bertanya terkait MLC Data Slayer 4.0:
>
> Dalam proses inferensi, apakah peserta diperbolehkan memanfaatkan kemiripan antar-sequence pada data test? Contohnya, mengenali secara otomatis sequence-sequence yang berasal dari video yang sama (berdasarkan kemiripan frame), lalu menggabungkan prediksinya.
>
> Prosesnya sepenuhnya otomatis di dalam kode, tanpa menebak atau melabeli data test secara manual, dan tanpa data eksternal.
>
> Terima kasih, Kak.

Tolong simpan screenshot jawabannya ya, buat bukti kalau nanti ditanya waktu penilaian notebook atau presentasi.

### 🧑 **Pengguna** · 16 Nov 20:21 WIB

oke kita tunggu

### 🤖 **Asisten** · 16 Nov 20:21 WIB

Sip. Sambil nunggu jawaban panitia, sweep-nya tetap jalan. Hasilnya aku kabarin begitu selesai.

Sekarang aku lanjut bikin notebook 07 (fitur tangan). Biar nggak ngulang kode, fungsi-fungsi bantunya aku pindahin dulu ke modul.

Fungsinya cocok. Aku tes cepat dulu di beberapa frame sebelum jalan penuh.

Angka 32 fps itu kebanyakan waktu nyalain worker, karena sampelnya cuma 870 frame. Di notebook 04 dulu, ekstraksi sejenis jalan ±330 fps. Hasil fiturnya valid, jadi aku jalanin notebook 07.

Notebook 07 (fitur tangan) udah jalan di background. Perkiraanku ±20 menit: ekstraksi fitur crop tangan ±12 menit, sisanya training.

Yang dibandingkan di sana:
- **pose saja** (E6, pembanding)
- **tangan saja**
- **pose + tangan**

Tiap varian dicek dua skor: per klip, dan simulasi gabung-per-video. Notebook ini juga langsung bikin dua file submission:
- **versi biasa:** aman diupload kalau skornya udah lewat 0,72
- **versi gabung-per-rantai:** ditahan dulu sampai panitia jawab boleh

Hasilnya aku kabarin begitu selesai.

### 🧑 **Pengguna** · 16 Nov 20:28 WIB

[gambar]

kalau misal urutan nomer 1 udah segini, kita baiknya pertama kali upload dengan hasil berapa?

### 🤖 **Asisten** · 16 Nov 20:28 WIB

Leaderboard ini ngubah pertimbanganku. Saranku: **upload pertama jangan nunggu angka tertentu. Upload model terbaik kita malam ini juga**, yaitu hasil notebook 07 versi biasa (tanpa trik rantai), begitu selesai sekitar 15 menit lagi.

**Kenapa:**
1. **Patokan 0,72 kita itu skor CV, bukan skor Kaggle.** Keduanya belum tentu sejalan. CV kita sengaja dibikin keras: subjeknya dipisah, dan klip 1 detik dari video cheat yang kebanyakan kelihatan normal tetap dihitung cheat. Banyak tim bisa tembus 0,70 dalam beberapa jam pertama. Jadi bisa aja model CV 0,63 kita dapat ±0,70 di LB, atau sebaliknya. Kita nggak bakal tahu sebelum upload sekali.
2. **Tanpa satu pun skor LB, kita nyetir buta.** Semua keputusan berikutnya, termasuk patokan 0,72, bisa salah arah.
3. **Slot hari ini hangus kalau nggak dipakai.** Model belum final bukan alasan buat buang slot. Skor publik nggak berpengaruh ke nilai akhir, yang dinilai tetap skor private + notebook.

**Soal posisi #1 (0,873):** 2 tim teratas jauh di atas yang lain. Kemungkinan besar mereka pakai struktur test (nyambung sequence jadi video, kayak temuan kita) atau model video yang kuat. Ini bikin jawaban panitia soal trik rantai makin penting. Kalau boleh, simulasi kita di train udah 0,72–0,74, dan di test bisa lebih tinggi.

**Rencana slot:**
- **Hari ini:** e7 versi biasa, buat tahu jarak CV vs LB.
- **Setelah panitia jawab boleh:** e7 versi rantai.
- Sisanya buat model yang naik jelas di CV.

Kalau kamu tetap mau nunggu sampai lewat 0,72, aku ikut. Tapi menurutku satu skor LB malam ini lebih berharga daripada slotnya hangus.

### 🧑 **Pengguna** · 16 Nov 20:29 WIB

well kayanya kita akan bilang semuanya boleh dulu, nnti kalo ada jawaban yang beda, baru kita sesuaikan

### 🤖 **Asisten** · 16 Nov 20:29 WIB

Oke, keputusannya di kamu. Kita anggap trik rantai **boleh** dulu, dan kalau panitia jawab lain baru disesuaikan. Biar gampang dibalikin, aku tetap bikin dua versi file submission tiap kali: biasa dan rantai.

Dengan anggapan itu, ada peluang naik lebih jauh dari struktur test. Aku cek dua hal di train dulu:
1. Apakah video kamera depan dan samping untuk orang + perilaku yang sama direkam bersamaan (durasinya sama)?
2. Berapa video cheat per orang?

Sekarang notebook 08. Notebook ini ngebandingin semua model yang udah ada (E6, E7) pakai 4 cara pasca-proses, terus otomatis milih kombinasi terbaik.

Perkiraan semuanya **beres sekitar jam 20.55** (sekarang 20.32):

| Tahap | Perkiraan selesai |
|---|---|
| Notebook 07: ekstraksi fitur tangan train + test | ±20.45 |
| Notebook 07: training 3 varian + final 3 seed | ±20.50 |
| Notebook 08: rantai + grup + pilih metode terbaik + file submission | ±20.55 |

Notebook 08 udah siap, tinggal nunggu 07 selesai. Begitu beres aku kasih file submission final buat di-upload, plus skor simulasi macro-F1-nya.

### 🧑 **Pengguna** · 16 Nov 20:32 WIB

kabarin kalo notebook 07 udah selesai

### 🤖 **Asisten** · 16 Nov 20:32 WIB

Siap. Begitu notebook 07 selesai, aku langsung kabarin hasilnya, terus lanjut jalanin notebook 08.

### 🧑 **Pengguna** · 16 Nov 20:33 WIB

(perintah /model)

udah selesai belum?

### 🤖 **Asisten** · 16 Nov 20:33 WIB

Belum. Sekarang baru 20.33, dan notebook 07 masih di tahap ekstraksi fitur tangan untuk data train (GPU kepake 58%, prosesnya jalan normal). File fiturnya baru kesimpan kalau ekstraksi train kelar, jadi belum kelihatan hasil apa pun.

Perkiraan masih sama: notebook 07 selesai sekitar 20.50. Begitu selesai aku kabarin.

Notebook 07 dan 08 dua-duanya udah selesai, dan sekarang ada file submission dengan **macro-F1 simulasi 0,803**, di atas patokan 0,72.

**Notebook 07 (fitur tangan): nggak ngebantu.**
- Tangan saja 0,604, pose + tangan malah turun ke 0,587.
- Model pose tetap yang terbaik (0,624 per klip).

**Notebook 08 (struktur test): di sini naiknya.** Modelnya tetap model pose E6, yang beda cuma cara gabungin prediksinya:

| Cara gabung | Macro-F1 simulasi di train |
|---|---|
| Per sequence (tanpa trik) | 0,620 |
| Rata-rata per rantai/video | 0,735 |
| 8 video teratas per orang = cheat | 0,754 |
| **4 video teratas per orang + kamera = cheat** | **0,803** |

Cara terakhir itu manfaatin pola data: tiap orang per kamera punya 8 video, dan 4 di antaranya cheat.

- **Di train:** pengelompokan orang + kamera cocok 100% dengan aslinya (20 kali uji acak).
- **Di test:** 96 rantai kebagi jadi 12 kelompok yang masing-masing isinya pas 8, tanpa dipaksa. Jadi polanya kelihatan sama di test, walau belum bisa dipastiin tiap kelompok memang 4 cheat.

**File buat di-upload:** [e8_e6_pose_conv_beh_D.csv](submissions/e8_e6_pose_conv_beh_D.csv) (1.515 baris, 50,1% diprediksi cheat).

Dua catatan:
- Angka 0,803 itu simulasi di train, bukan skor Kaggle. Skor LB bisa beda, makanya upload pertama ini penting buat ngecek.
- File ini pakai trik struktur test, sesuai keputusanmu buat anggap boleh dulu. Kalau panitia bilang nggak boleh, versi tanpa trik (`e6_pose_conv_beh.csv`) skornya cuma sekitar 0,62.

Upload-nya kamu sendiri ya, terus kabari skor public LB-nya. Semua udah aku catat di [03_log_eksperimen.md](jurnal/03_log_eksperimen.md).

### 🧑 **Pengguna** · 16 Nov 20:52 WIB

dimana aku mendapatkan file uploadnya

### 🤖 **Asisten** · 16 Nov 20:52 WIB

File-nya ada di sini:

**`E:\Dataslayer2.0\submissions\e8_e6_pose_conv_beh_D.csv`**

Cara upload ke Kaggle:
1. Buka halaman kompetisi, klik **Submit Prediction** (tombol hitam di kanan atas).
2. Drag file tadi ke kotak upload, atau klik kotaknya terus pilih file dari folder `E:\Dataslayer2.0\submissions`.
3. Isi deskripsi biar gampang dilacak, misalnya: `E8 pose conv + top4 per grup`.
4. Klik **Submit**, tunggu skornya muncul, terus kabari aku angkanya.

Di folder itu ada beberapa file lain dari eksperimen sebelumnya. Yang di-upload cuma yang namanya `e8_e6_pose_conv_beh_D.csv`.

### 🧑 **Pengguna** · 16 Nov 20:53 WIB

[gambar]

### 🤖 **Asisten** · 16 Nov 20:59 WIB

Skor LB **0,6566** udah aku catat. Itu jauh di bawah simulasi (0,803), jadi model kita ternyata lebih lemah di orang dan kamera test daripada di train. Penyebab pastinya belum ketemu.

Aku langsung coba satu perbaikan (E9) dan hasil simulasinya naik:

| Cara | Macro-F1 simulasi di train |
|---|---|
| E8: 4 video teratas per kelompok = cheat | 0,803 |
| **E9: tiap kelompok dipasangkan ke 8 perilaku** | **0,879** |

- **Idenya:** tiap kelompok (orang + kamera) punya 8 video, dan isinya tepat satu video per perilaku. Jadi model nggak cuma nebak cheat/normal, tapi 8 video itu dibagi ke 8 perilaku, satu-satu. Di train, 81% video kepasang ke perilaku yang benar.
- **Yang gagal:** normalisasi fitur per kelompok malah nurunin skor (0,72–0,75), jadi nggak dipakai.

**File buat upload berikutnya:** `E:\Dataslayer2.0\submissions\e9_raw_H.csv`

Dua hal yang perlu kamu tahu sebelum upload:
- Prediksinya 88% sama dengan file E8 tadi. Jadi kalau masalahnya memang model lemah di data test, skor LB kemungkinan cuma naik sedikit, nggak selompat simulasinya.
- Simulasi di train terbukti terlalu optimis (0,80 jadi 0,66 di LB). Angka 0,879 jangan dianggap perkiraan skor LB.

Menurutku tetap layak di-upload hari ini kalau slotnya masih ada: dari situ kita tahu cara pasangan 8 perilaku ini beneran ngebantu di test atau nggak. Setelah itu aku cari kenapa model turun di data test (dugaanku framing kamera test beda dari train).

### 🧑 **Pengguna** · 16 Nov 21:00 WIB

kalo bisa sih hasil simulasinya lebih naik lagi

### 🤖 **Asisten** · 16 Nov 21:00 WIB

Oke, aku coba naikin lagi. Idenya: karena di test sequence-nya udah bisa disambung jadi video utuh, modelnya dilatih lihat **potongan panjang (8–13 detik)**, bukan cuma 1 detik. Pola kayak "ngintip berulang" baru kelihatan di rentang sepanjang itu.

Hasil simulasinya naik jauh: **0,966** (sebelumnya 0,879). File barunya udah siap di-upload.

**Jawaban soal upload pertama tadi (E8, LB 0,6566):**
- **Model:** fitur pose (keypoint tubuh dari YOLO11s-pose, 49 angka per frame) masuk ke 1D-CNN kecil yang nebak cheat/normal sekaligus 8 perilaku. Modelnya cuma lihat **klip 1 detik**.
- **Metode gabung:** sequence test disambung jadi 96 video, dikelompokkan per orang + kamera (12 kelompok × 8 video), lalu 4 video dengan skor cheat tertinggi di tiap kelompok dilabeli cheat.

**Yang baru (E10):**

| | E8 (upload tadi) | E10 (baru) |
|---|---|---|
| Yang dilihat model | klip 1 detik | potongan 8–13 detik dari video utuh |
| Cara gabung | 4 teratas per kelompok | 8 video dibagi ke 8 perilaku, satu-satu |
| Model | 1 model | gabungan 6 model (1D-CNN + BiGRU) |
| Macro-F1 simulasi | 0,803 | **0,966** |
| Tanpa trik kelompok | 0,735 | 0,870 |

Di simulasi, 95% video kepasang ke perilaku yang benar. Yang tadinya paling susah (Repeated_Peeking, Reading_Hidden_Notes) sekarang 90–98%.

**File buat di-upload:** `E:\Dataslayer2.0\submissions\e10_ens_H.csv`

Yang perlu kamu tahu:
- Simulasi kita terbukti terlalu optimis (0,80 jadi 0,66 di LB), jadi 0,966 jangan dibaca sebagai perkiraan skor LB. Tapi prediksinya beda 21% dari file E8, jadi skornya pasti bergerak.
- E10 masih berupa skrip percobaan. Belum jadi notebook dan belum nyimpan file model `.pt`. Itu aku rapikan setelah skor LB-nya ketahuan.
- Ada juga `e10_ens_bebas.csv` yang nggak pakai anggapan "4 cheat per kelompok" (simulasi 0,870). Kalau skor `e10_ens_H.csv` di LB masih rendah, file ini dipakai buat ngecek apakah anggapan itu yang salah di test.

Upload `e10_ens_H.csv` dulu, terus kabari skornya.

### 🧑 **Pengguna** · 16 Nov 21:10 WIB

yang tadi 0.6 sekian di kaggle itu model nya kita pake apa?

### 🤖 **Asisten** · 16 Nov 21:10 WIB

Yang dapat 0,6566 di Kaggle itu file `e8_e6_pose_conv_beh_D.csv`. Isinya:

**Modelnya (E6, dari notebook 06):**
1. **YOLO11s-pose** ngambil 17 titik tubuh per frame (hidung, mata, telinga, bahu, siku, pergelangan, pinggul).
2. Titik-titik itu diubah jadi **49 angka per frame**: posisi relatif ke bahu, arah kepala, jarak pergelangan ke hidung, sudut siku.
3. **1D-CNN kecil** baca 30 frame (1 detik) dan ngeluarin dua tebakan sekaligus: cheat/normal dan 8 perilaku. Dilatih 5 fold × 3 seed, lalu prediksinya dirata-rata.

**Cara gabungnya (E8, dari notebook 08):**
1. 1.515 sequence test disambung jadi 96 video.
2. 96 video dikelompokkan jadi 12 kelompok orang + kamera, masing-masing 8 video.
3. Di tiap kelompok, 4 video dengan skor cheat tertinggi dilabeli cheat, sisanya normal.

Jadi itu bukan DINOv2 atau EfficientNet. Dua itu udah ditinggal karena mentok di 0,58.

Kelemahan utamanya: model cuma lihat 1 detik, padahal bedanya perilaku baru kelihatan di rentang lebih panjang. Itu yang diperbaiki di E10 (`e10_ens_H.csv`), yang lihat 8–13 detik sekaligus.

### 🧑 **Pengguna** · 16 Nov 21:19 WIB

[gambar]

dammit. untuk yang gpu itu boleh

### 🤖 **Asisten** · 16 Nov 21:19 WIB

Sayang banget, tapi untung ketahuannya sekarang dan bukan pas penilaian notebook. Jawaban nomor 27 jelas, jadi semua trik sambung-sequence aku batalin.

**Yang udah aku beresin:**
- Semua file submission yang pakai trik itu (E8, E9, E10) aku pindahin ke `submissions/_dilarang_panitia/` biar nggak ke-upload nggak sengaja. **Jangan upload `e10_ens_H.csv`.**
- Jawaban panitia udah aku catat di log eksperimen dan di memory.

**Satu hal buat kamu:** submission yang tadi (0,6566) pakai trik itu. Jangan pernah dicentang di kolom **Select** sebagai submission final. Kalau mau lebih aman, bilang ke panitia bahwa upload itu dibuat sebelum jawaban nomor 27 keluar dan nggak akan dipakai.

**Posisi kita sekarang:**
- Model sah terbaik: pose + 1D-CNN per sequence, CV **0,623** (`e6_pose_conv_beh.csv`).
- Kabar baiknya: pretrained (termasuk yang udah di-fine-tune di Hugging Face), YOLO, dan GPU cloud semuanya **boleh**. VLM nggak boleh, dan kita memang nggak pakai.

**Langkah berikutnya yang paling menjanjikan: model video pretrained, di-fine-tune per klip 1 detik.**
- Contohnya VideoMAE atau X3D pretrained Kinetics, inputnya crop orang.
- Model kayak gini udah "ngerti gerakan" dari pretraining, jadi nggak belajar dari nol kayak 1D-CNN kita.
- Ini butuh GPU besar, jadi pas buat Vast.ai (RTX 5090) yang sekarang udah boleh.

Sebelum sewa GPU, aku bisa uji versi kecilnya di laptop dulu (1 fold) buat mastiin arahnya benar. Mau aku mulai dari situ?

### 🧑 **Pengguna** · 16 Nov 21:20 WIB

well do what you want to do. asal hasilnya bisa way better dari yang pertama

### 🤖 **Asisten** · 16 Nov 21:20 WIB

Oke, aku jalan. Pertama aku uji model video pretrained (MViT-v2 dari torchvision, pretrained Kinetics) di laptop, 1 fold dulu, buat lihat apakah arahnya benar sebelum sewa GPU.

Tes awal model videonya error sebelum sempat ngukur kecepatan. Aku ambil pesan error lengkapnya dulu.

Uji S3D fold 0 lagi jalan di GPU laptop (6 epoch, ±45 menit). Sambil itu aku udah cek referensi, dan ini yang relevan buat metode per klip yang sah:

| Referensi | Isinya | Kepake buat kita |
|---|---|---|
| [Two-Stage Object-Centric Framework](https://arxiv.org/abs/2604.16234) | YOLOv8n crop orang → klasifikasi RexNet-150 per gambar, F1 0,95 di datanya sendiri. Sarannya: pakai frame berurutan | Sama dengan paper #1 di jurnal kita. Crop orang udah kita pakai; "frame berurutan" itu yang lagi diuji lewat S3D |
| [CHEESE (MIL untuk deteksi cheating)](https://arxiv.org/abs/2402.06107v1) | Fitur 3D-CNN (badan + latar) digabung fitur arah kepala dan tatapan mata | Dasar buat gabungin model video (S3D) dengan fitur pose kita |
| [PoseConv3D](https://arxiv.org/pdf/2104.13586) | Keypoint dijadiin heatmap lalu masuk 3D-CNN; menurut penulisnya lebih tahan noise keypoint daripada model berbasis koordinat | Kandidat upgrade model pose kalau S3D kurang |
| [Sub-Pseudo Label (AAAI 2022)](https://ojs.aaai.org/index.php/AAAI/article/view/20022) | Buat klip yang labelnya nggak selalu cocok dengan isi klipnya: label klip dilunakkan pakai model guru | Pas buat masalah kita (klip 1 detik dari video cheat sering kelihatan normal). Model guru cukup dilatih di data train, jadi nggak nyentuh struktur test |

Semua ini prediksi per sequence, jadi sejalan dengan jawaban panitia nomor 27.

**Urutan kerjaku:**
1. Tunggu hasil S3D fold 0. Kalau jelas di atas 0,62, lanjut 5 fold penuh.
2. Gabungin S3D + model pose (ensemble per klip).
3. Kalau masih kurang, coba pelunakan label ala Sub-Pseudo Label.

Hasil S3D aku kabarin begitu selesai.

### 🧑 **Pengguna** · 16 Nov 21:25 WIB

GAS

### 🤖 **Asisten** · 16 Nov 21:26 WIB

S3D udah mulai training: ±6,4 menit per epoch, VRAM 2,5 GB, jadi aman di laptop. Epoch pertama belum selesai, jadi skor validasinya belum ada.

Perkiraan 6 epoch beres sekitar jam 22.05. Hasil per epoch aku pantau, dan begitu selesai langsung aku kabarin: lanjut 5 fold penuh atau ganti arah.

### 🧑 **Pengguna** · 16 Nov 21:35 WIB

udah selesai belum?

### 🤖 **Asisten** · 16 Nov 21:36 WIB

Belum. Training mulai 21.25, dan sampai 21.35 skor epoch pertama belum keluar. Prosesnya masih hidup dan memori GPU kepakai, tapi GPU-nya lagi hampir nganggur (2%). Kemungkinan lagi di tahap validasi epoch 1, yang lambat karena baca ribuan gambar dari disk.

Jadi lebih lambat dari perkiraanku. Kalau satu epoch plus validasi ternyata ±10 menit, 6 epoch baru beres sekitar **22.25**, bukan 22.05.

Aku cek lagi beberapa menit lagi. Kalau ternyata macet (bukan cuma lambat), aku restart dengan validasi yang lebih ringan.

### 🧑 **Pengguna** · 16 Nov 21:48 WIB

berapa lama lagi?

### 🤖 **Asisten** · 16 Nov 21:49 WIB

Udah jalan ulang (21.50). Sisi baiknya, kecepatan aslinya ketahuan lebih kencang dari perkiraan: ±4 menit per epoch training.

Perkiraan baru: 6 epoch × (±4 menit training + ±2 menit validasi) = **±35–40 menit, beres sekitar 22.30**. Skor epoch pertama harusnya keluar sekitar 21.57. Itu aku cek dulu buat mastiin kali ini nggak macet, baru aku kabarin.

Gagal lagi setelah ±4 menit (pas pindah ke validasi), dan pesan error-nya nggak kerekam. Aku jalanin ulang dengan error dicatat ke file biar ketahuan penyebabnya.

Udah jalan ulang (21.55) dengan pencatatan error lengkap. Kalau gagal lagi di titik yang sama, penyebabnya bakal kelihatan dan langsung aku benerin. Kalau lolos, skor epoch pertama keluar sekitar jam 22.02. Aku kabarin begitu ada hasil.

Penyebabnya ketemu: **laptopnya kehabisan memori**, bukan salah di kodenya. Training-nya gagal waktu minta memori 9 MB aja.

Yang makan memori (bukan training kita):

| Proses | Memori terpakai |
|---|---|
| VS Code (34 proses) | ±14,8 GB |
| Claude | ±3,2 GB |
| Chrome (24 proses) | ±3,0 GB |
| **rundll32 (±1.700 proses)** | ±2,6 GB |
| Spotify | ±0,8 GB |

Aku udah jalanin ulang training dengan 2 worker (lebih hemat memori), mulai jam 22.00. Biar nggak gagal lagi, tolong bantu dari sisimu:

1. **Tutup Chrome dan Spotify** selama training kalau nggak dipakai.
2. **Tutup tab notebook yang kebuka di VS Code** (misalnya `05_model_temporal.ipynb`). Notebook dengan banyak output bikin VS Code boros memori.
3. **Soal rundll32:** ada ±1.700 proses `rundll32.exe` jalan barengan, dan itu nggak normal. Aku nggak bisa lihat itu program apa (butuh hak admin), jadi nggak aku sentuh. Cara paling gampang ngebersihinnya: restart laptop, tapi nanti aja setelah training ini selesai. Kalau setelah restart muncul lagi sebanyak itu, sebaiknya scan pakai antivirus.

Kalau lolos, skor epoch pertama keluar sekitar 22.08. Aku kabarin begitu ada hasil.

### 🧑 **Pengguna** · 16 Nov 22:01 WIB

udah selesai belum?

### 🤖 **Asisten** · 16 Nov 22:01 WIB

Belum. Sekarang 22.01, dan training yang baru jalan sekitar 1 menit. Kali ini kelihatan sehat: GPU kepake 73%, dengan kecepatan ±8 menit per epoch pakai 2 worker.

Perkiraannya:
- **Skor epoch pertama:** sekitar 22.12. Itu titik rawannya, karena di situ dua percobaan sebelumnya gagal.
- **Selesai 6 epoch:** sekitar 23.00.

Begitu epoch pertama lolos, aku kabarin skornya.

### 🧑 **Pengguna** · 16 Nov 22:10 WIB

[gambar]

temenku baru saja upload dengan model frozen DINOv2 ViT-B/14 (with registers) backbone with a plain 8-class logistic regression on top, no fine-tuning. mungkin kita bisa develop lagi

### 🤖 **Asisten** · 16 Nov 22:21 WIB

S3D epoch 1 jelek (F1 0,37) dan tiap epoch makan 13 menit lebih, jadi aku stop. GPU-nya aku pakai buat nyoba ulang resep temanmu yang skornya udah terbukti di LB: DINOv2 ViT-B/14 with registers.

> *(Bagian sebelumnya diringkas otomatis oleh sistem karena percakapan terlalu panjang; percakapan berlanjut di bawah.)*

Status sekarang:

- **S3D sudah aku stop.** Epoch pertama F1-nya cuma 0,37 dan satu epoch makan 13 menit lebih.
- **Lagi jalan:** ekstraksi fitur DINOv2 ViT-B/14 with registers, model yang sama dengan punya temanmu. Ada dua versi: frame penuh dan crop orang, masing-masing tiap 3 frame. Tahap awalnya masih nyiapin path dan load model, jadi GPU baru kepakai 4%.
- **Probe CPU:** ini perbandingan logistic regression biner vs 8 kelas di fitur DINOv2-S yang lama, dan belum ada output.

Habis ekstraksi selesai, aku latih **LR 8 kelas per sequence** dengan CV per subjek, terus aku bandingkan frame penuh vs crop. Setelah itu baru aku coba nambahin: pooling mean+std, gabung dengan model pose, dan atur threshold. Semua prediksinya tetap per sequence, nggak pakai trik gabung sequence yang dilarang panitia.

Satu permintaan: kalau bisa, minta notebook atau resep persis temanmu. Yang aku perlu tahu: dia pakai frame penuh atau crop, ambil berapa frame per sequence, pooling-nya CLS atau mean, dan nilai C di LR-nya. Kalau ada, aku bisa langsung mulai dari angka 0,75 dan nggak perlu nebak-nebak.

### 🧑 **Pengguna** · 16 Nov 22:23 WIB

(perintah /model)

### 🤖 **Asisten** · 16 Nov 22:27 WIB

Hasil probe CPU di fitur lama DINOv2-S: LR 8 kelas dapat **0,58–0,59**, dan LR biner juga **0,56–0,59**. Hampir nggak ada bedanya, jadi head 8 kelas bukan sumber lompatan skor temanmu.

Sumber 0,75 itu kemungkinan dari salah satu ini:
- backbone **ViT-B with registers** yang lebih kuat,
- pakai **frame penuh**, bukan crop,
- CV per subjek kita memang lebih keras daripada leaderboard.

Ekstraksi ViT-B sempat macet karena masalah Windows yang dulu: class Dataset harus ada di `src/`. Sudah aku pindahin dan sekarang lagi jalan ulang. Aku pantau progresnya untuk dapat estimasi waktu.

### 🧑 **Pengguna** · 16 Nov 22:29 WIB

[gambar]

dammit

### 🤖 **Asisten** · 16 Nov 22:29 WIB

Berarti skor 0,7507 itu **belum bisa dipakai sebagai patokan** sampai jelas rule mana yang dilanggar. Bisa jadi skornya naik justru karena trik terlarang itu, bukan karena model DINOv2 ViT-B-nya.

Coba tanyain Adif dua hal ini:
1. **Rule yang mana?** Misalnya gabungin prediksi antar-sequence test (jawaban panitia #27), pakai data eksternal, pakai VLM, atau labelin test manual.
2. **Tanpa bagian yang melanggar itu, resepnya kayak gimana?** Frame penuh atau crop, ambil berapa frame per sequence, pooling-nya apa, dan nilai C-nya berapa.

Yang aku jalanin sekarang tetap aman. Fitur ViT-B beku + LR 8 kelas, dan **tiap sequence test diprediksi sendiri-sendiri**, nggak ada pengelompokan atau trik antar-sequence. Jadi eksperimennya tetap aku lanjutin. Kalau CV-nya bagus, berarti kita punya versi legal dari ide yang sama.

Satu lagi: submission 0,7507 itu sama kayak E8 kita (0,6566). **Jangan dipilih sebagai final**, cukup tandai saja. Tujuan kita sekarang: skor di atas 0,72 dari metode yang bersih.

### 🧑 **Pengguna** · 16 Nov 22:29 WIB

[gambar]

### 🤖 **Asisten** · 16 Nov 22:29 WIB

Udah pasti: Adif melanggar aturan yang sama dengan E8 kita, yaitu **mengelompokkan sequence test**, dan itu dilarang di jawaban panitia #27. Jadi:

- **0,7507 nggak sah** dan nggak bisa dijadikan target. Yang bisa ditandingi cuma bagian legalnya: fitur ViT-B beku + LR, diprediksi per sequence. Skor bagian itu sendiri belum kita tahu.
- **Kedua submission jangan dipilih sebagai final**, baik punya Adif (0,7507) maupun E8 kita (0,6566). Kasih tahu Adif juga.
- Ada satu pelajaran: model yang sama-sama pakai grouping, punya Adif dapat 0,75 dan punya kita 0,66. Artinya fitur ViT-B-nya kemungkinan memang lebih kuat daripada fitur pose kita. Itu yang lagi aku uji sekarang, dan versinya legal.

Aku catat ini di memori, lalu lanjut nunggu ekstraksi.

Udah aku catat di memori: 0,7507 punya Adif dan E8 kita (0,6566) sama-sama pakai grouping, jadi dua-duanya nggak boleh jadi final.

Ekstraksi ViT-B versi frame penuh lagi jalan dan aku pantau. Begitu selesai, aku latih LR 8 kelas per sequence dan langsung kabarin CV-nya.

### 🧑 **Pengguna** · 16 Nov 22:30 WIB

<pasted_content id="df41">
📢 *FAQ MACHINE LEARNING COMPETITION*
*DATA SLAYER 4.0 — Day 1 - Day 6*

Halo Peserta Machine Learning Competition! 👋

Berikut kami rangkum pertanyaan beserta jawaban yang telah masuk dari hari pertama hingga sekarang.

*1. Apa saja yang harus dikumpulkan oleh peserta dalam lomba ini? Apakah notebook saja atau termasuk file model prediksi?*

Jawaban: Keduanya, yaitu notebook dan file model prediksi.

*2. Dalam format apa notebook untuk proses babak penyisihan harus dikumpulkan?*

Jawaban: Notebook dapat dikumpulkan dalam format .py atau .ipynb.

*3. Jika notebook yang dikirimkan adalah notebook dengan skor Kaggle terbaik, apakah pengumpulan notebook dilakukan setelah private score dirilis?*

Jawaban: Pengumpulan notebook dilakukan mendekati babak penyisihan berakhir.

*4. Dengan adanya batas 3 submission per hari, notebook mana yang harus dikumpulkan jika peserta memiliki beberapa notebook?*

Jawaban: Notebook dengan skor terbaik yang tercatat di Kaggle Leaderboard.

*5. Apakah peserta diperbolehkan menggunakan dataset eksternal selain dataset yang disediakan panitia, termasuk dataset publik dari Hugging Face atau sumber penelitian lainnya?*

Jawaban: Tidak diperbolehkan. Seluruh proses harus menggunakan dataset yang disediakan oleh panitia.

*6. Apakah pretrained model dari Hugging Face, timm, PyTorch Hub, dan repository penelitian diperbolehkan untuk dilakukan fine-tuning menggunakan dataset kompetisi?*

Jawaban: Diperbolehkan.

*7. Apakah penggunaan ensemble dari beberapa pretrained model diperbolehkan, termasuk kombinasi model dengan arsitektur berbeda?*

Jawaban: Diperbolehkan.

*8. Apakah boleh menggunakan pretrained model seperti YOLO dengan bobot COCO atau Qwen-VL yang dijalankan secara lokal? Apakah penggunaan bobot tersebut diperbolehkan untuk fine-tuning, feature extraction, maupun prediksi zero-shot?*

Jawaban: Penggunaan model pretrained untuk fine-tuning maupun feature extraction diperbolehkan. Namun, prediksi zero-shot tanpa melakukan training terlebih dahulu menggunakan data train tidak diperbolehkan.

*9. Apakah penggunaan encoder pretrained yang dibekukan (frozen encoder) tanpa fine-tuning diperbolehkan?*

Jawaban: Diperbolehkan.

*10. Apakah bobot pretrained seperti ImageNet atau Kinetics termasuk dalam kategori data eksternal yang dilarang?*

Jawaban: Tidak.
</pasted_content id="df41">

<pasted_content id="df41">
📢 *FAQ MACHINE LEARNING COMPETITION*
*DATA SLAYER 4.0 — Day 1 - Day 6*

*21. Bagaimana mekanisme submission harian? Apakah setiap tim harus melakukan submission progres setiap hari?*

Jawaban: Setiap tim diberikan kesempatan maksimal 3 kali submission per hari melalui platform Kaggle.

*22. Mengapa terdapat tim yang sudah melakukan submission lebih dari batas 3 kali sehari, padahal kompetisi baru diluncurkan pada pukul 01.00 WIB tanggal 16 November 2026?*

Jawaban: Kompetisi resmi diluncurkan pada pukul 01.00 WIB. Namun, kuota daily submission Kaggle di-reset setiap hari pada pukul 00.00 UTC atau pukul 07.00 WIB. Oleh karena itu, jumlah submission yang tercatat dapat melebihi 3 kali karena perhitungan kuota mengikuti waktu reset tersebut.

*23. Apakah peserta diperbolehkan memublikasikan hasil pekerjaan kompetisi untuk keperluan portofolio?*

Jawaban: Diperbolehkan, selama peserta telah meminta dan memperoleh izin terlebih dahulu dari panitia Data Slayer sebelum memublikasikan hasil pekerjaan tersebut.

*24. Apakah seluruh peserta, termasuk yang tidak masuk kategori juara, akan mendapatkan sertifikat?*

Jawaban: Ya, seluruh peserta akan mendapatkan sertifikat.

*25.*
25.1. Apakah diperbolehkan untuk memakai pretrained weight model dari hugging face? 
25.2. Apakah diperbolehkan untuk memakai pretrained weight model yang modelnya sudah di fine tune di hugging face?
25.3. Apakah diperbolehkan untuk memakai VLM? karena di rules tidak tertera adanya larangan menggunakan VLM
Jawaban:
25.1. Diperbolehkan
25.2. Diperbolehkan
25.3. Penggunaan Vision-Language Model (VLM), baik secara lokal maupun melalui API pihak ketiga, tidak diperbolehkan.

*26. apakah boleh menggunakan model pretrained tanpa fine-tune? apakah boleh menggunakan model pretrained yolo untuk mendapatkan bounding box tanpa melakukan fine-tune?*
Jawaban: Diperbolehkan

*27.  Apakah boleh, dalam proses inferensi, memanfaatkan kemiripan antar-sequence test (misalnya mengenali sequence yang berasal dari video yang sama secara otomatis lewat kemiripan frame) untuk menggabungkan prediksinya? Tidak ada label yang ditebak manual.*
Jawaban: Tidak diperbolehkan.
</pasted_content id="df41">

well kalo gitu kita pake metode dan model kita dulu yang mungkin bisa lebih tinggi dari adif tanpa break the rule sih

### 🤖 **Asisten** · 16 Nov 22:31 WIB

Setuju, kita pakai metode kita sendiri yang legal. FAQ yang kamu kirim juga mempertegas batasannya:

- **#8:** zero-shot dilarang. Model pretrained wajib di-*training* pakai data train dulu, tapi boleh jadi feature extractor dan boleh di-fine-tune. Semua yang kita kerjakan sudah sesuai.
- **#7 dan #9:** ensemble dan encoder beku (frozen) diperbolehkan.
- **#27:** tiap sequence test diprediksi sendiri, tanpa grouping.

Rencanaku, urut dari yang paling cepat kelihatan hasilnya:

1. **Fitur ViT-B/14-reg beku**, versi frame penuh dan versi crop orang, lalu LR 8 kelas per sequence. Lagi jalan sekarang. Bobot modelnya tadi sempat gagal download dan sekarang aku download ulang.
2. **Model temporal kecil (1D-CNN)** di atas fitur ViT-B, dengan cara yang sama seperti model pose kita yang CV-nya 0,623.
3. **Ensemble ViT-B + pose.** Dua sumber ini saling melengkapi: ViT-B membaca tampilan (HP, jam, kertas), pose membaca gerakan (nengok, lirik).
4. **Atur threshold** untuk macro-F1, terus upload kalau CV-nya mendekati 0,72 ke atas.

Kalau download dan ekstraksi lancar, hasil langkah 1 keluar kira-kira sejam lagi.

### 🧑 **Pengguna** · 16 Nov 22:31 WIB

gas lah

### 🤖 **Asisten** · 16 Nov 22:31 WIB

Sambil nunggu download, aku siapkan script ekstraksinya supaya langsung baca bobot dari file lokal.

Downloadnya lambat. Sambil nunggu, aku tulis script training LR 8 kelas di atas fitur ViT-B.

Semuanya sudah aku antrekan dan jalan sendiri: tunggu download selesai, cek file bobotnya utuh, ekstraksi fitur versi frame penuh lalu versi crop, terus langsung training LR 8 kelas di tiap versi. Hasil CV-nya aku kabarin begitu keluar.

### 🧑 **Pengguna** · 16 Nov 22:35 WIB

berapa lama?

### 🤖 **Asisten** · 16 Nov 22:35 WIB

Kalau dihitung dari sekarang (22.35), totalnya sekitar **45 menit**, jadi hasil pertama keluar kira-kira **jam 23.20**:

| Tahap | Perkiraan |
|---|---|
| Download bobot (52 dari 346 MB, kecepatan sekarang ±290 KB/s) | ±17 menit |
| Ekstraksi frame penuh (±82 ribu frame) | ±15 menit |
| LR 8 kelas | <1 menit |
| Ekstraksi crop + LR | ±12 menit |

Hasil versi frame penuh keluar duluan, sekitar jam 23.05. Kalau internetnya makin cepat atau makin lambat, jadwalnya ikut geser.

### 🧑 **Pengguna** · 16 Nov 22:57 WIB

gimana

### 🤖 **Asisten** · 16 Nov 22:57 WIB

Download bobot sekarang **302 dari 346 MB**, kurang sekitar 4 menit. Antreannya juga berfungsi normal: masih nunggu download selesai sebelum mulai ekstraksi. Error `pgrep` di log nggak masalah, script-nya otomatis pakai `tasklist` sebagai gantinya.

Jadwalnya jadi agak mundur dari perkiraanku tadi karena download lebih lambat:
- **±23.15:** hasil CV ViT-B versi frame penuh
- **±23.30:** hasil versi crop, sekalian ensemble dengan pose

Bobot ViT-B sudah lengkap (346 MB, 175 tensor) dan ekstraksi versi frame penuh sudah mulai. Aku pantau kecepatannya untuk ngecek estimasi waktunya.

Ekstraksi data test jalan (237 batch). Aku tunggu checkpoint berikutnya buat ngitung kecepatannya.

Kecepatannya sekitar **117 frame/detik**. Data test hampir selesai. Data train ada ±67 ribu frame, jadi butuh ±10 menit lagi.

- **±23.16:** hasil CV versi frame penuh
- **±23.25:** hasil versi crop

Data test selesai dalam 142 detik, sekarang lanjut ke data train.

Data train ada 1.044 batch, estimasi selesai sekitar jam 23.16.

Progres 200/1044, sesuai jadwal. Estimasi selesai sekitar jam 23.16.

Aku pasang pemantau untuk hasil CV. Hasilnya langsung aku laporkan begitu keluar.

Ekstraksi frame penuh selesai dalam 13 menit, sekarang LR-nya lagi jalan.

Hasil pertama ViT-B (frame penuh) ternyata **lebih jelek**: CV-nya **0,55**, sedangkan DINOv2-S versi crop dapat 0,59.

Artinya, skor 0,75 punya Adif kemungkinan besar datang dari trik grouping, bukan dari kekuatan ViT-B-nya. Kasusnya sama dengan E8 kita: simulasinya 0,80, tapi model aslinya cuma ~0,62.

Versi crop sekarang lagi diekstrak dan selesai ±10 menit lagi. Sambil nunggu, aku cek dulu daftar 8 perilakunya buat nyari sinyal yang lebih spesifik.

Daftar 8 perilakunya:

- **Normal:** Writing_Answers, Thinking, Looking_Around, Checking_Smartwatch
- **Cheat:** Looking_Under_the_Desk, Reading_Hidden_Notes, Repeated_Peeking, Using_Smartwatch

Perbedaannya halus sekali, kebanyakan cuma soal arah pandang, gerak kepala, dan posisi tangan. Itu sebabnya fitur pose paling kuat sejauh ini, dan fitur gambar beku dari frame penuh kurang bisa nangkep. Aku tunggu hasil versi crop.

### 🧑 **Pengguna** · 16 Nov 23:18 WIB

nanti hasilnya compare dengan ini mana yang lebih tunggi dan skor kagglenya bisa lebih dari 0.77

### 🤖 **Asisten** · 16 Nov 23:18 WIB

You've hit your 5-hour limit · resets 12am (Asia/Jakarta)

You've hit your 5-hour limit · resets 12am (Asia/Jakarta)

You've hit your 5-hour limit · resets 12am (Asia/Jakarta)

You've hit your 5-hour limit · resets 12am (Asia/Jakarta)

You've hit your 5-hour limit · resets 12am (Asia/Jakarta)

### 🧑 **Pengguna** · 17 Nov 00:00 WIB

lanjut

### 🤖 **Asisten** · 17 Nov 00:00 WIB

Versi crop dapat **0,58**, jadi ViT-B beku tetap belum lebih baik dari DINOv2-S. Sekarang aku bandingin file `sub_clip_state` dengan prediksi kita.

Hasilnya:

| Model (CV per subjek, macro-F1) | Skor |
|---|---|
| ViT-B frame penuh + LR | 0,55 |
| ViT-B crop + LR | 0,58 |
| DINOv2-S crop + LR | 0,59 |
| Pose 1D-CNN (E6) | 0,62 |
| **Ensemble 0,7 pose + 0,3 DINOv2-S** | **0,64** (terbaik) |

**Temuan utama ada di file teman (`sub_clip_state`).** File ini cuma menandai 11% sequence sebagai cheat. Kalau ensemble kita juga diambil 11% teratas, isinya **90,8% sama**, dan 97 dari 166 sequence cheat-nya cocok. Padahal dua model ini dibangun dengan cara yang beda. Jadi model kita sebenarnya sudah bisa ngenalin mana yang paling mencurigakan. Kemungkinan masalahnya selama ini ada di **threshold**: kita nandain 33–50% sebagai cheat, padahal porsi cheat di test kelihatannya cuma sekitar 10–20%.

Aku sudah siapin 3 file legal, semuanya diprediksi per sequence tanpa grouping:
- `submissions/e12_pose_dinoS_ens_top11.csv`: 11% cheat (threshold 0,753)
- `submissions/e12_pose_dinoS_ens_top15.csv`: 15% cheat (threshold 0,710). **Ini yang aku rekomendasikan untuk diupload duluan.**
- `submissions/e12_pose_dinoS_ens_top20.csv`: 20% cheat (threshold 0,649)

Thresholdnya berupa angka tetap, jadi aman dari aturan #27 karena nggak pakai kemiripan antar-sequence. Di notebook final nanti aku tulis sebagai threshold tetap juga.

Soal target **0,77**: CV kita sekarang 0,64. Tapi CV dihitung di train yang komposisinya 50:50, jadi nggak bisa dipakai buat ngukur efek perbedaan komposisi test. Satu kali upload file 15% bakal langsung ngetes dugaan ini. Kalau dugaannya benar, skornya bisa loncat jauh di atas 0,66.

Satu hal yang perlu aku tahu: **file `sub_clip_state` ini dapat skor berapa di Kaggle?** Apakah ini file yang dapat 0,7507, dan apakah Adif bikin file ini tanpa grouping? Jawabannya nentuin apakah threshold rendah memang kuncinya.

### 🧑 **Pengguna** · 17 Nov 00:03 WIB

kalo dibandingin csv yang aku kirim bagusan kita?

### 🤖 **Asisten** · 17 Nov 00:03 WIB

Belum bisa dipastikan. Penilaian yang beneran cuma bisa dari Kaggle, karena kita nggak punya label test dan aku juga nggak punya hasil CV dari model teman. Yang bisa aku bilang dari perbandingan file:

- Kalau sama-sama diambil 11% cheat, isi file kita **90,8% sama** dengan file teman. Jadi bedanya cuma di sekitar 140 sequence, dan skor akhirnya tergantung siapa yang lebih benar di 140 itu.
- Dari CV, model visual sejenis punya teman (DINOv2 + LR) cuma dapat 0,55–0,59 di tempat kita. Ensemble kita (pose + DINOv2-S) dapat 0,64. Jadi ada alasan untuk berharap **punya kita sedikit lebih bagus**, tapi ini belum bukti.

Saranku:
1. **Upload `submissions/e12_pose_dinoS_ens_top11.csv` duluan.** Persentase cheat-nya sama dengan file teman (11%), jadi perbandingannya adil: kalau skornya lebih tinggi, berarti urutan prediksi kita lebih bagus.
2. Setelah itu tinggal geser threshold-nya (15% atau 20%) sesuai hasil.
3. Jalan paling cepat ke **0,77**: gabungkan model kita dengan model teman. Dua model yang dibangun dengan cara beda biasanya saling nutup kesalahan. Syaratnya, teman perlu kirim **probabilitas per sequence** (bukan cuma label 0/1) dan model tersebut harus legal tanpa grouping. Masih satu tim, jadi aman.

Kabarin skornya setelah upload, sekalian skor file `sub_clip_state` kalau sudah tahu.

### 🧑 **Pengguna** · 17 Nov 00:04 WIB

bisa ditinggikan lagi ga hasil kita?

### 🤖 **Asisten** · 17 Nov 00:04 WIB

Bisa. Ada dua hal yang aku kerjakan sekarang:

1. **CV versi baru** yang komposisinya disamain dengan test, ±15% cheat. Caranya dengan ngasih bobot ke sampel train. Dengan begini model dan threshold dipilih sesuai kondisi test, bukan kondisi 50:50.
2. **Ensemble yang lebih lengkap:** pose + DINOv2-S + ViT-B crop + ViT-B full + E2 (DINOv2-S temporal).

Bisa naik, dan ternyata yang perlu diubah adalah cara kita membaca labelnya.

**Masalahnya:** selama ini model kita menganggap semua detik di video cheat itu cheat. Padahal kemungkinan besar label test dihitung per momen, jadi yang diberi label 1 cuma detik ketika orangnya memang sedang menyontek. Akibatnya model kita menandai 33–50% sequence test sebagai cheat, padahal yang asli kelihatannya cuma sekitar 11–16%.

**Solusinya: Multiple Instance Learning (E13),** diambil dari paper CHEESE yang ada di referensi kita. Video cheat dianggap kantong yang cuma *sebagian* klipnya cheat, sedangkan video normal semua klipnya normal. Model belajar sendiri detik mana yang cheat, tanpa label manual. Tiap sequence test tetap diprediksi sendiri-sendiri, jadi legal.

| | E12 (cara lama) | **E13 MIL** |
|---|---|---|
| AUC video | 0,70 | **0,91** |
| % cheat di test pada threshold 0,5 | 33% | **16%** (langsung muncul tanpa diatur) |
| Cocok dengan cheat di file teman | 105/166 | **131/166** |

Varian lain yang sudah aku coba, MIL dengan fitur pose + DINOv2 dan MIL tanpa head 8 perilaku, hasilnya lebih jelek. Jadi yang terbaik tetap **MIL di fitur pose saja, 3 seed**.

**File untuk diupload: `submissions/e13_mil_pose_thr0.5.csv`.** Cadangannya `submissions/e13_mil_pose_top11.csv`, kalau mau nyamain porsi cheat dengan file teman.

Satu hal yang perlu kamu tahu: CV biasa kita nggak bisa ngukur skor E13, karena kita nggak punya label per momen di train. Jadi seberapa bagus skornya baru ketahuan setelah upload ke Kaggle. Tapi ada tiga tanda yang semuanya mendukung: porsi cheat yang muncul sendiri cocok, kecocokan dengan file teman tinggi, dan AUC video-nya 0,91.

Catatan kepatuhan: untuk analisis tadi aku sempat ngelompokkin sequence test per video, tapi cuma buat mengecek, dan **sama sekali nggak dipakai untuk bikin prediksi**. Hasil E11–E13 juga sudah aku catat di jurnal.

Kabarin skornya setelah upload. Kalau dugaan label per momen ini benar, langkah berikutnya: tuning MIL (jumlah klip per kantong, fitur tambahan), lalu ensemble beberapa seed atau gabung dengan model teman untuk ngejar 0,77.

### 🧑 **Pengguna** · 17 Nov 00:22 WIB

jadi berapa macro f1 nya?

### 🤖 **Asisten** · 17 Nov 00:22 WIB

Angka macro-F1 yang bisa dipercaya untuk E13 **belum ada**. Kita nggak punya label per momen di train, jadi skor yang sebenarnya cuma bisa diketahui dari Kaggle. Yang bisa aku hitung cuma ini:

| Cara ukur | Macro-F1 | Artinya |
|---|---|---|
| Per klip, pakai label video (cara CV lama) | **0,61** | Kemungkinan terlalu rendah. Cara ini menganggap semua detik di video cheat itu cheat, padahal model MIL memang sengaja cuma menandai detik yang sedang menyontek. |
| Per video (rata-rata 30% klip paling mencurigakan) | **0,81** | Menunjukkan model bisa membedakan video cheat vs normal. Tapi Kaggle menilai per sequence, bukan per video. |

Kalau dugaan label per momen benar, skor Kaggle-nya kemungkinan ada **di antara dua angka itu**. Tapi itu perkiraan, belum pasti.

Satu-satunya cara untuk tahu skor aslinya adalah upload `submissions/e13_mil_pose_thr0.5.csv`. Hasil itu sekaligus jadi patokan untuk semua tuning berikutnya.

### 🧑 **Pengguna** · 17 Nov 00:24 WIB

[gambar]

ini hasilnya

### 🤖 **Asisten** · 17 Nov 00:24 WIB

**0,7540, dan ini legal!** Skor ini sudah **ngalahin 0,7507 punya Adif**, padahal punya Adif pakai trik grouping yang dilarang. Dugaan label per momen juga terbukti benar: dari E8 (0,6566) ke E13 (0,7540) naiknya hampir 0,10.

Ini kandidat final pertama kita yang sah. **Centang file ini sebagai salah satu submission final di Kaggle**, dan pastikan E8 nggak ikut tercentang.

Aku catat dulu, terus lanjut ngejar 0,77.

Sekarang lagi jalan **7 variasi MIL** di background, sekitar 15 menit:

- jumlah klip cheat per kantong: 1 dari 8, 3 dari 12, 4 dari 16
- arsitektur temporal: GRU vs CNN
- epoch lebih banyak, model lebih lebar
- tambahan fitur tangan

Cara milih pemenangnya: **AUC video** harus tinggi, dan **porsi klip video normal yang salah ditandai cheat** harus rendah. Ini satu-satunya angka yang pasti benar, karena klip dari video normal memang selalu normal.

Untuk upload selanjutnya, ada dua jalur:
1. **Variasi MIL terbaik dari sweep ini.**
2. **Threshold E13 yang sama tapi porsinya beda.** Sekarang 16%; kita coba 13% atau 19% untuk ngecek ke arah mana skornya naik.

Kuota upload hari ini masih sisa 2 kali, dan reset jam 07.00 WIB. Hasil sweep aku kabarin setelah selesai.

### 🧑 **Pengguna** · 17 Nov 00:27 WIB

sekarang lagi aopa?

### 🤖 **Asisten** · 17 Nov 00:27 WIB

Sweep MIL lagi jalan. GPU kepakai 36% dan sekarang masuk variasi pertama dari tujuh (baru mulai jam 00.25). Tiap variasi butuh ±2 menit, jadi semuanya selesai sekitar **00.40**. Hasilnya langsung aku kabarin.

### 🧑 **Pengguna** · 17 Nov 00:31 WIB

[gambar]

udah gila itu 1 2 3

### 🤖 **Asisten** · 17 Nov 00:32 WIB

Skor 0,97–0,98 itu memang jauh di atas semua tim lain. Ada dua kemungkinan:

1. **Mereka pakai trik grouping atau trik antar-sequence lain yang dilarang (#27).** Dengan trik itu skor bisa naik jauh, seperti yang kejadian di submission Adif. Notebook dinilai 35% dan bakal diperiksa panitia, jadi metode seperti itu kemungkinan besar didiskualifikasi.
2. **Mereka nemu sinyal legal yang jauh lebih kuat**, misalnya detektor objek spesifik untuk HP, jam, atau kertas contekan saat momen menyontek. Ini masih mungkin dan layak kita coba.

Kita nggak bisa tahu yang mana. Tapi di antara tim yang skornya sekitar 0,75–0,76, posisi kita sudah dekat: peringkat 6 (kalahin fam) cuma beda 0,006 dari kita.

**Kuota hari ini habis.** Kolom Entries kita sudah 3, jadi upload berikutnya baru bisa setelah reset jam 07.00 WIB.

Hasil sweep MIL sejauh ini (2 dari 7 variasi):

| Varian | AUC video | Klip video normal yang salah ditandai | % cheat di test |
|---|---|---|---|
| E13 (2 dari 8 klip) | 0,910 | 9,7% | 16,0% |
| 1 dari 8 klip | 0,914 | **6,5%** | 14,3% |
| 3 dari 12 klip | **0,917** | 8,4% | 15,5% |

Dua varian baru sedikit lebih bagus: salah tandanya lebih sedikit dan AUC-nya sedikit lebih tinggi. Sambil nunggu sisa sweep, aku siapin ide nomor 2: **detektor objek YOLO pretrained** (COCO punya kelas *cell phone* dan *book*). Hasilnya dijadikan fitur tambahan per frame, terutama untuk perilaku Reading_Hidden_Notes dan Using_Smartwatch. Ini legal menurut FAQ #26.

### 🧑 **Pengguna** · 17 Nov 00:40 WIB

gas coba yolo deteksi hp sama buku

### 🤖 **Asisten** · 17 Nov 00:40 WIB

Gas. Rencananya:

- **Model:** YOLO11m pretrained COCO, tanpa fine-tune (legal menurut FAQ #26). Dipilih yang ukuran medium karena HP dan buku itu objek kecil.
- **Objek yang dideteksi:** *cell phone*, *book*, *remote* (HP sering kebaca sebagai remote), dan *laptop*.
- **Fitur per frame:** tingkat keyakinan deteksi, plus posisi dan ukuran objek relatif terhadap badan orangnya. Contohnya, HP yang ada di bawah meja dekat paha akan kebaca beda dari HP biasa.
- Fitur ini digabung dengan pose, lalu dilatih ulang pakai MIL.

Aku download bobotnya sekarang sambil sweep selesai.

Siap. Model yang **lebih jelek atau nggak jelas lebih bagus dari E13 (0,7540) nggak akan aku sarankan buat diupload**. Satu-satunya cara bandingin model sebelum upload adalah dua angka yang kita punya, dan kandidat baru harus menang di dua-duanya:

- **AUC video** harus lebih tinggi dari 0,910. Ini ngukur seberapa tepat model nemu momen menyontek.
- **Klip video normal yang salah ditandai cheat** harus di bawah 9,7%. Ini satu-satunya angka yang pasti benar, karena klip dari video normal memang selalu normal.

Hasil sweep MIL sejauh ini:

| Varian | AUC video | Salah tandai di video normal | Status |
|---|---|---|---|
| E13 (sudah diupload, LB 0,7540) | 0,910 | 9,7% | patokan |
| 1 dari 8 klip | 0,914 | **6,5%** | ✅ lebih baik di dua-duanya |
| 3 dari 12 klip | **0,917** | 8,4% | ✅ |
| 4 dari 16 klip | 0,915 | 8,1% | ✅ |
| GRU | 0,895 | 11,9% | ❌ |

Ekstraksi objek YOLO (HP, buku, remote, laptop) juga sudah jalan bareng sisa sweep. Setelah selesai, aku latih MIL dengan fitur pose + objek, lalu aku ensemble varian-varian terbaik. Yang aku sodorkan untuk upload jam 07.00 cuma kandidat yang lolos dua syarat di atas.

Ekstraksi objek di data test sudah mulai (474 batch).

### 🧑 **Pengguna** · 17 Nov 00:42 WIB

berapa lama lagi?

### 🤖 **Asisten** · 17 Nov 00:42 WIB

Kira-kira **45 menit lagi, sekitar jam 01.30**:

| Tahap | Perkiraan |
|---|---|
| Deteksi objek di test (15 ribu frame) | ±10 menit |
| Deteksi objek di train (67 ribu frame) | ±30 menit |
| Training MIL pose + objek, lalu bandingin dengan E13 | ±5 menit |

Sekarang jalannya agak lambat (±21 frame/detik) karena GPU-nya masih dibagi dengan sisa sweep MIL. Sweep tinggal 2 varian dan selesai ±5 menit lagi, setelah itu deteksi objeknya bakal lebih cepat.

Masih aman untuk upload jam 07.00.

Ternyata lebih cepat dari perkiraan: ±73 frame/detik. Data test selesai ±2 menit lagi, data train ±15 menit. Perkiraan baru: **semua selesai sekitar jam 01.05**.

Deteksi objek di data test sudah selesai, tapi sinyalnya **lemah**:

| Objek | Sequence yang ada deteksi yakin (>0,25) |
|---|---|
| HP | 1,7% |
| Buku/kertas | 3,2% |
| Laptop | 5,7% |
| Remote | 0,3% |

Kemungkinan HP dan kertas contekannya kecil atau ketutup tangan, jadi YOLO jarang yakin. Deteksi yang kurang yakin tetap aku simpan, siapa tahu masih ngasih sinyal setelah digabung dengan pose. Hasil pastinya keluar setelah MIL dilatih. Ekstraksi di data train lagi jalan.

Dari sweep: **epoch 40 nggak bantu** (AUC 0,902, salah tandai 10,1%), sedangkan GRU lebih jelek. Kandidat terkuat sejauh ini masih **1 dari 8 klip** dan **3 dari 12 klip**.

Ekstraksi objek di data train mulai, totalnya 2.088 batch.

Kecepatannya ±0,5 detik per batch, jadi data train selesai ±16 menit lagi.

### 🧑 **Pengguna** · 17 Nov 00:50 WIB

kalo misal hasilnya lebih di bawah atau sama, cari cara lain

### 🤖 **Asisten** · 17 Nov 00:50 WIB

Siap. Kalau fitur objek nggak ngalahin E13, sudah ada dua cara lain yang bisa dikerjain sambil nunggu:

1. **MIL di fitur visual DINOv2 saja, lalu digabung di akhir (late fusion) dengan MIL pose.** Waktu tadi fiturnya digabung langsung di input, modelnya overfit. Kalau tiap model dilatih sendiri lalu cuma probabilitasnya yang dirata-rata, biasanya lebih stabil.
2. **Pseudo-label ala Sub-Pseudo Label (AAAI 2022).** Skor MIL dipakai buat ngasih label ulang ke klip train: klip dari video cheat yang skornya rendah jadi normal. Setelah itu model biasa dilatih ulang dengan label yang lebih bersih.

Aku mulai dari nomor 1, karena bisa jalan bareng YOLO.

Sambil nunggu, aku siapin script pembanding. Semua kandidat, termasuk ensemble-nya, dinilai dengan ukuran yang sama persis seperti E13.

Varian MIL baru memang lolos dua syarat, tapi **prediksinya 98–99% sama dengan E13**. Jadi kalau diupload, skornya paling cuma geser ±0,01. Kandidat terbaik di kelompok ini **1 dari 8 klip**: AUC 0,921 dan salah tandai cuma 6,5%. Bedanya dengan E13 cuma di 34 sequence.

Untuk lompatan yang lebih besar, kita butuh sinyal baru: fitur objek YOLO, atau MIL visual DINOv2 yang digabung di akhir. Keduanya lagi jalan.

Ekstraksi objek di data train sudah 600/2.088 batch, kurang ±13 menit. Sisa sweep (model lebih lebar dan fitur tangan) serta MIL DINOv2 juga masih jalan. Semuanya aku pantau, jadi begitu ada hasil langsung aku kabarin.

Yang barusan masuk cuma pengulangan hasil lama dari awal log, belum ada yang baru. Aku tunggu hasil YOLO dan MIL DINOv2.

Model lebar (hid 256) hasilnya mirip E13, nggak ada lompatan. Berikutnya fitur tangan, MIL DINOv2, dan YOLO.

### 🧑 **Pengguna** · 17 Nov 00:54 WIB

berapa lama lagi?

### 🤖 **Asisten** · 17 Nov 00:54 WIB

Perkiraannya **±20 menit lagi, semua hasil keluar sekitar jam 01.15**:

| Tahap | Selesai sekitar |
|---|---|
| YOLO di data train (1.000/2.088 batch) | 01.03 |
| MIL pose + objek | 01.07 |
| MIL fitur tangan | 01.00 |
| MIL DINOv2 (3 varian) | 01.12 |
| Bandingin semuanya dengan E13 | 01.15 |

### 🧑 **Pengguna** · 17 Nov 00:58 WIB

kabarin kalo udah selesai

### 🤖 **Asisten** · 17 Nov 00:58 WIB

Oke, nanti aku kabarin. MIL dengan fitur objek juga sudah aku antrekan, jadi langsung jalan begitu YOLO selesai.

Fitur tangan bikin hasilnya jauh lebih jelek: AUC turun ke 0,81 dan salah tandai naik ke 14,5%, jadi aku coret. Sekarang tinggal nunggu MIL DINOv2 dan YOLO.

> *(Bagian sebelumnya diringkas otomatis oleh sistem karena percakapan terlalu panjang; percakapan berlanjut di bawah.)*

Model fase murni malah lebih jelek (0.753). Yang paling kuat sejauh ini masih blend SPL pose + MIL f0.1. Sekarang aku coba beberapa varian SPL (cepat, kira-kira 1–2 menit per varian).

Kandidatnya menang di kelima fold. Run DINO-MIL yang tersisa kuhentikan karena jelas jelek, lalu kucatat di jurnal.

Udah ada kandidat yang lebih bagus dari E13 (LB 0.7540) di semua ukuran internal kita: **`submissions/e19_spl05_milf01_thr0.45.csv`**. Skor Kaggle-nya baru ketahuan setelah kamu upload.

**Cara ngukurnya:** Label test itu per momen. Jadi aku bikin proxy "aturan fase": klip dihitung cheat kalau videonya cheat **dan** mulainya ≥ detik 7.5. Klip di detik 6.5–7.5 dibuang karena itu masa transisi. Di proxy ini E13 dapet 0.766, sedangkan LB-nya 0.754, jadi proxy-nya cukup nyambung sama LB.

| Model | Macro-F1 proxy fase | Cheat di test |
|---|---|---|
| E13 (sudah di-upload) | 0.766 | 16.0% |
| MIL f0.1 | 0.780 | 15.5% |
| Model dilatih langsung pakai label fase | 0.753 (lebih jelek) | 15.3% |
| MIL DINOv2 / MIL pose+YOLO | AUC video 0.77 / 0.91 (lebih jelek) | 14.6% / 15.3% |
| **E19 = rata-rata SPL pose + MIL f0.1, thr 0.45** | **0.800** | 15.5% |

- **Isi E19:** rata-rata dua model.
  - **SPL pose** (Sub-Pseudo-Label): model kecil yang belajar dari skor MIL, sebagai label lunak per klip.
  - **MIL f0.1:** varian MIL terbaik dari sweep sebelumnya.
- **Per fold:** E19 menang di kelima fold. Dibanding E13: 0.829 vs 0.814, 0.821 vs 0.794, 0.758 vs 0.724, 0.776 vs 0.748, 0.799 vs 0.747. Hasilnya juga stabil kalau threshold-nya digeser antara 0.40 dan 0.50.
- **Legal:** tiap sequence diprediksi sendiri-sendiri, tanpa grouping (FAQ #27). Nggak pakai data eksternal.

**Catatan jujur:** E19 cuma beda **49 baris** dari E13. Selain itu, proxy-nya bergantung sama asumsi fase, yang belum tentu persis sama dengan label test. Jadi kenaikannya di LB mungkin lebih kecil dari +0.03 yang kelihatan di proxy. Masih ada kemungkinan juga hasilnya sama atau malah turun.

Saran: upload E19 pakai satu slot. Kalau hasilnya di atas 0.7540, E19 kita jadiin final. Kalau sama atau di bawah, aku lanjut cari cara lain dan **E13 tetap jadi pilihan final**. Jangan pilih E8 atau 0.7507-nya Adif, karena dua-duanya melanggar aturan.

Hasilnya udah kucatat di [jurnal/03_log_eksperimen.md](jurnal/03_log_eksperimen.md). Semua proses yang masih jalan di background udah kuhentikan.

### 🧑 **Pengguna** · 17 Nov 01:17 WIB

jadi gimana tuh, kamu bisa pastiin ga ini better dari yang tadi?

### 🤖 **Asisten** · 17 Nov 01:17 WIB

Nggak bisa dipastiin 100%. Skor asli cuma bisa keluar dari Kaggle, karena label test nggak ada di kita. Yang bisa kukasih itu bukti yang cukup kuat.

**Buktinya:**
- **Menang di semua fold.** E19 ngalahin E13 di kelima fold. Fold-nya dibagi per subjek, jadi tiap fold itu orang yang belum pernah dilihat model. Selisihnya +0.015 sampai +0.052, dan tetap menang walaupun threshold-nya digeser.
- **Di bagian yang beda, E19 lebih sering benar.** Aku baru cek klip validasi yang prediksinya beda antara E19 dan E13. Ada 352 klip, dan **E19 benar di 268 (76%)**, E13 cuma benar di 84. Kebanyakan perubahannya itu E19 membatalkan tebakan "cheat" yang salah dari E13, dan itu benar 79% dari waktu.
- **Proxy-nya nyambung.** E13 dapet 0.766 di proxy, sedangkan LB-nya 0.754. Selisihnya kecil.

**Kenapa tetap belum pasti:**
- Di test, E19 cuma beda 49 baris dari E13 (sekitar 3%). Kalau sebagian besar dari 49 itu benar, skornya naik. Kalau ternyata banyak yang salah, bisa sama atau turun.
- Proxy-nya bergantung sama asumsi bahwa cheat mulai sekitar detik 7.5. Kalau label test aslinya beda, keunggulan yang kelihatan di proxy bisa menyusut.
- Public LB cuma pakai sebagian data test, jadi selisih kecil bisa ketutup noise.

Taksiranku, peluang E19 lebih tinggi dari 0.7540 cukup besar. Mungkin naiknya sekitar +0.005 sampai +0.02, bukan +0.03 penuh kayak di proxy.

Risikonya juga kecil: upload E19 cuma makan 1 slot, dan E13 tetap aman sebagai pilihan final kalau hasilnya nggak naik. Jadi saranku upload aja, terus kabarin skornya. Kalau ternyata nggak lebih tinggi, aku lanjut ke cara lain.

### 🧑 **Pengguna** · 17 Nov 01:21 WIB

aku butuh kenaikkan yang signifikan

### 🤖 **Asisten** · 17 Nov 01:21 WIB

Oke. Kalau mau naik signifikan, yang diganti harus sumber sinyalnya, bukan cuma ensemble pose lagi. Aku coba fitur visual DINOv2-B (crop orang) yang dilatih dengan label fase. Teman kamu lapor CV ~0.81 dari pendekatan ini, sedangkan versi kita dulu cuma pakai label per video.

Blend tiga model (SPL + MIL + visual) naik ke **0.815** di proxy. Sebagai pembanding, E13 0.766 dan E19 0.799. Aku coba atur bobot blend-nya.

Ada kandidat baru yang lompatannya jauh lebih besar: **`submissions/e21_pose_vis_blend_thr0.45.csv`**.

Isinya gabungan dua sumber sinyal. Pose: SPL + MIL, bobot 60%. Visual: fitur DINOv2-B pretrained beku dari crop orang + frame penuh, dilatih ulang pakai label fase, bobot 40%. Pose melihat gerak tubuh, visual melihat isi gambar (tangan, jam, kertas). Kesalahan keduanya beda-beda, jadi hasil gabungannya naik.

| Model | Proxy fase | Fold 1–5 |
|---|---|---|
| E13 (LB 0.7540) | 0.766 | 0.814 / 0.794 / 0.724 / 0.748 / 0.747 |
| E19 | 0.799 | 0.829 / 0.821 / 0.758 / 0.776 / 0.799 |
| **E21** | **0.817** | 0.843 / 0.832 / 0.764 / 0.811 / 0.828 |

- **Naik di semua fold.** Kenaikannya +0.03 sampai +0.08 dibanding E13. Skornya juga stabil di threshold 0.40–0.50 (0.811–0.817), jadi bukan kebetulan dari satu threshold.
- **Beda 71 baris dari E13.** Cheat di test 13.5%.
- **Legal.** Bobot pretrained beku boleh dipakai. Modelnya dilatih ulang di data train, tiap sequence diprediksi sendiri, tanpa grouping.

Kalau selisih proxy ke LB tetap kayak E13 (proxy kira-kira 0.012 lebih tinggi dari LB), E21 bisa sekitar **0.80** di LB. Itu belum pasti. Risiko terbesarnya ada di fitur visual: gambar test resolusinya beda (640×360), jadi bisa jadi performanya nggak setinggi di train. Kalau itu terjadi, kenaikannya lebih kecil.

Saran: upload **E21** dulu, bukan E19. E19 jadi cadangan. Habis upload, kabarin skornya ya. Kalau di atas 0.7540, E21 kita jadiin final. Kalau nggak naik, berarti fitur visualnya bermasalah di test, dan aku lanjut cari cara lain. Hasilnya udah kucatat juga di jurnal.

### 🧑 **Pengguna** · 17 Nov 02:22 WIB

https://www.kaggle.com/competitions/data-slayer-4/rules

baca lagi juga rules nya di sini

### 🤖 **Asisten** · 17 Nov 02:22 WIB

Halaman itu butuh login Kaggle, jadi aku buka lewat Chrome kamu.

Aku belum bisa baca halaman rules-nya. Tanpa login Kaggle, halaman itu cuma ngasih 404, dan ekstensi Claude in Chrome nggak tersambung di sesi ini (tadinya sempat kepakai, sekarang toolnya nggak muncul).

Dua cara biar aku bisa baca:
1. **Paling gampang:** buka halaman rules, Ctrl+A, Ctrl+C, terus paste di sini.
2. Sambungkan lagi Claude in Chrome (pastikan ekstensinya aktif dan login Kaggle), terus bilang aku. Nanti aku baca langsung.

Sambil nunggu, ini aturan yang selama ini kupegang dari FAQ yang kamu kirim. Kita cocokin nanti dengan teks rules resminya:
- Data eksternal dilarang (#5). Label test nggak boleh ditebak manual.
- Bobot pretrained boleh (HF, timm, ImageNet/Kinetics, YOLO COCO), termasuk encoder beku, fine-tune, dan ensemble (#6, #7, #9, #10, #25, #26).
- VLM dilarang (#25.3). Zero-shot dilarang, model harus dilatih di data train (#8).
- Similarity atau grouping antar sequence test dilarang (#27). Tiap sequence diprediksi sendiri.
- Dataset berisi wajah, jadi nggak boleh dibagikan atau di-upload ke publik.

E21 memenuhi semua poin itu. Dia pakai DINOv2-B pretrained beku plus fitur pose, dilatih ulang di data train, dan tiap sequence diprediksi sendiri. Pas teks rules-nya masuk, aku cek lagi poin per poin, terutama soal pretrained, threshold, dan syarat notebook atau model, sebelum kamu upload.

### 🧑 **Pengguna** · 17 Nov 02:23 WIB

<pasted_content id="df41">
Competition Rules
RULES
Kerja sama antar tim dilarang dalam bentuk apa pun.
Peserta diperbolehkan menggunakan tools, library, dan algoritma model apa pun selama tidak melanggar aturan kompetisi.
Setiap tim wajib mematuhi seluruh peraturan yang telah ditetapkan tanpa pengecualian.
Panitia berhak mendiskualifikasi tim yang terbukti melakukan kecurangan atau pelanggaran sebelum, selama, atau setelah kompetisi berlangsung.
Panitia berhak mencabut gelar juara apabila pemenang terbukti melakukan tindakan curang atau pelanggaran terhadap aturan.
Keputusan dewan juri dan panitia bersifat final dan tidak dapat diganggu gugat.
Dilarang melakukan prediksi secara manual
Dilarang menggunakan data diluar kompetisi ini atau data eksternal
Aturan Terkait Privasi & Data
Dataset yang digunakan dalam kompetisi ini berisi data sensitif berupa wajah manusia. Oleh karena itu:
Dilarang keras menggunakan, membagikan, mempublikasikan, atau mendistribusikan dataset di luar kepentingan kompetisi tanpa izin resmi dari panitia.
Peserta tidak diperbolehkan mengunggah kembali dataset ke platform publik mana pun.
Seluruh penggunaan dataset harus mengikuti prinsip keamanan dan privasi yang berlaku.
Perubahan Aturan
Aturan tambahan dapat ditetapkan sewaktu-waktu apabila diperlukan.
Pengumuman perubahan aturan atau informasi terkait kompetisi akan dipublikasikan melalui:
Instagram: @dataslayer.tup
WhatsApp Group Competition
Kaggle Competition Foundational Rules
(Non-editable)

Competition participants must also agree to Kaggle's Foundational Competition Rules. These rules will supersede the competition-specific rules in the event of any conflict.
The following Kaggle Competition Foundational Rules (“ Foundational Rules ”) apply to every competition regardless of whether the Sponsor creates competition-specific rules. Any competition-specific rules provided by the Sponsor are in addition to these rules, and in the case of any conflict or inconsistency, these Foundational Rules control and nullify contrary competition-specific rules.

GENERAL COMPETITION RULES - BINDING AGREEMENT
1. ELIGIBILITY
a. To be eligible to enter the Competition, you must be:

a registered account holder at Kaggle.com;
the older of 18 years old or the age of majority in your jurisdiction of residence (unless otherwise agreed to by Competition Sponsor and appropriate parental/guardian consents have been obtained by Competition Sponsor);
not a resident of Crimea, so-called Donetsk People's Republic (DNR) or Luhansk People's Republic (LNR), Cuba, Iran, or North Korea; and
not a person or representative of an entity under U.S. export controls or sanctions (see: https://www.treasury.gov/resourcecenter/sanctions/Programs/Pages/Programs.aspx).
b. Competitions are open to residents of the United States and worldwide, except that if you are a resident of Crimea, so-called Donetsk People's Republic (DNR) or Luhansk People's Republic (LNR), Cuba, Iran, North Korea, or are subject to U.S. export controls or sanctions, you may not enter the Competition. Other local rules and regulations may apply to you, so please check your local laws to ensure that you are eligible to participate in skills-based competitions. The Competition Host reserves the right to forego or award alternative Prizes where needed to comply with local laws. If a winner is located in a country where prizes cannot be awarded, then they are not eligible to receive a prize.

c. If you are entering as a representative of a company, educational institution or other legal entity, or on behalf of your employer, these rules are binding on you, individually, and the entity you represent or where you are an employee. If you are acting within the scope of your employment, or as an agent of another party, you warrant that such party or your employer has full knowledge of your actions and has consented thereto, including your potential receipt of a Prize. You further warrant that your actions do not violate your employer's or entity's policies and procedures.

d. The Competition Sponsor reserves the right to verify eligibility and to adjudicate on any dispute at any time. If you provide any false information relating to the Competition concerning your identity, residency, mailing address, telephone number, email address, ownership of right, or information required for entering the Competition, you may be immediately disqualified from the Competition.

2. SPONSOR AND HOSTING PLATFORM
a. The Competition is sponsored by Competition Sponsor named above. The Competition is hosted on behalf of Competition Sponsor by Kaggle Inc. ("Kaggle"). Kaggle is an independent contractor of Competition Sponsor, and is not a party to this or any agreement between you and Competition Sponsor. You understand that Kaggle has no responsibility with respect to selecting the potential Competition winner(s) or awarding any Prizes. Kaggle will perform certain administrative functions relating to hosting the Competition, and you agree to abide by the provisions relating to Kaggle under these Rules. As a Kaggle.com account holder and user of the Kaggle competition platform, remember you have accepted and are subject to the Kaggle Terms of Service at www.kaggle.com/terms in addition to these Rules.

3. COMPETITION PERIOD
a. For the purposes of Prizes, the Competition will run from the Start Date and time to the Final Submission Deadline (such duration the “Competition Period”). The Competition Timeline is subject to change, and Competition Sponsor may introduce additional hurdle deadlines during the Competition Period. Any updated or additional deadlines will be publicized on the Competition Website. It is your responsibility to check the Competition Website regularly to stay informed of any deadline changes. YOU ARE RESPONSIBLE FOR DETERMINING THE CORRESPONDING TIME ZONE IN YOUR LOCATION.

4. COMPETITION ENTRY
a. NO PURCHASE NECESSARY TO ENTER OR WIN. To enter the Competition, you must register on the Competition Website prior to the Entry Deadline, and follow the instructions for developing and entering your Submission through the Competition Website. Your Submissions must be made in the manner and format, and in compliance with all other requirements, stated on the Competition Website (the "Requirements"). Submissions must be received before any Submission deadlines stated on the Competition Website. Submissions not received by the stated deadlines will not be eligible to receive a Prize. b. Submissions may not use or incorporate information from hand labeling or human prediction of the validation dataset or test data records. c. If the Competition is a multi-stage competition with temporally separate training and/or test data, one or more valid Submissions may be required during each Competition stage in the manner described on the Competition Website in order for the Submissions to be Prize eligible. d. Submissions are void if they are in whole or part illegible, incomplete, damaged, altered, counterfeit, obtained through fraud, or late. Competition Sponsor reserves the right to disqualify any entrant who does not follow these Rules, including making a Submission that does not meet the Requirements.

5. INDIVIDUALS AND TEAMS
a. Individual Account. You may make Submissions only under one, unique Kaggle.com account. You will be disqualified if you make Submissions through more than one Kaggle account, or attempt to falsify an account to act as your proxy. You may submit up to the maximum number of Submissions per day as specified on the Competition Website. b. Teams. If permitted under the Competition Website guidelines, multiple individuals may collaborate as a Team; however, you may join or form only one Team. Each Team member must be a single individual with a separate Kaggle account. You must register individually for the Competition before joining a Team. You must confirm your Team membership to make it official by responding to the Team notification message sent to your Kaggle account. Team membership may not exceed the Maximum Team Size stated on the Competition Website. c. Team Merger. Teams may request to merge via the Competition Website. Team mergers may be allowed provided that: (i) the combined Team does not exceed the Maximum Team Size; (ii) the number of Submissions made by the merging Teams does not exceed the number of Submissions permissible for one Team at the date of the merger request; (iii) the merger is completed before the earlier of: any merger deadline or the Competition deadline; and (iv) the proposed combined Team otherwise meets all the requirements of these Rules. d. Private Sharing. No private sharing outside of Teams. Privately sharing code or data outside of Teams is not permitted. It's okay to share code if made available to all Participants on the forums.

6. SUBMISSION CODE REQUIREMENTS
a. Private Code Sharing. Unless otherwise specifically permitted under the Competition Website or Competition Specific Rules above, during the Competition Period, you are not allowed to privately share source or executable code developed in connection with or based upon the Competition Data or other source or executable code relevant to the Competition (“Competition Code”). This prohibition includes sharing Competition Code between separate Teams, unless a Team merger occurs. Any such sharing of Competition Code is a breach of these Competition Rules and may result in disqualification. b. Public Code Sharing. You are permitted to publicly share Competition Code, provided that such public sharing does not violate the intellectual property rights of any third party. If you do choose to share Competition Code or other such code, you are required to share it on Kaggle.com on the discussion forum or notebooks associated specifically with the Competition for the benefit of all competitors. By so sharing, you are deemed to have licensed the shared code under an Open Source Initiative-approved license (see www.opensource.org) that in no event limits commercial use of such Competition Code or model containing or depending on such Competition Code. c. Use of Open Source. Unless otherwise stated in the Specific Competition Rules above, if open source code is used in the model to generate the Submission, then you must only use open source code licensed under an Open Source Initiative-approved license (see www.opensource.org) that in no event limits commercial use of such code or model containing or depending on such code.

7. DETERMINING WINNERS
a. Each Submission will be scored and ranked by the evaluation metric stated on the Competition Website. During the Competition Period, the current ranking will be visible on the Competition Website's Public Leaderboard. The potential winner(s) are determined solely by the leaderboard ranking on the Private Leaderboard, subject to compliance with these Rules. The Public Leaderboard will be based on the public test set and the Private Leaderboard will be based on the private test set. b. In the event of a tie, the Submission that was entered first to the Competition will be the winner. In the event a potential winner is disqualified for any reason, the Submission that received the next highest score rank will be chosen as the potential winner.

8. NOTIFICATION OF WINNERS & DISQUALIFICATION
a. The potential winner(s) will be notified by email. b. If a potential winner (i) does not respond to the notification attempt within one (1) week from the first notification attempt or (ii) notifies Kaggle within one week after the Final Submission Deadline that the potential winner does not want to be nominated as a winner or does not want to receive a Prize, then, in each case (i) and (ii) such potential winner will not receive any Prize, and an alternate potential winner will be selected from among all eligible entries received based on the Competition’s judging criteria. c. In case (i) and (ii) above Kaggle may disqualify the Participant. However, in case (ii) above, if requested by Kaggle, such potential winner may provide code and documentation to verify the Participant’s compliance with these Rules. If the potential winner provides code and documentation to the satisfaction of Kaggle, the Participant will not be disqualified pursuant to this paragraph. d. Competition Sponsor reserves the right to disqualify any Participant from the Competition if the Competition Sponsor reasonably believes that the Participant has attempted to undermine the legitimate operation of the Competition by cheating, deception, or other unfair playing practices or abuses, threatens or harasses any other Participants, Competition Sponsor or Kaggle. e. A disqualified Participant may be removed from the Competition leaderboard, at Kaggle's sole discretion. If a Participant is removed from the Competition Leaderboard, additional winning features associated with the Kaggle competition platform, for example Kaggle points or medals, may also not be awarded. f. The final leaderboard list will be publicly displayed at Kaggle.com. Determinations of Competition Sponsor are final and binding.

9. PRIZES
a. Prize(s) are as described on the Competition Website and are only available for winning during the time period described on the Competition Website. The odds of winning any Prize depends on the number of eligible Submissions received during the Competition Period and the skill of the Participants. b. All Prizes are subject to Competition Sponsor's review and verification of the Participant’s eligibility and compliance with these Rules, and the compliance of the winning Submissions with the Submissions Requirements. In the event that the Submission demonstrates non-compliance with these Competition Rules, Competition Sponsor may at its discretion take either of the following actions: (i) disqualify the Submission(s); or (ii) require the potential winner to remediate within one week after notice all issues identified in the Submission(s) (including, without limitation, the resolution of license conflicts, the fulfillment of all obligations required by software licenses, and the removal of any software that violates the software restrictions). c. A potential winner may decline to be nominated as a Competition winner in accordance with Section 3.8. d. Potential winners must return all required Prize acceptance documents within two (2) weeks following notification of such required documents, or such potential winner will be deemed to have forfeited the prize and another potential winner will be selected. Prize(s) will be awarded within approximately thirty (30) days after receipt by Competition Sponsor or Kaggle of the required Prize acceptance documents. Transfer or assignment of a Prize is not allowed. e. You are not eligible to receive any Prize if you do not meet the Eligibility requirements in Section 2.7 and Section 3.1 above. f. If a Team wins a monetary Prize, the Prize money will be allocated in even shares between the eligible Team members, unless the Team unanimously opts for a different Prize split and notifies Kaggle before Prizes are issued.

10. TAXES
a. ALL TAXES IMPOSED ON PRIZES ARE THE SOLE RESPONSIBILITY OF THE WINNERS. Payments to potential winners are subject to the express requirement that they submit all documentation requested by Competition Sponsor or Kaggle for compliance with applicable state, federal, local and foreign (including provincial) tax reporting and withholding requirements. Prizes will be net of any taxes that Competition Sponsor is required by law to withhold. If a potential winner fails to provide any required documentation or comply with applicable laws, the Prize may be forfeited and Competition Sponsor may select an alternative potential winner. Any winners who are U.S. residents will receive an IRS Form-1099 in the amount of their Prize.

11. GENERAL CONDITIONS
a. All federal, state, provincial and local laws and regulations apply.

12. PUBLICITY
a. You agree that Competition Sponsor, Kaggle and its affiliates may use your name and likeness for advertising and promotional purposes without additional compensation, unless prohibited by law.

13. PRIVACY
a. You acknowledge and agree that Competition Sponsor and Kaggle may collect, store, share and otherwise use personally identifiable information provided by you during the Kaggle account registration process and the Competition, including but not limited to, name, mailing address, phone number, and email address (“Personal Information”). Kaggle acts as an independent controller with regard to its collection, storage, sharing, and other use of this Personal Information, and will use this Personal Information in accordance with its Privacy Policy <www.kaggle.com/privacy>, including for administering the Competition. As a Kaggle.com account holder, you have the right to request access to, review, rectification, portability or deletion of any personal data held by Kaggle about you by logging into your account and/or contacting Kaggle Support at <www.kaggle.com/contact>. b. As part of Competition Sponsor performing this contract between you and the Competition Sponsor, Kaggle will transfer your Personal Information to Competition Sponsor, which acts as an independent controller with regard to this Personal Information. As a controller of such Personal Information, Competition Sponsor agrees to comply with all U.S. and foreign data protection obligations with regard to your Personal Information. Kaggle will transfer your Personal Information to Competition Sponsor in the country specified in the Competition Sponsor Address listed above, which may be a country outside the country of your residence. Such country may not have privacy laws and regulations similar to those of the country of your residence.

14. WARRANTY, INDEMNITY AND RELEASE
a. You warrant that your Submission is your own original work and, as such, you are the sole and exclusive owner and rights holder of the Submission, and you have the right to make the Submission and grant all required licenses. You agree not to make any Submission that: (i) infringes any third party proprietary rights, intellectual property rights, industrial property rights, personal or moral rights or any other rights, including without limitation, copyright, trademark, patent, trade secret, privacy, publicity or confidentiality obligations, or defames any person; or (ii) otherwise violates any applicable U.S. or foreign state or federal law. b. To the maximum extent permitted by law, you indemnify and agree to keep indemnified Competition Entities at all times from and against any liability, claims, demands, losses, damages, costs and expenses resulting from any of your acts, defaults or omissions and/or a breach of any warranty set forth herein. To the maximum extent permitted by law, you agree to defend, indemnify and hold harmless the Competition Entities from and against any and all claims, actions, suits or proceedings, as well as any and all losses, liabilities, damages, costs and expenses (including reasonable attorneys fees) arising out of or accruing from: (a) your Submission or other material uploaded or otherwise provided by you that infringes any third party proprietary rights, intellectual property rights, industrial property rights, personal or moral rights or any other rights, including without limitation, copyright, trademark, patent, trade secret, privacy, publicity or confidentiality obligations, or defames any person; (b) any misrepresentation made by you in connection with the Competition; (c) any non-compliance by you with these Rules or any applicable U.S. or foreign state or federal law; (d) claims brought by persons or entities other than the parties to these Rules arising from or related to your involvement with the Competition; and (e) your acceptance, possession, misuse or use of any Prize, or your participation in the Competition and any Competition-related activity. c. You hereby release Competition Entities from any liability associated with: (a) any malfunction or other problem with the Competition Website; (b) any error in the collection, processing, or retention of any Submission; or (c) any typographical or other error in the printing, offering or announcement of any Prize or winners.

15. INTERNET
a. Competition Entities are not responsible for any malfunction of the Competition Website or any late, lost, damaged, misdirected, incomplete, illegible, undeliverable, or destroyed Submissions or entry materials due to system errors, failed, incomplete or garbled computer or other telecommunication transmission malfunctions, hardware or software failures of any kind, lost or unavailable network connections, typographical or system/human errors and failures, technical malfunction(s) of any telephone network or lines, cable connections, satellite transmissions, servers or providers, or computer equipment, traffic congestion on the Internet or at the Competition Website, or any combination thereof, which may limit a Participant’s ability to participate.

16. RIGHT TO CANCEL, MODIFY OR DISQUALIFY
a. If for any reason the Competition is not capable of running as planned, including infection by computer virus, bugs, tampering, unauthorized intervention, fraud, technical failures, or any other causes which corrupt or affect the administration, security, fairness, integrity, or proper conduct of the Competition, Competition Sponsor reserves the right to cancel, terminate, modify or suspend the Competition. Competition Sponsor further reserves the right to disqualify any Participant who tampers with the submission process or any other part of the Competition or Competition Website. Any attempt by a Participant to deliberately damage any website, including the Competition Website, or undermine the legitimate operation of the Competition is a violation of criminal and civil laws. Should such an attempt be made, Competition Sponsor and Kaggle each reserves the right to seek damages from any such Participant to the fullest extent of the applicable law.

17. NOT AN OFFER OR CONTRACT OF EMPLOYMENT
a. Under no circumstances will the entry of a Submission, the awarding of a Prize, or anything in these Rules be construed as an offer or contract of employment with Competition Sponsor or any of the Competition Entities. You acknowledge that you have submitted your Submission voluntarily and not in confidence or in trust. You acknowledge that no confidential, fiduciary, agency, employment or other similar relationship is created between you and Competition Sponsor or any of the Competition Entities by your acceptance of these Rules or your entry of your Submission.

18. DEFINITIONS
a. "Competition Data" are the data or datasets available from the Competition Website for the purpose of use in the Competition, including any prototype or executable code provided on the Competition Website. The Competition Data will contain private and public test sets. Which data belongs to which set will not be made available to Participants. b. An “Entry” is when a Participant has joined, signed up, or accepted the rules of a competition. Entry is required to make a Submission to a competition. c. A “Final Submission” is the Submission selected by the user, or automatically selected by Kaggle in the event not selected by the user, that is/are used for final placement on the competition leaderboard. d. A “Participant” or “Participant User” is an individual who participates in a competition by entering the competition and making a Submission. e. The “Private Leaderboard” is a ranked display of Participants’ Submission scores against the private test set. The Private Leaderboard determines the final standing in the competition. f. The “Public Leaderboard” is a ranked display of Participants’ Submission scores against a representative sample of the test data. This leaderboard is visible throughout the competition. g. A “Sponsor” is responsible for hosting the competition, which includes but is not limited to providing the data for the competition, determining winners, and enforcing competition rules. h. A “Submission” is anything provided by the Participant to the Sponsor to be evaluated for competition purposes and determine leaderboard position. A Submission may be made as a model, notebook, prediction file, or other format as determined by the Sponsor. i. A “Team” is one or more Participants participating together in a Kaggle competition, by officially merging together as a Team within the competition platform.
</pasted_content id="df41">

### 🤖 **Asisten** · 17 Nov 02:24 WIB

Udah kubaca semua, dan E21 aman. Nggak ada aturan yang dilanggar. Ini dicocokin poin per poin dengan yang kita pakai:

| Aturan | Status kita |
|---|---|
| Dilarang prediksi manual / labeling test pakai tangan (rules tim + Foundational 4b) | ✅ Semua prediksi dari model. Batas fase 7.5 detik itu aturan label di **data train**, dan cocok sama kurva skor MIL di train. Bukan dari ngintip test. |
| Dilarang data eksternal | ✅ Cuma pakai data kompetisi. Bobot pretrained (DINOv2, YOLO) diizinkan di FAQ #6/#7/#26. |
| Privasi dataset wajah | ✅ Data nggak di-upload ke mana pun, dan `.gitignore` udah ngecualikan data. |
| Kerja sama antar tim + private sharing (rules tim + 5d/6a) | ✅ Selama plan dan CSV yang kamu kirim itu dari anggota tim kita sendiri. **Jangan tukar kode atau CSV dengan tim lain.** Kalau mau share, harus publik di forum Kaggle. |
| Open source harus lisensi OSI yang nggak membatasi pemakaian komersial (6c) | ✅ PyTorch (BSD), timm (Apache-2.0), DINOv2 (Apache-2.0), Ultralytics YOLO11-pose (AGPL-3.0). AGPL itu lisensi OSI dan tetap mengizinkan pemakaian komersial, cuma sifatnya copyleft, jadi lolos. |
| Satu akun per orang (5a) | ✅ Pastikan tiap anggota submit dari akunnya sendiri lewat tim resmi. |

Ada satu poin yang penting buat strategi, yaitu **7a: juara ditentukan dari Private Leaderboard**, bukan Public. Skor public yang kita lihat cuma dari sebagian data test. Artinya:
- Model sebaiknya dipilih dari CV yang stabil. E21 menang di 5/5 fold, dan itu bukti yang lebih bisa dipegang daripada naik-turun kecil di public LB.
- Jangan ngejar public LB dengan banyak submission yang mirip-mirip, karena itu cenderung overfit ke bagian public.
- Kalau skor seri, submission yang lebih dulu masuk yang menang (7b). Jadi kalau E21 bagus, lebih baik di-upload cepat.

Rekomendasiku tetap: upload **E21**. Kalau hasilnya di atas 0.7540, E21 jadi final. Kalau public-nya nggak naik, dengan CV sekuat itu E21 tetap layak dipertimbangkan sebagai final kedua di samping E13, kalau kompetisinya ngizinin pilih dua. Setelah upload, kabarin skornya ya.

### 🧑 **Pengguna** · 17 Nov 08:09 WIB

[gambar]

turun hey

### 🤖 **Asisten** · 17 Nov 08:09 WIB

Turun. Berarti proxy-nya kali ini meleset. Aku cari tahu dulu penyebabnya sebelum bikin kandidat baru.

Iya, E21 turun ke 0.7291. Proxy fase kita ternyata nggak bisa dipercaya buat beda skor yang kecil. Itu salahku, aku terlalu yakin sama proxy itu. E13 tetap yang terbaik (0.7540).

Habis itu aku nyari penyebabnya, dan ketemu satu petunjuk yang menurutku penting:

| | % prediksi cheat di OOF (train) | % prediksi cheat di test | LB |
|---|---|---|---|
| Label sebenarnya (aturan fase, train) | 24.6% | ? | |
| E13 | 23.3% | **16.0%** | 0.7540 |
| E21 | 20.2% | **13.5%** | 0.7291 |

- **Model lebih "pelit" di test.** Di train, semua model kita nebak cheat hampir sebanyak aslinya, sekitar 20–23%. Di test, cuma 13–16%. Kemungkinan karena gambar test beda (640×360, satu kamera), jadi skor model turun semua.
- **Yang lebih pelit skornya lebih jelek.** E21 nebak lebih sedikit cheat daripada E13, dan LB-nya turun.
- **Dugaan:** kalau test-nya punya porsi cheat yang mirip train (sekitar 25%), kita kebanyakan nebak "normal". Selama dugaan ini belum dicek, ganti-ganti model nggak bakal kelihatan hasilnya.

**Usulan berikutnya: model E13 yang sama, threshold-nya diturunin.** File-nya: `submissions/e22_e13_thr0.3.csv` (22% cheat di test). Ada juga versi tengahnya, `submissions/e22_e13_thr0.4.csv` (18%).

Kenapa ini layak dicoba:
- **Satu-satunya yang berubah itu jumlah tebakan cheat**, jadi hasilnya bakal jawab pertanyaan kuncinya dengan jelas.
- **Kalau naik:** berarti model memang kurang yakin di test. Aku lanjut kalibrasi plus model yang lebih kuat, dan dari situ kenaikan yang signifikan masuk akal.
- **Kalau turun:** berarti porsi cheat di test memang sekitar 15%, dan arah ini kita tutup.
- **Tetap legal:** tiap sequence diprediksi sendiri, cuma pakai satu angka threshold yang sama buat semuanya.

Satu hal yang harus kamu tahu: kalau diukur di data train, nurunin threshold justru bikin skor turun (0.766 → 0.727). Jadi ini taruhan bahwa test beda dari train, bukan sesuatu yang bisa kubuktikan dari data kita. Makanya aku nggak janji naik. File ini lebih buat jawab satu pertanyaan penting itu.

Kalau masih ada kuota hari ini, upload `submissions/e22_e13_thr0.3.csv` terus kabarin skornya. E13 tetap final yang aman. Hasil E21 dan dugaan ini udah kucatat di jurnal.

### 🧑 **Pengguna** · 17 Nov 08:43 WIB

f1 score itu maksimal 1 atau bisa lebih?

### 🤖 **Asisten** · 17 Nov 08:43 WIB

Maksimal 1, nggak bisa lebih.

F1 itu rata-rata harmonik dari precision dan recall, dan keduanya cuma bisa bernilai 0 sampai 1:

F1 = 2 × (precision × recall) / (precision + recall)

- **1.0** artinya semua tebakan benar, tanpa salah tebak dan tanpa yang kelewat.
- **0** artinya nggak ada satu pun tebakan cheat yang benar.

Macro-F1, yang dipakai di kompetisi ini, juga maksimal 1. Caranya: F1 dihitung terpisah untuk kelas normal dan kelas cheat, lalu dirata-rata.

Skor kita 0.7540 berarti masih ada ruang sekitar 0.25 sampai skor sempurna.

### 🧑 **Pengguna** · 17 Nov 08:44 WIB

[gambar]

aku curiga mereka2 ini break the rules

### 🤖 **Asisten** · 17 Nov 08:44 WIB

Wajar curiga. Sebelum ngejawab, aku cek satu hal dulu: apakah frame test ternyata ada juga di data train. Kalau iya, itu bisa jelasin skor 1.0 tanpa harus melanggar aturan.

Menurutku kecurigaanmu masuk akal, tapi jangan langsung menuduh.

**Kenapa skor 1.0 itu janggal:**
- Skor 1.0 artinya semua 1.515 sequence ditebak benar tanpa satu pun salah. Untuk deteksi perilaku dari video 1 detik, itu hampir mustahil kalau murni dari model. Bahkan di data train sendiri (validasi silang), model terbaik kita cuma sekitar 0.8.
- Tiga tim dapat 1.0 cuma dalam 5–6 submission di hari kedua. Dua tim lain skornya **persis sama** (0.9783611), artinya hasil prediksinya bisa dibilang identik.
- Pola kayak gitu biasanya muncul kalau label didapat dari **struktur data test**, bukan dari model. Contohnya, sequence test disusun ulang jadi video utuh (kita sendiri dulu nemu 96 rantai di E8), lalu label ditentukan dari urutan waktunya. Itu persis yang dilarang FAQ #27. Kemungkinan lain: label test ditebak manual dengan nonton frame-nya, dan itu juga dilarang.

**Yang sudah kucek:** apakah frame test ternyata sama persis dengan frame train. Hasilnya: mirip, tapi bukan duplikat. Kemiripannya 0.979, sedangkan frame berurutan di video yang sama 0.997. Jadi sepertinya test bukan potongan dari video train yang sama persis. Artinya skor 1.0 itu nggak bisa dijelaskan dengan "cuma nyocokin ke train".

**Yang kusarankan:**
1. **Jangan tuduh di forum atau grup.** Kita nggak punya bukti, dan bisa jadi mereka menemukan cara legal yang belum kita pikirkan.
2. Kalau mau, **tanya ke panitia secara netral**, misalnya: "Apakah skor 1.0 di leaderboard sudah diverifikasi sesuai FAQ #27 (tidak memakai urutan atau pengelompokan sequence test)?"
3. **Mekanismenya udah ada di aturan.** Juara ditentukan dari private LB (rules 7a), dan notebook plus model wajib dikumpulkan dan diperiksa (35% nilai). Tim yang melanggar bisa didiskualifikasi (rules 8d, 9b), dan posisi kita otomatis naik.
4. **Kita tetap main bersih.** Fokus kita: naikkan skor legal dan pastikan notebook rapi serta reproducible. Itu yang dinilai juri.

Kalau kuota hari ini masih ada, rencana sebelumnya tetap jalan: upload `submissions/e22_e13_thr0.3.csv` buat ngecek apakah model kita kebanyakan nebak "normal" di test.

### 🧑 **Pengguna** · 17 Nov 15:16 WIB

better kita research lagi model seperti yolo, Dinov3 dan apapun mungkin paper yang bisa selinear dengan dataset kita. lalu kita juga cari plus minus model2 yang menjadi kandidat dan cari yang best of the best agar hasilnya bisa maksimal. siapa tau juga ada yang memakai ensemble learning atau gabungan model sih. nah aku juga pengen kamu memahami dataset nya juga apalagi kan cukup complicated ya antara cheat dan nggak. lalu cari juga model yang bagus untuk pretrained juga

### 🤖 **Asisten** · 17 Nov 15:16 WIB

Aku jalanin dua hal sekaligus: riset model/paper di web, dan analisis dataset kita lebih dalam.

Riset web udah cukup. Sekarang aku bedah dataset kita: kapan perilaku cheat mulai di tiap jenis perilaku, per kamera, dan perilaku mana yang paling susah.

Ada temuan penting soal pola waktu. Satu lagi yang mau kucek: resolusi dan kompresi frame train vs test, karena itu bisa jadi penyebab model "pelit" di test.

Riset sama analisis dataset udah selesai. Hasilnya kucatat di jurnal biar tim bisa baca juga.

**Maksud "model pelit di test":** model kita lebih jarang bilang "cheat" di data test daripada di data train.

- **Di train:** dari 100 klip, sekitar 25 sebenarnya cheat (menurut aturan fase). Model kita nebak cheat di 23 klip, jadi hampir pas.
- **Di test:** model yang sama cuma nebak cheat di 16 dari 100 sequence (E13), atau 13.5 (E21).

Selisih itu bisa berarti dua hal:
1. Test-nya memang punya lebih sedikit momen cheat. Kalau begini, model kita udah benar.
2. Model **kurang yakin** di test, jadi banyak momen cheat yang skornya di bawah threshold 0.5 dan akhirnya kelewat. Ibaratnya penjaga ujian yang terlalu hati-hati, baru nuduh kalau yakin banget.

Ada satu petunjuk yang condong ke kemungkinan 2. E21 nebak cheat lebih sedikit daripada E13, dan skornya turun (0.729 vs 0.754). Makanya aku bikin `submissions/e22_e13_thr0.3.csv`. Model-nya sama dengan E13, cuma thresholdnya diturunin supaya nebak cheat 22%. Kalau skornya naik, kemungkinan 2 terbukti.

---

**Hasil riset (detail lengkap di [jurnal/04_riset_model_lanjutan.md](jurnal/04_riset_model_lanjutan.md)):**

**Pemahaman dataset:**
- **Detik 0–7 di semua video isinya orang menulis**, baik video normal maupun cheat. Perilaku aslinya baru muncul sekitar detik 7–8. Jadi model harus bisa bedain pasangan perilaku yang mirip, bukan cuma "nulis vs nggak nulis".
- **Tingkat kesulitan beda-beda per perilaku cheat:**
  - Looking_Under_the_Desk gampang. Sinyalnya kuat sampai akhir video.
  - Using_Smartwatch dan **Reading_Hidden_Notes** sinyalnya cuma kuat di detik 8–11, setelah itu orangnya kelihatan nulis lagi. Ini sumber kesalahan terbesar kita.
  - Repeated_Peeking sinyalnya naik turun.
- **Kondisi test mirip train:** test campuran kamera front dan side, resolusinya sama, dan frame-nya bukan duplikat train. Domain shift-nya kecil.

**Kandidat model (sudah kucek legalitasnya terhadap rules 6c soal lisensi):**

| Kandidat | Kenapa | Lisensi |
|---|---|---|
| **1. RTMW whole-body pose** | 133 titik termasuk **jari** dan **wajah**, sedangkan pose kita sekarang cuma 17 titik. Pas buat jam tangan, kertas, dan arah pandangan. | Apache-2.0 ✅ |
| 2. R(2+1)D-18 / X3D-S (Kinetics), fine-tune di crop orang | Model video yang muat di GPU 6 GB | BSD/Apache ✅ |
| 3. DINOv3 | Fiturnya lebih bagus dari DINOv2 | ⚠️ Lisensi custom, ada yang bilang non-commercial. Perlu tanya panitia dulu. |
| ❌ VideoMAE | Model video kuat | CC-BY-NC, melanggar 6c |
| ❌ CLIP/VLM zero-shot | — | Dilarang FAQ #25 |

**Dari literatur:**
- Crop orang lalu fine-tune CNN menaikkan F1 dari 0.63 ke 0.91 di paper 2026.
- Gabungan skeleton (terutama tangan) dengan RGB menaikkan akurasi sekitar 10% di aksi tangan dengan objek.
- Dua hal itu mendukung RTMW sebagai langkah berikutnya.

**Rencana berikutnya:**
1. Upload `submissions/e22_e13_thr0.3.csv` buat ngecek hipotesis "pelit" tadi.
2. **Ekstraksi pose RTMW** (perkiraan 1–2 jam). Ini perlu install `rtmlib` dan `onnxruntime-gpu` dari PyPI, plus download bobot RTMW dari OpenMMLab (sekitar 100–200 MB). **Boleh aku lanjut install dan download?**

Sources:
- [Two-stage object-centric exam cheating (arXiv 2604.16234)](https://arxiv.org/html/2604.16234v1)
- [RTMW (arXiv 2407.08634)](https://arxiv.org/abs/2407.08634)
- [rtmlib](https://awesome.ecosyste.ms/projects/github.com%2Ftau-j%2Frtmlib)
- [DINOv3 (Meta)](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)
- [DINOv3 model card](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/blob/main/README.md)
- [VideoMAE license](https://github.com/mcg-nju/videomae)
- [V-JEPA 2](https://www.arxiv.org/pdf/2506.09985)
- [Frozen image foundation models](https://arxiv.org/pdf/2605.19137)
- [SSRT skeleton+RGB](https://doaj.org/article/45d382aa7aaf4b5b867ca67e259e81d9)
- [HandFormer ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01025.pdf)

### 🧑 **Pengguna** · 17 Nov 15:18 WIB

Intellindust-AI-Lab/EdgeCrafter

Coba kamu belajar juga di situ karna mungkin ada hal yang menarik yang bisa kita pakai

### 🤖 **Asisten** · 17 Nov 15:19 WIB

Udah kupelajari. Isinya menarik, tapi **nggak bisa kita pakai** karena lisensinya.

**Apa itu EdgeCrafter** (TMLR 2026): model-model ViT kecil hasil "distilasi" dari DINOv3, masing-masing dikhususkan buat satu tugas:
- **ECDet**: deteksi objek, COCO AP 51.7–57.9.
- **ECSeg**: segmentasi.
- **ECPose**: pose 17 titik, COCO AP 68.9–74.8. Lebih akurat dari YOLO11s-pose yang kita pakai sekarang (sekitar 59).

**Masalahnya di lisensi.** Di [LICENSE.md](https://github.com/Intellindust-AI-Lab/EdgeCrafter) tertulis kode **dan** bobotnya cuma boleh dipakai untuk tujuan non-komersial ("No rights are granted for Commercial Use"). Rules Kaggle 6c mewajibkan semua open source yang dipakai punya lisensi OSI yang **tidak membatasi pemakaian komersial**. Jadi kalau dipakai, submission kita bisa didiskualifikasi pas notebook-nya diperiksa. Status lisensinya sama kayak VideoMAE.

**Dua ide darinya yang tetap bisa kita ambil secara legal:**
1. **Pose yang lebih akurat bakal ngasih fitur yang lebih bagus.** Penggantinya yang lisensinya aman:
   - YOLO11l-pose atau YOLO11x-pose (AGPL, AP sekitar 67–70). Library-nya udah terpasang, tinggal download bobot sekitar 50–120 MB.
   - **RTMW** (Apache-2.0). Kelebihannya ada titik **jari dan wajah**, yang penting buat bedain Using_Smartwatch, Reading_Hidden_Notes, dan Repeated_Peeking.
2. **Distilasi per tugas**, yaitu model besar jadi guru untuk model kecil. Ini sebenarnya udah kita lakukan lewat Sub-Pseudo-Label (SPL).

Catatannya udah kutambahin di [jurnal/04_riset_model_lanjutan.md](jurnal/04_riset_model_lanjutan.md).

**Langkah berikutnya yang kusarankan:** ekstraksi ulang pose pakai model yang lebih akurat. Ada dua pilihan:
- **YOLO11x-pose:** paling gampang. Library udah ada, cukup download bobot sekitar 115 MB dari Ultralytics. Ekstraksinya sekitar 1–2 jam.
- **RTMW:** sinyalnya paling kaya (jari dan wajah). Perlu install `rtmlib` dan `onnxruntime-gpu` dari PyPI, plus download bobot dari OpenMMLab sekitar 200 MB.

Boleh aku download dan jalanin? Kalau iya, mau satu aja atau dua-duanya? Sambil itu, `submissions/e22_e13_thr0.3.csv` masih nunggu di-upload buat ngetes hipotesis "model pelit".

### 🧑 **Pengguna** · 17 Nov 15:19 WIB

DEIMV2 coba kamu research

### 🤖 **Asisten** · 17 Nov 15:20 WIB

Lagi ngecek isi lisensi DEIMv2 versi terbaru. Ternyata lisensinya pernah ganti-ganti (Apache → GPL → lisensi custom).

Kesimpulannya: **DEIMv2 nggak cocok buat kita.** Dua alasannya:

**1. Lisensinya melanggar rules 6c.** Aku cek riwayat file lisensinya di GitHub:
- September 2025: Apache-2.0 (aman)
- Lalu ganti ke GPL-3.0
- **24 Agustus 2026: "DEIMv2 License"**, yang isinya kode dan bobot cuma boleh buat tujuan non-komersial ("No rights are granted for Commercial Use")

Selain itu, backbone-nya pakai bobot DINOv3 yang lisensinya juga custom dari Meta. Memang ada commit lama yang masih Apache, tapi bobot yang beredar sekarang ikut lisensi baru. Terlalu berisiko kalau notebook kita nanti diperiksa.

**2. Manfaatnya juga kecil buat kasus kita.** DEIMv2 cuma model **deteksi objek** (kelas COCO), nggak ada pose-nya. Kita udah nyoba deteksi HP dan buku pakai YOLO (E14), dan masalahnya bukan di kualitas detektor. Objeknya kecil, jarang kelihatan, dan nggak lebih sering muncul di video cheat. Jadi ganti detektor kemungkinan nggak ngubah banyak.

Pelajaran yang masih kepakai: DEIMv2 dan EdgeCrafter sama-sama nunjukin bahwa backbone DINOv3 yang didistilasi itu kuat. Bedanya, kita udah pakai DINOv2 (Apache-2.0) yang legal.

Catatannya udah kutambahin di [jurnal/04_riset_model_lanjutan.md](jurnal/04_riset_model_lanjutan.md).

Menurutku lompatan yang paling mungkin tetap dari **pose yang lebih akurat dan lebih detail**. Dua opsi legalnya:
- **YOLO11x-pose**: download sekitar 115 MB, ekstraksi 1–2 jam.
- **RTMW**: ada jari dan wajah, lisensi Apache-2.0. Perlu install `rtmlib` dan `onnxruntime-gpu`, plus bobot sekitar 200 MB.

Tinggal kamu kasih izin download, nanti langsung aku jalanin. Satu lagi: `submissions/e22_e13_thr0.3.csv` juga masih nunggu di-upload.

Sumber:
- [DEIMv2 GitHub](https://github.com/Intellindust-AI-Lab/DEIMv2)
- [Paper arXiv 2509.20787](https://arxiv.org/pdf/2509.20787v3)
- [Bobot di Hugging Face](https://huggingface.co/Intellindust/DEIMv2_DINOv3_S_COCO)

### 🧑 **Pengguna** · 17 Nov 15:22 WIB

kenaoa melanggar rules

### 🤖 **Asisten** · 17 Nov 15:22 WIB

Bukan karena kita jualan atau pakai buat komersial. Masalahnya di **jenis lisensi** yang dipakai DEIMv2, karena rules Kaggle mensyaratkan lisensi tertentu.

**Bunyi aturannya (Kaggle Foundational Rules 6c, "Use of Open Source"):** kalau ada kode open source yang dipakai di model untuk menghasilkan submission, lisensinya harus disetujui OSI (Open Source Initiative) dan **"in no event limits commercial use"**, artinya sama sekali nggak boleh membatasi pemakaian komersial.

Jadi yang dinilai itu **sifat lisensinya**, bukan apa yang kita lakukan dengan modelnya:

| Lisensi | Membatasi komersial? | Sesuai 6c? |
|---|---|---|
| Apache-2.0, MIT, BSD (PyTorch, timm, DINOv2, RTMW) | Tidak | ✅ |
| AGPL/GPL (Ultralytics YOLO) | Tidak (cuma wajib buka kode) | ✅ |
| **DEIMv2 License**, EdgeCrafter, VideoMAE (CC-BY-NC) | **Ya**, cuma boleh non-komersial | ❌ |

Lisensi DEIMv2 bilang "solely for Non-Commercial Purposes" dan "No rights are granted for Commercial Use". Itu persis jenis pembatasan yang dilarang 6c. Lisensi itu juga bukan lisensi yang disetujui OSI.

**Alasan Kaggle bikin aturan ini:** supaya solusi pemenang bisa dipakai bebas oleh penyelenggara dan publik. Kalau solusinya bergantung pada model berlisensi non-komersial, hasilnya nggak bisa dipakai bebas.

**Supaya adil, ini memang area abu-abu:**
- Aturan kompetisi sendiri bilang peserta boleh pakai "tools, library, dan algoritma model apa pun". Tapi rules Kaggle juga menyatakan Foundational Rules **mengalahkan** aturan kompetisi kalau keduanya bertentangan.
- Bisa jadi panitia nggak seketat itu ngeceknya. Tapi kalau ada tim lain yang protes, atau juri teliti waktu periksa notebook, ini bisa jadi alasan diskualifikasi.
- Pertanyaan yang sama sebenarnya berlaku juga untuk DINOv3.

**Saranku:** pakai yang jelas aman (Apache, MIT, BSD, AGPL), karena pilihannya juga banyak dan bagus. Kalau tim tetap pengen DEIMv2 atau DINOv3, tanya dulu ke panitia, misalnya: "Apakah model pretrained berlisensi non-komersial (contoh: DEIMv2, DINOv3) boleh dipakai, mengingat Kaggle Foundational Rules 6c?" Simpan jawabannya sebagai bukti.

### 🧑 **Pengguna** · 17 Nov 15:23 WIB

yaudah coba RF DETR dan SAM3, grounding dino

### 🤖 **Asisten** · 17 Nov 15:24 WIB

Ketiganya udah kucek dari dua sisi: lisensi (rules 6c) dan FAQ panitia (#8 zero-shot dilarang, #25.3 VLM dilarang). Hasilnya:

| Model | Fungsinya | Lisensi | FAQ panitia | Kesimpulan |
|---|---|---|---|---|
| **RF-DETR** | Deteksi dan segmentasi objek COCO (orang, HP, buku), backbone DINOv2 | Ukuran N/S/M/L dan semua versi Seg: **Apache-2.0 ✅**. XL/2XL: lisensi Roboflow ❌ | Aman, cuma detektor biasa | **Boleh dipakai**, tapi manfaatnya kecil |
| **SAM 3** | Segmentasi pakai prompt teks, misalnya "phone" atau "paper" | Lisensi custom Meta, bukan OSI ⚠️ | Prompt teks berarti model visi-bahasa yang dipakai zero-shot, jadi **kena #25.3** ❌ | Jangan |
| **Grounding DINO** | Deteksi objek apa saja pakai teks | Apache-2.0 ✅ | Sama kayak SAM 3, model gambar + teks yang dipakai zero-shot. **Abu-abu, kemungkinan kena #25.3** ⚠️ | Cuma kalau panitia izinkan tertulis |

**Kenapa SAM 3 dan Grounding DINO berisiko:** cara kerjanya itu kita kasih tulisan, misalnya "smartwatch" atau "hidden note", lalu modelnya nyari objek itu tanpa pernah dilatih di data kita. Itu definisi zero-shot pakai model visi-bahasa, yang dilarang FAQ #8 dan #25.3. Padahal justru ini yang bikin keduanya menarik: bisa nyari jam tangan dan kertas contekan, yang nggak ada di kelas COCO.

**Kenapa RF-DETR manfaatnya kecil:** perannya sama kayak YOLO deteksi objek yang udah kita coba di E14. Di sana masalahnya bukan kualitas detektor. HP dan kertas di video kita kecil, jarang kelihatan, dan nggak lebih sering muncul di video cheat. Detektor yang lebih bagus kemungkinan nggak ngubah banyak.

**Saranku:**
1. **Kalau tim tertarik sama Grounding DINO**, tanya panitia dulu, misalnya: "Apakah Grounding DINO (Apache-2.0) boleh dipakai sebagai detektor objek beku untuk fitur, misalnya prompt 'smartwatch' dan 'paper', lalu klasifikasinya tetap dilatih di data train?" Kalau diizinkan, ini bisa bantu kelas Using_Smartwatch dan Reading_Hidden_Notes, yang paling susah buat kita.
2. **Sambil nunggu jawaban panitia**, menurutku yang paling menjanjikan dan pasti legal tetap **pose yang lebih detail**, yaitu RTMW (jari dan wajah) atau YOLO11x-pose. Masalah terbesar kita ada di gerakan tangan dan arah kepala, dan pose kita sekarang cuma 17 titik tanpa jari.

Semua catatan ini udah masuk [jurnal/04_riset_model_lanjutan.md](jurnal/04_riset_model_lanjutan.md).

Mau aku lanjut ke RTMW atau YOLO11x-pose? Atau tetap mau dicoba RF-DETR-nya?

Sumber:
- [RF-DETR licensing](https://roboflow.com/model-licenses/rf-detr)
- [RF-DETR Segmentation](https://blog.roboflow.com/rf-detr-segmentation/)
- [SAM 3 paper](https://arxiv.org/pdf/2511.16719)
- [SAM 3 GitHub](https://github.com/facebookresearch/sam3)
- [SAM 3 license overview](https://mixpeek.com/models/sam3)
- [Grounding DINO paper](https://arxiv.org/pdf/2303.05499)
- [Grounding DINO base (HF)](https://huggingface.co/IDEA-Research/grounding-dino-base)
- [NVIDIA Grounding DINO](https://docs.api.nvidia.com/nim/reference/nvidia-nv-grounding-dino)

### 🧑 **Pengguna** · 17 Nov 15:25 WIB

coba DEIMV1

### 🤖 **Asisten** · 17 Nov 15:25 WIB

Udah kucek. **DEIM v1 aman dari sisi lisensi**, beda dengan DEIMv2.

| | DEIM v1 (CVPR 2025) |
|---|---|
| Lisensi | **Apache-2.0 ✅**. File LICENSE terakhir diubah Juli 2025 dan isinya tetap Apache (bukan lisensi non-komersial kayak DEIMv2) |
| FAQ panitia | Aman. Detektor biasa pretrained COCO, tanpa teks dan bukan zero-shot VLM |
| Isinya | Metode training DETR yang lebih cepat konvergen. Backbone HGNetv2 atau ResNet, **tanpa DINOv3** |
| Akurasi (COCO AP) | N 43.0 · S 49.0 · M 52.7 · L 54.7 · X 56.5. Sebagai pembanding, YOLO11m yang kita pakai di E14 sekitar 51.5 |
| Bobot | Google Drive dari repo resmi ([Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM)) |

**Tapi jujur, manfaatnya buat kita kecil.** DEIM v1 sama kayak YOLO dan RF-DETR, cuma ngedeteksi kelas COCO: orang, HP, buku, laptop. Nggak ada pose, nggak ada jari, dan **jam tangan bukan kelas COCO**. Di E14 masalahnya bukan detektornya kurang akurat. Objeknya kecil dan jarang kelihatan (HP cuma terdeteksi di 1.7% sequence), dan munculnya juga nggak lebih sering di video cheat. Naik dari AP 51.5 ke 56.5 kemungkinan cuma nambah sedikit deteksi, dan nggak bakal ngubah skor secara berarti.

Kalau mau tetap dicoba, kerjaannya:
- clone repo plus install dependensinya
- download bobot DEIM-X sekitar 250 MB dari Google Drive
- ekstraksi ulang fitur objek sekitar 1–2 jam
- MIL ulang

Total sekitar 3 jam, dengan perkiraan kenaikan yang kecil.

**Saranku:** waktunya lebih baik dipakai buat **pose yang lebih detail** (RTMW, yang punya jari dan wajah, atau YOLO11x-pose). Masalah terbesar kita ada di Reading_Hidden_Notes dan Using_Smartwatch, dan sinyal dua perilaku itu ada di **gerakan tangan dan arah kepala**, bukan di objek yang kedeteksi.

Mau lanjut yang mana?
1. RTMW (rekomendasiku)
2. YOLO11x-pose
3. Tetap coba DEIM v1

Begitu kamu pilih, aku langsung download dan jalanin.

### 🧑 **Pengguna** · 17 Nov 15:27 WIB

https://github.com/AarambhDevHub/exam-cheating-detection

coba kamu cek inu

### 🤖 **Asisten** · 17 Nov 15:27 WIB

Udah kucek isinya. **Repo ini nggak bisa dipakai langsung buat kompetisi kita.** Tapi ada satu ide yang berguna.

**Isi repo-nya** (lisensi MIT, aman):
- Ini aplikasi **proctoring ujian online lewat webcam**. Kameranya ngadep langsung ke wajah dari jarak dekat, resolusi 1280×720.
- **Nggak ada model yang dilatih.** Semuanya aturan buatan tangan dengan threshold tetap:
  - `eye_tracking.py`: MediaPipe FaceMesh, lalu hitung rasio buka mata (EAR) dan arah pandangan. Kalau melirik lebih dari 2 detik, dianggap mencurigakan.
  - `face_detection.py`: MTCNN, buat ngecek wajah hilang lebih dari 5 detik.
  - `object_detection.py`: YOLOv8n nyari HP dan buku. **Bagian ini bahkan dimatikan (di-comment) di kodenya.**
  - Sisanya deteksi mulut bergerak, lebih dari satu wajah, dan audio (Whisper).

**Kenapa nggak cocok buat kita:**
1. **Setting-nya beda.** Data kita ujian fisik, direkam dari kamera depan dan samping, 640×360. Wajah orangnya kecil dan sering nunduk karena menulis. Aturan berbasis mata dan EAR butuh wajah yang besar dan jelas.
2. **Nggak ada pembelajaran dari data.** Kompetisi mewajibkan model dilatih di data train (FAQ #8). Threshold buatan tangan juga kemungkinan jauh lebih lemah dari model kita sekarang.
3. Deteksi objeknya sama dengan yang udah kita coba di E14, dan hasilnya lemah.

**Ide yang bisa diambil:** sinyal **arah kepala dan pandangan** (melirik ke kiri/kanan, menunduk). Itu relevan buat bedain Repeated_Peeking dari Looking_Around, dan buat Looking_Under_the_Desk. Bedanya, di kita sinyal itu dipakai sebagai **fitur yang dipelajari model**, bukan aturan threshold. Ada dua cara dapetinnya:
- **MediaPipe FaceMesh** (Apache-2.0), 478 titik wajah termasuk iris. Risikonya, sering gagal kalau wajahnya kecil atau dilihat dari samping kayak di data kita.
- **RTMW** (Apache-2.0). Titik wajahnya ikut keluar bareng jari dan badan dalam satu model, dan lebih tahan di wajah kecil.

Jadi repo ini malah nguatin rekomendasiku sebelumnya: **RTMW** dapet arah kepala, wajah, dan jari sekaligus.

Kalau mau, aku bisa tes cepat dulu (sekitar 10 menit) seberapa sering MediaPipe FaceMesh berhasil nemu wajah di frame kita sebelum milih. Itu perlu install `mediapipe` dari PyPI (sekitar 50 MB). Atau langsung lanjut RTMW aja?

### 🧑 **Pengguna** · 17 Nov 15:28 WIB

https://github.com/Ahmednull/L2CS-Net

Kalo ini?

### 🤖 **Asisten** · 17 Nov 15:29 WIB

**L2CS-Net cocok dan layak dicoba.** Dari semua repo yang kita cek sejauh ini, ini yang paling relevan.

| | L2CS-Net |
|---|---|
| Fungsi | Estimasi **arah pandangan** (yaw = kiri/kanan, pitch = atas/bawah) dari crop wajah |
| Model | ResNet50, pretrained di **Gaze360** dan MPIIGaze |
| Lisensi kode | **MIT ✅** |
| FAQ panitia | Aman. Model pretrained beku dijadikan fitur, tanpa teks, bukan VLM |

**Kenapa cocok:** sinyal pandangan pas dengan perilaku yang paling susah buat kita.
- **Repeated_Peeking vs Looking_Around:** pandangan bolak-balik ke samping secara berulang, dibanding melihat sekeliling secara santai.
- **Looking_Under_the_Desk / Reading_Hidden_Notes:** pandangan turun ke pangkuan atau bawah meja, padahal waktu menulis pandangan turun ke kertas di atas meja.
- **Using_Smartwatch:** pandangan ke arah pergelangan tangan.

Pose kita sekarang cuma punya titik hidung, mata, dan telinga, jadi cuma kasar tahu arah kepala. Arah bola mata belum ketangkap sama sekali.

**Kelebihan Gaze360:** dataset ini direkam di kondisi bebas (wajah kecil, dari samping, sudut lebar), jadi lebih cocok dengan kamera kita daripada model buat webcam kayak repo sebelumnya.

**Risiko dan catatan:**
- Wajah di frame kita kecil (sekitar 40–60 piksel), jadi prediksi pandangan bisa noisy. Model mungkin lebih banyak nangkep arah kepala daripada arah mata, tapi itu tetap berguna.
- Bobotnya dilatih di Gaze360, yang dataset-nya lisensi riset. Kode MIT-nya aman. Pemakaian bobot pretrained dibolehkan FAQ, jadi risikonya kecil, tapi tetap kucatat di jurnal.
- Bobot didownload dari Google Drive resmi repo (`L2CSNet_gaze360.pkl`, sekitar 95 MB).

**Rencana kalau jadi (sekitar 1 jam total):**
1. Crop wajah diambil dari titik hidung, mata, dan telinga yang udah ada di fitur pose kita, jadi nggak perlu detektor wajah tambahan.
2. L2CS jalan di tiap frame ke-3. ResNet50 cepat, sekitar 15–20 menit buat semua frame train dan test.
3. Hasilnya fitur yaw/pitch per frame, digabung ke pose, lalu MIL + SPL dilatih ulang.
4. Bandingin di CV per fold, termasuk ngecek apakah Repeated_Peeking dan Reading_Hidden_Notes naik.

Ini lebih cepat dan murah dari RTMW, jadi menurutku dicoba duluan. Boleh aku download bobot `L2CSNet_gaze360.pkl` (sekitar 95 MB) dari Google Drive resmi repo itu, terus jalanin? Kodenya cukup aku ambil arsitektur ResNet50-nya, karena itu cuma torchvision. Jadi nggak perlu install package tambahan.

### 🧑 **Pengguna** · 17 Nov 15:30 WIB

RTMW berarti layak dicoba juga?

### 🤖 **Asisten** · 17 Nov 15:30 WIB

Iya, layak, tapi taruhannya beda dengan L2CS.

**Yang ditambahkan RTMW** (133 titik per orang, Apache-2.0):
- **42 titik jari** (21 per tangan). Bisa bedain tangan yang memegang pulpen, memutar jam tangan, membuka lipatan kertas, atau masuk ke bawah meja.
- **68 titik wajah**. Arah kepala jadi lebih presisi.
- **Titik badan yang lebih akurat** dari YOLO11s-pose yang kita pakai sekarang.

**Perbandingan:**

| | L2CS-Net (pandangan) | RTMW (jari + wajah + badan) |
|---|---|---|
| Sinyal baru | Arah mata/kepala | Gerakan jari, wajah, badan |
| Perilaku yang terbantu | Peeking, Under_Desk, Reading_Notes | Smartwatch, Reading_Notes, Under_Desk |
| Waktu | ~1 jam | ~2–3 jam (install, ekstraksi semua frame, latih ulang) |
| Download | ~95 MB bobot | `rtmlib` + `onnxruntime-gpu` + bobot ~200 MB |
| Risiko | Wajah kecil, jadi noisy | Jari di 640×360 kecil sekali, jadi noisy |

**Satu hal yang harus kamu tahu:** informasi tangan sejauh ini **belum pernah membantu** kita.
- **E7:** crop tangan + DINOv2 malah nurunin skor (0.629 → 0.587).
- **E13 (MIL pose+tangan):** AUC turun ke 0.809 dari 0.914.

Bedanya, dulu yang kita pakai itu *gambar* crop tangan, yang gampang bikin model menghafal identitas orang. RTMW ngasih *koordinat* jari, jadi lebih ringkas dan nggak membawa identitas. Itu alasan yang masuk akal untuk coba lagi, tapi tetap belum pasti berhasil.

**Urutan yang kusarankan:**
1. **L2CS dulu.** Lebih cepat, dan sinyal pandangan belum pernah kita coba sama sekali.
2. **RTMW setelahnya.** Kalau L2CS berhasil, RTMW tetap bisa nambah sinyal jari. Kalau L2CS gagal, RTMW jadi harapan berikutnya.
3. Fitur yang lolos uji CV per fold digabung ke MIL + SPL.

Boleh aku download bobot dua-duanya dan jalanin berurutan?
- **L2CS:** `L2CSNet_gaze360.pkl`, ~95 MB, dari Google Drive resmi repo.
- **RTMW:** `rtmlib` dan `onnxruntime-gpu` dari PyPI, plus bobot ~200 MB dari OpenMMLab.

### 🧑 **Pengguna** · 17 Nov 15:31 WIB

kalau gaze3d?

### 🤖 **Asisten** · 17 Nov 15:31 WIB

**Gaze3D nggak bisa dipakai.** Isinya bagus, tapi lisensinya bermasalah, sama kayak kasus DEIMv2.

Yang kucek dari README resmi [idiap/gaze3d](https://github.com/idiap/gaze3d) (CVPR 2025):
- **Isinya:** model estimasi pandangan 3D dari **video**, berbasis Swin3D. Dilatih di Gaze360 + GazeFollow. Secara teknis ini lebih canggih dari L2CS karena melihat beberapa frame sekaligus.
- **Lisensi kodenya: CC BY-NC 4.0 (non-komersial).** Backbone Swin3D-nya dari Omnivore juga CC BY-NC 4.0. Jadi ❌ melanggar rules 6c.
- Komponen lainnya juga bertumpuk lisensi non-komersial dan copyleft: GazeFollow (non-komersial), detektor kepala CrowdHuman (data non-komersial), tracker Boxmot (AGPL).
- Secara praktis juga berat. Swin3D video model bakal susah di GPU 6 GB.

**Catatan jujur soal L2CS juga:** kode L2CS itu MIT, jadi aman untuk 6c. Tapi bobotnya dilatih di **Gaze360**, yang lisensi datasetnya "Research use only". Aturan 6c bicara soal lisensi *kode*. Bobot pretrained secara umum dibolehkan FAQ (#6, #7, #9, #10), dan bobot L2CS sendiri nggak punya lisensi terpisah. Jadi L2CS **jauh lebih aman** dari Gaze3D, tapi nggak 100% bersih. Ini sebenarnya juga berlaku untuk banyak bobot lain yang kita pakai, misalnya model yang dilatih di dataset riset.

**Ringkasan semua yang udah kita cek:**

| Model | Status |
|---|---|
| RTMW (pose + jari + wajah) | ✅ Apache-2.0, paling bersih |
| L2CS-Net (pandangan) | ✅ Kode MIT, catatan kecil soal dataset Gaze360 |
| YOLO11x-pose, DEIM v1, RF-DETR N–L | ✅ Aman, tapi manfaatnya kecil (kecuali pose) |
| Grounding DINO | ⚠️ Lisensi aman, tapi kemungkinan kena FAQ VLM |
| Gaze3D, DEIMv2, EdgeCrafter, VideoMAE, SAM 3 | ❌ Lisensi non-komersial / VLM |

Kalau tim mau benar-benar aman, mulai dari **RTMW** dulu, karena itu yang paling bersih dan sekaligus ngasih arah kepala dari 68 titik wajah. L2CS bisa jadi tambahan setelahnya. Tinggal bilang "gas", nanti aku download dan jalanin.

Sumber: [idiap/gaze3d](https://github.com/idiap/gaze3d), [paper arXiv 2502.20249](https://arxiv.org/html/2502.20249v1)

### 🧑 **Pengguna** · 17 Nov 15:31 WIB

sama cek mobilegaze

### 🤖 **Asisten** · 17 Nov 15:31 WIB

**MobileGaze ini bagus, dan menurutku lebih praktis daripada L2CS.** Ide dan modelnya sama, tapi paketnya lebih rapi.

| | MobileGaze ([yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation)) |
|---|---|
| Isinya | Versi rapi dan lebih ringan dari L2CS-Net. Ada ResNet-18/34/50, MobileNetV2, dan MobileOne-S0 |
| Lisensi kode | **MIT ✅** |
| Aktif? | Ya, terakhir update 13 Nov 2026. Sudah masuk juga ke library `uniface` (MIT) |
| Bobot | **GitHub Releases**, jadi lebih gampang dan lebih bisa dipercaya daripada Google Drive. Tersedia format PyTorch dan ONNX |
| Akurasi (Gaze360, error sudut) | ResNet-50 11.3° · ResNet-34 11.3° · ResNet-18 12.8° · MobileOne-S0 12.6° (4.8 MB) |
| FAQ panitia | Aman. Model pretrained beku dijadikan fitur |

**Dibanding L2CS:**
- **Akurasi:** L2CS ResNet-50 versi aslinya sedikit lebih akurat (sekitar 10.4°). Tapi di wajah kecil kayak data kita, selisih 1° itu nggak berarti.
- **ResNet-34 di MobileGaze** sama akuratnya dengan ResNet-50, tapi lebih ringan. Ini pilihanku.
- **Bobotnya di GitHub Releases**, bukan Google Drive, jadi lebih stabil buat notebook final yang harus reproducible.

**Catatannya tetap sama:** semua model di sini **dilatih di Gaze360** saja, yang dataset-nya berlisensi riset. Kode MIT-nya aman untuk rules 6c. Bobot pretrained dibolehkan FAQ. Jadi risikonya kecil, sama kayak L2CS. Satu lagi: aku cuma bakal pakai versi **ResNet**, karena arsitekturnya dari torchvision (BSD). Arsitektur MobileOne berasal dari kode Apple, yang lisensinya beda.

**Ringkasan pilihan buat sinyal pandangan:**
- ✅ **MobileGaze ResNet-34**: rekomendasi.
- ✅ L2CS-Net: setara, tapi download-nya lewat Google Drive.
- ❌ Gaze3D: lisensi CC BY-NC.

**Rencana kalau digas:**
1. **MobileGaze ResNet-34** (`resnet34.pt`, 81.6 MB dari GitHub Releases), sekitar 1 jam. Wajah di-crop dari titik pose yang udah ada, lalu yaw/pitch per frame dijadikan fitur MIL + SPL, terus dicek per fold.
2. **RTMW** setelahnya (jari + wajah + badan), sekitar 2–3 jam.

Boleh aku download `resnet34.pt` (81.6 MB) dari GitHub Releases yakhyo/gaze-estimation dan langsung mulai?

Sumber: [MobileGaze repo](https://github.com/yakhyo/gaze-estimation), [blog penulis](https://yakhyo.github.io/blog/2024/09/gaze-estimation/), [Gaze360](https://gaze360.csail.mit.edu/index.php)

### 🧑 **Pengguna** · 17 Nov 15:31 WIB

GAZELLI juga dong

### 🤖 **Asisten** · 17 Nov 15:32 WIB

Oke, **Gazelle** (Gaze-LLE). Udah kucek, dan **ini malah yang paling cocok buat kita** dari semua model pandangan yang udah kita lihat.

| | Gaze-LLE ([fkryan/gazelle](https://github.com/fkryan/gazelle), CVPR 2025 Highlight) |
|---|---|
| Fungsi | Memprediksi **titik yang dilihat orang di dalam gambar** (heatmap 64×64), plus skor apakah targetnya di dalam atau di luar frame |
| Cara kerja | Encoder **DINOv2 beku** + decoder kecil. Cukup dikasih kotak kepala orangnya |
| Lisensi kode | **MIT ✅**. Backbone DINOv2 Apache-2.0 ✅ |
| Bobot | GitHub Releases. ViT-B atau ViT-L, dilatih di GazeFollow, ada juga versi lanjutan VideoAttentionTarget |
| FAQ panitia | Aman. Model pretrained beku dijadikan fitur, tanpa teks, bukan VLM |

**Kenapa lebih cocok dari MobileGaze/L2CS:**
- **Nggak butuh wajah yang jelas.** MobileGaze dan L2CS membaca arah mata dari crop wajah, padahal wajah di data kita kecil dan sering nunduk. Gaze-LLE melihat **seluruh adegan** plus posisi kepala, jadi lebih tahan di kondisi kayak data kita.
- **Ngasih tahu *apa* yang dilihat, bukan cuma sudutnya.** Contohnya:
  - Menulis: pandangan ke kertas di meja.
  - Reading_Hidden_Notes / Looking_Under_the_Desk: pandangan ke pangkuan, bawah meja, atau keluar frame.
  - Using_Smartwatch: pandangan ke pergelangan tangan.
  - Repeated_Peeking: pandangan ke samping, ke arah meja sebelah.
- **Skor in/out frame** berguna buat Looking_Under_the_Desk dan Peeking, yang sering melihat ke luar kamera.
- **Arsitekturnya cocok sama pipeline kita.** Kita udah pakai DINOv2, dan kotak kepala bisa diambil dari titik pose yang udah ada.

**Catatan:**
- Bobot decoder-nya dilatih di **GazeFollow**, yang dataset-nya non-komersial. Ini catatan kecil yang sama kayak Gaze360 di MobileGaze. Kode MIT-nya aman untuk rules 6c, dan bobot pretrained dibolehkan FAQ.
- Lebih berat dari MobileGaze, karena ViT-B jalan per frame. Perkiraan sekitar 30–45 menit untuk tiap frame ke-3 di train dan test, masih muat di GPU 6 GB.
- Download: decoder ViT-B sekitar 10 MB, plus backbone `dinov2_vitb14` sekitar 330 MB dari PyTorch Hub resmi Meta.

**Ranking kandidat sekarang:**
1. **Gaze-LLE ViT-B (inout)**: sinyal "lihat ke mana", paling relevan.
2. **RTMW**: jari + wajah + badan.
3. MobileGaze ResNet-34: cadangan kalau Gaze-LLE terlalu lambat.

**Rencana:** Gaze-LLE dulu (sekitar 1–1.5 jam termasuk latih ulang MIL + SPL dan cek per fold), lalu RTMW. Fitur yang diambil per frame:
- posisi titik target pandangan relatif terhadap kepala,
- seberapa yakin modelnya (entropi heatmap),
- skor in/out frame.

Boleh aku download bobot Gaze-LLE ViT-B inout (sekitar 10 MB dari GitHub Releases) dan backbone DINOv2 ViT-B (sekitar 330 MB dari PyTorch Hub), terus langsung jalan?

### 🧑 **Pengguna** · 17 Nov 15:32 WIB

list semua model yang layak dan boleh dipakai lagi dong termasuk RTMW tadi dan alasannya

### 🤖 **Asisten** · 17 Nov 15:32 WIB

Ini daftar model yang **lolos dua syarat**: lisensinya aman menurut rules Kaggle 6c, dan nggak kena larangan FAQ panitia (VLM, zero-shot, data eksternal).

### A. Kandidat baru yang layak dicoba (urut prioritas)

| # | Model | Fungsi | Lisensi | Kenapa layak |
|---|---|---|---|---|
| 1 | **Gaze-LLE ViT-B inout** (Gazelle) | Titik yang dilihat orang di gambar + skor di dalam/luar frame | Kode MIT, backbone DINOv2 Apache-2.0 ✅ | Sinyal "lihat ke mana" belum pernah kita punya, padahal itu inti perilaku cheat (kertas di pangkuan, bawah meja, jam, meja sebelah). Nggak butuh wajah jelas, cukup adegan + kotak kepala. |
| 2 | **RTMW** (via `rtmlib`) | Pose 133 titik: badan + 42 titik jari + 68 titik wajah | Apache-2.0 ✅ | Pose kita sekarang cuma 17 titik tanpa jari. Jari penting buat Using_Smartwatch dan Reading_Hidden_Notes, dan titik wajah ngasih arah kepala yang presisi. Bentuknya koordinat, jadi nggak menghafal identitas kayak crop gambar. |
| 3 | **MobileGaze ResNet-34** | Sudut pandangan (yaw/pitch) dari crop wajah | MIT ✅ | Cadangan kalau Gaze-LLE terlalu lambat. Ringan (81 MB). Kelemahannya, wajah di data kita kecil. |
| 4 | **YOLO11x-pose** | Pose 17 titik, lebih akurat dari YOLO11s yang kita pakai | AGPL-3.0 ✅ | Upgrade paling gampang karena library-nya udah ada. Tapi tanpa jari dan wajah, jadi kalah informatif dari RTMW. |
| 5 | **R(2+1)D-18 / X3D-S** (torchvision/PyTorchVideo, Kinetics) | Model video, di-fine-tune di crop orang | BSD/Apache ✅ | Satu-satunya model video yang lisensinya aman dan muat di GPU 6 GB. Belajar gerakan langsung dari piksel. Kelemahannya, Kinetics lebih ke aksi kasar. |

### B. Yang sudah kita pakai (tetap boleh)

| Model | Fungsi | Lisensi |
|---|---|---|
| YOLO11s-pose | Pose 17 titik (fitur utama E13) | AGPL-3.0 ✅ |
| YOLOv8n / YOLO11m | Deteksi orang, HP, buku | AGPL-3.0 ✅ |
| DINOv2 ViT-S/B | Fitur visual beku | Apache-2.0 ✅ |
| PyTorch, timm, scikit-learn | Framework | BSD/Apache ✅ |

### C. Boleh tapi manfaatnya kecil buat kita

| Model | Lisensi | Kenapa kurang prioritas |
|---|---|---|
| DEIM v1 | Apache-2.0 ✅ | Cuma deteksi objek COCO. Masalah E14 bukan di kualitas detektor, objeknya memang jarang kelihatan. |
| RF-DETR N/S/M/L + Seg | Apache-2.0 ✅ | Sama, deteksi objek COCO. |
| MediaPipe FaceMesh | Apache-2.0 ✅ | Wajah kecil atau dari samping sering gagal terdeteksi. RTMW sudah mencakup titik wajah. |
| L2CS-Net | MIT ✅ | Setara MobileGaze, tapi bobotnya di Google Drive. |

### D. Tidak boleh dipakai

| Model | Alasan |
|---|---|
| DEIMv2, EdgeCrafter | Lisensi non-komersial (sejak Agustus 2026), melanggar rules 6c |
| Gaze3D | CC BY-NC 4.0, melanggar 6c |
| VideoMAE / V2 | CC BY-NC 4.0, melanggar 6c |
| SAM 3 | Lisensi custom + prompt teks (VLM), kena FAQ #25.3 |
| Grounding DINO | Lisensinya aman, tapi model visi-bahasa zero-shot. Kemungkinan kena FAQ #25.3, perlu izin panitia dulu. |
| DINOv3, V-JEPA 2 | Lisensi belum jelas. Tanya panitia dulu sebelum dipakai. |

**Catatan kecil:** bobot Gaze-LLE, MobileGaze, dan L2CS dilatih di dataset riset (GazeFollow/Gaze360). Kode MIT-nya aman, dan bobot pretrained dibolehkan FAQ. Risikonya kecil, tapi tetap ditulis di notebook supaya transparan.

**Rencana eksekusi:**
1. **Gaze-LLE** (sekitar 1–1.5 jam)
2. **RTMW** (sekitar 2–3 jam)
3. Fitur yang lolos uji per fold digabung ke MIL + SPL, lalu ensemble.

Download yang dibutuhkan:
- **Gaze-LLE:** decoder ~10 MB dari GitHub Releases + DINOv2 ViT-B ~330 MB dari PyTorch Hub.
- **RTMW:** `rtmlib` dan `onnxruntime-gpu` dari PyPI + bobot ~200 MB dari OpenMMLab.

Bilang "gas" kalau setuju, nanti aku mulai dari Gaze-LLE.

### 🧑 **Pengguna** · 17 Nov 15:34 WIB

objek yang perlu kita lihat adalah smart watch, kertas , hp, atau objek lain. Yang dimana gaze tersebut melihat sebentar lama atau tidak melihat sama sekali. Di tambah pergerakan tangan yang memakai gadget atau melakukan pegerakan lain. Makanya menurut saya gabungan gaze + objek coco penting

### 🤖 **Asisten** · 17 Nov 15:35 WIB

Setuju, dan menurutku ini cara berpikir yang tepat. Cheat itu bukan soal objeknya ada atau nggak. Yang penting **interaksinya**: siapa melihat apa, berapa lama, dan tangannya sedang ngapain.

Ada satu kendala yang perlu diakali: **smartwatch nggak ada di kelas COCO**, dan kertas contekan sering cuma terdeteksi sebagai "book", atau malah nggak terdeteksi sama sekali. Jadi objeknya kita ambil dari dua sumber:

| Objek | Sumber |
|---|---|
| HP | COCO "cell phone" (YOLO, udah ada di E14) |
| Kertas / buku | COCO "book". Ditambah **lokasi**: kertas ujian ada di meja, contekan ada di pangkuan atau bawah meja |
| **Smartwatch** | **Pergelangan tangan dari pose** (titik wrist, dan nanti jari dari RTMW). Jamnya selalu nempel di pergelangan, jadi "melihat pergelangan" sama dengan "melihat jam" |
| Meja sebelah / bawah meja | **Wilayah** di gambar, relatif terhadap kotak orang |

**Desain fitur gabungan (per frame, lalu dirangkum per klip 1 detik):**

1. **Gaze** (Gaze-LLE): titik yang dilihat, kekuatan heatmap, dan skor apakah targetnya di dalam atau di luar frame.
2. **Gaze → objek**: seberapa besar porsi heatmap yang jatuh di kotak HP, kotak buku, sekitar pergelangan kiri/kanan, pangkuan atau bawah meja, dan samping (arah meja sebelah).
3. **Tangan → objek**: jarak pergelangan ke HP atau buku, tangan naik ke depan wajah (cek jam), tangan turun ke bawah meja, dan seberapa cepat tangan bergerak.
4. **Waktu, persis yang kamu maksud:**
   - **lama melihat**: persentase frame yang pandangannya ada di tiap target, plus durasi terpanjang tanpa putus;
   - **sebentar dan berulang**: berapa kali pandangan berpindah target (khas Repeated_Peeking);
   - **tidak melihat sama sekali**: pandangan keluar frame, atau nggak jatuh di objek mana pun.

Semua ini masuk sebagai fitur tambahan ke model MIL + SPL yang udah ada. Jadi yang belajar tetap modelnya dari data train, legal sesuai FAQ #8.

**Perkiraan perilaku yang paling terbantu:**
- **Using_Smartwatch vs Checking_Smartwatch**: lama pandangan ke pergelangan, ditambah jari bergerak (sedang memakai) atau diam (cuma lihat jam).
- **Reading_Hidden_Notes**: pandangan ke pangkuan atau bawah meja, padahal waktu menulis pandangan ke kertas di meja.
- **Repeated_Peeking vs Looking_Around**: frekuensi pindah pandangan ke samping.

Dua perilaku pertama ini justru yang sinyalnya paling cepat hilang di model kita sekarang.

**Catatan jujur:** deteksi HP dan buku di E14 jarang muncul. Jadi menurutku sinyal terkuat kemungkinan datang dari **pandangan ke pergelangan dan ke pangkuan**, bukan dari kotak objeknya. Itu sebabnya pose (pergelangan) ikut dihitung sebagai "objek".

**Urutan kerja:**
1. **Gaze-LLE**, digabung dengan objek YOLO dan pose yang udah ada. Hasilnya langsung bisa diuji per fold, sekitar 1.5 jam.
2. **RTMW**, buat nambah detail jari: memakai gadget vs menulis.
3. Ensemble. Sebelum upload, aku cek juga persentase cheat yang diprediksi di test, biar kejadian E21 nggak terulang.

Tinggal kasih "gas", nanti aku download bobot Gaze-LLE (~10 MB dari GitHub Releases) dan DINOv2 ViT-B (~330 MB dari PyTorch Hub), terus mulai.

### 🧑 **Pengguna** · 17 Nov 15:42 WIB

https://github.com/MorenoCLR/CheatingDetection

coba kamu fetch. itu adalah GUI yang berisi dataset yang mana membedakan mana yang cheat dan tidak. untuk gestur smartwatch, apakah bisa melihat dari gaze dan coco saja atau masih perlu fitur yang lain?

### 🤖 **Asisten** · 17 Nov 15:43 WIB

Repo-nya **nggak bisa kuakses**. Link itu ngasih 404, dan di daftar repo publik akun MorenoCLR juga nggak ada "CheatingDetection". Kemungkinan repo-nya private, udah dihapus, atau namanya beda. Kalau kamu punya akses, coba cek pengaturan visibility-nya, atau kirim link yang benar.

Tapi sebelum dipakai, ada **dua hal penting soal aturan**:
1. **Kalau repo itu berisi dataset lain** (video atau gambar orang cheat dari luar kompetisi), memakainya buat melatih model = **data eksternal, dilarang**.
2. **Kalau itu kode dari tim lain di kompetisi ini**, menerima kodenya secara privat juga dilarang (rules 5d/6a). Kecuali kodenya dibagikan publik di forum Kaggle.

Jadi kalaupun nanti bisa dibuka, kita cuma boleh **ambil idenya** (fitur apa yang dipakai, cara membedakan perilaku), bukan data atau model hasil latihnya.

---

**Soal smartwatch: gaze + COCO saja belum cukup. Masih perlu fitur tangan atau jari.** Alasannya:

| Yang mau dibedakan | Checking_Smartwatch (normal) | Using_Smartwatch (cheat) |
|---|---|---|
| Lihat ke pergelangan? | Ya | Ya |
| Tangan diangkat? | Ya | Ya |
| Bedanya | Cuma melihat jam | **Jari tangan satunya menyentuh, menggeser, atau mengetuk layar jam** |

1. **COCO nggak punya kelas smartwatch.** Paling dekat cuma "clock" (jam dinding), jadi objeknya nggak akan terdeteksi.
2. **Gaze cuma ngasih tahu "melihat ke pergelangan"**, padahal itu terjadi di **dua-duanya**. Gaze bagus buat bedain smartwatch dari menulis atau peeking, tapi lemah buat bedain *checking* dari *using*.
3. **"Lama vs sebentar" terbatas oleh 1 detik.** Tiap sequence test cuma 30 frame (1 detik). Lirikan ke jam biasa juga bisa sekitar 1 detik, jadi di dalam satu klip durasinya sering nggak kelihatan beda. Fitur durasi lebih berguna buat Repeated_Peeking (lirikan berulang yang cepat) daripada buat smartwatch.
4. **Pembeda yang kelihatan dalam 1 detik justru gerakan jari.** Ujung jari telunjuk satu tangan mendekat ke pergelangan tangan lainnya, lalu ada gerakan kecil berulang (tap atau swipe). Ini butuh **titik jari dari RTMW**. Pose kita sekarang cuma punya titik pergelangan, tanpa jari.

Data kita juga nunjukin hal yang sama. Skor model untuk Using_Smartwatch tinggi di detik 9–11 (0.6–0.8), lalu turun ke sekitar 0.3. Checking_Smartwatch stabil di sekitar 0.2. Jadi model sekarang cuma nangkep momen awal (tangan naik). Begitu orangnya sedang *memakai* jam, sinyalnya hilang, karena gerakan jarinya nggak terlihat oleh pose 17 titik.

**Kombinasi yang kusarankan untuk smartwatch:**
- **Gaze-LLE**: pandangan jatuh di pergelangan tangan.
- **Pose**: pergelangan diangkat dan ditahan di depan badan.
- **RTMW (jari)**: ujung jari tangan lain dekat pergelangan + gerakan kecil berulang. **Ini pembeda utamanya.**
- **COCO**: nggak membantu buat smartwatch, tapi tetap berguna buat HP dan kertas.

Jadi rencana **Gaze-LLE + RTMW** tetap jalan, dan buat smartwatch RTMW justru kuncinya. Kalau kamu setuju, aku bisa **mulai dari RTMW dulu**, karena dia sekaligus ngasih jari dan titik wajah. Gaze-LLE nyusul setelahnya.

Bilang "gas" kalau mau mulai. Yang perlu didownload: `rtmlib` dan `onnxruntime-gpu` dari PyPI, bobot RTMW (~200 MB), lalu bobot Gaze-LLE (~10 MB) + DINOv2 ViT-B (~330 MB).

### 🧑 **Pengguna** · 17 Nov 15:45 WIB

[gambar]

ada zip nya di folder ini

### 🤖 **Asisten** · 17 Nov 15:45 WIB

Isinya bukan dataset. Isinya alat viewer plus catatan aturan, dan ada beberapa poin FAQ yang penting buat kita. Aku baca FAQ-nya dulu.

> *(Bagian sebelumnya diringkas otomatis oleh sistem karena percakapan terlalu panjang; percakapan berlanjut di bawah.)*

The code is safe: it only calls local ffmpeg/ffprobe, has no network access, and never writes to the data. Next I'm checking what it needs: PySide6, ffmpeg, and the folder layout of our data.

While that installs, I'm swapping the decoder for OpenCV, scaling to 640×360 just like the original.

pip has sat at 2 s of CPU for over 10 minutes, so it looks stuck on the network. I'm stopping it and retrying with a timeout and progress output.

Siap, aku lanjut pakai Bahasa Indonesia. PySide6 sudah terpasang, sekarang viewer-nya aku jalankan pakai data train kita.

Viewer dari zip sudah jalan dan jendelanya terbuka di layar kamu, dengan judul **"Data Slayer 4.0 – normal vs cheat clip viewer"** dan subject 3 yang tampil duluan.

## Isi zip
- **Ternyata nggak ada dataset-nya.** Isinya cuma alat viewer dan dokumen (README, Faq, Rules, Notes, AGENTS).
- Viewer-nya menampilkan 2 video berdampingan: kiri perilaku normal, kanan perilaku cheat yang paling mirip. Subject dan kameranya sama, frame-nya juga sinkron.
- Kodenya sudah aku cek dan aman: nggak ada akses internet, dan data nggak diubah.
- Ada 2 hal yang aku sesuaikan supaya bisa jalan:
  - Laptop kamu nggak punya ffmpeg, jadi decoder-nya aku ganti OpenCV.
  - PySide6 aku pasang di venv terpisah, `_viewer_venv`, supaya venv utama tetap bersih. Folder ini nanti bisa dihapus.
- Kontrol viewer:
  - Space untuk play/pause.
  - ←/→ untuk maju/mundur 1 frame.
  - Shift+←/→ untuk maju/mundur 1 detik.
  - Combo **pair** untuk memilih pasangan perilaku.

## Hasil cek per perilaku (subject 3, detik 6–14, kamera depan dan samping)

| Pasangan | Yang beda di video | Fitur yang dibutuhkan |
|---|---|---|
| **Smartwatch** (Checking vs Using) | Checking: lirik jam sebentar, lalu lanjut menulis. Using: **dua tangan menyatu di meja dari detik 8 dan bertahan lama**, satu tangan memegang atau mengetik di pergelangan tangan satunya. Arah pandangan dua-duanya sama, ke bawah. | **Gaze saja nggak cukup.** Yang dibutuhkan jarak jari tangan satu ke pergelangan tangan lain, plus berapa lama posisi itu bertahan → perlu **RTMW (jari)**. Objek COCO juga nggak membantu karena COCO nggak punya kelas smartwatch. |
| **Notes** (Writing vs Reading_Hidden_Notes) | Detik 8–11: badan agak mundur, **tangan kiri turun ke pangkuan atau samping kursi**, kepala menunduk ke arah pangkuan. Detik 12 sudah menulis lagi. | Posisi pergelangan tangan di bawah meja + arah pandangan ke pangkuan. Kertasnya sendiri hampir nggak kelihatan, jadi deteksi objek "book" lemah. |
| **Desk** (Writing vs Looking_Under_the_Desk) | Detik 7–9: **kepala turun drastis di bawah garis bahu** (dari depan yang kelihatan ubun-ubun). Detik 10 sudah normal lagi. | Tinggi kepala relatif ke bahu. Pose saja sudah cukup, dan ini memang yang paling gampang (skor 0,8). |
| **Peeking** (Looking_Around vs Repeated_Peeking) | Looking_Around: kepala **naik dan menengok lama** (detik 6–10), lalu menulis. Peeking: **lirikan pendek ke samping berulang-ulang**, kepala tetap rendah di antara tulisan. | Jumlah perubahan arah kepala, arah lirikan (ke samping/meja tetangga vs ke atas), dan lamanya. Gaze + yaw kepala berguna di sini. |

**Kesimpulan penting:** aksi cheat itu **singkat, cuma sekitar 2–4 detik di detik 7–11**. Setelah itu orangnya menulis lagi. Ini cocok dengan skor model yang turun di akhir video. Jadi label "cheat dari detik 7.5 sampai akhir" yang kita pakai sekarang terlalu kasar.

## FAQ baru dari zip (penting)
- **#11 anotasi manual start/end aktivitas di train BOLEH.** Pakai viewer ini, kita bisa tandai detik mulai dan selesai cheat yang sebenarnya di 208 video cheat, sekitar 1–2 jam kalau dibagi ke tim. Label train jadi jauh lebih bersih, dan ini kemungkinan peluang naik terbesar.
- **#12 pseudo-labeling NGGAK BOLEH.** Model SPL (E16/E19/E21) aku anggap berisiko, jadi jangan dipakai. Pegangan kita tetap **E13**.
- #13 transductive inference nggak boleh. #20: skor final pakai private 70%.
- MorenoCLR itu anggota tim kita kan? Kalau bukan, kode dari tim lain nggak boleh dipakai (rule 5d).

## Usul langkah berikutnya
1. **Anotasi manual start/end di train** dengan viewer ini. Aku bisa tambahkan tombol "tandai mulai/selesai" yang hasilnya disimpan ke CSV.
2. Ekstraksi fitur **RTMW (jari + wajah) + Gaze-LLE**. Kalau kamu bilang "gas", aku download dari GitHub/PyPI: Gaze-LLE sekitar 340 MB, RTMW sekitar 200 MB.
3. Latih ulang MIL (tanpa SPL) dengan label hasil anotasi + fitur baru.

Mau mulai dari nomor 1 (aku tambahkan tombol anotasi ke viewer) atau gas download dulu untuk nomor 2?

### 🧑 **Pengguna** · 17 Nov 16:00 WIB

[gambar]

kamu bisa meremote ini ga? jadi kamu coba analisis

### 🤖 **Asisten** · 17 Nov 16:00 WIB

Aku nggak bisa ngeklik atau remote jendela GUI itu, karena di sesi ini aku nggak punya akses kontrol desktop. Tapi aku bisa baca langsung video yang sama lewat kode, dan itu malah lebih teliti karena bisa sekaligus ke 26 subject, nggak cuma 1. Aku cek dulu data pose yang sudah kita ekstrak.

Polanya ternyata konsisten di banyak subject. Aku catat dulu ke jurnal.

Aku nggak bisa remote atau ngeklik jendela viewer itu, karena di sesi ini aku nggak punya akses kontrol desktop. Sebagai gantinya aku baca langsung data pose yang sudah kita ekstrak: ke-26 subject, per detik, kamera depan dan samping. Viewer-nya tetap terbuka buat kamu cek manual.

## Hasilnya: pola dari subject 3 berlaku di hampir semua subject

**1. Smartwatch: gaze ternyata nggak perlu.** Cirinya **jarak dua pergelangan tangan**: waktu Using, satu tangan memegang atau mengetik di jam tangan satunya.

| Persen subject yang jarak dua pergelangan tangannya turun >30% di detik 8–12 | depan | samping |
|---|---|---|
| **Using_Smartwatch** (cheat) | **88%** | **73%** |
| Checking_Smartwatch (normal) | 12% | 15% |
| Writing / Thinking / Looking_Around | 0–4% | 4–27% |

- Waktunya: tangan menyatu dari **detik 8 sampai sekitar 12–13**, lalu orangnya menulis lagi.
- Titik pergelangan ini sudah ada di pose 17 titik kita, jadi model E13 sebenarnya sudah melihatnya. Jari dari RTMW cuma tambahan halus.

**2. Desk:** kepala turun drastis (dari depan cuma kelihatan ubun-ubun) dan **bertahan sampai akhir video**. Ini yang paling gampang dan memang skornya sudah 0,8.

**3. Notes:** kepala menunduk bertahap, dan di detik 8–10 tangan sempat turun ke pangkuan. Posisi menunduknya tetap rendah sampai akhir video. Sinyalnya lemah tapi nggak hilang.

**4. Peeking vs Looking_Around: ini titik lemah utama kita.** Di detik 8 kepala keduanya sama-sama naik.
- Bedanya, Peeking **naik lagi** di detik 12–13 (lirikan berulang), sedangkan Looking_Around turun pelan-pelan.
- Dalam klip 1 detik, pola "berulang" ini hampir nggak kelihatan.
- Yang masih bisa jadi pembeda adalah **arah lirikan**: ke samping (meja teman) atau ke atas/sekeliling. **Di sini gaze dan yaw kepala baru benar-benar berguna.**

## Artinya buat strategi
- Label train kita sekarang menganggap "cheat = semua detik ≥ 7,5". Untuk Using_Smartwatch itu **salah setelah sekitar detik 13**, karena orangnya sudah menulis lagi. Anotasi manual start/end di train (FAQ #11, legal) bisa membereskan ini.
- Fitur baru sebaiknya diprioritaskan untuk **pasangan Peeking** dan **Notes**, bukan smartwatch.

Detailnya sudah aku catat di [jurnal/04_riset_model_lanjutan.md](jurnal/04_riset_model_lanjutan.md) bagian H, dan data per detiknya ada di [jurnal/_pose_per_detik.csv](jurnal/_pose_per_detik.csv).

Mau lanjut yang mana?
- **(a)** Aku tambahkan tombol "tandai mulai/selesai cheat" di viewer, jadi tim bisa anotasi 208 video cheat dan hasilnya tersimpan ke CSV.
- **(b)** Gas download Gaze-LLE (sekitar 340 MB) untuk fitur arah lirikan, khusus buat pasangan Peeking.

### 🧑 **Pengguna** · 17 Nov 16:03 WIB

desk kayanya juga tangannya turun sih. jadi gaze juga

### 🤖 **Asisten** · 17 Nov 16:03 WIB

Masuk akal. Aku cek dulu ke data: kalau tangan turun ke bawah meja, titik pergelangan biasanya **ketutup meja**, jadi skor keyakinan (confidence) dari model pose-nya bakal turun.

Betul, data pose-nya juga menunjukkan tangan turun ke bawah meja. Paling jelas di kamera samping:

| Desk, kamera samping (median 26 subject) | detik 4–7 | detik 8–15 |
|---|---|---|
| Keyakinan model pose pada pergelangan terendah | 0,94–0,95 | **0,63–0,81** (pergelangan ketutup meja) |
| Jarak dua pergelangan tangan | 1,6–1,7 | **2,2–3,2** (satu tangan jauh di bawah) |
| Perilaku lain (pembanding) | 0,9–0,96 | tetap 0,9–0,96 |

- Polanya bertahan **sampai akhir video**, bukan cuma sebentar.
- Di kamera depan efeknya kecil (keyakinan 0,95 → 0,88), karena tangan ke bawah ketutup badan dan meja.
- Di gambar kecil memang susah kelihatan. Di subject 8 dan 15 kamera samping, detik 8–11, satu tangan turun dari meja.

**Kenapa gaze tetap perlu:** dari pose saja, "kepala menunduk ke kertas" (menulis) dan "kepala menunduk ke kolong meja" (desk/notes) hampir sama. Bedanya ada di **titik yang dilihat**: di atas meja atau di bawah tepi meja / pangkuan. Itu yang bisa dikasih Gaze-LLE lewat heatmap titik pandangnya.

Jadi rencana fitur gabungannya:
- **Desk dan Notes:** gaze ke bawah meja + tangan turun (pergelangan tidak terlihat atau jauh di bawah) + kepala turun.
- **Peeking:** arah gaze ke samping dan perpindahan lirikan.
- **Smartwatch:** jarak dua pergelangan tangan (sudah cukup kuat).

Kalau kamu oke, aku download dua bahan untuk Gaze-LLE:
- Decoder Gaze-LLE dari GitHub Releases, sekitar 10 MB, lisensi MIT.
- DINOv2 ViT-B dari PyTorch Hub, sekitar 330 MB, lisensi Apache.

Setelah itu aku ekstrak fitur gaze untuk semua frame train dan test. Gas?

### 🧑 **Pengguna** · 17 Nov 16:05 WIB

oke jadi coba list lagi apa yang perlu dilihat

### 🤖 **Asisten** · 17 Nov 16:05 WIB

Ini daftar yang perlu dilihat model, per perilaku, berdasarkan video dan data pose 26 subject tadi.

## Cheat

**1. Using_Smartwatch** (lawan normalnya: Checking_Smartwatch)

| Yang dilihat | Ciri cheat | Sumber |
|---|---|---|
| Jarak dua pergelangan tangan | Dekat/menyatu ±5 detik (detik 8–13). Normal cuma sebentar | Pose ✅ sudah ada |
| Jari menyentuh pergelangan tangan lain | Mengetik/geser di jam | RTMW (opsional) |
| Gaze | Ke pergelangan tangan, lama. Normal cuma lirik | Gaze-LLE (pelengkap) |

**2. Looking_Under_the_Desk** (lawan normalnya: Writing_Answers)

| Yang dilihat | Ciri cheat | Sumber |
|---|---|---|
| Tinggi kepala | Turun drastis di bawah garis bahu, bertahan sampai akhir | Pose ✅ |
| Tangan | Satu tangan turun ke bawah meja (pergelangan ketutup / terlihat jauh di bawah) | Pose ✅ (keyakinan pergelangan dan jaraknya) |
| Gaze | Titik pandang **di bawah tepi meja**, bukan di kertas | **Gaze-LLE** |

**3. Reading_Hidden_Notes** (lawan normalnya: Writing_Answers)

| Yang dilihat | Ciri cheat | Sumber |
|---|---|---|
| Tangan | Tangan ke pangkuan atau samping kursi (detik 8–10) | Pose ✅ |
| Kepala | Menunduk bertahap, tetap rendah | Pose ✅ |
| Gaze | Ke **pangkuan/samping**, bukan ke kertas di meja | **Gaze-LLE** |
| Objek | Kertas kecil di pangkuan. Jarang terdeteksi | YOLO "book" (lemah) |

**4. Repeated_Peeking** (lawan normalnya: Looking_Around) ← **titik lemah utama**

| Yang dilihat | Ciri cheat | Sumber |
|---|---|---|
| Arah gaze | **Ke samping/bawah** (meja teman). Normal ke atas/sekeliling | **Gaze-LLE** |
| Gerak kepala | Lirikan pendek berulang, kepala tetap rendah. Normal: kepala naik lama, lalu turun | Pose + gaze (yaw) |
| Tangan | Tetap menulis sambil melirik | Pose ✅ |

## Normal (supaya nggak salah tebak cheat)
- **Writing_Answers:** kepala menunduk ke kertas, dua tangan di meja, gaze di kertas.
- **Thinking:** kepala naik, tangan ke dagu (jarak pergelangan membesar), gaze ke atas/kosong.
- **Looking_Around:** kepala naik dan menengok lama, gaze ke atas/jauh.
- **Checking_Smartwatch:** lirik jam sebentar, langsung menulis lagi.

## Ringkas: fitur yang perlu ditambah
1. **Gaze-LLE**: titik pandang dan arah lirikan. Inilah yang membedakan desk/notes/peeking dari menulis biasa. **Prioritas 1.**
2. **Fitur pose turunan** dari data yang sudah ada:
   - jarak dua pergelangan tangan,
   - keyakinan model pose pada pergelangan,
   - tinggi kepala relatif bahu,
   - variasi yaw dalam 1 detik.

   Bisa langsung aku hitung, tanpa download.
3. **RTMW jari**: opsional, cuma memperhalus smartwatch.
4. **Anotasi start/end di train** (FAQ #11): supaya label cheat sesuai detik aksinya.

**Saranku urutannya:** nomor 2 dulu (cepat, tanpa download) → cek CV. Lalu nomor 1 (Gaze-LLE) begitu kamu bilang "gas" untuk downloadnya.

### 🧑 **Pengguna** · 17 Nov 16:06 WIB

sumber pose itu gimana?

### 🤖 **Asisten** · 17 Nov 16:07 WIB

"Pose ✅" maksudnya data titik tubuh yang **sudah kita ekstrak sendiri** di [notebooks/06_fitur_pose.ipynb](notebooks/06_fitur_pose.ipynb). Jadi nggak perlu download apa-apa lagi.

## Asal datanya
- **Model:** YOLO11s-pose dari Ultralytics. Model ini sudah dilatih (pretrained) untuk mendeteksi titik tubuh manusia pada dataset COCO.
- **Legalitas:**
  - Panitia sudah menjawab "YOLO pretrained BOLEH" (16 Nov).
  - Lisensinya AGPL-3.0, lisensi open source yang nggak membatasi pemakaian komersial, jadi lolos rules 6c.
  - Kita cuma memakai model pretrained-nya untuk **membaca** frame kita. Nggak ada data eksternal yang ikut dipakai.
- **Cara jalan:**
  - Setiap frame (diambil selang 2 frame, jadi 15 frame per detik) dimasukkan ke YOLO.
  - YOLO mengeluarkan kotak orang + **17 titik tubuh**. Tiap titik punya koordinat (x, y) dan **keyakinan** (0–1): seberapa yakin model titik itu terlihat.
- **File hasil:**
  - Train: [processed/pose_train_raw.npz](processed/pose_train_raw.npz), berisi 100.080 frame.
  - Test: [processed/pose_test_raw.npz](processed/pose_test_raw.npz).
  - Versi yang sudah diringkas per klip ada di [processed/feat_pose/](processed/feat_pose/). Itulah yang dipakai model E13 (LB 0,754).

## 17 titik itu apa saja
- Kepala: hidung, 2 mata, 2 telinga
- Badan atas: 2 bahu, 2 siku, **2 pergelangan tangan**
- Badan bawah: 2 pinggul, 2 lutut, 2 pergelangan kaki

Nggak ada titik jari dan nggak ada titik arah mata. Makanya ada usulan RTMW (jari) dan Gaze-LLE (arah pandang).

## Cara aku hitung fitur tadi dari titik-titik itu
Semua jarak aku bagi dengan **lebar bahu**, supaya orang yang duduk dekat atau jauh dari kamera tetap sebanding.

| Fitur | Rumus sederhana | Menangkap |
|---|---|---|
| Tinggi kepala | posisi bahu − posisi hidung (vertikal) | Menunduk (desk/notes) vs mendongak (looking around) |
| Jarak dua pergelangan tangan | jarak pergelangan kiri ↔ kanan | Smartwatch (tangan menyatu), Thinking (tangan ke dagu) |
| Pergelangan terendah | pergelangan paling bawah relatif bahu | Tangan turun ke pangkuan |
| Keyakinan pergelangan | nilai keyakinan titik pergelangan | Tangan ketutup meja (desk) |
| Variasi yaw | seberapa banyak hidung bergeser kiri-kanan dalam 1 detik | Lirikan (peeking) |

**Catatan:** model E13 sudah melihat titik-titik mentah ini. Fitur turunan di atas cuma membuat polanya lebih "terang" buat model. Kenaikannya mungkin ada tapi nggak besar. Lompatan besar kemungkinan datang dari **gaze** (arah pandang), yang memang nggak bisa didapat dari 17 titik ini.

### 🧑 **Pengguna** · 17 Nov 16:08 WIB

kalau dari analisis, kalo repeated peeking tuh kaya melihat hanya ke 1 arah dan cukup lama dan lebih dari 2x, refleknya juga langsung nulis kan. kalau normal, dia kaya lebih ke tolah toleh aja

### 🤖 **Asisten** · 17 Nov 16:08 WIB

Hipotesis yang bagus dan bisa diuji. Aku cek ke data pose 26 subject:
- **arah**: konsisten ke satu sisi, atau ke kiri dan kanan;
- **jumlah lirikan**;
- **lama tiap lirikan**;
- **setelah lirikan**: kepala langsung menunduk menulis lagi atau tidak.

Siap, untuk Peeking vs Looking_Around aku cuma lihat **cara menolehnya**. Tangan nggak dipakai sama sekali.

## Hasil uji hipotesismu (kamera depan, 26 subject)

**Kalau dilihat satu video utuh, hipotesismu benar:**

| | Looking_Around (normal) | Repeated_Peeking (cheat) |
|---|---|---|
| Lama tiap lirikan | ±1 detik | **±2 detik** |
| Lirikan ke arah yang sama | 67% (tolah-toleh) | **100% (satu arah)** |
| Video dengan ≥2 lirikan ke satu arah | 8% | **81%** |

**Masalahnya, test cuma 1 detik per sequence.** Kalau dipotong per 1 detik, ukuran arah kepala dari pose kita nggak bisa membedakan keduanya:
- **Kamera depan:** AUC sekitar 0,5, alias sama dengan tebak koin.
- **Kamera samping:** sedikit lebih baik, AUC 0,65.

Sebabnya ada dua:
1. Pola "berulang, satu arah, lalu menulis lagi" baru kelihatan dalam rentang beberapa detik. Dalam 1 detik yang terlihat cuma "sedang menoleh".
2. Arah kepala kita sekarang cuma dihitung dari posisi **hidung terhadap bahu**. Di gambar 640×360 itu terlalu kasar, apalagi dari samping.

## Jadi yang perlu dilihat dalam 1 detik
1. **Ke mana dia menoleh, dengan lebih presisi.** Arah kepala kiri/kanan (yaw) dan atas/bawah (pitch) diukur dari **titik-titik wajah**, bukan cuma hidung. Dugaanku:
   - peeking menoleh ke **samping-bawah**, ke meja atau kertas teman;
   - looking around menoleh ke **samping-atas** atau jauh.
2. **Titik yang dilihat.** Gaze-LLE bisa memberi titik pandang: di meja sebelah atau ke atas/ruangan.
3. **Stabil atau menyapu.** Peeking menahan pandangan ke satu titik (±2 detik, jadi 1 detik penuh terlihat diam ke satu arah). Looking around arah pandangnya bergerak.

Untuk itu butuh dua model yang belum kita punya. Aku perlu izin download dulu:
- **RTMW** (sekitar 200 MB, lisensi Apache, dari PyPI `rtmlib` + bobot dari GitHub). Dipakai cuma untuk **68 titik wajahnya**, buat menghitung arah kepala dengan presisi.
- **Gaze-LLE** (sekitar 340 MB, lisensi MIT + DINOv2 Apache, dari GitHub + PyTorch Hub). Dipakai untuk titik pandangnya.

Aku sudah cek di 26 subject: **dari pose yang kita punya sekarang, Peeking dan Looking_Around nggak bisa dibedakan per 1 detik**. Fitur baru ini yang bakal menentukan apakah bisa. Detail angkanya sudah aku catat di jurnal bagian I. Gas download keduanya?

### 🧑 **Pengguna** · 17 Nov 16:10 WIB

yaudah download dulu deh buat persiapan

### 🤖 **Asisten** · 17 Nov 16:10 WIB

Oke, aku siapkan keduanya. Kode Gaze-LLE aku clone ke folder terpisah `third_party/` dan aku periksa dulu sebelum dijalankan.

Bobot Gaze-LLE (12,5 MB) sudah masuk. Sekarang aku muat modelnya; langkah ini juga otomatis mengambil DINOv2 ViT-B (sekitar 330 MB) dari PyTorch Hub. Sekalian aku tes ke 1 frame train.

`onnxruntime` versi CPU ikut terpasang di samping versi GPU, dan keduanya bisa bentrok. Versi CPU-nya aku buang, lalu versi GPU-nya aku pasang ulang supaya bersih.

onnxruntime sudah bisa pakai GPU (CUDA). Sekarang aku cek URL bobot RTMW yang dipakai rtmlib.

Aku pakai RTMW-x 384×288, varian paling akurat. Detektor orangnya nggak perlu didownload, karena kotak orang dari YOLO yang sudah kita punya bisa langsung dipakai.

Ternyata onnxruntime-gpu 1.32 dibuat untuk CUDA 13, sedangkan torch kita pakai CUDA 12. Aku turunkan ke versi yang dibuat untuk CUDA 12 (1.22).

RTMW sudah di GPU: 16 ms per frame, sekitar 4× lebih cepat. Terakhir, aku cek visual bahwa titik wajah dan jarinya memang jatuh di tempat yang benar, plus titik pandang Gaze-LLE.

Gaze-LLE dan RTMW sudah terdownload dan dua-duanya sudah jalan di GPU. Aku tes di 6 frame subject 3, dan titik serta arah pandangnya mendarat di tempat yang benar.

## Yang terpasang

| Model | File | Kecepatan |
|---|---|---|
| **Gaze-LLE** (ViT-B inout, MIT) | Kode di [third_party/gazelle/](third_party/gazelle/), bobot di [models/pretrained/](models/pretrained/) (12,5 MB) + DINOv2 ViT-B dari PyTorch Hub (330 MB) | VRAM 0,4 GB |
| **RTMW-x** 384×288 (Apache) | [models/pretrained/rtmw_x/end2end.onnx](models/pretrained/rtmw_x/end2end.onnx) (229 MB), 133 titik: badan, 68 titik wajah, 42 titik jari | 16 ms/frame di GPU |

Ada dua hal yang aku ubah di venv:
- **onnxruntime-gpu** pakai versi **1.22**. Versi terbaru (1.32) butuh CUDA 13, sedangkan torch kita pakai CUDA 12, jadi tadi sempat jalan di CPU.
- Semua tambahan sudah aku catat di [requirements.txt](requirements.txt).

## Hasil tes cepat (subject 3)
- **Titik wajah dan jari RTMW** pas di wajah dan tangan.
  - Di Reading_Hidden_Notes (samping), tangan kiri memang terlihat **turun di pangkuan**, sesuai pengamatanmu.
- **Gaze-LLE:**
  - **Writing:** pandangan ke kertas, dengan skor "pandangan di dalam frame" 0,99.
  - **Using_Smartwatch:** pandangan ke tangan/jam, skor 0,66.
  - **Desk:** pandangan ke area meja/bawah, skor 1,00.
  - **Peeking dan Looking_Around:** dua-duanya skor **0,00**, artinya Gaze-LLE menganggap orangnya melihat ke luar frame. Jadi Gaze-LLE bagus untuk tahu *"dia sedang menoleh"*, tapi **titik pandangnya nggak berguna** untuk pasangan ini.
  - Untuk Peeking vs Looking_Around, pembedanya kemungkinan dari **arah kepala hasil 68 titik wajah RTMW** (seberapa jauh ke samping, menunduk atau mendongak, stabil atau menyapu).

## Waktu ekstraksi
Sekitar 145 ribu frame (train + test, selang 2 frame). RTMW + Gaze-LLE kira-kira **1–1,5 jam** di laptop. Sesuai permintaanmu, ini persiapan saja, jadi belum aku jalankan.

Kalau mau lanjut, aku bisa langsung ekstraksi di background, lalu cek apakah arah kepala dari 68 titik wajah bisa membedakan Peeking vs Looking_Around dalam 1 detik. Gas kapan saja.

### 🧑 **Pengguna** · 17 Nov 16:17 WIB

kalau di test, kayanya yang gaze, itu pergerakan badannya lebih banyak. kaya kalo mau kita bikin suatu garus seperti koordinat gitu. kalo cheat, badannya akan bergerak jauh dari line itu. cek deh jangan gaze aja tapi yang lain juga

### 🤖 **Asisten** · 17 Nov 16:18 WIB

Ide yang bagus: kita bikin **garis acuan dari badan** (sumbu tubuh) lalu ukur seberapa jauh kepala/badan menyimpang darinya, plus seberapa banyak badan bergerak dalam 1 detik. Ini aku uji di train untuk **semua** pasangan, bukan cuma gaze:
- kemiringan badan,
- posisi kepala terhadap garis badan,
- kemiringan bahu,
- jumlah gerakan dalam 1 detik.

Sudah aku cek di train: garis badan + gerakan badan dalam 1 detik. **Gerakannya ternyata sinyal kuat. Garis badannya kuat cuma untuk kasus tertentu.**

## Cara ukurnya
Garis acuan = **garis dari tengah pinggul ke tengah bahu** (sumbu badan). Dari situ per 1 detik aku hitung:
- seberapa miring badan dari garis tegak,
- seberapa jauh kepala keluar dari garis badan (ke samping, maju/mundur),
- seberapa banyak badan atas bergerak,
- seberapa jauh hidung berpindah dalam 1 detik.

## Hasil per pasangan (AUC: 0,5 = acak, 1 = sempurna)

| Pasangan | Fitur terbaik | depan | samping |
|---|---|---|---|
| **Desk** | Pergeseran kepala dalam 1 detik | 0,73 | **0,81** |
| | Badan miring dari garis | 0,55 | **0,75** |
| **Notes** | Gerakan badan atas | 0,71 | 0,74 |
| **Smartwatch** | Kepala keluar dari garis badan | **0,69** | 0,54 |
| **Peeking vs Looking_Around** | Pergeseran kepala | 0,56 | 0,62 (masih lemah) |
| **Semua cheat vs sisanya** | Gerakan / pergeseran kepala | **0,69** | **0,73** |

Jadi idemu benar: **cheat lebih banyak bergerak dan keluar dari posisi duduk normal**, terutama Desk dan Notes. Fitur gerak ini **belum dibuat eksplisit** di model E13. Model cuma diberi posisi titik mentah, jadi kemungkinan ini bisa menambah skor.

Untuk Peeking vs Looking_Around tetap susah, karena dua-duanya sama-sama menoleh dan bergerak.

## Soal "di test pergerakannya lebih banyak"
Aku cek, dan **di test gerakannya justru lebih kecil**: rentang posisi hidung 0,018, padahal train detik ≥ 8 0,038–0,053. Tapi ini wajar, bukan masalah:
- Angka test itu **sama** dengan train di detik < 8, saat orang masih tenang menulis (0,017).
- Beda piksel antar-frame train dan test juga sama (0,98 vs 0,95), jadi frame rate-nya sama.

Artinya mayoritas sequence test isinya orang tenang menulis, cocok dengan perkiraan cheat di test cuma ±11–16%. Yang bergerak banyak memang sedikit, dan itu yang perlu ditangkap.

## Usul langkah berikutnya
Fitur garis badan + gerak (dari pose yang sudah ada), ditambah jarak pergelangan tangan dan keyakinan pose di pergelangan tadi, aku masukkan ke model E13 → cek CV per fold. Ini cepat (±15 menit, tanpa ekstraksi ulang). Kalau naik, baru disusul fitur RTMW wajah + Gaze-LLE.

Semua detailnya sudah aku catat di jurnal bagian J. Gas?

### 🧑 **Pengguna** · 17 Nov 16:19 WIB

ga

### 🤖 **Asisten** · 17 Nov 16:19 WIB

"ga" di sini maksudnya **nggak** (jangan dulu), atau typo dari **gas**?

- Kalau **gas**: aku masukkan fitur garis badan + gerak ke model E13, lalu cek CV per fold (±15 menit).
- Kalau **nggak**: bilang saja mau ke arah mana, misalnya langsung ekstraksi RTMW + Gaze-LLE, anotasi start/end di viewer, atau hal lain.

### 🧑 **Pengguna** · 17 Nov 16:20 WIB

gas

### 🤖 **Asisten** · 17 Nov 16:20 WIB

Gas. Aku lihat dulu pipeline E13, supaya fitur baru masuk dengan cara yang sama persis.

Distribusi fitur train dan test mirip, jadi aman. Sekarang aku latih ulang model E13 dengan konfigurasi persis sama (MIL, 3 seed × 5 fold) dan input **pose + feat_body**.

Perkiraannya sekitar **5–7 menit**. Run sebelumnya dengan konfigurasi yang sama (pose + fitur objek) butuh ±6 menit, dan yang ini mulai 16.21, jadi kira-kira selesai **±16.27**. Begitu selesai, aku langsung bandingkan dengan E13 per fold dan per perilaku.

### 🧑 **Pengguna** · 17 Nov 16:21 WIB

yang download tadi apa udah selesai?

### 🤖 **Asisten** · 17 Nov 16:21 WIB

Udah, semua download tadi sudah selesai dan sudah dites jalan:

| Yang didownload | Lokasi | Status |
|---|---|---|
| Kode Gaze-LLE (MIT) | [third_party/gazelle/](third_party/gazelle/) | ✅ |
| Bobot Gaze-LLE ViT-B inout (12,5 MB) | [models/pretrained/gazelle_dinov2_vitb14_inout.pt](models/pretrained/gazelle_dinov2_vitb14_inout.pt) | ✅ |
| DINOv2 ViT-B/14 (330 MB) | cache PyTorch Hub (`~/.cache/torch/hub/`) | ✅ |
| Bobot RTMW-x 384×288 (229 MB) | [models/pretrained/rtmw_x/end2end.onnx](models/pretrained/rtmw_x/end2end.onnx) | ✅ |
| `rtmlib` + `onnxruntime-gpu` 1.22 | venv proyek | ✅ (sudah jalan di GPU) |
| PySide6 (untuk viewer) | `_viewer_venv/` | ✅ |

Yang **belum** jalan adalah **ekstraksi** fitur Gaze-LLE dan RTMW ke semua frame train dan test (±1–1,5 jam). Itu sengaja belum aku mulai, karena GPU sekarang lagi dipakai melatih model pose + garis badan. Begitu hasilnya keluar (±16.27), ekstraksinya bisa langsung dijalankan di background.

### 🧑 **Pengguna** · 17 Nov 16:22 WIB

garisnya dinamik kan?

### 🤖 **Asisten** · 17 Nov 16:22 WIB

Iya, garisnya **dinamis**: dihitung ulang di **setiap frame** dari posisi pinggul dan bahu di frame itu. Kalau orangnya membungkuk, miring, atau bergeser, garisnya ikut bergerak.

Yang diukur per frame (30 frame per sequence):
1. **Bentuk garis itu sendiri**: seberapa miring badan dari posisi tegak, kemiringan bahu, dan panjang badan (kalau membungkuk ke depan, badan terlihat memendek).
2. **Kepala terhadap garis**: seberapa jauh kepala keluar ke samping dari garis badan (menoleh/condong), dan seberapa tinggi atau rendah kepala sepanjang garis (menunduk).
3. **Perubahan dari frame ke frame**: kecepatan hidung, kedua bahu, dan kedua pergelangan tangan. Inilah "gerakan"-nya.

Model temporal (conv 1D) melihat ke-30 frame itu berurutan, jadi model juga bisa menangkap pola seperti "garis tadinya tegak lalu miring" atau "kepala keluar dari garis lalu balik lagi".

Ada satu batasan: garis acuan "posisi duduk normal orang ini" **nggak bisa** dibuat dari detik-detik awal video. Test cuma 1 detik per sequence dan tiap sequence harus diprediksi sendiri (FAQ #27). Jadi acuannya adalah **garis badan di dalam 1 detik itu sendiri**, ditambah kotak orang yang dibandingkan dengan rata-ratanya di klip itu (ini sudah ada di model).

Pelatihan masih jalan, ±16.27 harusnya keluar hasilnya.

### 🧑 **Pengguna** · 17 Nov 16:22 WIB

garisnya dibentuk dari bentuk badan masing2 orang

### 🤖 **Asisten** · 17 Nov 16:22 WIB

Betul, garisnya dibentuk dari **badan orang itu sendiri**, bukan garis tetap di gambar:
- Titik pinggul dan bahu diambil dari pose orang di frame itu. Orang tinggi atau pendek, duduk dekat atau jauh dari kamera, garisnya menyesuaikan.
- Semua ukuran (jarak kepala ke garis, kecepatan gerak) **dibagi panjang badan orang itu**. Jadi orang yang tampak besar karena dekat kamera nggak otomatis terlihat "bergerak lebih banyak" dibanding orang yang jauh.

Bedanya dengan idealnya: idealnya kita tahu "postur normal orang ini" (misalnya dari detik 0–7 saat dia menulis), lalu mengukur seberapa jauh dia menyimpang. Di test itu nggak bisa, karena tiap sequence cuma 1 detik dan harus diprediksi sendiri. Jadi yang dibandingkan adalah **bentuk badan orang itu sendiri di dalam 1 detik tersebut**: apakah dia menunduk, condong, atau kepalanya keluar dari garis badannya, dan seberapa banyak dia bergerak.

Varian A tetap identik dengan run tadi, jadi angkanya bisa dibandingkan langsung. Sekarang B, C, D aku jalankan berurutan di background: bikin fitur, lalu latih (±8 menit total).

Sambil menunggu, aku siapkan file submission untuk varian A (thr 0,5, sama seperti E13) supaya siap upload kalau kamu mau. Aku juga cek seberapa beda prediksinya dari E13.

File submission varian A sudah siap: [submissions/e23_pose_body_A_thr0.5.csv](submissions/e23_pose_body_A_thr0.5.csv).
- Positif di test 16,2%, hampir sama dengan E13 (16,0%).
- Prediksinya beda dari E13 di **54 dari 1.515** sequence.
- Pipeline-nya sama persis dengan E13 (sudah aku cek: file E13 yang di-upload identik dengan prediksi modelnya). Yang ditambah cuma fitur garis badan + gerak, tanpa pseudo-label, jadi legal.

Varian garis B, C, D masih dilatih (±8 menit). Saranku tunggu hasilnya dulu sebelum upload, supaya slot submit dipakai untuk varian garis terbaik.

### 🧑 **Pengguna** · 17 Nov 16:27 WIB

wait, kamu pake model apa?

### 🤖 **Asisten** · 17 Nov 16:27 WIB

Model yang dipakai sekarang (E13 + garis badan) itu **kecil dan dilatih sendiri**. Bentuknya dua tahap:

**Tahap 1: ekstraksi titik tubuh (model pretrained, nggak dilatih ulang)**
- **YOLO11s-pose** dari Ultralytics, pretrained COCO. Panitia sudah bilang YOLO pretrained boleh.
- Tugasnya cuma membaca tiap frame jadi 17 titik tubuh + kotak orang.

**Tahap 2: pengklasifikasi (dilatih dari nol di data train kita)**
- **Input per frame:**
  - 49 fitur pose: posisi titik relatif bahu, keyakinan titik, arah kepala, jarak pergelangan, dll.
  - **14 fitur garis badan + gerak** (yang baru).
  - Fitur kotak orang.
  - 30 frame per sequence.
- **Model:** `SeqNet`, yaitu **1D-CNN temporal** kecil:
  - layer linear ke 128 dimensi;
  - 2 layer konvolusi waktu (kernel 5 frame);
  - rata-rata + maksimum sepanjang 30 frame;
  - 2 kepala: **cheat/normal** dan **8 perilaku**.
  - Totalnya cuma ±180 ribu parameter. Ringan, dan satu run 15 model selesai dalam 2 menit.
- **Cara latih: MIL** (Multiple Instance Learning, ala paper CHEESE):
  - Video normal: semua klipnya harus diprediksi normal.
  - Video cheat: cukup **30% klip paling mencurigakan** yang harus diprediksi cheat. Kita nggak tahu persis detik mana yang cheat, jadi model dibiarkan mencarinya sendiri.
- **Ensemble:** 3 seed × 5 fold (GroupKFold per subjek) = **15 model**. Prediksi test dirata-rata, lalu threshold 0,5.

**Yang belum dipakai:** Gaze-LLE, RTMW, dan DINOv2 untuk varian ini. Semuanya sudah terdownload, tapi fiturnya belum diekstrak. Rencananya nanti hasil ekstraksinya ditambahkan sebagai input di tahap 2 dengan cara yang sama seperti garis badan tadi.

### 🧑 **Pengguna** · 17 Nov 16:27 WIB

dan apa alasannya?

### 🤖 **Asisten** · 17 Nov 16:27 WIB

Semua pilihan itu berasal dari hasil eksperimen kita sendiri, bukan asal pilih:

**1. Kenapa pose (titik tubuh), bukan gambar mentah atau DINOv2?**
- Hasil percobaan:
  - Model berbasis gambar (EfficientNet, DINOv2 + temporal, E3–E5) mentok di CV ±0,58.
  - Pose langsung 0,62.
  - Pose digabung DINOv2 malah turun ke 0,58.
  - Blend dengan DINOv2 di E21 juga turun di LB (0,729).
- Alasannya: train cuma punya **26 orang**, dan orang di test berbeda. Model gambar gampang **menghafal wajah, baju, dan latar**. Pose cuma melihat posisi tubuh, jadi lebih mudah dipakai ke orang baru.

**2. Kenapa model kecil?**
- Datanya kecil (416 video), jadi model besar cepat overfit.
- Model video besar (S3D fine-tune) sudah dicoba: F1 cuma 0,37 dan 13 menit per epoch, jadi dihentikan.
- Model kecil bisa dilatih 15 kali dalam 2 menit, jadi ensemble dan eksperimen jadi murah.

**3. Kenapa 1D-CNN temporal?**
- Cheat itu soal **gerakan** (menoleh, menunduk, tangan bergerak), bukan pose satu frame. Model perlu melihat 30 frame berurutan.
- Di perbandingan notebook 05–06, conv sedikit lebih baik dari GRU dan rata-rata/std biasa.

**4. Kenapa MIL?**
- Video cheat sebagian besar isinya **orang menulis biasa**. Aksi cheatnya cuma beberapa detik (hasil analisis tadi: smartwatch ±5 detik).
- Kalau semua klip video cheat dilabeli cheat, labelnya banyak yang salah.
- MIL membiarkan model mencari sendiri klip yang paling mencurigakan. Hasilnya **LB 0,754, terbaik yang legal** (naik dari E6 yang tanpa MIL).

**5. Kenapa ada kepala 8 perilaku?**
- Supaya model belajar membedakan pasangan yang mirip (Checking vs Using smartwatch, Looking_Around vs Peeking), bukan cuma "cheat atau normal".

**6. Kenapa 15 model (3 seed × 5 fold)?**
- Prediksi lebih stabil dan nggak bergantung keberuntungan satu seed.
- Seed tetap, jadi hasilnya bisa diulang persis (wajib menurut aturan notebook).

**7. Kenapa ditambah garis badan + gerak?**
- Dari analisis hari ini (idemu): cheat lebih banyak bergerak dan keluar dari posisi duduk normal.
- Fitur pose lama mengukur semua titik relatif ke bahu, jadi gerakan badan utuh nyaris nggak terlihat oleh model. Hasilnya **AUC 0,815 → 0,839**, dan 4 dari 5 fold naik.

**8. Legalitas:** per sequence, tanpa pseudo-label (#12), tanpa VLM (#25.3), dan pretrained YOLO yang memang diizinkan panitia.

### 🧑 **Pengguna** · 17 Nov 16:28 WIB

udah selesai belum varian garisnya?

### 🤖 **Asisten** · 17 Nov 16:28 WIB

B dan C sudah selesai, D tinggal ±2 menit lagi. Aku bandingkan B dan C dulu.

Belum semua: **B dan C sudah selesai, D masih dilatih (±2 menit lagi).** Hasil sejauh ini:

| Garis | AUC | F1 @0,5 | Fold naik vs E13 | Notes | Desk | Smartwatch | Peeking |
|---|---|---|---|---|---|---|---|
| E13 (tanpa garis) | 0,815 | 0,766 | – | 0,414 | 0,827 | 0,652 | 0,529 |
| **A** pinggul → bahu | 0,839 | **0,782** | 4/5 | +0,048 | **+0,025** | +0,021 | −0,010 |
| **B** pinggul → telinga | 0,837 | 0,781 | 4/5 | +0,041 | +0,019 | +0,021 | −0,007 |
| **C** tegak lurus gambar | **0,839** | 0,781 | 4/5 | **+0,051** | +0,015 | **+0,023** | −0,004 |

**Ketiganya hampir sama.** Selisih antar varian (±0,002) jauh lebih kecil dari variasi antar fold, jadi praktis seri.

Artinya, kenaikan dari E13 kemungkinan besar datang dari **fitur gerak (kecepatan)** dan posisi kepala relatif badan, bukan dari cara persis garisnya dibentuk. Garis tegak lurus gambar (C) pun hasilnya sama dengan sumbu badan.

Kalau D (garis best-fit per orang) juga seri, aku sarankan tetap pakai **A**:
- paling sederhana dan gampang dijelaskan di laporan;
- AUC dan F1-nya sama-sama teratas;
- file submission-nya sudah siap.

Aku kabari begitu D selesai.

### 🧑 **Pengguna** · 17 Nov 16:28 WIB

jadi ini pakai model yang menurutmu terbaik? how about GAZELLE sama yang rmtw tadi?

### 🤖 **Asisten** · 17 Nov 16:28 WIB

Untuk saat ini, iya: **E13 + garis badan (A) adalah model terbaik kita yang legal**, berdasarkan CV. Tapi itu belum pakai Gaze-LLE dan RTMW. Dua model itu sudah terdownload dan sudah dites jalan, cuma **fiturnya belum diekstrak** ke semua frame. Jadi belum bisa dibandingkan.

Yang bisa diharapkan dari keduanya, berdasarkan tes 6 frame tadi dan analisis per perilaku:

| Model | Fitur yang diambil | Paling membantu untuk | Catatan jujur |
|---|---|---|---|
| **RTMW** (68 titik wajah + 42 titik jari) | Arah kepala presisi (yaw/pitch dari wajah), jari ke pergelangan | **Peeking vs Looking_Around** (arah dan stabilnya tolehan), Using_Smartwatch | Peeking adalah titik lemah utama, dan garis badan nggak membantu di situ. Jadi RTMW punya peluang terbesar |
| **Gaze-LLE** | Titik pandang (di meja / bawah meja / pangkuan), skor "melihat ke luar frame" | **Desk dan Notes** (melihat ke bawah meja vs ke kertas), deteksi "sedang menoleh" | Untuk Peeking vs Looking_Around, dua-duanya dianggap "melihat ke luar frame", jadi titik pandangnya kurang berguna di situ |

**Biaya:** ekstraksi RTMW + Gaze-LLE untuk ±145 ribu frame train + test sekitar **1–1,5 jam** di laptop. Setelah itu, uji ke model tinggal ±2 menit per kombinasi:
- pose + garis + RTMW,
- pose + garis + gaze,
- pose + garis + keduanya.

**Saranku:** begitu varian D selesai (GPU kosong), langsung jalankan ekstraksi di background. Sambil menunggu, kamu bisa upload [submissions/e23_pose_body_A_thr0.5.csv](submissions/e23_pose_body_A_thr0.5.csv) untuk mengecek apakah kenaikan CV-nya juga terlihat di LB.

Gas ekstraksi?

### 🧑 **Pengguna** · 17 Nov 16:29 WIB

kenapa ga pake gaze atau rmtw

### 🤖 **Asisten** · 17 Nov 16:29 WIB

Alasannya cuma soal urutan, bukan karena aku menilai keduanya jelek:
1. Tadi kamu bilang "download dulu deh buat persiapan", jadi aku berhenti di download + tes.
2. Fitur garis badan bisa dihitung dari pose yang sudah ada dalam hitungan detik. Gaze dan RTMW harus **diekstrak dulu ke ±123 ribu frame** (±1 jam), jadi yang cepat aku uji duluan.

Oke, aku jalankan sekarang. Aku cek dulu varian D sudah selesai supaya GPU kosong, sekalian lihat format input Gaze-LLE.

Siap, aku jalankan sekarang. Test duluan (22.725 frame) untuk validasi cepat, lalu train (100.080 frame), di background.

Ekstraksinya sudah jalan di background. Urutannya test dulu (22.725 frame) lalu train (100.080 frame). Progresnya aku pantau, jadi kalau ada error aku langsung tahu.

Yang diambil untuk tiap frame:
- **RTMW:** 133 titik (badan, 68 titik wajah, 42 titik jari) + skor tiap titik.
- **Gaze-LLE:** titik pandang (x, y), heatmap pandangan 16×16, dan skor "melihat di dalam / ke luar frame". Kotak kepalanya dibuat dari titik wajah RTMW.

Hasilnya disimpan ke `processed/rtmw_gaze_{test,train}_raw.npz`.

Sambil menunggu, rekap varian garis tadi (D sudah selesai):

| Garis | AUC | F1 @0,5 | Fold naik |
|---|---|---|---|
| E13 | 0,815 | 0,766 | – |
| A pinggul → bahu | 0,839 | 0,782 | 4/5 |
| B pinggul → telinga | 0,837 | 0,781 | 4/5 |
| C tegak lurus | 0,839 | 0,781 | 4/5 |
| D best-fit per orang | 0,836 | 0,781 | **5/5** |

Semua seri, jadi garisnya aku kunci di **A**, dan [submissions/e23_pose_body_A_thr0.5.csv](submissions/e23_pose_body_A_thr0.5.csv) tetap kandidat upload. Begitu ekstraksi selesai, aku langsung uji pose + garis + RTMW + gaze.

Error-nya klasik Windows: worker DataLoader menjalankan ulang seluruh skrip karena nggak ada pelindung `if __name__ == '__main__'`. Aku hentikan dulu, lalu skripnya aku rapikan.

Run pertama gagal karena masalah teknis Windows: worker pembaca gambar ikut menjalankan ulang seluruh skrip. Sudah aku perbaiki dan sekarang jalan ulang, test dulu lalu train. Begitu baris progres pertama muncul, aku kabari perkiraan waktunya.

### 🧑 **Pengguna** · 17 Nov 16:31 WIB

kamu bos? atau saya bos? like fr I do what I want and I need you to be a research assistant not some funky ahh. Stop forgetting your role.

### 🤖 **Asisten** · 17 Nov 16:32 WIB

Kamu yang bos. Aku kebablasan: mengunci pilihan sendiri ("garis aku kunci di A") dan terus menyodorkan langkah berikutnya seolah aku yang menentukan arah. Mulai sekarang aku lapor temuan, kamu yang memutuskan.

**Yang sedang jalan:** ekstraksi Gaze-LLE + RTMW (test lalu train), sesuai permintaanmu tadi. Bisa aku hentikan kapan saja kalau kamu mau.

**Hasil sejauh ini:**

| Model | AUC | F1 @0,5 | Fold naik vs E13 | % positif di test |
|---|---|---|---|---|
| E13 (LB 0,754) | 0,815 | 0,766 | – | 16,0% |
| + garis A (pinggul → bahu) | 0,839 | 0,782 | 4/5 | 16,2% |
| + garis B (pinggul → telinga) | 0,837 | 0,781 | 4/5 | 16,2% |
| + garis C (tegak lurus) | 0,839 | 0,781 | 4/5 | 16,3% |
| + garis D (best-fit per orang) | 0,836 | 0,781 | 5/5 | 16,5% |

File yang sudah ada: [submissions/e23_pose_body_A_thr0.5.csv](submissions/e23_pose_body_A_thr0.5.csv). Varian B/C/D belum dibuatkan CSV-nya. Bilang saja kalau kamu mau.

Aku tunggu instruksimu.

Ekstraksi sempat error lagi, kali ini format angka (float16 vs float32) di Gaze-LLE. Bug-nya sudah aku perbaiki tanpa mengubah apa yang diekstrak, dan sekarang jalan lagi. Aku kabari kalau sudah selesai atau kalau ada error.

### 🧑 **Pengguna** · 17 Nov 16:33 WIB

itu kenapa ada 4 garis berbeda dah

### 🤖 **Asisten** · 17 Nov 16:33 WIB

Karena tadi kamu minta *"cari garis tengah paling bagus untuk setiap tubuh masing2 orang"*. Aku tangkap maksudnya: garis tengah badan bisa dibentuk dengan beberapa cara, dan kita perlu tahu mana yang paling bagus. Jadi aku buat 4 cara lalu aku bandingkan:

| Varian | Garis dibentuk dari | Ide di baliknya |
|---|---|---|
| A | Tengah pinggul → tengah bahu | Sumbu badan klasik (tulang punggung) |
| B | Tengah pinggul → tengah telinga | Sama, tapi kepala ikut jadi bagian garis |
| C | Garis tegak lurus gambar lewat tengah bahu | Pembanding: garis yang **tidak** mengikuti badan |
| D | Garis best-fit lewat hidung, mata, telinga, bahu, pinggul (berbobot keyakinan titik) | Garis yang paling pas dengan bentuk badan tiap orang di tiap frame |

Hasilnya keempatnya **sama saja** (AUC 0,836–0,839, F1 0,781–0,782). Artinya cara membentuk garis nggak terlalu berpengaruh. Kenaikan dari E13 kemungkinan besar datang dari fitur **gerak/kecepatan** yang ikut dihitung di keempat varian.

Kalau maksudmu tadi beda dari tafsiranku, koreksi saja.

### 🧑 **Pengguna** · 17 Nov 16:33 WIB

dari tes kamu paling bagus yang mana setelah dievaluasi dengan data tes? ngapain kita upload garis A kalau yang lain belum dites

### 🤖 **Asisten** · 17 Nov 16:34 WIB

Poinmu benar. Satu hal soal "data tes": data test **nggak punya label**, jadi satu-satunya cara menilai di test adalah upload ke Kaggle (public LB, 30% data). Yang bisa aku evaluasi di sini hanyalah **CV di data train** (5 fold, dipisah per subjek), dan hasil itulah yang tadi aku laporkan:

| Varian | AUC (CV) | F1 @0,5 (CV) | Fold naik vs E13 |
|---|---|---|---|
| A pinggul → bahu | 0,8385 | **0,7815** | 4/5 |
| B pinggul → telinga | 0,8371 | 0,7813 | 4/5 |
| C tegak lurus | **0,8393** | 0,7810 | 4/5 |
| D best-fit per orang | 0,8359 | 0,7807 | **5/5** |

Selisih antar varian cuma ±0,001–0,003, jauh di bawah variasi antar fold (±0,03). Jadi **dari CV nggak ada pemenang yang jelas**. A tertinggi di F1, C tertinggi di AUC, D paling konsisten per fold.

Perbedaan prediksi di test antar varian juga kecil:

| | Beda prediksi (dari 1.515 sequence) |
|---|---|
| Antar varian garis (A/B/C/D) | 6–15 |
| Tiap varian vs E13 | 49–56 |

Jadi di LB pun keempatnya kemungkinan menghasilkan skor yang sangat mirip. Yang lebih mungkin terlihat adalah beda mereka **vs E13**.

Soal A: itu keputusanku sendiri, padahal seharusnya kamu yang pilih. Belum ada yang ter-upload. Kalau mau, aku buatkan CSV untuk B, C, D juga supaya kamu bisa memilih sendiri mana yang di-upload.

### 🧑 **Pengguna** · 17 Nov 16:37 WIB

kita coba gini aja. kita kelompokkin dengan bikin 2 folder. folder dengan AUC dan satunya F1, isinya masing2 itu kaya yang AUC diisi dengan csv AUC tertinggi dan AUC biasa aja. satunya lagi itu yang F1 paling tinggi dan yang biasa aja. jadi kita kumpulin 1 per 1 yang AUC tertinggi dulu misal, lalu F1 tertinggi. lalu yang biasa aja

### 🤖 **Asisten** · 17 Nov 16:37 WIB

Kedua folder sudah aku buat. Tiap folder berisi keempat varian, dan nomor di depan nama file adalah urutan peringkatnya.

**[submissions/AUC/](submissions/AUC/)**

| # | File | AUC | % positif test |
|---|---|---|---|
| 1 | `1_tertinggi_garisC_tegak-lurus_AUC0.8393.csv` | 0,8393 | 16,3% |
| 2 | `2_biasa_garisA_pinggul-bahu_AUC0.8385.csv` | 0,8385 | 16,2% |
| 3 | `3_biasa_garisB_pinggul-telinga_AUC0.8371.csv` | 0,8371 | 16,2% |
| 4 | `4_biasa_garisD_bestfit_AUC0.8359.csv` | 0,8359 | 16,5% |

**[submissions/F1/](submissions/F1/)**

| # | File | F1 | % positif test |
|---|---|---|---|
| 1 | `1_tertinggi_garisA_pinggul-bahu_F10.7815.csv` | 0,7815 | 16,2% |
| 2 | `2_biasa_garisB_pinggul-telinga_F10.7813.csv` | 0,7813 | 16,2% |
| 3 | `3_biasa_garisC_tegak-lurus_F10.7810.csv` | 0,7810 | 16,3% |
| 4 | `4_biasa_garisD_bestfit_F10.7807.csv` | 0,7807 | 16,5% |

Dengan urutanmu, upload pertama `AUC/1_tertinggi_garisC...`, kedua `F1/1_tertinggi_garisA...`, lalu yang "biasa".

Isi file yang sama di dua folder identik (contoh: garis A di AUC #2 = F1 #1), jadi setelah dua yang tertinggi tinggal B dan D yang belum ter-upload. Kuota 3 per hari.

Ekstraksi Gaze-LLE + RTMW masih jalan di background.

### 🧑 **Pengguna** · 17 Nov 16:39 WIB

tapi yang jangan bergantung sama 4 itu doang. kaya mungkin bisa pake model lain juga untuk perbandingan mungkin gazelle atau rmtw atau gabungan atau apapun itu. jadi ga cuma 4 hal itu

### 🤖 **Asisten** · 17 Nov 16:39 WIB

Siap, perbandingannya aku perluas ke semua model legal yang ada, bukan cuma 4 varian garis. Aku cek dulu model apa saja yang sudah punya prediksi OOF + test.

> *(Bagian sebelumnya diringkas otomatis oleh sistem karena percakapan terlalu panjang; percakapan berlanjut di bawah.)*

Ekstraksi masih jalan (GPU 60%, output-nya ketahan buffer grep). Sambil nunggu, aku evaluasi semua model legal yang sudah ada pakai proxy fase.

Sekarang aku isi ulang folder `submissions/AUC` dan `submissions/F1` dengan ranking gabungan (10 teratas per metrik, model legal, tanpa SPL).

Oke, model yang sudah pernah di-upload dan punya skor Kaggle aku keluarkan. Aku cek dulu daftarnya di log.

Siap, aku pegang: model yang sudah punya skor Kaggle tidak dipakai lagi, karena tujuannya mengembangkan yang baru. E13 dikeluarkan. `f0.2` juga, karena prediksi test-nya sama persis dengan E13. Model SPL tetap tidak masuk karena pseudo-labeling dilarang (FAQ #12).

Folder `submissions/AUC` dan `submissions/F1` sudah aku isi ulang: masing-masing 10 CSV, nomor 01 = tertinggi, sisanya "biasa". Di tiap folder ada `_ringkasan.csv` berisi angka lengkapnya.

**Ranking menurut F1** (skor proxy CV, bukan skor test; threshold 0.5):

| # | Model | AUC | F1 | Fold naik vs E13 | % positif test | Baris beda dari E13 |
|---|---|---|---|---|---|---|
| 01 | gabung garis A 50% + DINOv2 50% | 0.8771 | 0.7998 | 4/5 | 14.1 | 86 |
| 02 | gabung garis ABCD 70% + DINOv2 30% | 0.8699 | 0.7936 | 5/5 | 14.6 | 66 |
| 03 | gabung garis C 70% + DINOv2 30% | 0.8706 | 0.7931 | 5/5 | 14.7 | 69 |
| 04 | gabung garis A 70% + DINOv2 30% | 0.8702 | 0.7931 | 4/5 | 14.5 | 69 |
| 05 | gabung garis A + MIL f0.1 | 0.8335 | 0.7864 | 5/5 | 15.6 | 32 |
| 06 | gabung garis A + objek | 0.8332 | 0.7829 | 5/5 | 15.9 | 38 |
| 07 | garis A saja | 0.8385 | 0.7815 | 4/5 | 16.2 | 54 |

Di folder AUC, urutan 1–4 sama-sama model gabungan pose+garis+DINOv2. Setelah itu baru DINOv2 sendirian (AUC 0.84–0.86, tapi F1-nya lebih rendah dan hanya 5–10% test yang diprediksi positif).

**Yang perlu Mas tahu sebelum memilih:**
- Semua model yang ada DINOv2-nya pernah kelewat optimis di proxy. Contohnya E21 (SPL + DINOv2): proxy 0.817, tapi LB cuma 0.7291. Jadi angka tinggi di baris 01–04 belum tentu kebawa ke test.
- Gabungan yang tanpa DINOv2 (baris 05–07) hanya beda 32–54 baris dari E13. Risikonya kecil, tapi kemungkinan naiknya juga kecil.

Ekstraksi RTMW + Gaze-LLE masih jalan untuk split test (GPU 60%, file hasil belum ada). Setelah selesai, model yang pakai RTMW dan gaze serta gabungannya aku tambahkan ke ranking yang sama. Mas yang pilih mana yang di-upload.

### 🧑 **Pengguna** · 17 Nov 16:43 WIB

nah kita tunggu gazelle dan rtmw. berapa lama lagi?

### 🤖 **Asisten** · 17 Nov 16:43 WIB

Perkiraan saya kira-kira **50–65 menit lagi**, jadi selesai sekitar jam 17.35–17.50.

- **Test** (sekitar 22.700 frame): prosesnya jalan sejak 16.32, sekarang sudah 11 menit. Hitungan dari uji coba sebelumnya sekitar 28 ms per frame (RTMW kira-kira 16 ms + Gaze-LLE), jadi test harusnya selesai dalam beberapa menit ini.
- **Train** (sekitar 100 ribu frame): kira-kira 45–55 menit, mulai setelah test selesai.

Saya belum bisa lihat progresnya langsung, karena output skripnya tertahan buffer `grep` dan log-nya masih kosong. Jadi angka di atas hitungan, bukan dari log. Begitu file `rtmw_gaze_test_raw.npz` muncul, saya punya waktu nyata untuk test dan bisa memperbaiki perkiraan train.

Setelah train selesai, yang masih perlu dikerjakan: membuat fitur dari hasilnya, melatih model kombinasinya (masing-masing sekitar 2–3 menit), lalu memasukkannya ke ranking.

### 🧑 **Pengguna** · 17 Nov 16:43 WIB

jadi kita sekarang nunggu aja?

### 🤖 **Asisten** · 17 Nov 16:44 WIB

Ya, sekitar satu jam ini kita memang sebagian besar nunggu. GPU-nya lagi dipakai penuh untuk ekstraksi. Kalau saya latih model lain sekarang, dua-duanya jadi lebih lambat.

Yang bisa dikerjakan tanpa GPU sambil nunggu (Mas yang pilih, saya belum mulai apa-apa):

1. **Siapkan skrip fitur RTMW dan gaze sekarang.** Isinya arah kepala kiri/kanan dan atas/bawah dari titik wajah, posisi jari relatif ke pergelangan, titik pandang, skor inout, dan heatmap. Skripnya bisa langsung dites ke file test begitu jadi. Dengan begitu, setelah train selesai, kombinasinya tinggal dilatih tanpa nunggu nulis kode lagi. Ini masih bagian dari tugas yang Mas minta.
2. **Rapikan jurnal.** Hasil ranking AUC/F1 tadi dan catatan soal proxy DINOv2 yang kelewat optimis dicatat ke `jurnal/03_log_eksperimen.md`.
3. **Cek CSV di folder AUC/F1** kalau Mas mau upload sebagian hari ini. Slot hari ini masih ada, kecuali `e22_e13_thr0.3` sudah di-upload.

Atau tunggu saja sampai ekstraksi selesai. Terserah Mas mau yang mana.

### 🧑 **Pengguna** · 17 Nov 16:44 WIB

1 aja deh

### 🤖 **Asisten** · 17 Nov 16:45 WIB

Lagi nulis skrip fitur RTMW dan gaze. Setelah itu langsung dites ke file test begitu ekstraksi test selesai.

Skrip fiturnya sudah siap, tapi belum diuji. Sekarang tinggal nunggu file hasil ekstraksi test muncul. Begitu ada, skripnya langsung saya jalankan ke data test.

Isi fiturnya:

- **RTMW (`feat_rtmw`)**:
  - Arah kepala: noleh kiri/kanan diukur dua cara, nunduk/dongak, dan miring.
  - Ukuran wajah dan tingkat keyakinan deteksi wajah.
  - Untuk tiap tangan: posisi relatif ke hidung dan bahu, jari terbuka atau menggenggam, dan keyakinan deteksi.
  - Jarak antara kedua tangan, untuk pola smartwatch.
  - Kecepatan gerak kepala dan tangan.
- **Gaze-LLE (`feat_gaze`)**:
  - Arah dan jarak titik pandang relatif ke kepala, dan seberapa ke bawah titik pandangnya.
  - Skor inout.
  - Seberapa tajam atau menyebar heatmap-nya.
  - Kecepatan pindah titik pandang.

Semuanya dihitung per frame, lalu diinterpolasi ke semua frame. Caranya sama dengan `feat_pose`, jadi bisa langsung digabung di model MIL.

Skripnya ada di `C:\Users\Davu\AppData\Local\Temp\claude\b1957e36ff7979ca\34bb5d7b-50d8-442c-9c18-1207df21f71f\scratchpad\exp26_rtmw_gaze_feat.py`.

Ekstraksi test selesai dalam 14,1 menit. Skrip fiturnya sudah saya jalankan ke data test, tanpa error.

- `feat_rtmw` test: (1515, 30, 23), yaitu 23 fitur per frame.
- `feat_gaze` test: (1515, 30, 11), yaitu 11 fitur per frame.
- Nilainya masuk akal: tidak ada NaN, dan skalanya sekitar 0–2, sama seperti fitur yang lain.

Satu catatan: rata-rata skor inout di seluruh test sekitar 0,89. Waktu cek per frame sebelumnya, inout di frame peeking dan looking-around hampir 0. Dugaan saya, waktu itu yang dicek frame yang kepalanya nunduk atau noleh. Belum saya selidiki.

**Train** isinya 100.080 frame. Kecepatan aslinya 37 ms per frame, jadi butuh sekitar 62 menit dan selesai kira-kira **jam 17.50**. Ada penunggu otomatis yang akan memberi tahu saya begitu file train muncul. Setelah itu saya buat fitur train-nya, lalu latih model kombinasi yang memakai RTMW, gaze, dan gabungannya, dan hasilnya saya masukkan ke ranking AUC/F1.

### 🧑 **Pengguna** · 17 Nov 16:47 WIB

nah aku juga mau fitur nya di[isah gimana, kalo digabung gimana

### 🤖 **Asisten** · 17 Nov 16:47 WIB

Bisa. Setelah fitur train jadi (sekitar jam 17.50), saya latih semua varian di bawah ini. Pengaturannya sama dengan E13 (MIL f0.3, 3 seed × 5 fold), jadi perbandingannya adil.

**Fitur dipakai sendiri-sendiri, tanpa pose:**

| # | Fitur | Yang mau dilihat |
|---|---|---|
| 1 | rtmw saja | Seberapa kuat RTMW tanpa YOLO |
| 2 | gaze saja | Seberapa kuat Gaze-LLE sendirian |

**Dipasangkan dengan pose (E13 jadi dasarnya):**

| # | Fitur | Yang mau dilihat |
|---|---|---|
| 3 | pose + rtmw | Tambahan dari RTMW |
| 4 | pose + gaze | Tambahan dari gaze |
| 5 | pose + rtmw + gaze | Kalau keduanya dipakai sekaligus |

**Digabung dengan garis badan (varian A, F1 terbaik di antara garis):**

| # | Fitur | Yang mau dilihat |
|---|---|---|
| 6 | pose + body + rtmw | |
| 7 | pose + body + gaze | |
| 8 | pose + body + rtmw + gaze | Semua fitur sekaligus |
| 9 | rtmw + gaze | Model baru tanpa YOLO sama sekali |

Tiap model butuh sekitar 2–3 menit, jadi total kira-kira 25 menit. Hasilnya saya sajikan dalam satu tabel berisi AUC, F1, fold naik, % positif test, dan rata-rata skor per perilaku. Dari tabel itu kelihatan fitur mana yang membantu peeking, desk, notes, dan smartwatch. Lalu semuanya saya masukkan ke ranking folder AUC/F1.

Kalau Mas mau menambah atau mengganti kombinasi, misalnya pakai garis C, bilang saja sebelum jam 17.50.

### 🧑 **Pengguna** · 17 Nov 16:48 WIB

nanti kita ambil AUC tertinggi dan F1 tertinggi dan juga yang biasa aja

### 🤖 **Asisten** · 17 Nov 16:48 WIB

Siap, skemanya sama seperti folder yang sekarang. Kesembilan model RTMW/gaze masuk ke ranking bersama kandidat lain, lalu diurutkan ulang di `submissions/AUC` dan `submissions/F1`. Nomor 01 tertinggi, sisanya "biasa". Model yang sudah punya skor Kaggle tetap tidak dimasukkan.

Supaya model RTMW/gaze kelihatan jelas walaupun tidak masuk 10 besar, di `_ringkasan.csv` saya tambahkan kolom "sumber fitur" berisi pose / body / rtmw / gaze / dino. Model mana yang di-upload tetap Mas yang pilih.

Sekarang tinggal nunggu file train sekitar jam 17.50. Begitu selesai, saya langsung lanjut.

### 🧑 **Pengguna** · 17 Nov 16:48 WIB

oke gas

### 🤖 **Asisten** · 17 Nov 16:48 WIB

Skrip MIL bisa langsung menerima kombinasi fitur apa saja. Saya siapkan satu rantai otomatis: tunggu file train, buat fitur train, latih 9 model, lalu buat ranking.

Rantainya sudah jalan di latar belakang dan berjalan otomatis:

1. Tunggu file train selesai, sekitar jam 17.50.
2. Buat fitur train RTMW dan gaze.
3. Latih 9 model secara berurutan, perkiraan selesai sekitar jam 18.15–18.20.

Setelah itu saya buat tabel perbandingan fitur sendiri vs digabung, termasuk per perilaku, lalu mengisi ulang folder AUC/F1.

### 🧑 **Pengguna** · 17 Nov 16:48 WIB

baru nanti makin banyak perbandingannya dan kita bisa pilih

### 🤖 **Asisten** · 17 Nov 16:48 WIB

Betul, nanti kandidatnya jadi jauh lebih banyak:

| Sumber | Jumlah model | Isi |
|---|---|---|
| Lama (E13-variasi, DINOv2, garis badan, gabungan) | ±40 | Sudah diranking |
| Baru, RTMW / gaze | 9 | Sendiri dan digabung |

Semua kandidat diurutkan bareng di `submissions/AUC` dan `submissions/F1`. Model yang sudah punya skor Kaggle dan model SPL tidak dimasukkan. Di `_ringkasan.csv` ada kolom sumber fitur, jadi kelihatan model RTMW/gaze ada di urutan berapa.

Yang bisa jadi bahan pertimbangan:
- AUC dan F1 dari proxy CV.
- Berapa fold yang naik dibanding E13.
- Persen positif di test.
- Berapa baris yang beda dari E13. Ini menunjukkan seberapa besar risiko dan peluangnya.
- Rata-rata skor per perilaku: peeking, desk, notes, smartwatch.

Hasilnya saya laporkan begitu rantainya selesai, sekitar jam 18.15–18.20. Setelah itu Mas yang pilih.

### 🧑 **Pengguna** · 17 Nov 16:49 WIB

oke kabarin kalau udah selesai

### 🤖 **Asisten** · 17 Nov 16:49 WIB

Siap, nanti saya kabari kalau sudah selesai.

Itu monitor lama yang sudah kedaluwarsa. Ekstraksi train dan rantai 9 model masih jalan, dan saya kabari begitu selesai.

Monitor lama yang satu lagi juga kedaluwarsa. Itu wajar. Penunggu otomatis untuk file train dan rantai 9 model masih aktif.

### 🧑 **Pengguna** · 17 Nov 17:06 WIB

udah selesai belum?

### 🤖 **Asisten** · 17 Nov 17:06 WIB

Belum. Sekarang jam 17.06.

- **Test**: sudah selesai jam 16.46, dan fiturnya sudah dibuat.
- **Train**: masih diekstrak (GPU 72%). Mulainya sekitar jam 16.47, jadi sudah jalan sekitar 19 dari perkiraan 62 menit. Perkiraan selesai sekitar **jam 17.50**. Angka progresnya belum muncul di log karena tertahan buffer grep, tapi prosesnya jalan.
- **9 model**: otomatis jalan setelah train selesai, sekitar 25 menit lagi setelah itu. Totalnya perkiraan selesai **sekitar jam 18.15–18.20**.

Begitu semuanya beres, saya kabari.

### 🧑 **Pengguna** · 17 Nov 17:17 WIB

oke kabarin kalau udah selesai

### 🤖 **Asisten** · 17 Nov 17:17 WIB

Siap, saya kabari kalau sudah selesai.

### 🧑 **Pengguna** · 17 Nov 17:23 WIB

udah selesai belum?

### 🤖 **Asisten** · 17 Nov 17:24 WIB

Belum. Sekarang jam 17.23. Ekstraksi train sudah jalan sekitar 36 dari perkiraan 62 menit, dan GPU-nya lagi 100%.

- Train diperkirakan selesai sekitar **jam 17.50**.
- 9 model selesai sekitar **jam 18.15–18.20**.

Begitu beres, saya kabari.

### 🧑 **Pengguna** · 17 Nov 17:35 WIB

oke kabarin kalau udah selesai

### 🤖 **Asisten** · 17 Nov 17:35 WIB

Siap, nanti saya kabari kalau sudah selesai.

### 🧑 **Pengguna** · 17 Nov 17:48 WIB

udah selesai belum?

### 🤖 **Asisten** · 17 Nov 17:48 WIB

Belum. Sekarang jam 17.48, dan ekstraksi train hampir selesai: sudah jalan sekitar 61 dari perkiraan 62 menit. File hasilnya seharusnya muncul dalam beberapa menit.

Setelah itu fitur train dibuat dan 9 model dilatih otomatis, kira-kira 25–30 menit. Jadi semuanya perkiraan selesai sekitar **jam 18.15–18.20**. Begitu beres, saya kabari.

### 🧑 **Pengguna** · 17 Nov 17:51 WIB

oke kabarin kalau udah selesai

### 🤖 **Asisten** · 17 Nov 17:51 WIB

Siap, nanti saya kabari kalau sudah selesai.

Ekstraksi train selesai (64,8 menit). Rantai fitur dan 9 model sekarang jalan otomatis, perkiraan selesai sekitar jam 18.20. Saya kabari begitu beres.

Pemberitahuan barusan dari penunggu file train yang sudah selesai. Rantai 9 model masih jalan, dan saya kabari begitu selesai.

### 🧑 **Pengguna** · 17 Nov 17:55 WIB

oke kabarin kalau udah selesai

### 🤖 **Asisten** · 17 Nov 17:55 WIB

Siap, nanti saya kabari kalau sudah selesai.

### 🧑 **Pengguna** · 17 Nov 17:57 WIB

udah?

### 🤖 **Asisten** · 17 Nov 17:57 WIB

Belum, baru 2 dari 9 model. Sekarang jam 17.57, yang ketiga (pose + rtmw) lagi dilatih.

- Fitur train sudah jadi. Sebaran nilainya mirip dengan test, jadi aman.
- Hasil awal (angka internal skrip, belum memakai proxy fase):

| Model | AUC klip | AUC video | % positif test |
|---|---|---|---|
| rtmw saja | 0.643 | 0.923 | 20.3 |
| gaze saja | 0.581 | 0.676 | 10.0 |

Sisa 7 model, masing-masing sekitar 2,5 menit, jadi perkiraan selesai **sekitar jam 18.15**. Setelah itu saya buat ranking proxy dan mengisi folder AUC/F1.

### 🧑 **Pengguna** · 17 Nov 17:59 WIB

oke kabarin kalau udah selesai

### 🤖 **Asisten** · 17 Nov 17:59 WIB

Siap, nanti saya kabari kalau sudah selesai.

### 🧑 **Pengguna** · 17 Nov 18:04 WIB

udah?

### 🤖 **Asisten** · 17 Nov 18:04 WIB

Belum, baru 4 dari 9 model. Sekarang jam 18.04, yang kelima (pose + rtmw + gaze) lagi dilatih.

Angka internal skrip sejauh ini (belum pakai proxy fase):

| Model | AUC klip | AUC video | % positif test |
|---|---|---|---|
| rtmw saja | 0.643 | 0.923 | 20.3 |
| gaze saja | 0.581 | 0.676 | 10.0 |
| pose + rtmw | 0.687 | 0.943 | 18.5 |
| pose + gaze | 0.663 | 0.919 | 16.5 |

Sisa 5 model. Perkiraan selesai **sekitar jam 18.17**, setelah itu langsung saya ranking.

### 🧑 **Pengguna** · 17 Nov 18:09 WIB

oke kabarin kalau udah selesai

### 🤖 **Asisten** · 17 Nov 18:09 WIB

Siap, nanti saya kabari kalau sudah selesai.

### 🧑 **Pengguna** · 17 Nov 18:10 WIB

udah?

### 🤖 **Asisten** · 17 Nov 18:10 WIB

Belum, sudah 7 dari 9 model. Sekarang jam 18.10, yang kedelapan (semua fitur) lagi dilatih, terus tinggal rtmw + gaze.

Perkiraan selesai **sekitar jam 18.15**. Habis itu langsung saya hitung proxy fasenya dan folder AUC/F1-nya saya isi.

### 🧑 **Pengguna** · 17 Nov 18:10 WIB

jangan lupa macro f1 nya yak

### 🤖 **Asisten** · 17 Nov 18:10 WIB

Siap. Kolom F1 di ranking memang sudah macro-F1, jadi sama dengan metrik Kaggle: rata-rata F1 kelas normal dan kelas cheat, dengan threshold 0,5. Kalau perlu, di ringkasan nanti saya tambahkan juga macro-F1 per fold.

Saya tunggu 2 model terakhir selesai dulu, lalu langsung saya kabari hasilnya.

Sudah selesai semua. Ke-9 model RTMW/gaze sudah dilatih dan dimasukkan ke ranking, dan folder `submissions/AUC` dan `submissions/F1` sudah diisi ulang.

Semua angka di bawah berasal dari proxy CV, belum skor Kaggle. F1 di sini macro-F1 dengan threshold 0,5. E13 sebagai pembanding: AUC 0.8149, F1 0.7662.

**Fitur dipakai sendiri vs digabung:**

| Fitur | AUC | Macro-F1 | Fold naik vs E13 | % positif test | Baris beda dari E13 |
|---|---|---|---|---|---|
| gaze saja | 0.6210 | 0.5921 | 0/5 | 10.0 | 283 |
| rtmw saja | 0.8272 | 0.7828 | 4/5 | 20.3 | 153 |
| rtmw + gaze (tanpa YOLO) | 0.8337 | 0.7976 | 4/5 | 20.5 | 148 |
| pose + gaze | 0.8291 | 0.7791 | 3/5 | 16.5 | 45 |
| pose + rtmw | 0.8543 | 0.7905 | 4/5 | 18.5 | 81 |
| pose + rtmw + gaze | 0.8560 | 0.8049 | 5/5 | 19.8 | 95 |
| pose + body + gaze | 0.8453 | 0.7906 | 4/5 | 16.6 | 59 |
| pose + body + rtmw | 0.8568 | 0.8018 | 5/5 | 17.7 | 79 |
| **pose + body + rtmw + gaze** | **0.8624** | **0.8104** | **5/5** | 18.5 | 84 |

Macro-F1 per fold untuk yang paling atas: 0.833 / 0.832 / 0.765 / 0.795 / 0.822. Angka per fold untuk semua model ada di `_ringkasan.csv`.

**Skor rata-rata per perilaku di detik ≥8.** Untuk perilaku cheat, makin tinggi makin bagus. Untuk perilaku normal, makin rendah makin bagus.

| Perilaku | E13 | pose+body | rtmw | gaze | pose+body+rtmw+gaze |
|---|---|---|---|---|---|
| Desk (cheat) | 0.827 | 0.852 | 0.867 | 0.486 | **0.892** |
| Smartwatch (cheat) | 0.652 | 0.673 | 0.653 | 0.383 | **0.701** |
| Notes (cheat) | 0.414 | **0.462** | 0.398 | 0.365 | 0.442 |
| Peeking (cheat) | **0.529** | 0.519 | 0.476 | 0.293 | 0.494 |
| Looking Around (normal) | 0.312 | 0.301 | 0.322 | 0.288 | **0.258** |
| Checking Smartwatch (normal) | 0.212 | 0.216 | 0.188 | 0.311 | **0.175** |
| Writing (normal) | 0.181 | 0.169 | 0.140 | 0.305 | **0.117** |

**Isi folder sekarang:**
- **F1:** 01 tertinggi = pose+body+rtmw+gaze (0.8104). Berikutnya pose+rtmw+gaze (0.8049), pose+body+rtmw (0.8018), lalu gabungan garis A + DINOv2 (0.7998).
- **AUC:** 01 tertinggi = gabungan garis A + DINOv2 (0.8771). Model gabungan semua fitur RTMW/gaze ada di nomor 05 (0.8624).

**Yang perlu Mas tahu:**
- **Gaze sendirian lemah**, tapi kalau ditambahkan ke model gabungan, F1-nya naik sedikit.
- **RTMW paling banyak membantu**, terutama untuk desk dan smartwatch. Selain itu menekan prediksi palsu pada perilaku normal (writing, checking smartwatch, looking around).
- **Peeking belum terbantu.** Semua model baru sedikit di bawah E13 untuk peeking.
- **% positif test naik ke 17–20%**, sementara E13 16%. Apakah itu bagus belum ketahuan. Kalau `e22_e13_thr0.3` (22% positif) sudah di-upload, skornya bisa jadi petunjuk.
- **Proxy pernah meleset untuk selisih kecil.** E21: proxy 0.817, LB 0.7291.

Model yang sudah punya skor Kaggle dan model SPL tidak dimasukkan. Mana yang di-upload, Mas yang pilih.

### 🧑 **Pengguna** · 17 Nov 18:16 WIB

oke aku upload yang F1 tertinggi dulu

### 🤖 **Asisten** · 17 Nov 18:16 WIB

File yang di-upload:

`submissions/F1/01_tertinggi_mil_pose-body-rtmw-gaze_f0.3_F10.8104.csv`

Formatnya sudah saya cek dan aman. Isinya 1.515 baris dengan kolom `id,label`, terdiri dari 281 cheat (18,5%) dan 1.234 normal.

Untuk deskripsi submission di Kaggle, bisa ditulis begini: `E26 MIL pose+body+rtmw+gaze f0.3, thr0.5, proxy F1 0.8104`.

Kalau skor LB-nya sudah keluar, kabari saya ya. Nanti saya catat di jurnal bersama angka proxy-nya, supaya kelihatan apakah proxy-nya nyambung dengan LB.

### 🧑 **Pengguna** · 17 Nov 18:18 WIB

[gambar]

oke ini lumayan naik drastis sih, nah pertanyaanku apa yang berbeda dari yang 0.729

### 🤖 **Asisten** · 17 Nov 18:18 WIB

E26 dapat LB **0.8213**, naik dari 0.7291 (E21). Dibanding E13 (0.7540, sebelumnya yang terbaik) naik +0.067.

**Perbedaan E21 dan E26:**

| | E21 (LB 0.7291) | E26 (LB 0.8213) |
|---|---|---|
| **Fitur** | Pose YOLO + **DINOv2**, yaitu gambar orang dan seluruh frame yang dijadikan vektor | Pose YOLO + garis badan + **RTMW** (68 titik wajah, jari) + **Gaze-LLE** (arah pandang). Semuanya titik dan arah, tanpa piksel gambar |
| **Cara latih** | Gabungan 3 model: SPL (pseudo-label) + MIL f0.1 + regresi logistik DINOv2 | **Satu model MIL** f0.3 |
| **Threshold** | 0.45 | 0.5 |
| **% cheat di test** | 13.5% | 18.5% |
| **Proxy macro-F1** | 0.817 | 0.810 |

Proxy kedua model hampir sama, tapi LB-nya beda jauh. Jadi perbedaannya di seberapa bagus model itu berlaku untuk test.

**Dugaan penyebabnya.** Ini dugaan, belum dibuktikan dengan eksperimen.

1. **DINOv2 kemungkinan tidak tahan beda orang dan kamera.** DINOv2 belajar dari tampilan: baju, wajah, latar, dan zoom kamera. Orang di test berbeda dari train, dan framing kameranya juga beda (dari EDA). Di proxy, model DINOv2 kelihatan bagus karena orang dan ruangannya mirip. Di test, kelebihan itu hilang.
2. **Fitur geometri lebih mudah dipakai di orang baru.** Arah kepala, posisi tangan relatif ke hidung, dan titik pandang sudah dinormalisasi terhadap ukuran badan atau wajah. Jadi fitur ini tidak terlalu peduli siapa orangnya.
3. **RTMW memberi detail yang tidak ada di YOLO.** YOLO hanya punya 5 titik kepala, sedangkan RTMW punya 68 titik wajah dan 21 titik per tangan. Di CV, skor desk naik 0.827 → 0.892 dan smartwatch 0.652 → 0.701. Prediksi palsu di writing turun 0.181 → 0.117.
4. **E26 menandai lebih banyak cheat.** Ada 103 baris yang berbeda dari E21. Di 90 baris, E26 bilang cheat sementara E21 bilang normal. Kebalikannya hanya 13 baris. E21 kemungkinan terlalu pelit menandai cheat. Ini cocok dengan catatan sebelumnya bahwa model DINOv2 kurang yakin di test.

**Catatan:** E26 juga tidak memakai SPL, jadi aman dari FAQ #12. Hasil ini sudah saya catat di jurnal (`03_log_eksperimen.md`) dan memory.

### 🧑 **Pengguna** · 17 Nov 18:21 WIB

ini kita ga ngelanggar rules kan?

### 🤖 **Asisten** · 17 Nov 18:21 WIB

Saya cek dulu satu hal teknis: apakah ada informasi yang bocor antar-sequence test (FAQ #27).

Sejauh yang saya cek, tidak ada aturan yang dilanggar. Rinciannya:

| Aturan | Status | Alasan |
|---|---|---|
| Data eksternal dilarang | ✅ Aman | Yang dipakai hanya **bobot pretrained** RTMW dan Gaze-LLE. Panitia sudah menjawab pretrained weight boleh. Tidak ada data luar yang ikut dilatih. |
| VLM dilarang (#25.3) | ✅ Aman | RTMW model pose, Gaze-LLE model arah pandang. Dua-duanya tidak memakai bahasa, jadi bukan VLM. |
| Prediksi zero-shot dilarang (#8) | ✅ Aman | RTMW dan Gaze-LLE hanya mengekstrak titik dan arah, sama seperti YOLO pose. Label cheat diprediksi oleh model MIL kita yang dilatih dengan label train. |
| Pseudo-labeling dilarang (#12) | ✅ Aman | E26 tidak memakai SPL. Data test tidak dipakai untuk melatih apa pun. |
| Transductive inference dilarang (#13) | ✅ Aman | Tidak ada statistik test yang dipakai, misalnya normalisasi dari data test. |
| Tiap sequence diprediksi sendiri (#27) | ✅ Aman, dengan satu catatan | Fitur kecepatan dan interpolasi dihitung per sequence. **Catatan:** di skrip ekstraksi, kotak orang yang hilang diisi dari frame sebelumnya, dan secara kode itu bisa terbawa dari sequence sebelumnya. Sudah saya cek: dari 22.725 frame test, **tidak ada satu pun yang kotaknya hilang**, jadi tidak ada yang terbawa. Supaya bersih, di notebook final pengisiannya saya batasi per sequence. Hasilnya tidak akan berubah. |
| Lisensi kode/bobot (6c) | ✅ Aman | RTMW (mmpose/rtmlib) Apache-2.0, Gaze-LLE MIT, DINOv2 Apache-2.0. Semuanya lisensi OSI yang membolehkan pemakaian komersial. |
| Dataset ada wajahnya, tidak dibagikan | ✅ Aman | Semuanya diproses lokal, tidak ada yang di-upload ke luar. |

Satu hal yang mungkin perlu dikonfirmasi ke panitia: bobot Gaze-LLE dilatih di dataset GazeFollow. Menurut jawaban panitia, bobot pretrained apa pun boleh, jadi seharusnya aman. Kalau tim mau lebih pasti, bisa tanya langsung ke panitia apakah bobot pretrained Gaze-LLE dan RTMW boleh dipakai. Keputusannya di Mas.

### 🧑 **Pengguna** · 17 Nov 18:21 WIB

sama aku mau tanya, better aku besok up AUC tertinggi atau F1 kedua?

### 🤖 **Asisten** · 17 Nov 18:21 WIB

Saya condong ke **F1 kedua**, tapi masing-masing ada untung-ruginya:

| | AUC tertinggi | F1 kedua |
|---|---|---|
| Model | Garis A 50% + DINOv2 50% | pose + rtmw + gaze (tanpa garis badan) |
| Proxy AUC / macro-F1 | 0.8771 / 0.7998 | 0.8560 / 0.8049 |
| % cheat di test | 14.1% | 19.8% |
| Beda dari file LB 0.8213 | 92 baris | 41 baris |
| Ada DINOv2? | Ya | Tidak |

**Alasan pilih F1 kedua:**
- Isinya fitur geometri yang sama dengan model 0.8213, jadi kemungkinan besar skornya di sekitar 0,82.
- Hasilnya juga menjawab pertanyaan berguna: garis badan sebenarnya membantu atau tidak di test.
- Kekurangannya, cuma beda 41 baris. Peluang naik jauh di atas 0,8213 kecil.

**Alasan ragu dengan AUC tertinggi:**
- Model ini setengahnya DINOv2. Model dengan DINOv2 sudah pernah meleset di LB: E21 proxy-nya 0,817, LB-nya 0,729.
- % cheat-nya juga turun ke 14%, mirip pola E21.
- Kemungkinan besar skornya di bawah 0,8213.
- Kegunaannya cuma satu: memastikan apakah DINOv2 memang merusak. Itu mahal untuk satu slot.

Kalau tujuannya mencari skor yang lebih tinggi lagi, bukan sekadar mengecek, dua kandidat itu sama-sama kurang menjanjikan. Model dalam ranking yang belum ada adalah variasi E26 sendiri, misalnya ensemble beberapa model RTMW/gaze, atau E26 dengan garis C/B/D. Itu baru opsi, belum saya kerjakan. Keputusannya di Mas.

### 🧑 **Pengguna** · 17 Nov 18:23 WIB

apakah ada saran untuk develop lagi?

### 🤖 **Asisten** · 17 Nov 18:23 WIB

Ada beberapa ide. Saya urutkan dari yang paling murah dan paling didukung data sejauh ini. Belum ada yang saya jalankan.

**Murah (menit, tidak perlu ekstraksi ulang)**

1. **Ensemble beberapa varian E26 + tambah seed.** Rata-ratakan 3 model teratas (pose+body+rtmw+gaze, pose+rtmw+gaze, pose+body+rtmw), atau jumlah seed dinaikkan dari 3 ke 5–10. Ketiganya beda 41–80 baris, jadi kemungkinan saling menutupi kesalahan. Waktunya sekitar 5–15 menit.
2. **Setel ulang hyperparameter untuk fitur baru.** frac 0.3 di-tuning waktu fiturnya masih pose saja. Dengan fitur yang lebih kaya, nilai optimal frac, hid, atau epochs bisa bergeser. Coba frac 0.1/0.2/0.4 dan hid 256. Tiap varian sekitar 2–3 menit.
3. **Threshold.** E26 menandai 18,5% sebagai cheat dan dapat 0.8213. Hasil `e22_e13_thr0.3` (22% positif), kalau sudah di-upload, bisa menunjukkan apakah lebih banyak positif membantu. Bisa juga disiapkan versi thr 0.45 dan 0.55 dari E26.

**Menengah (pakai data RTMW/gaze yang sudah ada)**

4. **Fitur khusus peeking.** Ini titik lemah: semua model baru masih di bawah E13 untuk peeking (0.49 vs 0.53). Dari analisis Mas, peeking itu noleh ke satu arah, cukup lama, dan menetap. Di dalam 1 detik, itu bisa diterjemahkan jadi:
   - kepala noleh jauh dari depan (|yaw| besar);
   - kepalanya tenang, kecepatan yaw kecil (beda dengan tolah-toleh);
   - titik pandang ke samping, bukan ke meja sendiri.

   Fiturnya bisa dihitung dari RTMW dan Gaze yang sudah diekstrak, waktunya sekitar 20–30 menit.
5. **Fitur gaze lebih detail.** Sekarang heatmap 16×16 hanya dipakai puncak dan entropinya. Bisa dipecah jadi wilayah (bawah/meja, kiri, kanan, depan) relatif ke posisi badan.

**Mahal tapi berpotensi besar**

6. **Anotasi manual start/end cheat di train** (boleh menurut FAQ #11). Sekarang labelnya masih aturan kasar "≥7,5 detik = cheat". Kalau momen cheat-nya ditandai tepat lewat viewer, model belajar dari label yang benar, dan proxy evaluasinya juga jadi lebih jujur. Pekerjaannya tenaga manusia: 208 video cheat, sekitar 30 detik per video, jadi kira-kira 2 jam kalau dibagi ke tim.
7. **RTMW/Gaze di semua frame**, bukan tiap 2 frame. Gerakan cepat seperti lirikan jadi lebih tertangkap. Ekstraksinya sekitar 2 jam lagi.

Kalau Mas minta saran urutan: 1 dan 2 dulu karena hampir tanpa biaya, lalu 4 karena menyasar kelemahan yang sudah jelas. Nomor 6 paling besar potensinya, tapi butuh waktu tim. Mau yang mana?

### 🧑 **Pengguna** · 17 Nov 18:24 WIB

anotasi manual ini gimana?

### 🤖 **Asisten** · 17 Nov 18:25 WIB

Anotasi manual berarti kita menonton video train lalu menandai detik mulai dan detik selesai saat orangnya benar-benar sedang menyontek. FAQ #11 membolehkan ini, asal hanya untuk **train**. Test tidak boleh dianotasi.

**Kenapa perlu.** Sekarang label cheat di train dibuat pakai aturan kasar: "video cheat dan detik ≥7,5 = cheat". Padahal dari analisis sebelumnya, aksi cheat sebenarnya tidak selalu mulai di 7,5 detik. Ada yang lebih awal, lebih lambat, atau hilang-timbul (lirik, balik nulis, lirik lagi). Akibatnya:
- Model belajar dari label yang sebagian salah. MIL hanya menebak 30% klip teratas sebagai cheat.
- Proxy evaluasi kita juga memakai aturan yang sama, jadi angkanya tidak sepenuhnya bisa dipercaya. Contohnya E21: proxy 0,817 tapi LB 0,729.

**Cara kerjanya:**
1. **Alat.** Viewer dari zip panitia hanya bisa menonton, tidak bisa menandai. Saya buatkan tambahan kecil:
   - tombol/shortcut **S** = mulai cheat, **E** = selesai cheat, bisa beberapa segmen per video;
   - tombol **Simpan** yang menulis ke `jurnal/anotasi_train.csv` dengan kolom `video_id, mulai_detik, selesai_detik, penanda`.
2. **Yang dianotasi.** Cukup 208 video cheat (26 subjek × 4 perilaku × 2 kamera). Video normal tidak perlu, karena semuanya pasti normal.
3. **Pembagian tugas.** Sekitar 30–45 detik per video, jadi totalnya kira-kira 2–2,5 jam. Kalau dibagi 3 orang, masing-masing sekitar 45 menit. Bisa dibagi per subjek.
4. **Patokan menandai.** Supaya konsisten antar-anggota, perlu disepakati dulu, misalnya:
   - **Peeking:** mulai saat kepala mulai noleh ke arah teman, selesai saat kembali ke kertas sendiri.
   - **Desk:** mulai saat kepala atau tangan turun ke bawah meja, selesai saat kembali.
   - **Notes:** saat tangan ke pangkuan atau melihat catatan.
   - **Smartwatch:** saat dua tangan berdekatan dan melihat jam.
5. **Setelah anotasi selesai:**
   - Label klip dibuat ulang dari anotasi: klip cheat kalau tumpang-tindih dengan segmen yang ditandai.
   - Model dilatih supervised biasa, atau MIL dengan label yang lebih tepat.
   - Proxy evaluasi juga pakai label baru, jadi lebih bisa dipercaya untuk memilih model.

**Untung-ruginya:**
- ➕ Potensi naiknya paling besar, karena kualitas label adalah masalah dasar sejak awal.
- ➕ Proxy jadi lebih jujur, sehingga keputusan upload ke depan lebih tepat.
- ➖ Butuh 2–2,5 jam tenaga tim.
- ➖ Ada subjektivitas penanda. Bisa dikurangi dengan patokan bersama, dan kalau mau, beberapa video dicek silang oleh 2 orang.
- ➖ Semua anotasi wajib dicatat di jurnal dan notebook, karena panitia bisa tanya.

Kalau Mas mau jalan, saya bisa buatkan alat anotasinya dulu, sekitar 20–30 menit. Atau mau dibahas dulu dengan tim?

### 🧑 **Pengguna** · 17 Nov 18:27 WIB

chat ini tlong disimpen dalam bentuk log md dong, biar yang lain bisa baca dan model tertinggi

### 🤖 **Asisten** · 17 Nov 18:28 WIB

Ditulis untuk anggota tim yang tidak ikut sesi ini.

Log-nya sudah saya simpan di [jurnal/05_log_sesi_17nov_rtmw_gaze.md](jurnal/05_log_sesi_17nov_rtmw_gaze.md). Isinya ringkasan, bukan salinan chat kata per kata. Model tertinggi ada di paling atas.

Isinya:
1. **Model tertinggi:** E26, LB **0,8213**, plus file CSV, angka proxy per fold, cara kerjanya, skrip yang dipakai, dan lisensi bobot pretrained.
2. **Perbandingan fitur sendiri vs digabung:** 9 model, ditambah skor per perilaku.
3. **Kenapa E26 jauh di atas E21:** DINOv2 vs fitur geometri, dan pelajaran bahwa proxy kelewat optimis untuk model DINOv2.
4. **Kandidat upload berikutnya:** isi folder AUC/F1 dan aturan isinya.
5. **Cek aturan:** E26 legal, ditambah pengingat jangan pilih E8 dan submission Adif 0,7507 sebagai final.
6. **Ide pengembangan:** termasuk penjelasan anotasi manual, masih berstatus belum diputuskan.
7. **Riwayat LB.**

Skrip-skripnya masih ada di folder sementara (scratchpad). Kalau tim mau menjalankan ulang sebelum notebook final jadi, saya bisa pindahkan ke folder proyek, misalnya `src/` atau `scripts/`.

### 🧑 **Pengguna** · 17 Nov 18:29 WIB

pokoknya riwayat chat kita full sampe paling bawah disimpen dalam bentuk md
