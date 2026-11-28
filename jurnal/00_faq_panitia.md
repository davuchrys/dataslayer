# FAQ Panitia: Machine Learning Competition Data Slayer 4.0

Disalin dari pengumuman resmi panitia (Day 1 – Day 8). Ini rujukan aturan untuk semua keputusan tim.

> Catatan: nomor 38–41 tidak ada di salinan yang diterima tim (pengumuman Day 8 langsung dimulai dari nomor 42).
> Jawaban panitia sebelumnya (16 Nov, lewat kontak langsung) dicatat di bagian bawah.

---

## Day 1 – Day 6

**1. Apa saja yang harus dikumpulkan oleh peserta dalam lomba ini? Apakah notebook saja atau termasuk file model prediksi?**
Jawaban: Keduanya, yaitu notebook dan file model prediksi.

**2. Dalam format apa notebook untuk proses babak penyisihan harus dikumpulkan?**
Jawaban: Notebook dapat dikumpulkan dalam format .py atau .ipynb.

**3. Jika notebook yang dikirimkan adalah notebook dengan skor Kaggle terbaik, apakah pengumpulan notebook dilakukan setelah private score dirilis?**
Jawaban: Pengumpulan notebook dilakukan mendekati babak penyisihan berakhir.

**4. Dengan adanya batas 3 submission per hari, notebook mana yang harus dikumpulkan jika peserta memiliki beberapa notebook?**
Jawaban: Notebook dengan skor terbaik yang tercatat di Kaggle Leaderboard.

**5. Apakah peserta diperbolehkan menggunakan dataset eksternal selain dataset yang disediakan panitia, termasuk dataset publik dari Hugging Face atau sumber penelitian lainnya?**
Jawaban: Tidak diperbolehkan. Seluruh proses harus menggunakan dataset yang disediakan oleh panitia.

**6. Apakah pretrained model dari Hugging Face, timm, PyTorch Hub, dan repository penelitian diperbolehkan untuk dilakukan fine-tuning menggunakan dataset kompetisi?**
Jawaban: Diperbolehkan.

**7. Apakah penggunaan ensemble dari beberapa pretrained model diperbolehkan, termasuk kombinasi model dengan arsitektur berbeda?**
Jawaban: Diperbolehkan.

**8. Apakah boleh menggunakan pretrained model seperti YOLO dengan bobot COCO atau Qwen-VL yang dijalankan secara lokal? Apakah penggunaan bobot tersebut diperbolehkan untuk fine-tuning, feature extraction, maupun prediksi zero-shot?**
Jawaban: Penggunaan model pretrained untuk fine-tuning maupun feature extraction diperbolehkan. Namun, prediksi zero-shot tanpa melakukan training terlebih dahulu menggunakan data train tidak diperbolehkan.

**9. Apakah penggunaan encoder pretrained yang dibekukan (frozen encoder) tanpa fine-tuning diperbolehkan?**
Jawaban: Diperbolehkan.

**10. Apakah bobot pretrained seperti ImageNet atau Kinetics termasuk dalam kategori data eksternal yang dilarang?**
Jawaban: Tidak.

**11. Apakah peserta diperbolehkan melakukan anotasi secara manual pada data train, misalnya menentukan kapan suatu aktivitas dimulai dan berakhir dalam video?**
Jawaban: Diperbolehkan.

**12. Apakah penggunaan pseudo-labeling diperbolehkan?**
Jawaban: Tidak diperbolehkan.

**13. Apakah penggunaan teknik Transductive Inference diperbolehkan?**
Jawaban: Tidak diperbolehkan menggunakan inference pada data test.

**14. Apakah penggunaan AI diperbolehkan dalam pengerjaan kompetisi? Jika diperbolehkan, sampai sejauh mana penggunaannya?**
Jawaban: Penggunaan AI diperbolehkan sebagai alat bantu, seperti memahami konsep atau menulis kode. Namun, peserta harus tetap bertanggung jawab atas setiap proses pengerjaan yang dilakukan.

**15. Apakah peserta diperbolehkan menggunakan bantuan dari dosen pendamping?**
Jawaban: Diperbolehkan. Tidak ada kewajiban untuk menggunakan bantuan dosen pendamping, selama dosen tersebut tidak tercatat sebagai bagian dari tim peserta.

**16. Apakah peserta diperbolehkan menyewa GPU Cloud, seperti RunPod, untuk menjalankan proses training?**
Jawaban: Diperbolehkan, selama dataset hanya digunakan untuk keperluan kompetisi, tidak dibagikan ke publik, dan dihapus setelah kompetisi selesai.

**17. Dataset untuk babak penyisihan dapat diakses melalui platform mana?**
Jawaban: Dataset dapat diakses melalui Kaggle.

**18. Bagaimana cara peserta bergabung ke Kaggle Competition? Apakah terdapat link khusus?**
Jawaban: Link kompetisi dikirimkan melalui email yang telah didaftarkan pada Google Form sebelumnya.

**19. Apa metrik evaluasi model yang digunakan dalam kompetisi ini? Apakah Confusion Matrix atau metrik lainnya?**
Jawaban: Evaluasi model menggunakan Macro F1 Score.

**20. Berapa pembagian bobot penilaian Public Leaderboard dan Private Leaderboard?**
Jawaban: Bobot penilaian adalah 30% untuk Public Leaderboard dan 70% untuk Private Leaderboard.

**21. Bagaimana mekanisme submission harian? Apakah setiap tim harus melakukan submission progres setiap hari?**
Jawaban: Setiap tim diberikan kesempatan maksimal 3 kali submission per hari melalui platform Kaggle.

**22. Mengapa terdapat tim yang sudah melakukan submission lebih dari batas 3 kali sehari, padahal kompetisi baru diluncurkan pada pukul 01.00 WIB tanggal 16 November 2026?**
Jawaban: Kompetisi resmi diluncurkan pada pukul 01.00 WIB. Namun, kuota daily submission Kaggle di-reset setiap hari pada pukul 00.00 UTC atau pukul 07.00 WIB. Oleh karena itu, jumlah submission yang tercatat dapat melebihi 3 kali karena perhitungan kuota mengikuti waktu reset tersebut.

**23. Apakah peserta diperbolehkan memublikasikan hasil pekerjaan kompetisi untuk keperluan portofolio?**
Jawaban: Diperbolehkan, selama peserta telah meminta dan memperoleh izin terlebih dahulu dari panitia Data Slayer sebelum memublikasikan hasil pekerjaan tersebut.

**24. Apakah seluruh peserta, termasuk yang tidak masuk kategori juara, akan mendapatkan sertifikat?**
Jawaban: Ya, seluruh peserta akan mendapatkan sertifikat.

**25.**
- 25.1. Apakah diperbolehkan untuk memakai pretrained weight model dari Hugging Face?
- 25.2. Apakah diperbolehkan untuk memakai pretrained weight model yang modelnya sudah di-fine-tune di Hugging Face?
- 25.3. Apakah diperbolehkan untuk memakai VLM? Karena di rules tidak tertera adanya larangan menggunakan VLM.

Jawaban:
- 25.1. Diperbolehkan.
- 25.2. Diperbolehkan.
- 25.3. Penggunaan Vision-Language Model (VLM), baik secara lokal maupun melalui API pihak ketiga, tidak diperbolehkan.

**26. Apakah boleh menggunakan model pretrained tanpa fine-tune? Apakah boleh menggunakan model pretrained YOLO untuk mendapatkan bounding box tanpa melakukan fine-tune?**
Jawaban: Diperbolehkan.

**27. Apakah boleh, dalam proses inferensi, memanfaatkan kemiripan antar-sequence test (misalnya mengenali sequence yang berasal dari video yang sama secara otomatis lewat kemiripan frame) untuk menggabungkan prediksinya? Tidak ada label yang ditebak manual.**
Jawaban: Tidak diperbolehkan.

---

## Day 7

**28. Apakah peserta diperbolehkan menyimpan fitur turunan dari dataset (misalnya koordinat pose hasil model pretrained) sebagai output notebook Kaggle privat untuk dipakai ulang di notebook lain dalam tim? Dan apakah cuplikan frame (wajah diburamkan) boleh ditampilkan di laporan dan presentasi final?**
Jawaban: Diperbolehkan dengan catatan kode proses ekstraksi fitur tetap harus dicantumkan. Cuplikan frame dengan wajah yang telah diburamkan juga diperbolehkan untuk ditampilkan dalam laporan dan presentasi final.

**29. Untuk notebook apakah harus di-run di Kaggle? Dan apakah harus ambil datanya dari Kaggle secara langsung? Apabila ingin datanya didownload dan di-training sendiri secara lokal apakah boleh?**
Jawaban: Diperbolehkan.

**30. Apakah diperbolehkan untuk pelabelan dataset di Roboflow atau aplikasi lainnya?**
Jawaban: Diperbolehkan, selama tidak mengubah label bawaan (ground truth) yang telah disediakan oleh panitia. Seluruh proses anotasi harus dapat ditunjukkan dan diperiksa oleh panitia.

**31. Kalau terdapat lebih dari satu notebook apakah boleh (contohnya: notebook EDA, preprocessing dan modeling) atau diharuskan untuk menjadikan satu end-to-end pipeline dari awal EDA sampai akhir?**
Jawaban: Diperbolehkan, nantinya akan digabung menjadi satu file dalam bentuk zip, rar, dan sejenisnya.

**32. Apakah peserta diperbolehkan memanfaatkan informasi subperilaku (8 jenis aktivitas) dan sudut kamera (front/side) yang tercantum pada nama file video di folder train sebagai label bantu saat proses training?**
Jawaban: Diperbolehkan.

**33. Apakah label setiap sequence pada data test mengikuti label videonya (misalnya seluruh sequence dari video "Repeated Peeking" berlabel cheat), atau dianotasi per sequence sesuai perilaku yang benar-benar terlihat dalam 30 frame tersebut? Jika mengikuti label video, apakah sequence yang hanya memperlihatkan aktivitas netral (misalnya menulis) di dalam video cheat tetap berlabel cheat? Apakah sequence pada data test diambil dari seluruh durasi video, atau hanya dari bagian ketika perilaku tersebut terjadi? Selain itu, apakah panitia akan memverifikasi bahwa notebook finalis memprediksi setiap sequence secara independen sesuai FAQ #27?**
Jawaban:
1. Label setiap sequence pada data test ditentukan berdasarkan perilaku yang benar-benar terlihat dalam sequence tersebut.
2. Tidak. Sequence yang hanya memperlihatkan aktivitas netral tetap berlabel normal.
3. Sequence diambil dari seluruh durasi video, dengan setiap sequence terdiri dari 30 fps.
4. Iya, notebook finalis akan diperiksa dan disubmit ulang untuk memastikan seluruh prediksi sequence dilakukan secara independen sesuai FAQ #27.

**34. Bagaimana dengan menggunakan model di Hugging Face yang sudah di-fine-tune untuk data atau case yang mirip, apakah termasuk penggunaan data eksternal?**
Jawaban: Penggunaan pretrained model diperbolehkan, termasuk model yang tidak di-fine-tune ulang, selama model tersebut tidak langsung digunakan untuk melakukan zero-shot prediction.

**35. Saat proses inference otomatis di dalam notebook, apakah peserta diperbolehkan memanfaatkan informasi distribusi keseluruhan data test tanpa label (misalnya normalisasi fitur berbasis statistik test set, clustering, atau pendekatan transductive/semi-supervised lainnya)? Apakah setiap sequence test wajib diprediksi secara independen, atau model boleh memanfaatkan informasi dari sequence lain (misalnya kemiripan atau keterkaitan antar-sequence), selama seluruh prosesnya dilakukan otomatis oleh kode tanpa pelabelan manual? Terkait ketentuan pengumpulan "notebook dengan skor terbaik yang tercatat di Kaggle Leaderboard" (FAQ Day 2), apakah penilaian Private Leaderboard mengikuti submission yang dipilih manual di Kaggle, dan notebook yang dikumpulkan adalah notebook yang menghasilkan submission Private terbaik tersebut?**
Jawaban:
1. Tidak diperbolehkan menggunakan distribusi data test untuk proses adaptasi atau transductive learning.
2. Setiap sequence wajib diprediksi secara independen tanpa memanfaatkan informasi sequence lainnya.
3. Iya, notebook yang dikumpulkan harus menghasilkan submission dengan skor Private Leaderboard terbaik. Namun, notebook tetap akan diperiksa kembali oleh panitia.

**36. Untuk ke babak final, berapa tim yang diambil? Di guidebook tidak tertulis.**
Jawaban: Terkait jumlah tim yang lolos ke babak final yaitu 10 tim calon finalis dan 10 tim waiting list.

**37. Apakah boleh membuat data cleaning untuk mempermudah training?**
Jawaban: Diperbolehkan.

---

## Day 8

**42. Apakah anotasi per detik pada data train boleh dibuat dengan bantuan VLM/asisten AI (misalnya AI melihat cuplikan frame train lalu mengusulkan label)? Anotasi ini hanya untuk melatih model. VLM tidak dipakai sama sekali untuk memprediksi data test, dan prediksi test tetap dibuat oleh model kami sendiri yang dilatih dengan data train.**
Jawaban: Tidak diperbolehkan, anotasi hanya boleh dilakukan secara manual pada data train saja.

**43. Terkait peserta yang submit skor sempurna (skor 1): apa yang mereka lakukan, dan apa yang akan dilakukan jika ketahuan submit GT, GT buatan, atau fine-tune dengan GT buatan? Hukumannya apa?**
Jawaban: Setiap peserta akan diperiksa notebook-nya dan dilakukan submit ulang oleh panitia. Jika ditemukan pelanggaran atau kecurangan, peserta akan didiskualifikasi.

**44. Apakah diperbolehkan menambah anotasi baru, misal melabeli area khusus kemudian ambil area khusus dan dijadikan label baru untuk model lain dengan task lain?**
Jawaban: Boleh, selama anotasi tersebut merupakan anotasi tambahan dan tidak mengubah ground truth atau label bawaan dataset kompetisi. Proses anotasi juga harus dicantumkan dalam notebook dan dapat diperiksa oleh panitia.

**45. Apakah diizinkan melakukan anotasi secara manual pada data train, yaitu melakukan pelabelan manual pada detik video yang terdapat cheat?**
Jawaban: Boleh.

---

## Jawaban langsung panitia ke tim (16 Nov 2026, 21.17)

1. Memanfaatkan kemiripan antar-sequence test, menyambung rantai sequence, atau menggabungkan prediksi antar-sequence: **tidak boleh**. Tiap sequence test harus diprediksi sendiri. (E8/E9/E10 dibatalkan; E8 LB 0,6566 jangan dipilih sebagai final.)
2. Pretrained weight (Hugging Face, termasuk yang sudah di-fine-tune) **boleh**; YOLO pretrained **boleh**.
3. VLM (lokal/API) **tidak boleh**.
4. GPU cloud **boleh**.

---

## Ringkasan dampak ke pekerjaan tim

| Aturan | Dampak |
|---|---|
| #5, #8, #34 | Tidak ada data luar; pretrained hanya untuk ekstraksi fitur/fine-tune, tidak boleh prediksi zero-shot |
| #12, #13, #35 | Tidak boleh pseudo-label (SPL/E16/E19/E21 berisiko), tidak boleh normalisasi/clustering memakai data test |
| #27, #33, #35 | Tiap sequence test diprediksi sendiri; notebook finalis di-run ulang dan dicek |
| #25.3, #42 | VLM dilarang, termasuk untuk membantu anotasi. Anotasi train harus manual oleh anggota tim |
| #11, #30, #44, #45 | Anotasi manual train boleh, tidak mengubah label bawaan, prosesnya dicantumkan di notebook |
| #28 | Fitur turunan boleh disimpan/dipakai ulang; kode ekstraksi wajib dicantumkan |
| #32 | Label 8 perilaku dan kamera dari nama file boleh dipakai sebagai label bantu |
| #33 | Label test per momen (perilaku yang terlihat di sequence), bukan per video. Mendukung pendekatan MIL |
| #3, #4, #35 | Notebook dikumpulkan menjelang akhir penyisihan dan harus menghasilkan submission private terbaik |
| #36 | 10 tim calon finalis + 10 waiting list |

## Day 9 (dibaca 19 Nov 2026 malam) — poin yang berdampak
- #49/#58: selisih skor kecil notebook vs Kaggle tidak otomatis diskualifikasi; panitia mengeksekusi ulang notebook.
- #50.1: model boleh membantu anotasi train asal label diperiksa/divalidasi manusia dan tidak memakai data test. #50.2: anotasi front boleh dipakai untuk side (digeser).
- #50.3/#63: label test = perilaku dominan dalam 30 frame; gerakan awal/akhir aksi dihitung cheat; #64 cheat dimulai saat mulai memakai/membaca notes.
- #54: batas eksekusi Kaggle 12 jam per sesi; ada form khusus submission_final + model.
- #57: label bantu aturan waktu seragam di train boleh asal transparan. #60: pembersihan label otomatis dari train boleh.
- **#65: penilaian akhir mengacu Private Leaderboard** (menggantikan 30/70 di #20).
- **#66: seluruh 30 frame tiap sequence WAJIB dipakai; tidak boleh pengurangan/pengacakan frame.** Crop/resize/normalisasi boleh.
  → E26 menjalankan detektor hanya di frame genap (0,2,...,28) lalu interpolasi frame ganjil. Berisiko dianggap pengurangan frame. Varian semua frame (E29, LB 0.8092) memakai 30 frame.
- **#67: analisis data test (statistik warna, cek domain shift, resolusi) TIDAK BOLEH; test hanya untuk inference.**
  → notebook 01_eda (bandingkan kecerahan/resolusi train vs test) tidak boleh masuk paket final, atau bagian test-nya dihapus.
  → E32 feat_inter12 dibuat karena melihat statistik fitur test → tidak sah, tidak dipakai.
  → Mulai sekarang: pemilihan model/ambang hanya dari OOF train; tidak lagi memakai jumlah positif/statistik prediksi test sebagai kriteria.

## Day 10 (dibaca 20 Nov 2026 malam) — poin yang berdampak
- **#70 (jawaban atas pertanyaan tim soal #66): frame genap + interpolasi TIDAK BOLEH.** Seluruh 30 frame wajib diproses langsung, termasuk di tahap ekstraksi fitur.
  → **E26 (LB 0,8213) dan semua varian frame genap tidak boleh jadi final.** E34 (semua 30 frame, LB 0,8234) aman.
- #69/#73.4: Looking_Around = melihat ke berbagai arah; Repeated_Peeking = lirikan berulang dan terarah ke contekan/jawaban orang lain. Satu lirikan singkat tidak otomatis cheat; yang dihitung perilaku dominan dalam 30 frame.
- #71: nilai waktu label bantu (#57, mis. 7,5 dtk) boleh dipilih dari analisis data train saja.
- #72.1: Reading_Hidden_Notes yang didominasi menulis sendiri sambil sesekali melirik contekan = normal; membaca contekan dominan = cheat.
- #72.2: Using_Smartwatch yang hanya melihat layar tanpa mengoperasikan = normal; mengoperasikan untuk menyontek = cheat walau pandangan tetap ke kertas.
- #72.3: menyimpan kembali contekan masih bisa cheat bila bagian dari aktivitas menyontek yang dominan.
- #73 (jawaban atas pertanyaan tim): praproses train → 640×360 JPEG (karena dilihat sebelum #67/#68 terbit) **boleh** dipakai.
- #74: Google Colab/Drive pribadi untuk dataset boleh, asal tidak dibagikan.

## Day 11–13 (dibaca 23 Nov 2026 malam): poin yang berdampak
- #76/#80: multi-clip atau frame dibagi beberapa input dalam satu sequence boleh, asal seluruh 30 frame diproses langsung dan penggabungan hanya di dalam sequence yang sama. Aturan 30 frame hanya berlaku di test; frame sampling saat training boleh (subsample E52–E54 aman).
- #81: boleh memilih antara label anotasi manual dan label aturan waktu (#55) **berdasarkan validasi train saja**; proses dan dasar pemilihan dicantumkan di notebook.
- #82: Looking_Under_the_Desk dihitung cheat **sejak mulai menunduk**.
- **Threshold (Day 13):** pertanyaan "boleh pilih threshold dari skor public LB?" dijawab "pemilihan threshold dibebaskan selama tidak menggunakan informasi atau label ground truth data test, tidak menggabungkan prediksi antar-sequence, dan tiap sequence diprediksi independen dengan 30 frame penuh". Jawabannya ambigu (skor LB berasal dari label test), tapi kalimat "dibebaskan" menjawab langsung pertanyaan soal LB. Sampai ada keputusan user, ambang final tetap 0,5 dari OOF train.
- Reading_Hidden_Notes: merogoh saku/tas **tanpa** mulai memakai/membaca contekan = normal; sudah mulai memakai = cheat; akhirnya ikut perilaku dominan 30 frame.
- Pengumpulan notebook, model, dan submission final cukup oleh satu perwakilan tim.
- #88: gerakan persiapan atau jeda tidak otomatis cheat, tapi dihitung kalau bagian dari rangkaian menyontek; penentuan berdasar konteks dan perilaku dominan 30 frame.

## Day 14 (dibaca 24 Nov 2026 sore): poin yang berdampak
- **Two-stage pipeline boleh.** Contoh dari panitia: model pretrained (mis. RTMPose) menghasilkan keypoint, lalu model kedua yang dilatih dari data train mengklasifikasi normal/cheat. Alur model utama kita (pose/RTMW/gaze/flow → MIL SeqNet) sesuai.
- **Looking_Under_the_Desk:** tangan di bawah meja tetapi kepala menoleh ke sekitar tidak otomatis cheat. Gerakan persiapan dihitung cheat kalau jelas bagian dari rangkaian menyontek. Penentuan berdasar konteks dan perilaku dominan 30 frame. Sejalan dengan #82: cheat sejak mulai menunduk.
- **Subjek train dan test berbeda: 26 subjek di train, 6 subjek baru di test.**
  → GroupKFold per subjek memang meniru kondisi test, jadi skor OOF kita relevan.
  → Model yang menghafal tampilan subjek/latar (gejala model per-frame E52–E54: loss train ~0,003) tidak akan tertolong di test. Fitur pose/gerak yang tidak bergantung tampilan lebih aman.
- YOLOv8-Pose boleh (kita memakai yolo11s-pose, termasuk pretrained yang diizinkan #8/#26).

## Day 15 (dibaca 25 Nov 2026 malam): poin yang berdampak

- **Ensemble:** jumlah model tidak dibatasi, selama setiap model sesuai aturan, prosesnya transparan, dan bisa dijalankan serta diperiksa lewat notebook.
- **Parameter label boleh dipilih dengan bantuan public LB.** Contoh yang ditanyakan: parameter GAP antar-segmen. Syaratnya: tidak memakai informasi atau label ground truth test, tidak mengubah ground truth asli, dan pembentukan label bisa diperiksa serta direproduksi lewat notebook. Panitia juga mengingatkan bahwa nilai akhir = **Private LB + notebook**.
  → Bersama jawaban threshold Day 13, ini menegaskan bahwa memilih threshold atau parameter berdasarkan skor public LB **tidak melanggar**.
  → Risikonya overfit ke public LB, yang hanya sebagian kecil data test; private LB berbobot penuh untuk nilai akhir. Pilihan berbasis LB sebaiknya tetap masuk akal di OOF train.
  → Keputusan threshold final tetap di tangan user (saat ini 0,5 dari OOF).
