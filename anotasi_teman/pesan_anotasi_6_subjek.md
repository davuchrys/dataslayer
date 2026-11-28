# Permintaan anotasi lanjutan: 6 subjek sisa

Makasih buat anotasi interval kemarin. Model yang dilatih dengan anotasimu (E49) naik ke **0,8395** di public LB, skor terbaik kita sejauh ini. Sekarang anotasinya baru mencakup 20 dari 26 subjek, dan dua subjek yang belum dianotasi (25 dan 18) termasuk yang paling sering salah ditebak model. Jadi kami minta tolong lanjutkan untuk 6 subjek sisa.

## Yang perlu dianotasi

Subjek **18, 21, 23, 24, 25, 26**, hanya video **cheat**. Ada 4 perilaku × 2 kamera per subjek, jadi **48 video** (sekitar 24 kalau sisi samping diturunkan dari depan, lihat di bawah):

- Looking_Under_the_Desk
- Reading_Hidden_Notes
- Repeated_Peeking
- Using_Smartwatch

Di `annotator.py` (urutan `subject`), tombol `return` langsung lompat ke klip yang belum dianotasi, jadi cukup lanjut dari situ.

## Aturan (sama dengan sebelumnya)

- Pakai **konvensi penandaan yang sama** seperti di `annotations/README.md` (awal, akhir, satu interval per episode, aturan FAQ 63–73). Konsistensi dengan 160 video sebelumnya lebih penting daripada kesempurnaan.
- **Manual penuh**: tanpa model, AI, atau VLM yang mengusulkan interval. Notebook final menulis bahwa anotasinya manual.
- **Hanya video train.** Jangan buka atau menandai sequence test di viewer.
- Kalau sisi samping diturunkan dari depan dengan geser waktu, tolong tetap cek sekilas di video samping supaya awal dan akhirnya pas.

## Yang dikirim balik

File `annotations/cheat_intervals.json` versi lengkap, berisi 160 video lama dan 48 video baru (208 entri). Entri lama sebaiknya tidak diubah. Kalau ada yang memang perlu diubah, beri tahu yang mana.

Begitu file diterima, kami cek otomatis (n_frames, interval valid, tidak tumpang tindih). Hasilnya bisa diupload ke Kaggle sekitar setengah jam kemudian.
