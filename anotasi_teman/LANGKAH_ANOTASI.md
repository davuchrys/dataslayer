# Langkah anotasi manual: 6 subjek sisa (18, 21, 23, 24, 25, 26)

Targetnya **48 video cheat**: 6 subjek × 4 perilaku × 2 kamera. Perkiraan waktu 1–1,5 jam (video 15 detik, sekitar 1–2 menit per video).
Alatnya sama dengan yang dipakai temanmu, supaya hasilnya konsisten dengan 160 video sebelumnya.

## A. Persiapan (sekali saja, di PowerShell)

1. **Pasang ffmpeg** (dipakai alat untuk membuka video .MOV; unduhan sekitar 100 MB):
   ```powershell
   winget install --id Gyan.FFmpeg -e
   ```
   Tutup PowerShell lalu buka lagi. Cek dengan `ffmpeg -version` (harus keluar versi).

2. **Buat environment khusus alat anotasi** (terpisah dari `.venv` training; PySide6 sekitar 80 MB):
   ```powershell
   cd E:\Dataslayer2.0\anotasi_teman\handoff_20261122\dataslayer4-annotator
   py -3.12 -m venv .venv_annot
   .\.venv_annot\Scripts\pip install -r requirements.txt
   ```

3. **Cadangkan anotasi lama** (160 video):
   ```powershell
   copy annotations\cheat_intervals.json annotations\cheat_intervals_backup_160.json
   ```

**Status 23 Nov:** langkah A sudah selesai.
- ffmpeg 9.1 terpasang lewat winget.
- `.venv_annot` berisi PySide6 6.12, numpy 2.5.5, pillow 13.0.
- Cadangan `cheat_intervals_backup_160.json` sudah dibuat.
- Uji baca video subjek 18 berhasil.

## B. Menjalankan alat

Cara paling mudah:
```powershell
cd E:\Dataslayer2.0\anotasi_teman\handoff_20261122\dataslayer4-annotator
.\jalankan_anotasi.ps1
```
Skrip ini memuat PATH terbaru (ffmpeg), lalu membuka alat. Kalau muncul pesan bahwa skrip diblokir, buka file `.ps1` itu, salin baris terakhirnya, dan jalankan langsung.

Cara manual: selalu jalankan dari folder `dataslayer4-annotator`, karena hasil disimpan ke `annotations\cheat_intervals.json` di folder itu:
```powershell
cd E:\Dataslayer2.0\anotasi_teman\handoff_20261122\dataslayer4-annotator
.\.venv_annot\Scripts\python -m tools.annotator --data E:\Dataslayer2.0\data\train
```
- Tekan **Enter** untuk lompat ke klip yang belum dianotasi (harusnya subjek 18). Bisa juga lewat combo **jump to** → subjek 18.
- Jangan pakai `--clips all` dan jangan buka data test.

## C. Tombol

| Tombol | Fungsi |
|---|---|
| Spasi | play / pause |
| ← / → | mundur / maju 1 frame |
| Shift + ← / → | mundur / maju 1 detik |
| Home / End | frame pertama / terakhir |
| `[` | tandai **awal** interval |
| `]` | tandai **akhir** interval |
| Backspace | hapus interval terakhir |
| Enter | simpan & lanjut ke klip berikutnya yang belum dianotasi |
| n / p | klip berikutnya / sebelumnya |

Progres tersimpan setiap kali menandai, jadi bisa berhenti dan lanjut kapan saja. Yang hilang hanya `[` yang belum ditutup `]`.

## D. Cara menandai satu video

1. Putar sekali penuh dengan Spasi untuk melihat kapan aksi curangnya terjadi.
2. Pergi ke awal aksi (Shift+← lalu ← / → untuk frame yang pas), lalu tekan `[`.
3. Pergi ke saat orangnya kembali bekerja normal, lalu tekan `]`.
4. Ada lebih dari satu episode (misalnya mengintip 2×, dengan menulis normal di antaranya)? Ulangi langkah 2–3 untuk tiap episode. Jangan disambung.
5. Tekan Enter.

Ketepatan cukup sekitar ±0,5 detik. Tidak perlu persis per frame.

## E. Aturan penandaan (ringkasan `annotations/README.md`, sama seperti 160 video sebelumnya)

- **Awal** = frame pertama ketika aksi curang jelas terlihat dari gambar: gerakan menuju aksi dimulai (misalnya tangan meninggalkan posisi menulis). Lirikan, peregangan, atau gerakan tak berhubungan sebelumnya tidak dihitung.
- **Akhir** = frame pertama ketika kerja normal terlihat lagi (pena di kertas, pandangan ke kertas sendiri, badan kembali ke posisi kerja).
- **Tandai yang terlihat, bukan yang ditebak.** Satu interval per episode, jangan menjembatani bagian normal.
- **Ragu-ragu → tandai lebih sedikit.**
- Per perilaku:
  - **Reading_Hidden_Notes**: mulai saat contekan **dibaca/dipakai**, bukan saat baru diambil dari saku (FAQ #64). Menyimpan kembali boleh ikut kalau masih bagian dari aksi (FAQ #72.3). Memegang contekan sambil menulis jawaban sendiri = normal.
  - **Using_Smartwatch**: mulai saat jam **dioperasikan**, bukan saat tangan baru diangkat. Sekadar melihat layar = normal.
  - **Repeated_Peeking**: lirikan yang **terarah** ke kertas orang lain atau contekan. Mulai saat kepala/badan mulai bergerak ke arah target. Satu interval per lirikan.
  - **Looking_Under_the_Desk**: mulai saat gerakan ke bawah meja dimulai, akhir saat kembali menulis (tangan tidak harus terlihat kembali).
  - Gerakan awal/akhir yang sudah mengarah ke aksi curang ikut dihitung (FAQ #63.2).
- Kerjakan **manual penuh**, tanpa model/AI yang mengusulkan interval.

## F. Setelah selesai

Kabari aku. Aku akan:
1. Mengecek file: 208 entri, n_frames cocok, interval valid dan tidak tumpang tindih, 160 entri lama tidak berubah.
2. Melatih E51 (setelan E49, 26 subjek, sekitar 25 menit).
3. Memberi CSV-nya: `submissions/e51_ivpos_26subjek_15seed_thr0.5.csv`.
