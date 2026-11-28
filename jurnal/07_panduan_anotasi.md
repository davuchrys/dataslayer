# Panduan Anotasi Manual — Data Slayer 4.0

Diperbarui 19 Nov 2026. Model saat ini: E26, LB publik 0.8213.

## Kenapa anotasi dibutuhkan
Model sekarang dilatih hanya dengan label video ("video ini curang"). Model tidak tahu detik keberapa kecurangan benar-benar terjadi. Hasil analisis kesalahan:

- Kesalahan terbesar adalah **kecurangan yang terlewat** (568 klip). Salah tuduh hanya 273 klip.
- Skor model di video curang memuncak di detik 8–9, lalu turun di detik ≥13. Di bagian akhir itu, 51% klip "salah". Ada dua kemungkinan: aktornya memang sudah berhenti curang, atau modelnya yang gagal. **Hanya anotasi yang bisa memastikan.**

## Aturan (FAQ panitia)
- Anotasi dikerjakan **manual oleh manusia**. **Tidak boleh dibantu AI/VLM** (FAQ #42).
- Label asli video (cheat/normal) tidak boleh diubah. Anotasi hanya menandai **kapan** perilaku terlihat.
- Hasilnya harus terdokumentasi dan bisa diperiksa panitia (FAQ #11, #30, #44, #45).
- Dataset berisi wajah. Jangan upload atau bagikan video ke luar tim.

## Yang ditandai
Untuk setiap video **cheat**, catat setiap rentang waktu ketika kecurangan **terlihat jelas**:

- **Mulai** (detik): saat perilaku curang pertama kali terlihat.
- **Selesai** (detik): saat perilaku itu berhenti. **Penting, jangan hanya tandai mulainya.**
- Kalau kecurangan terjadi berulang (misalnya mengintip 3 kali), buat satu baris untuk setiap kejadian.

Format CSV (satu baris per kejadian):

```
video_id,mulai_detik,selesai_detik,catatan
s02_front_Repeated_Peeking,7.8,9.1,
s02_front_Repeated_Peeking,11.4,12.0,mengintip ke kiri
```

`video_id` = nama file tanpa `.MOV`, diawali kode subjek. Contoh: `s02_front_Repeated_Peeking`.

## Urutan prioritas
1. **Reading_Hidden_Notes**: 32% klip salah (paling sulit).
2. **Repeated_Peeking**: 29% klip salah.
3. **Using_Smartwatch**: 16% klip salah.
4. **Looking_Under_the_Desk**: hanya 5% salah, jadi dikerjakan paling akhir.

Video normal (Looking_Around, Checking_Smartwatch, Writing, Thinking) **tidak perlu dianotasi**.

### Prioritas tertinggi: 23 video yang hampir seluruhnya terlewat model
| video_id | skor model (0–1) |
|---|---|
| s01_front_Reading_Hidden_Notes | 0.14 |
| s01_side_Reading_Hidden_Notes | 0.27 |
| s02_front_Repeated_Peeking | 0.06 |
| s04_front_Reading_Hidden_Notes | 0.14 |
| s04_side_Reading_Hidden_Notes | 0.25 |
| s05_front_Repeated_Peeking | 0.23 |
| s05_side_Repeated_Peeking | 0.19 |
| s06_front_Repeated_Peeking | 0.24 |
| s06_side_Reading_Hidden_Notes | 0.29 |
| s07_front_Repeated_Peeking | 0.17 |
| s08_front_Repeated_Peeking | 0.27 |
| s11_front_Repeated_Peeking | 0.14 |
| s12_front_Repeated_Peeking | 0.11 |
| s14_front_Reading_Hidden_Notes | 0.25 |
| s15_front_Reading_Hidden_Notes | 0.25 |
| s21_side_Repeated_Peeking | 0.10 |
| s22_front_Reading_Hidden_Notes | 0.26 |
| s24_front_Reading_Hidden_Notes | 0.19 |
| s24_side_Reading_Hidden_Notes | 0.25 |
| s25_front_Reading_Hidden_Notes | 0.30 |
| s25_front_Using_Smartwatch | 0.27 |
| s26_front_Repeated_Peeking | 0.21 |
| s26_side_Repeated_Peeking | 0.14 |

Saat menonton video-video ini, catat juga di kolom `catatan` kalau ada hal yang membuat kecurangannya sulit dilihat. Contoh: kertas tertutup tangan, intipan sangat singkat, atau orangnya membelakangi kamera. Info ini membantu kami menentukan fitur apa yang perlu ditambah.

## Setelah selesai
Kirim CSV-nya ke tim. Data fitur untuk semua frame sudah siap, jadi model bisa langsung dilatih ulang dengan label anotasi tanpa ekstraksi ulang.
