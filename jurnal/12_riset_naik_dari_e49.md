# Riset untuk menaikkan skor dari E49 (target +0,03–0,05)

Dicatat 22 Nov 2026. Titik awal: E49 public LB 0,8395. Semua analisis memakai OOF train saja. Data test tidak dianalisis (FAQ #67/#68).

## 1. Di mana E49 salah (OOF, label onset A, ambang 0,5)

Macro-F1 0,797. TP 998 · FP 471 · FN 432 · TN 4.328.

| Perilaku | Kamera | FP | FN |
|---|---|---|---|
| Reading_Hidden_Notes | front / side | 10 / 23 | **82 / 74** |
| Repeated_Peeking | front / side | 10 / 17 | **93 / 84** |
| Using_Smartwatch | front / side | 20 / 30 | 36 / 43 |
| Looking_Under_the_Desk | front / side | 18 / 21 | 7 / 13 |
| Checking_Smartwatch (normal) | front / side | 41 / **65** | – |
| Looking_Around (normal) | front / side | 40 / **61** | – |
| Thinking / Writing (normal) | front / side | 22 / 30 · 22 / 41 | – |

Batas atas jika satu perilaku ditebak sempurna: RHN 0,844, Peeking 0,848, Using_Smartwatch 0,827, lainnya 0,806–0,816.

Klip di dalam interval anotasi manual (≥ 80 % frame di dalam), persentase yang ditebak cheat:

| Perilaku | Dalam interval | Luar interval |
|---|---|---|
| Looking_Under_the_Desk | 93,2 % | 25,2 % |
| Using_Smartwatch | 97,6 % | 10,7 % |
| Reading_Hidden_Notes | **72,5 %** | 12,8 % |
| Repeated_Peeking | **74,5 %** | 11,9 % |

Kesimpulan:
- Sekitar 26 % aksi RHN dan Peeking yang jelas terlewat. Ini sumber kenaikan terbesar.
- Di sisi FP, kamera samping pada Checking_Smartwatch dan Looking_Around paling sering salah.

## 2. Pelajaran dari riwayat LB

| Arah | Contoh | LB |
|---|---|---|
| Lebih sedikit positif (klip didorong ke normal) | E31 onset, E48 iv | turun (0,7671, 0,8143) |
| Lebih banyak supervisi positif, tanpa dorongan ke normal | E49 ivpos | naik (0,8395) |
| Aliran keypoint mentah / tampilan piksel | E21, E36b, E39c, VideoMAE | turun (0,73–0,80), walau OOF naik |

FAQ #63.2/#72.3: gerakan awal, akhir, dan menyimpan contekan bisa tetap dihitung cheat.
FAQ #64: cheat dimulai saat memakai atau membaca contekan.
Jadi interval kita kemungkinan lebih sempit dari definisi panitia.

## 3. Literatur yang relevan

- AutoOEP (arXiv 2509.10887): interaksi tangan–objek (jarak tangan ke benda terlarang). Ide serupa (E32 interaksi pandang–tangan) belum naik.
- BHaRNet (arXiv 2503.14960) dan versi reliability-aware (arXiv 2601.00369): aliran khusus tangan untuk aksi tangan halus. Di data kita, aliran keypoint mentah selalu turun di LB karena rapuh terhadap sudut kamera (E39), jadi berisiko.
- PseudoFormer (arXiv 2504.14860) dan NoCo (AAAI 2025): label tingkat klip dari supervisi lemah. Arahnya sama dengan anotasi interval kita, dan sudah terbukti di E49.

## 4. Kandidat (diurutkan dari risiko terendah)

| # | Ide | Alasan | Biaya |
|---|---|---|---|
| A | E50 `ivpad` 15/30: interval diperlebar 0,5/1 dtk | FAQ #63.2/#72.3; arah "lebih banyak positif" yang menaikkan LB | 15 mnt/varian |
| B | E50 `ivthr` 0,3: klip ≥ 30 % di dalam interval → cheat | sama | 15 mnt |
| C | E50 `ivl` 2,0: bobot loss interval ganda | memperkuat supervisi RHN/Peeking yang terlewat | 15 mnt |
| D | Anotasi interval untuk 6 subjek sisa (18, 21, 23–26; 48 video cheat), manual oleh teman | E49 hanya mencakup 20/26 subjek; subjek 25 dan 18 termasuk yang paling banyak salah | kerja manual teman |
| E | Fitur khusus RHN/Peeking dari geometri (mis. pola bolak-balik yaw kepala, pandangan ke tangan) | menyasar FN terbesar | sedang, OOF melingkar |

Catatan evaluasi:
- OOF dengan label anotasi bersifat melingkar, jadi keputusan akhir varian A–C tetap lewat LB.
- Noise LB publik satu model sekitar SD 0,023. Kenaikan di bawah 0,01 belum tentu nyata.
