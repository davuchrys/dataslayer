# Stack tiap model per-frame (E52–E54), dari awal sampai akhir

Ditulis 24 Nov 2026 untuk menjawab pertanyaan teman tim ("stack of each model, from start to finish").

## Alur yang sama untuk semua model

1. **Data mentah → frame**
   - Video train: 416 file (26 subjek × 8 perilaku × 2 kamera).
   - Semua frame diekstrak ke JPEG 640×360 (`processed/frames/`), jadi totalnya 199.957 frame.
2. **Label per frame**
   - Frame dari video normal = 0.
   - Frame video cheat yang berada di dalam interval anotasi manual = 1.
   - Frame video cheat lain diabaikan.
   - Anotasi yang dipakai: 20 subjek (160 video), supaya semua model dibandingkan dengan label yang sama.
3. **Split**
   - GroupKFold 5 fold per subjek. Subjek yang sama tidak pernah ada di train dan validasi sekaligus.
4. **Sampling training**
   - Diambil tiap frame ke-4 dari frame normal dan tiap frame ke-2 dari frame cheat.
   - Hasilnya sekitar 28–32 ribu frame per fold, 9–11 ribu di antaranya positif.
5. **Augmentasi**
   - RandomResizedCrop (scale 0,8–1,0; rasio 1,6–1,9) ke ukuran input model.
   - ColorJitter (0,3 / 0,3 / 0,2 / 0,02).
6. **Training**
   - Loss: BCE dengan `pos_weight` = jumlah negatif / jumlah positif.
   - Optimizer: AdamW (weight decay 0,05) dengan jadwal OneCycle (warmup 10 %), 4 epoch.
7. **Validasi per frame**
   - AUC frame dihitung di fold yang ditahan.
8. **Dari frame ke sequence**
   - Tiap klip 30 frame di train diberi skor dari 30 probabilitas frame-nya. Tiga aturan dicoba:
     - "≥ k frame dengan prob ≥ 0,5" (k = 1, 2, 3, 5, 10, 15);
     - skor ke-k terbesar;
     - rata-rata 30 frame.
   - Hasilnya diukur dengan macro-F1 OOF (out-of-fold, hanya data train).
9. **Test**
   - Tiap frame dari 30 frame tiap sequence diprediksi oleh 5 model fold, lalu hasilnya dirata-rata.
   - Agregasi ke sequence hanya memakai frame dari sequence itu sendiri.

## Per model

| Model | Backbone & bobot awal | Lisensi | Input | Yang dilatih | Fitur → head | Setelan khusus |
|---|---|---|---|---|---|---|
| **DINOv2-S beku (E52)** | ViT-S/14 DINOv2 (`timm vit_small_patch14_dinov2.lvd142m`) | Apache-2.0 | crop orang 224×224 (YOLOv8n, kotak diperlebar ke meja/tangan, dibuat persegi) | hanya head; backbone beku, fitur diekstrak sekali | token CLS (384) + rata-rata token patch (384) = 768 → standardisasi → MLP (Dropout 0,5 → Linear 768→256 → GELU → Dropout 0,3 → Linear→1) | AdamW 1e-3, 6 epoch, batch 1024, semua frame berlabel (tanpa subsample) |
| **YOLO26s-cls (E53)** | Ultralytics `yolo26s-cls.pt` (ImageNet) | AGPL-3.0 | frame utuh 320×192 | seluruh jaringan (fine-tune penuh) | body YOLO → conv + pool head Classify (1280) → Dropout 0,3 → Linear→1 | AdamW 3e-4, batch 64, fp16 |
| **DINOv2-S fine-tune (E54)** | sama dengan E52 | Apache-2.0 | frame utuh 336×196 (kelipatan patch 14), normalisasi ImageNet | fine-tune penuh | token CLS (384) → Dropout 0,3 → Linear→1 | LR backbone 2e-5, head 1e-3, batch 64, bf16, clip grad 1,0 |
| **RF-DETR Small (E54)** | `rf-detr-small-coco.pth` (library `rfdetr` 1.12.1) | Apache-2.0 | frame utuh 320×192, normalisasi ImageNet | encoder + projector (decoder deteksi tidak dipakai) | rata-rata spasial layer encoder DINOv2-windowed terakhir (384) + output projector (256) = 640 → Dropout → Linear→1 | LR backbone 2e-5, head 1e-3, batch 32, bf16 |
| **DETR ResNet-50 (E54)** | `facebook/detr-resnet-50` (COCO, Hugging Face) | Apache-2.0 | frame utuh 320×192, normalisasi ImageNet | seluruh DetrModel (ResNet-50 + encoder + decoder transformer) | rata-rata hidden state encoder (256) + rata-rata 100 object query decoder (256) = 512 → Dropout → Linear→1 | LR backbone 2e-5, head 1e-3, batch 32, bf16 |
| **DEIM v1 S (E54)** | backbone HGNetv2-B0 dari checkpoint `deim_dfine_hgnetv2_s_coco_120e.pth` (repo DEIM) | Apache-2.0 | frame utuh 320×192, tanpa normalisasi ImageNet (mengikuti DEIM) | backbone saja (encoder/decoder deteksi tidak dipakai) | global average pool stage terakhir (1024) → Dropout → Linear→1 | LR backbone 2e-4, head 1e-3, batch 64, bf16 |
| **DINOv2-B registers (E54)** | `timm vit_base_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | frame utuh 336×196, normalisasi ImageNet | fine-tune penuh | token CLS (768) → Dropout → Linear→1 | LR backbone 1e-5, head 1e-3, batch 32, bf16; sedang jalan (~9 jam) |

Catatan detektor (RF-DETR, DETR, DEIM):
- Hanya backbone/encoder-nya yang dipakai, sebagai ekstraktor fitur gambar yang ikut di-fine-tune.
- Tidak ada anotasi kotak objek dan tidak ada prediksi deteksi.
- Bobot COCO hanya titik awal fine-tune; tidak ada prediksi zero-shot (FAQ #14/#26).

## Hasil (F1 sequence OOF, label A)

| Model | AUC frame per fold | ≥ 1 frame | Aturan terbaik |
|---|---|---|---|
| DINOv2-S fine-tune | 0,79 / 0,80 / 0,83 / 0,80 / 0,69 | 0,643 | 0,663 (rata-rata 30 frame) |
| DINOv2-S beku (E52) | 0,71 / 0,86 / 0,85 / 0,79 / 0,64 | 0,615 | 0,663 |
| RF-DETR Small | 0,79 / 0,81 / 0,78 / 0,74 / 0,58 | 0,617 | 0,628 |
| YOLO26s-cls | 0,77 / 0,77 / 0,68 / 0,78 / 0,70 | 0,589 | 0,624 |
| DETR ResNet-50 | 0,75 / 0,75 / 0,74 / 0,78 / 0,61 | 0,592 | 0,608 |
| DEIM v1 S | 0,73 / 0,76 / 0,65 / 0,72 / 0,50 | 0,542 | 0,567 |
| Pembanding: model utama E51 (MIL di fitur pose/gaze/gerak) | – | – | 0,801 |

Kenapa skornya rendah:
- Loss train turun sampai sekitar 0,003. Model menghafal tampilan subjek/latar, bukan aksinya.
- Satu frame tidak cukup untuk membedakan pasangan perilaku yang mirip (Checking vs Using Smartwatch, Looking Around vs Repeated Peeking).

Yang berguna: rata-rata 30 frame DINOv2-S fine-tune berkorelasi rendah (0,40) dengan model utama. Kalau digabung dengan bobot 10–20 % (E57), AUC OOF naik dari 0,880 ke 0,884.

Kode:
- `code_e49/e52_frame_dino.py`
- `code_e49/e53_yolo26cls_frame.py`
- `code_e49/e54_frame_backbone.py <backbone>`
- ekstraksi fitur E52: `notebooks/04_crop_fitur.ipynb`
