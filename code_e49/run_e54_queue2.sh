# Antrean E54 bagian 2: tunggu DINOv2-S selesai, lalu model cepat dulu, ViT-B terakhir
cd /e/Dataslayer2.0
until grep -a -q -E "rata-rata 30 frame|Traceback" logs_e54_dinov2s.txt; do sleep 30; done
echo "=== selesai dinov2s $(date +%H:%M)"; grep -a -E "AUC frame|>=|rata-rata" logs_e54_dinov2s.txt
cd code_e49
for bb in detr deim rfdetr dinov2b_reg; do
  echo "=== mulai $bb $(date +%H:%M)"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=5 ../.venv/Scripts/python.exe e54_frame_backbone.py $bb > ../logs_e54_$bb.txt 2>&1
  grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e54_$bb.txt
  echo "=== selesai $bb $(date +%H:%M)"
done
echo "E54 SEMUA SELESAI"
