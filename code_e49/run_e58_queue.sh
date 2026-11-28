# E58: alur per model (resolusi asli). Menunggu antrean E54 (DINOv2-B) selesai dulu, lalu jalan berurutan.
cd /e/Dataslayer2.0
until grep -q "E54 SEMUA SELESAI" logs_e54_queue3.txt; do sleep 60; done
cd code_e49
for bb in ${BBS:-rfdetr dinov2s deim detr}; do
  echo "=== mulai $bb $(date +%H:%M)"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=5 ../.venv/Scripts/python.exe e58_frame_native.py $bb > ../logs_e58_$bb.txt 2>&1
  grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e58_$bb.txt
  echo "=== selesai $bb $(date +%H:%M)"
done
echo "E58 SEMUA SELESAI"
