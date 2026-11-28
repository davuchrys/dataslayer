# E58b: YOLO26s-cls alur sendiri (640x352). Menunggu antrean E58 (rfdetr, dinov2s, deim, detr) selesai dulu.
cd /e/Dataslayer2.0
until grep -q "E58 SEMUA SELESAI" logs_e58_queue.txt 2>/dev/null; do sleep 60; done
cd code_e49
for bb in yolo26; do
  echo "=== mulai $bb $(date +%H:%M)"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=5 ../.venv/Scripts/python.exe e58_frame_native.py $bb > ../logs_e58_$bb.txt 2>&1
  grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e58_$bb.txt
  echo "=== selesai $bb $(date +%H:%M)"
done
echo "E58b SEMUA SELESAI"
