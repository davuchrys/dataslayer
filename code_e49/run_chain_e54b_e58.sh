# Lanjutan setelah perbaikan memori (24 Nov): DINOv2-B dari fold 2 (fold 0-1 dibaca dari .npy), lalu E58 semua model berurutan.
cd /e/Dataslayer2.0/code_e49
echo "=== lanjut dinov2b_reg dari fold 2 $(date +%H:%M)"
START_FOLD=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=5 ../.venv/Scripts/python.exe e54_frame_backbone.py dinov2b_reg >> ../logs_e54_dinov2b_reg.txt 2>&1
grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e54_dinov2b_reg.txt
echo "=== selesai dinov2b_reg $(date +%H:%M)"
for bb in ${BBS:-rfdetr dinov2s deim detr yolo26}; do
  echo "=== mulai $bb $(date +%H:%M)"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=5 ../.venv/Scripts/python.exe e58_frame_native.py $bb > ../logs_e58_$bb.txt 2>&1
  grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e58_$bb.txt
  echo "=== selesai $bb $(date +%H:%M)"
done
echo "RANTAI SEMUA SELESAI"
