# Antrean E54 v2 (normalisasi diperbaiki, bf16, LR backbone kecil + head 1e-3, clip grad)
cd /e/Dataslayer2.0/code_e49
for bb in ${BBS:-deim detr rfdetr dinov2s dinov2b_reg}; do
  echo "=== mulai $bb $(date +%H:%M)"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=5 ../.venv/Scripts/python.exe e54_frame_backbone.py $bb > ../logs_e54_$bb.txt 2>&1
  grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e54_$bb.txt
  echo "=== selesai $bb $(date +%H:%M)"
done
echo "E54 SEMUA SELESAI"
