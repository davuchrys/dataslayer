# Antrean E54: tunggu E51 selesai, lalu backbone per-frame satu per satu (protokol & anotasi sama dengan E53)
cd /e/Dataslayer2.0
# (E51 sudah selesai 18:21)
cd code_e49
for bb in ${BBS:-dinov2s dinov2b_reg detr deim}; do
  echo "=== mulai $bb $(date +%H:%M)"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=5 ../.venv/Scripts/python.exe e54_frame_backbone.py $bb > ../logs_e54_$bb.txt 2>&1
  grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e54_$bb.txt
  echo "=== selesai $bb $(date +%H:%M)"
done
echo "E54 SEMUA SELESAI"
