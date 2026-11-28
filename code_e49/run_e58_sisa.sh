# Sisa E58 setelah sesi terputus 25 Nov ~10:26 (DEIM baru di fold 0 → mulai ulang). Berurutan, satu job saja.
cd /e/Dataslayer2.0/code_e49
for bb in ${BBS:-deim detr yolo26}; do
  echo "=== mulai $bb $(date +%H:%M)"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=5 ../.venv/Scripts/python.exe e58_frame_native.py $bb > ../logs_e58_$bb.txt 2>&1
  grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e58_$bb.txt
  echo "=== selesai $bb $(date +%H:%M)"
done
echo "E58 SISA SEMUA SELESAI"
