# Menuntaskan E58: retry otomatis + lanjut dari fold terakhir yang tersimpan
cd /e/Dataslayer2.0
until grep -qa "DEIM ULANG SELESAI" logs_e58_deim_ulang.txt; do sleep 120; done
for bb in deim detr yolo26; do
  for try in 1 2 3; do
    last=$(ls -t logs_e58_${bb}*.txt 2>/dev/null | grep -v ulang | head -1)
    if [ -n "$last" ] && grep -qa "rata-rata 30 frame" "$last"; then echo "$bb sudah tuntas"; break; fi
    sf=$(.venv/Scripts/python.exe code_e49/e58_next_fold.py $bb)
    log=logs_e58_${bb}_r$(date +%H%M).txt
    echo "=== $bb percobaan $try mulai fold $sf $(date +%H:%M) -> $log"
    (cd code_e49 && START_FOLD=$sf OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=2 ../.venv/Scripts/python.exe e58_frame_native.py $bb > ../$log 2>&1)
    grep -a -E "AUC frame|>=|rata-rata|Error" $log
    echo "=== $bb selesai percobaan $try $(date +%H:%M)"
    sleep 60
  done
done
echo "E58 TUNTAS SEMUA"
