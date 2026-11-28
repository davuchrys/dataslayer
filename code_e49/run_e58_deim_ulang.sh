cd /e/Dataslayer2.0
until grep -qa "E58 SISA SEMUA SELESAI" logs_e58_sisa.txt; do sleep 120; done
echo "=== mulai deim ulang NW=2 $(date +%H:%M)"
cd code_e49
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NW=2 ../.venv/Scripts/python.exe e58_frame_native.py deim > ../logs_e58_deim.txt 2>&1
grep -a -E "AUC frame|>=|rata-rata|Error" ../logs_e58_deim.txt
echo "=== selesai deim $(date +%H:%M)"
echo "DEIM ULANG SELESAI"
