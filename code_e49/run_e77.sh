cd /e/Dataslayer2.0
until grep -qa "SELESAI" logs_e76_s2024.txt && grep -qa "^selesai" logs_e77_crops.txt; do sleep 30; done
export PYTHONIOENCODING=utf-8 SEED=42 TAG=e77_head CROP=crop77
(.venv/Scripts/python.exe -u code_e49/e76_video.py 0,1,2,3,4 && .venv/Scripts/python.exe -u code_e49/e76_video.py full) 2>&1 | grep --line-buffered -a -v -i "warn\|klip 12717" > logs_e77.txt
echo "E77 SELESAI $(date +%H:%M)" >> logs_e77.txt
