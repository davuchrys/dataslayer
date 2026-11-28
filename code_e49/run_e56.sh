# E56: lanjut arah E55 w2 (LB 0,8472). a) w3 = bobot interval 3,0. b) w2 + awal interval Under Desk dimajukan 15 frame (FAQ #82).
cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SFX=_s1 FLOWD=60 TAYLOR=0 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1
SD='[42,7,2024,100,101,102,103,104,105,106,107,108,109,110,111]'
REF=submissions/e55_w2_26subjek_15seed_thr0.5_LB0.8472.csv
for v in "w3|2.6|anotasi_teman/cheat_intervals_compact_v2.txt|\"ivl\":3.0" "w2lud|x|anotasi_teman/cheat_intervals_compact_v2_ludawal15.txt|\"ivl\":2.0"; do
  IFS='|' read n _ iv o <<< "$v"
  echo "=== mulai e56_$n $(date +%H:%M)"
  IVFILE=$iv SAVE=models/e56_${n}_15seed_weights $P $X "{\"bgneg\":0.5,$o,\"ivpos\":1,\"seeds\":$SD,\"tag\":\"e56_${n}_s1_seeds15\"}" 2>&1 | grep -a -v -i warn | tail -2
  python code_e49/write_csv.py e56_${n}_s1_seeds15 submissions/e56_${n}_26subjek_15seed_thr0.5.csv $REF
  echo "=== selesai e56_$n $(date +%H:%M)"
done
echo "E56 SELESAI"
