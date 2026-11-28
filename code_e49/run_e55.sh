# E55: varian label E50 (w2, thr03) di atas E51 (anotasi 26 subjek). Setelan lain identik E51.
cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SFX=_s1 FLOWD=60 TAYLOR=0 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1 IVFILE=anotasi_teman/cheat_intervals_compact_v2.txt
SD='[42,7,2024,100,101,102,103,104,105,106,107,108,109,110,111]'
REF=submissions/e51_ivpos_26subjek_15seed_thr0.5_LB0.8455.csv
for v in "w2:\"ivl\":2.0" "thr03:\"ivl\":1.0,\"ivthr\":0.3"; do
  n=${v%%:*}; o=${v#*:}
  echo "=== mulai e55_$n $(date +%H:%M)"
  SAVE=models/e55_${n}_15seed_weights $P $X "{\"bgneg\":0.5,$o,\"ivpos\":1,\"seeds\":$SD,\"tag\":\"e55_${n}_s1_seeds15\"}" 2>&1 | grep -a -v -i warn | tail -2
  python code_e49/write_csv.py e55_${n}_s1_seeds15 submissions/e55_${n}_26subjek_15seed_thr0.5.csv $REF
  echo "=== selesai e55_$n $(date +%H:%M)"
done
echo "E55 SELESAI"
