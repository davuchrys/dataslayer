# E62: E55 w2 + feat_sw62_s1 (jari -> pergelangan lain), 3 seed skrining
cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SFX=_s1 FLOWD=60 TAYLOR=0 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_sw62_s1,feat_flow_s1 IVFILE=anotasi_teman/cheat_intervals_compact_v2.txt
echo "=== mulai e62_sw3 $(date +%H:%M)"
$P $X '{"bgneg":0.5,"ivl":2.0,"ivpos":1,"seeds":[42,7,2024],"tag":"e62_sw_s1_seeds3"}' 2>&1 | grep -a -v -i warn | tail -3
echo "=== selesai e62_sw3 $(date +%H:%M)"
