# E64: SupCon (subjek beda) + kombinasi dengan MixStyle dan fitur E62. 3 seed skrining, setelah E63.
cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
until grep -qa "E63 SELESAI" logs_e63.txt; do sleep 30; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SFX=_s1 FLOWD=60 TAYLOR=0 IVFILE=anotasi_teman/cheat_intervals_compact_v2.txt
B='"bgneg":0.5,"ivl":2.0,"ivpos":1,"seeds":[42,7,2024]'
F0=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1
F1=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_sw62_s1,feat_pk62_s1,feat_flow_s1
run() { echo "=== mulai $1 $(date +%H:%M)"; FEATS=$2 $P $X "{$B,$3,\"tag\":\"$1\"}" 2>&1 | grep -a -v -i warn | tail -3; }
run e64_scl0.1_s1_seeds3        $F0 '"scl":0.1'
run e64_scl0.3_s1_seeds3        $F0 '"scl":0.3'
run e64_ms_scl0.1_s1_seeds3     $F0 '"scl":0.1,"ms":0.5,"msl":"inp"'
run e64_ms_scl0.1_swpk_s1_seeds3 $F1 '"scl":0.1,"ms":0.5,"msl":"inp"'
cd code_e49 && ../$P e62_eval.py e64_scl0.1_s1_seeds3 e64_scl0.3_s1_seeds3 e64_ms_scl0.1_s1_seeds3 e64_ms_scl0.1_swpk_s1_seeds3
echo "E64 SELESAI $(date +%H:%M)"
