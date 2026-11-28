# E63: E55 w2 + MixStyle temporal (3 seed skrining). Menunggu notebook final selesai dulu (GPU/memori).
cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
until grep -qa "NOTEBOOK FINAL SELESAI" logs_final_nb_rerun.txt; do sleep 30; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SFX=_s1 FLOWD=60 TAYLOR=0 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1 IVFILE=anotasi_teman/cheat_intervals_compact_v2.txt
for v in "inp 0.5 0.1" "tmp 0.5 0.1" "inp 0.5 0.3"; do
  set -- $v; tag=e63_ms${1}_p${2}_a${3}_s1_seeds3
  echo "=== mulai $tag $(date +%H:%M)"
  $P $X "{\"bgneg\":0.5,\"ivl\":2.0,\"ivpos\":1,\"seeds\":[42,7,2024],\"ms\":$2,\"msa\":$3,\"msl\":\"$1\",\"tag\":\"$tag\"}" 2>&1 | grep -a -v -i warn | tail -3
done
cd code_e49 && ../$P e62_eval.py e63_msinp_p0.5_a0.1_s1_seeds3 e63_mstmp_p0.5_a0.1_s1_seeds3 e63_msinp_p0.5_a0.3_s1_seeds3
echo "E63 SELESAI $(date +%H:%M)"
