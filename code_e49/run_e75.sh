# E75: arsitektur temporal lain (TCN dilated, Transformer 2 lapis) dengan resep w2 persis (fitur, label v2, bgneg 0.5, ivl 2, ivpos). Fold 15 seed + full 15 seed.
cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SFX=_s1 FLOWD=60 TAYLOR=0 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1 IVFILE=anotasi_teman/cheat_intervals_compact_v2.txt PYTHONIOENCODING=utf-8
SD='[42,7,2024,100,101,102,103,104,105,106,107,108,109,110,111]'
run(){ echo "=== $1 $(date +%H:%M)"; SAVE=models/$1_weights $P $X "$2" 2>&1 | grep -a -v -i warn | tail -1; }
for k in tcn tf; do
  run e75_$k "{\"kind\":\"$k\",\"bgneg\":0.5,\"ivl\":2.0,\"ivpos\":1,\"seeds\":$SD,\"tag\":\"e75_${k}_s1_seeds15\"}"
  run e75_full_$k "{\"kind\":\"$k\",\"bgneg\":0.5,\"ivl\":2.0,\"ivpos\":1,\"seeds\":$SD,\"full\":1,\"tag\":\"e75_full_${k}_s1_seeds15\"}"
done
echo "E75 SELESAI $(date +%H:%M)"
