# E74: resep w2 + fitur appearance PCA32 sebagai input MIL (flow tetap paling akhir karena FLOWD=60). 3 seed uji cepat.
cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SFX=_s1 FLOWD=60 TAYLOR=0 IVFILE=anotasi_teman/cheat_intervals_compact_v2.txt PYTHONIOENCODING=utf-8
B=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1
run(){ echo "=== $1 $(date +%H:%M)"; FEATS=$2 $P $X "{\"bgneg\":0.5,\"ivl\":2.0,\"ivpos\":1,\"seeds\":[42,7,2024],\"tag\":\"$1\"}" 2>&1 | grep -a -v -i warn | tail -1; }
run e74_hand $B,feat_hand_pca32,feat_flow_s1
run e74_dino $B,feat_dinov2s_pca32,feat_flow_s1
run e74_both $B,feat_hand_pca32,feat_dinov2s_pca32,feat_flow_s1
echo "E74 SELESAI $(date +%H:%M)"
