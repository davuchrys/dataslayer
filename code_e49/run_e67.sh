# E67: varian full-data (semua 26 subjek) dari resep yang terbukti di LB. Menunggu notebook E66 selesai dulu.
cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
until grep -qa "NOTEBOOK E66 SELESAI" logs_final_e66.txt; do sleep 30; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SFX=_s1 FLOWD=60 TAYLOR=0 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1
V2=anotasi_teman/cheat_intervals_compact_v2.txt; LUD=anotasi_teman/cheat_intervals_compact_v2_ludawal15.txt
SD2='[200,201,202,203,204,205,206,207,208,209,210,211,212,213,214]'
SD='[42,7,2024,100,101,102,103,104,105,106,107,108,109,110,111]'
run(){ echo "=== $1 $(date +%H:%M)"; IVFILE=$2 SAVE=models/$1_weights $P $X "$3" 2>&1 | grep -a -v -i warn | tail -1; }
run e67_full_w2b "$V2" "{\"bgneg\":0.5,\"ivl\":2.0,\"ivpos\":1,\"seeds\":$SD2,\"full\":1,\"tag\":\"e67_full_w2b_s1_seeds15\"}"
run e67_full_e51 "$V2" "{\"bgneg\":0.5,\"ivl\":1.0,\"ivpos\":1,\"seeds\":$SD,\"full\":1,\"tag\":\"e67_full_e51_s1_seeds15\"}"
run e67_full_lud "$LUD" "{\"bgneg\":0.5,\"ivl\":2.0,\"ivpos\":1,\"seeds\":$SD,\"full\":1,\"tag\":\"e67_full_lud_s1_seeds15\"}"
echo "E67 SELESAI $(date +%H:%M)"
