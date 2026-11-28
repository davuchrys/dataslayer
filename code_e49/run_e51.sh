# Pakai: bash run_e51.sh <cheat_intervals.json baru>
set -e; cd /e/Dataslayer2.0; P=.venv/Scripts/python.exe; X=code_e49/exp33_arch.py
IV2=anotasi_teman/cheat_intervals_compact_v2.txt
python code_e49/merge_intervals.py "$1" $IV2
export SFX=_s1 FLOWD=60 TAYLOR=0 FEATS=feat_pose_s1,feat_body_s1,feat_rtmw_s1,feat_gaze_s1,feat_flow_s1 IVFILE=$IV2
SD='[42,7,2024,100,101,102,103,104,105,106,107,108,109,110,111]'
SAVE=models/e51_ivpos26_15seed_weights $P $X "{\"bgneg\":0.5,\"ivl\":1.0,\"ivpos\":1,\"seeds\":$SD,\"tag\":\"e51_ivpos26_s1_seeds15\"}" 2>&1 | grep -a -v -i warn | tail -1
python code_e49/write_csv.py e51_ivpos26_s1_seeds15 submissions/e51_ivpos_26subjek_15seed_thr0.5.csv submissions/e49_ivpos_interval_e46setelan_15seed_thr0.5_LB0.8395.csv
echo "E51 SELESAI $(date +%H:%M)"
