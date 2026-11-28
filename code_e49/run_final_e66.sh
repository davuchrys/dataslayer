cd /e/Dataslayer2.0
echo "mulai $(date +%H:%M)"
.venv/Scripts/jupyter.exe nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=dataslayer --output final_e66_inferensi_rerun.ipynb final_e66/final_e66_inferensi.ipynb
echo "NOTEBOOK E66 SELESAI $(date +%H:%M) exit $?"
