cd /e/Dataslayer2.0
echo "mulai $(date +%H:%M)"
.venv/Scripts/jupyter.exe nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=dataslayer --output final_e55_inferensi_rerun.ipynb final_e55/final_e55_inferensi.ipynb
echo "NOTEBOOK FINAL SELESAI $(date +%H:%M) exit $?"
