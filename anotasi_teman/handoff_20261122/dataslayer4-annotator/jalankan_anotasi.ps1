# Membuka alat anotasi manual (video train saja). Pakai: klik kanan -> Run with PowerShell, atau di terminal: .\jalankan_anotasi.ps1
Set-Location $PSScriptRoot
# ambil PATH terbaru supaya ffmpeg/ffprobe (winget) terbaca walau terminal dibuka sebelum instalasi
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
.\.venv_annot\Scripts\python.exe -m tools.annotator --data E:\Dataslayer2.0\data\train
