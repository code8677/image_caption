@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set HF_DATASETS_OFFLINE=1
set TOKENIZERS_PARALLELISM=false
echo Starting Multimodal Scene Understanding Studio at http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
python serve.py
pause
