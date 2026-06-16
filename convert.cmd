@echo off
chcp 65001 >nul
conda activate llama_env


python convert_bert_to_gguf.py "models\rubert-tiny2" "rubert-tiny2.gguf" "rubert-tiny2_protocol.json"

pause
