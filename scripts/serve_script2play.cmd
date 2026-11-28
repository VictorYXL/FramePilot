@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set VLLM_WORKER_MULTIPROC_METHOD=spawn
set VLLM_USE_FLASHINFER_SAMPLER=0
set VLLM_NO_USAGE_STATS=1
set PYTHONUTF8=1
set PATH=%~dp0..\..\.venv-gamescaling\Scripts;%PATH%
"..\.venv-gamescaling\Scripts\python.exe" -m vllm.entrypoints.openai.api_server --model "..\models\Script2Play-4B" --served-model-name script2play --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1 --gpu-memory-utilization 0.70 --enforce-eager --data-parallel-rpc-port 29654 --attention-backend TRITON_ATTN --limit-mm-per-prompt "{\"image\":{\"count\":1,\"width\":832,\"height\":480},\"video\":0}"
exit /b %errorlevel%
