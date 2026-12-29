set -eo pipefail
umask 077
cd "$JOB"
export ARM="${1:?arm}" SDK="${2:?sdk}" CARDS="${3:?cards}"
export TREE="$JOB/$ARM" PROVIDER="$JOB/$SDK"
export MODEL="${MODEL:?Vidu-S3 checkpoint directory}" ASSETS="${ASSETS:?Vidu-S3 example assets}"
export PYTHONPATH="$TREE:$PROVIDER:$JOB/dep${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export ASCEND_RT_VISIBLE_DEVICES="$CARDS"
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_CACHE_ROOT="$JOB/cache/$ARM" TORCHINDUCTOR_CACHE_DIR="$JOB/inductor/$ARM" TRITON_CACHE_DIR="$JOB/triton/$ARM"
export HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=1800
test -d "$PROVIDER/mindiesd"
test -d "$TREE/vllm_omni"
cd "$TREE"
printf 'Omni %s SD %s cards %s\n' "$(cat commit-id)" "$SDK" "$CARDS"
if [ "${CHECK_FREE:-1}" = 1 ]; then
    python3 - <<'PY'
import os,subprocess,re
status=subprocess.check_output(["npu-smi","info"],text=True)
for i in os.environ["CARDS"].split(","):
    if not (i.isdigit() and re.search(rf"(?m)^\|\s*{i}\s*\|\s*Ascend950DT\s*\|\s*OK\s*\|",status) and re.search(rf"No running processes found in NPU {i}\s",status)):
        raise SystemExit("Unavailable card "+i)
print("Cards free and healthy")
PY
fi
