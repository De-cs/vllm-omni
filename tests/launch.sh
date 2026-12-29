#!/bin/bash
set -eo pipefail
umask 077
export JOB="${JOB:-$(dirname "$(realpath "$0")")}"
export MODE="${1:?audit, perf, prof, or plain}"
export OUT="$JOB/${2:?new output directory}"
export KIT="${KIT:-kit}"
mkdir "$OUT"
exec >"$OUT/run.log" 2>&1
trap 'rc=$?; date -u; echo "$rc" > "$OUT/rc"; exit "$rc"' EXIT
echo $$ > "$OUT/shell.pid"
date -u
export PYTHONPATH="$JOB/core:$JOB/backend${PYTHONPATH:+:$PYTHONPATH}"
source "$JOB/environment.sh" "${3:?arm}" sd341 "${CARDS_OVERRIDE:-0,1,2,3}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_ALGO=allgather:mesh HCCL_DETERMINISTIC=strict HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NO_PROXY=127.0.0.1,localhost
if [ "$MODE" != plain ]; then
    test -s "$JOB/$KIT/sitecustomize.py"
    export PYTHONPATH="$JOB/$KIT:$PYTHONPATH"
fi
echo "$MODE $ARM $SDK ${4:?warmup} ${5:?repeat} $KIT" > "$OUT/command"
python3 -u "$JOB/request.py" "$4" "$5"
