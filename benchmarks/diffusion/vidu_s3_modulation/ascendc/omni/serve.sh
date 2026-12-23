#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Run one disposable copy of the checkout's Python package with the normal vllm serve CLI.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bench=$(cd "$here/../.." && pwd)
root=$(cd "$bench/../../.." && pwd)
backend=${1:?usage: serve.sh native|dsl|ascendc}
case "$backend" in
    native|dsl) ;;
    ascendc)
        [[ -s "$here/../libvidu_rows.so" && "$here/../libvidu_rows.so" -nt "$here/../rows.asc" ]] ||
            { echo "Run bash $here/../build.sh first" >&2; exit 2; }
        ;;
    *) echo "Select native, dsl or ascendc" >&2; exit 2 ;;
esac
model=$(realpath "${MODEL:?set MODEL to the Vidu-S3 checkpoint root}")
assets=$(realpath "${ASSETS:?set ASSETS to the official Avatar sample directory}")
[[ -d "$model/avatar-pro/backbone/quantized" && -d "$model/refiner/avatar/quantized" ]]
[[ -r "$assets/avatar_example_image.png" && -r "$assets/avatar_example_audio.wav" ]]
profile_root=${PROFILE_ROOT:-/tmp/vidu-rows}
mkdir -p "$profile_root"
profile_dir=$(mktemp -d "$(realpath "$profile_root")/${backend}_XXXXXX")
config=$(python3 -c 'import json,sys;print(json.dumps(dict(profiler="torch",torch_profiler_dir=sys.argv[1],torch_profiler_record_shapes=True)))' "$profile_dir")
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
cp -R "$root/vllm_omni" "$overlay/"
if [[ $backend != native ]]; then
    cat >> "$overlay/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py" <<'PY'

from vidu_rows_hook import install as _install_vidu_rows
_install_vidu_rows(MoEBlock)
PY
fi
export VIDU_ROWS_BACKEND="$backend" TASK_QUEUE_ENABLE=0
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}
export HCCL_ALGO=allgather:mesh VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export VLLM_OMNI_VIDU_S3_CANNBOT_MATMUL=0 VLLM_OMNI_VIDU_S3_CANNBOT_QUANT_GRAPH=0
export PYTHONPATH="$overlay:$here:$bench:${PYTHONPATH:-}"
cd "$overlay"
echo "video_backend=$backend profile_dir=$profile_dir"
vllm serve "$model" --omni --served-model-name vidu-s3 \
    --host 127.0.0.1 --port "${PORT:-9098}" \
    --deploy-config "$root/vllm_omni/deploy/vidu_s3_pro_realtime.yaml" \
    --allowed-local-media-path "$assets" --stage-init-timeout 1800 --init-timeout 2100 \
    --profiler-config "$config"
