#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../../../" && pwd)
assets=$(realpath "${ASSETS:?set ASSETS to the directory visible to the server}")
port=${PORT:-9098}
params=$(python3 - "$assets" <<'PY'
import json
import sys
from pathlib import Path

assets = Path(sys.argv[1])
print(json.dumps({"image_path": str(assets / "avatar_example_image.png"),
                  "audio_path": str(assets / "avatar_example_audio.wav"), "backbone_resolution": "512"}))
PY
)
case "${1:-run}" in
    run) ;;
    prof)
        curl -fsS -X POST "http://127.0.0.1:$port/start_profile"
        trap 'curl -fsS -X POST "http://127.0.0.1:$port/stop_profile"' EXIT
        ;;
    *) echo 'usage: request.sh [run|prof] [output.mp4]' >&2; exit 2 ;;
esac
python3 "$root/examples/online_serving/streaming_video_generation/streaming_video_client.py" \
    --host 127.0.0.1 --port "$port" --model vidu-s3 --no-helios-distilled-preset \
    --fps 24 --num-frames 37 --width 768 --height 1376 --seed 42 \
    --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
    --extra-params "$params" --output "${2:-avatar.mp4}"
