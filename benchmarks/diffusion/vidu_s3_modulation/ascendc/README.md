# Avatar Pro 512 video modulation on Ascend 950

The original [DSL Rows](../vector_exact.py) specializes the same BF16 dual-output kernel
for video (774 rows per rank) and audio (6 or 7 rows). [rows.asc](rows.asc) implements
the 774 × 4096 **video** case in AscendC. Both online runs keep the same DSL audio path.

| Server option | Video body | Audio body |
| --- | --- | --- |
| `native` | Original | Original |
| `dsl` | DSL Rows, 64 blocks | DSL Rows, 6 or 7 blocks |
| `ascendc` | AscendC serial, 64 blocks | DSL Rows, 6 or 7 blocks |

Both fused options cover the attention-to-MLP and MLP-to-next-block pairs. Prefill,
caption, references, KV updates and the final unpaired residual keep their original
implementations. The normal server entry point is unchanged.

## Build and check one card

Run from this repository root inside an Ascend 950 environment with the matching Omni
checkout installed, CANN 9.3.0, CANNBot DSL 0.8.5 and torch_npu. The standalone
kernel was tested on Ascend950PR with PyTorch 2.13.0. Build in the target environment.

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh
B=benchmarks/diffusion/vidu_s3_modulation/ascendc
bash "$B/build.sh"
ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=0 python3 "$B/compare.py"
```

The single-card harness checks both outputs against the native FP32 RMSNorm and
BF16 rounding sequence on eight inputs. It varies address reuse while keeping
input values fixed. `serial` rereads the updated residual for the second reduction.
`fold` accumulates squares from the rounded register values in the same reduction
order. The latter is an additional microbenchmark only. Add `--profile` for a
separate msprof pass. Use a fresh writable directory in `VIDU_CAPTURE` to retain it.

## Experimental Omni comparison

The online harness has not been validated on a four-card server. Use one idle
TP4 group and the same image and checkpoints for both runs. Use the
[A5 setup](../../../../recipes/GensPI/Vidu-S3-NPU-950DT.md) and the official
Avatar PNG and WAV. Leave the default W4A8 backbone and INT8 refiner in place.

In the server terminal, set the paths visible inside your container. Choose a
writable profile root with enough free space for four traces.

```bash
B=benchmarks/diffusion/vidu_s3_modulation/ascendc
export MODEL=/model ASSETS=/media PROFILE_ROOT=/tmp/vidu-rows
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
bash "$B/omni/serve.sh" dsl
```

The wrapper uses `vllm serve --omni` and the stock Pro realtime YAML. It installs
the experimental hook into a temporary package copy inherited by spawned workers,
disables the optional W8A8 DSL projection and uses `TASK_QUEUE_ENABLE=0` for all
arms to keep direct kernel launches on the torch stream. The original benchmark's
2.10 version guard remains unchanged. The hook uses the low-level ABI from
`compare.py` and checks the first pair of each stream, site and shape on every
worker against the model's own norm. A mismatch stops that request. Check the
`Vidu Rows checked` messages before counting a run as fused.

From a second terminal on the same host, run a warmup, then three unprofiled
requests and finally one profiled request. The client requests 37 frames at
24 fps, 768 × 1376 output, seed 42 and backbone preset 512.

```bash
B=benchmarks/diffusion/vidu_s3_modulation/ascendc
export ASSETS=/media
arm=dsl
bash "$B/omni/request.sh" run "$arm-warm.mp4"
for i in 1 2 3; do bash "$B/omni/request.sh" run "$arm-$i.mp4"; done
bash "$B/omni/request.sh" prof "$arm-prof.mp4"
```

After the traces finish exporting, stop that server. Repeat with
`bash "$B/omni/serve.sh" ascendc` and `arm=ascendc`. Record both printed
`profile_dir` paths. For each run, use the last video chunk's `total_elapsed`
from the three unprofiled requests to compare request latency separately.

```bash
python3 "$B/omni/summarize.py" "$DSL_PROFILE" "$ASCENDC_PROFILE" --out comparison
```

Use one request per directory. The script reads four `op_summary*.csv` or four
`kernel_details.csv` files per run. For ambiguous device IDs, use one matching
file in each of `rank0/` through `rank3/`. It checks the alternating video/audio
launch sequence and aligns 29 intra-block and 28 cross-block video calls per
complete body forward. See `pairs.csv` for source lines and `summary.csv` for
per-rank and aggregate times in microseconds. Body numbers denote execution order.
The video kernel ratio excludes audio, communication and all other operators.
