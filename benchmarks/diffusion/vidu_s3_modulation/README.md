# Vidu S3 paired modulation on Ascend 950

This opt-in benchmark compares the native eager forward with a CANNBot DSL
kernel that produces both the updated residual and the next normalized input.
It runs in separate worker processes and leaves normal serving unchanged.

## What is fused

For a residual `x`, branch output `a`, gate `g` and next scale `s`,
the backbone computes two BF16 tensors.

```text
u = x + RMSNorm(a) * g
z = RMSNorm(u) * s
```

[Rows](vector_exact.py) preserves the native FP32 reduction order and the
BF16 rounding before the backbone multiplications. The Editing Refiner
instead multiplies by FP32 modulation tables before converting to BF16.
Its two segments use distinct table entries.

The attention residual pairs with the MLP input within a block. At a block
boundary, [Pending](cross_block.py) carries the residual, MLP output and
gate until the next scale is available for that stream. Initial input
scaling and the last residual update stay native. The benchmark verifies
the expected source fragments before replacing a block method and aborts
on an unknown layout. The original model files are never rewritten.

| Mode | Devices | Local video rows | Pairs per measured step per device |
| --- | ---: | ---: | --- |
| `avatar_pro` | 4 | 774 | 57 video + 57 audio |
| `avatar_mini` | 1 | 3096 | 47 video, with precomputed audio conditions |
| `pro` | 4 | 252 | 57 target + 56 source |
| `mini` | 1 | 1008 | 47 target + 47 source |
| `refiner` | 1 | 8064 | 47 video pairs, two launches each |

The 512 preset uses a 9:16 portrait and 9:16 source video. The Avatar
backbone uses a 384 × 688 canvas and the Editing backbone uses 384 × 672.
Avatar requests 25 frames and measures the first body step after prefill.
Editing requests nine frames and audits two windows, including source KV
reuse. The measured backbone step is the first evaluation of the second
window with an empty source cache. Refiner uses the native Editing Mini
latents and measures its second window with two 4032-row segments.

## Run

Use a compatible Linux vLLM-Omni installation from this checkout, local
Vidu S3 weights (BF16 backbone and INT8 Refiner), CANN 9.3.0, CANNBot DSL
0.8.5, g++ and the development headers for CANN, PyTorch and torch_npu.
The exact kernel checks for Ascend950PR_958d, torch 2.10.0 and torch_npu
2.10.0.post7. Source the CANN environment and expose only the intended
devices to the process. Set `MASTER_PORT` if port 29537 is occupied.

From the checkout root, set `MODEL`, `PORTRAIT`, `AUDIO` and `VIDEO` to
local input paths. Provide audio for Avatar or a source video for Editing.
Use a fresh output directory per run. Run the modes individually, with
four visible devices for Pro and one for the other modes.

```bash
set -euo pipefail
bench=benchmarks/diffusion/vidu_s3_modulation
base=results/vidu_s3_modulation
mode=avatar_pro
dir="$base/$mode"
mkdir -p "$base"
mkdir "$dir"
if [[ "$mode" == avatar_* ]]; then
    media=(--audio "$AUDIO")
else
    media=(--video "$VIDEO")
fi
python -u "$bench/bench_modulation.py" --mode "$mode" \
    --model "$MODEL" --portrait "$PORTRAIT" "${media[@]}" \
    --output "$dir/profiles" > "$dir/run.log"
grep -E '^(BUILD|STEP|SYNTH|AUDIT|TIMED|RESULT|DONE) ' "$dir/run.log" > "$dir/profiles/capture.log"
for capture in "$dir"/profiles/*/rank*/*/PROF_*; do
    test -d "$capture"
    msprof --export=on --output="$(realpath "$capture")"
done
python "$bench/summarize.py" "$base" --only "$mode" --out "$dir/summary"
```

For an operator-only smoke test, run `python "$bench/check_exact.py"` on
one device. For a combined offline summary after all five runs, use
`python "$bench/summarize.py" "$base" --out "$base/summary"`.
The summarizer uses only the Python standard library. Each mode needs
`profiles/capture.log` and one exported `op_summary_*.csv` under each
`profiles/<variant>/rankN/` directory. The variants are `native` and
`av` for Avatar Pro or `native` and `exact` for the remaining modes.

## Read the results

- Audits compare both BF16 outputs as raw int16 values. They also check
  the forward output and, where applicable, final audio or window latents.
  A mismatch prevents a successful comparison.
- Modulation speedup divides the sum of the matched native kernel durations
  by the sum of the corresponding fused durations, averaged across ranks.
  Video and audio can interleave. Each backbone pair replaces 17 kernels.
  The mixed Refiner window replaces 21 kernels with two launches per pair.
- For the fixed-communication estimate, merge overlapping compute intervals
  per device and average across ranks. For each corresponding HCCL event,
  take the maximum across all four ranks in both variants. Add the sum of
  those maxima to both compute totals. The modulation-only estimate keeps
  all other native compute unchanged.
- Wall time comes from alternating unprofiled replays. Use the slowest
  rank per replay and the median per variant over six rounds for the
  backbones or four for Refiner. These measurements cover one forward.
  They exclude condition preparation, video decoding and encoding, and
  other denoising steps.

The initial device captures used a development checkout based on
`402c739b` with separate attention changes. This branch isolates the
modulation experiment. Use new captures to measure this checkout.
