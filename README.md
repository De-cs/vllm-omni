# Vidu S3 Pro Avatar on Ascend 950DT

Reproduction and raw measurements for [vllm-omni #12888](https://github.com/vllm-project/vllm-omni/pull/12888). Both revisions use the same PyPI [MindIE-SD 3.4.1](https://pypi.org/project/mindiesd/3.4.1/) CPython 3.12 aarch64 wheel without additional SD patches or operators. The before and after clips come from separate offline requests.

| Arm | Omni revision | Full MP4 | Request record | Rank 0 |
| --- | --- | --- | --- | --- |
| A | [`e9bff3bbe`](https://github.com/vllm-project/vllm-omni/commit/e9bff3bbe1213cc35a8365a66753c62be6206e45) | [Before](runs/audit-a/sample-0.mp4) | [A request](runs/audit-a/requests.jsonl) | [A worker](runs/audit-a/rank-0.jsonl) |
| B | [`bb7f55ade`](https://github.com/De-cs/vllm-omni/commit/bb7f55ade79d51c0b30b48295733223fe582f50a) | [After](runs/audit-b/sample-0.mp4) | [B request](runs/audit-b/requests.jsonl) | [B worker](runs/audit-b/rank-0.jsonl) |

Each MP4 contains 241 H.264 frames at 768 × 1376, 24 fps, and an AAC mono track at 48 kHz. Both tracks start at zero and end at 10.041667 s. The hashes are equal because the generated files agree byte for byte. See [decoded streams](parity/decoded.json), [frame digests](parity/frame-sha256.csv) and [tensor checks](parity/tensors.json). Decoding the complete AAC stream yields 482,304 samples including codec padding. Its presentation timeline ends at sample 482,000. The alignment check tests stream start, duration and packet continuity, with no subjective lip-sync claim.

An [earlier review candidate](https://github.com/De-cs/vllm-omni/tree/f2f55f3d554a139a75494a299e6d29c29ae0ea10#request-and-module-results) at `3673fdbc4` showed opposite wall-time directions across its two batches (+2.22% and −2.62%). The follow-up changed optional SDK import handling and tests. All measurements here were repeated at the final commit. We report the two campaigns separately because stage loading varies between processes.

## Request and module results

**End-to-end time, backbone time and refiner time fell in all nine pairs on this revision.** Median request time fell by 1.73% in the primary run and 1.22% in the repeat. Stage loading alone was 1.701 s and 0.686 s shorter at the median. The request-level differences cannot be attributed entirely to the fused operation.

All times are seconds, except peak per-device memory in GiB. Each cell lists median / maximum. The primary experiment has five measured requests per arm. The repeat has four per arm. Both exclude one warmup per process. Both use 21 backbone calls including prefill, 62 backbone forward steps, 20 refiner windows and 241 output frames. The identical checkpoint contains 29 backbone and 24 refiner layers.

| Metric, P50 / P100 | A primary | B primary | A repeat | B repeat |
| --- | ---: | ---: | ---: | ---: |
| Request to MP4 bytes (`e2e_s`) | 180.836 / 181.059 | 177.708 / 179.058 | 176.371 / 177.389 | 174.218 / 174.431 |
| Worker pipeline (`pipeline_s`) | 180.759 / 180.984 | 177.625 / 178.980 | 176.294 / 177.314 | 174.141 / 174.355 |
| Outside worker pipeline (`outside_worker_s`) | 0.077 / 0.078 | 0.080 / 0.083 | 0.077 / 0.078 | 0.077 / 0.077 |
| Stage loading (`stage_load_s`) | 72.896 / 72.953 | 71.195 / 72.468 | 68.766 / 69.639 | 68.080 / 68.310 |
| Load backbone (`load_backbone_s`) | 59.042 / 59.110 | 57.715 / 58.702 | 56.539 / 56.570 | 56.416 / 56.635 |
| Load refiner (`load_refiner_s`) | 13.339 / 13.363 | 12.913 / 13.281 | 11.939 / 12.689 | 11.244 / 11.265 |
| Load VAE (`load_vae_s`) | 0.482 / 0.504 | 0.485 / 0.496 | 0.429 / 0.446 | 0.420 / 0.430 |
| Backbone events (`backbone_s`) | 11.860 / 11.870 | 10.978 / 11.002 | 11.834 / 11.852 | 10.971 / 10.974 |
| Refiner events (`refiner_s`) | 91.461 / 91.506 | 90.791 / 90.903 | 91.451 / 91.761 | 90.878 / 90.903 |
| Encoder push (`push_s`) | 0.00069 / 0.00080 | 0.00084 / 0.00093 | 0.00068 / 0.00079 | 0.00080 / 0.00085 |
| Encoder finish (`finish_s`) | 0.369 / 0.400 | 0.365 / 0.379 | 0.358 / 0.398 | 0.337 / 0.384 |
| Outside module sums (`other_s`) | 77.512 / 77.684 | 75.923 / 77.177 | 73.132 / 74.108 | 72.396 / 72.574 |
| Request less stage loading (`remainder_after_load_s`) | 107.940 / 108.106 | 106.424 / 106.590 | 107.681 / 107.912 | 106.155 / 106.198 |
| Peak allocated (`allocated_GiB`) | 67.651 / 67.651 | 67.651 / 67.651 | 67.651 / 67.651 | 67.651 / 67.651 |
| Peak reserved (`reserved_GiB`) | 67.779 / 67.779 | 67.721 / 67.721 | 67.779 / 67.779 | 67.721 / 67.721 |

The rows can overlap. The worker is timed inside the request. Stage loading is part of the worker time. Encoder push can overlap stage execution. Outside-worker time is the client wall time less the longest worker pipeline. The residual outside the module sums includes loading, VAE work, scheduling and postprocessing. No separate transfer-only or VAE-only measurement is implied. The request less stage loading is a diagnostic subtraction. Its median need not equal the difference of two medians.

| Rank 0, decode window 10 | BF16 input T × H × 3 × D | Calls per arm | A group ms | B group ms | V2 alone µs/call | A/B |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Backbone video | 3096 × 8 × 3 × 128 | 87 | 35.516 | 3.025 | 34.768 | 11.74× |
| Backbone audio | 25 × 8 × 3 × 128 | 87 | 8.229 | 0.469 | 5.393 | 17.54× |
| Refiner video | 16512 × 8 × 3 × 128 | 24 | 24.027 | 3.756 | 156.520 | 6.40× |
| Refiner audio | 27 × 8 × 3 × 128 | 24 | 2.031 | 0.229 | 5.458 | 8.86× |
| Total | | 222 | **69.802** | **7.480** | | **9.33×** |

These are device sums for a single profiled window. The candidate total includes 7.381551 ms in V2 and 0.098143 ms in 24 copies from non-contiguous refiner audio slices. Per-call V2 averages use only V2 time. Each backbone row covers 29 cache writes and 58 steps without cache writes. Refiner Q/K/V use BNSD output. See the [operator breakdown](operators/operators.csv) for the cache modes and device task types. The ratios apply only to the sampled operation groups.

## Scope and provenance

The only comparison is Pro Avatar, batch 1, TP4, eager, BF16 MoE backbone, INT8 refiner, preset 512, seed 42, default offline schedule and stage residency. No additional references. The [official portrait and driving audio](https://github.com/shengshu-ai/Vidu-S3/tree/667b55a0358e19827cb6858dcbdc2ddb3d25f6c7/assets) are pinned by blob ID and SHA-256. The fixed prompt is “A woman speaks to the camera in a warmly lit room.” The short prompt and BF16 backbone are explicit choices for this test. Use the BF16 export of the Pro backbone with the layout in the [Ascend recipe](https://github.com/vllm-project/vllm-omni/blob/e9bff3bbe1213cc35a8365a66753c62be6206e45/recipes/GensPI/Vidu-S3-Ascend.md). The recipe also describes the quantized backbone, which is a different workload.

- [Runtime and settings](identity/environment.json) and [checkpoint metadata](identity/checkpoint.json) identify the measured software, weight counts, sizes and index/config digests. The manifest fingerprints checkpoint metadata without publishing model weights.
- [PyPI artifacts](identity/release-wheels.json) and [installed file checks](identity/installed-wheels.json) cover two Python entry points and seven native libraries per SDK. The `loaded` record in each audited rank lists the actual Omni, SD, vLLM and Ascend import roots plus the loaded shared libraries.
- [Base](identity/source-e9bff3bbe.json) and [head](identity/source-bb7f55ade.json) checks cover the imported Omni source package, Vidu S3 tests, related selector test, setup.py, pyproject.toml and common/NPU requirements. The archived trees included the code and resources for the workload. Their package metadata was generated separately per revision.
- vLLM was built with the [NPU installer revision and empty target](https://github.com/vllm-project/vllm-omni/blob/e9bff3bbe1213cc35a8365a66753c62be6206e45/docker/install_npu_vllm.sh). The vllm-ascend Python source was [3f890258a](https://github.com/vllm-project/vllm-ascend/commit/3f890258a62f558a234ab4d8b8c9bd4c1223eb41), using the installed native components from the image as recorded in the runtime manifest. We used identical dependencies on both sides, without import substitutes or an explicit SD preload.
- The audit observes CPython 3.12 function entry and return events. It compares the actual returned native NPU tuple with the adapter and model helper result. The refiner Q/K/V checks use the concatenated inputs to attention, including the first video head group. The backbone checks fresh Q/K/V, raw keys when written and every velocity. The audit also compares each refiner window's output latent.

## Validation on the measured candidate

| Check | Result | Command and output |
| --- | --- | --- |
| Vidu S3 A5 kernel file, PyPI 3.4.1 | 31 passed, 48 deselected | [A5 selection](checks/a5-kernels.txt) |
| Nine-file A5 selection, PyPI 3.4.0 | 79 passed, 1 skipped, 109 deselected | [3.4.0](checks/a5-group-340.txt) |
| Same A5 selection, PyPI 3.4.1 | 79 passed, 1 skipped, 109 deselected | [3.4.1](checks/a5-group-341.txt) |
| Pipeline, platform selection and SDK compatibility, PyPI 3.4.1 | 384 passed | [Unit tests](checks/pipeline-and-compatibility.txt) |
| Offline A/B video comparison using Omni helpers | SSIM 1, PSNR ∞, exact match required | [FFmpeg](checks/video-accuracy.txt) |
| Pre-commit against the submitted change | 22 passed, 7 not applicable | [Hook report](checks/pre-commit.txt) |

These are local runs on the tested checkout. The [A5 job](https://github.com/vllm-project/vllm-omni/blob/bb7f55ade79d51c0b30b48295733223fe582f50a/.buildkite/npu/test-npu-ready.yml) includes the Vidu kernel file. The two group runs use its file list and markers. Both skip the same unrelated MiniCPM-O 5.5 module because the pinned vLLM lacks `vllm.model_executor.models.minicpmo5_5`. No Vidu case was skipped in the A5 selection. The test environment includes pytest-mock 3.14.0. The reported counts overlap. Paths in the transcripts have been shortened, and the command headers use portable paths.

The six A5 parameter combinations compare all BF16 output bits of the real SDK call with the original split implementation. They cover both phase layouts, cache writes, no-cache calls, and the shared refiner including an audio slice with a non-contiguous head band. A separate no-audio RefinerAttention case on A5 requires one native V2 result, no audio output and exact equality of the returned video with the unfused path. A CPU regression case simulates a package whose top-level import fails before testing a missing or incompatible entry point and the runtime error policy. A separate [import probe](checks/import-probe.txt) injected a deliberately failing Python module into an isolated process on A5. It compared preparation at the preliminary commit `3673fdbc4` with the fixed candidate. The generation runs never used that module. The separate full request records 3,596 backbone and 960 refiner V2 results actually used per rank. This includes 1,218 raw-key outputs and 2,378 backbone calls without a key output. Each rank has 198 matching tensor fingerprints, including every backbone velocity and every refiner window output. All four ranks agree across revisions at the sampled boundaries. The audit logged no use of a single-stream operator or fallback for an eligible QKV. Mini, Editing, additional reference inputs, online serving, other devices and other precisions are outside the measured generation comparison.

## Reproduce the requests

Start with a compatible Ascend environment matching the [runtime manifest](identity/environment.json). Use an isolated scratch directory and four idle, authorized cards. Export `MODEL`, `ASSETS` and `CARDS_OVERRIDE` for the checkpoint root, official assets directory and visible card list. Set `OMNI` to a local Omni Git repository with the two commits. Run these commands from the evidence directory. Use Python 3.12 and Bash on the NPU host. Offline analysis uses NumPy and FFmpeg with ffprobe. Set the environment variables to absolute paths and unset any NUM_FRAMES override before reproducing the 241-frame workload.

```bash
set -eu
unset NUM_FRAMES
export JOB="$(mktemp -d)"
cp -R tests/. "$JOB/"
git -C "$OMNI" worktree add --detach "$JOB/a" e9bff3bbe1213cc35a8365a66753c62be6206e45
git -C "$OMNI" worktree add --detach "$JOB/c" bb7f55ade79d51c0b30b48295733223fe582f50a
for arm in a c; do
    git -C "$JOB/$arm" rev-parse HEAD > "$JOB/$arm/commit-id"
    (cd "$JOB/$arm" && VLLM_OMNI_TARGET_DEVICE=npu python3 setup.py dist_info)
done
python3 -m pip install --no-deps --target "$JOB/sd341" mindiesd==3.4.1
python3 -m pip install --no-deps --target "$JOB/dep" cache-dit==1.5.11
python3 tests/checkpoint.py > "$JOB/checkpoint.json"
export KIT=kit
bash "$JOB/launch.sh" audit audit-a a 0 1
bash "$JOB/launch.sh" audit audit-b c 0 1
python3 tests/compare.py "$JOB/audit-a" "$JOB/audit-b" "$JOB/parity"
PYTHONPATH="$JOB/c/tests/e2e/accuracy:${PYTHONPATH:-}" python3 tests/check_video.py "$JOB/audit-a/sample-0.mp4" "$JOB/audit-b/sample-0.mp4"
export KIT=kit2
bash "$JOB/launch.sh" perf perf-a1 a 1 3
bash "$JOB/launch.sh" perf perf-b1 c 1 3
bash "$JOB/launch.sh" perf perf-b2 c 1 2
bash "$JOB/launch.sh" perf perf-a2 a 1 2
python3 tests/times.py "$JOB/timing" "$JOB/perf-a1" "$JOB/perf-b1" "$JOB/perf-b2" "$JOB/perf-a2"
bash "$JOB/launch.sh" prof prof-a a 1 1
bash "$JOB/launch.sh" prof prof-b c 1 1
python3 tests/analyse.py "$JOB/prof-a" "$JOB/traces/A"
python3 tests/analyse.py "$JOB/prof-b" "$JOB/traces/B"
python3 tests/link_trace.py "$JOB/traces" "$JOB/operators"
bash "$JOB/launch.sh" perf perf-b3 c 1 2
bash "$JOB/launch.sh" perf perf-a3 a 1 2
bash "$JOB/launch.sh" perf perf-a4 a 1 2
bash "$JOB/launch.sh" perf perf-b4 c 1 2
python3 tests/times.py --replication "$JOB/replication" "$JOB/perf-b3" "$JOB/perf-a3" "$JOB/perf-a4" "$JOB/perf-b4"
```

Here `c` is the candidate source directory for arm B. The last two arguments are warmup and measured request counts. Each launch creates a fresh process and directory. `kit` is the correctness observer. `kit2` adds host-side metadata and stage timing. Its perf mode records NPU events around module calls without per-layer audit, tracing or synchronization. It reads events after synchronization at the end of the request. For the FFmpeg gate install the dependencies of the pinned Omni accuracy helpers. Both files passed to the helper are offline clips. Its argument names `online_path` and `offline_path` only indicate the two sides. The helper's numeric PSNR parser excludes the infinity token, so the script explicitly reads FFmpeg's `average:inf` and passes it as the measured score.

## Inspect timings and traces

End-to-end time starts at `Omni.generate` and ends when MP4 bytes are available. It includes request-time loading, transfers, VAE work and encoding. Engine construction and saving the output are excluded. The backbone includes prefill and all decode calls. The refiner includes only `refiner.infer`. For a stage, sum NPU event durations within a rank and take the maximum of the four rank sums. Report the largest per-rank peak allocated and reserved memory. Stage loads, encoder push/finish and worker wall time are host observations. Video encoding overlaps computation.

[Raw requests](timing/times.csv) include warmups with a flag. [Statistics](timing/timings.json) exclude warmups. Pair by batch and request position. The first five pairs remain the primary result. A separate pre-planned [replication](replication/times.csv) used four fresh processes in BAAB order, each with one warmup and two measured requests. [Replication statistics](replication/timings.json) use only those four additional pairs. Stage loading is the largest rank-local sum of VAE, backbone and refiner stage_model host intervals. The wall-time remainder after subtracting that load is derived and is never used as end-to-end latency. Each [run](runs/) includes four rank records, the launcher arguments, exit status and the request identity including the MP4 digest. Duplicate measured clips are represented by the matching complete files in the audit folders.

[Rank 0 profiles](profile/) come from the tenth decode window in the second request of separate processes. The first request warmed up the model. [Operator totals](operators/operators.csv) join contiguous split copies and Q/K normalization and RoPE for A, versus the complete fused helper including required contiguous copies for B. Projections, history keys, identity addition and attention are outside these ranges. [Range and task links](operators/) give each marker, host submission, `async_npu` flow, device timestamp, stream, task and CSV row. Durations are device sums, distinct from wall latency. Normalize by logical QKV calls. A and B use identical stage, layer, modality and cache policy keys.

The default `torch_npu.profiler` schedule warned about stopping in the recording state. Both captures synchronized before stop and completed export. A has 522 backbone and 96 refiner markers, covering 10,614 and 2,304 device tasks. B has 174 and 48 markers, covering 174 and 72 tasks. Every marker has device work. The 222 matched QKV operations account for all 222 V2 calls in the candidate CSVs, plus 24 Refiner audio slice copies. Rerunning the join on the reduced traces produced the same marker and task tables as the full captures. We make no claim for events outside the selected ranges.

The trace extracts preserve the original marker, correlation and device timing fields used by the join. Unrelated process and framework metadata are omitted. Regenerate the main derived results from the downloaded evidence with the following commands in a new output directory.

```bash
set -eu
sha256sum -c SHA256SUMS
results="$(mktemp -d)"
python3 tests/compare.py runs/audit-a runs/audit-b "$results/parity"
python3 tests/times.py "$results/timing" runs/perf-a1 runs/perf-b1 runs/perf-b2 runs/perf-a2
python3 tests/times.py --replication "$results/replication" runs/perf-b3 runs/perf-a3 runs/perf-a4 runs/perf-b4
python3 tests/link_trace.py profile "$results/operators"
```

Or use one command to check the manifest, request identities, per-rank coverage and all derived files against a fresh replay. Run it from the evidence root with a new output path. Use a source archive or a checkout that preserves the original file bytes for the manifest.

```bash
python3 tests/verify_bundle.py . "$(mktemp -d)/replay"
```
