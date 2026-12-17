# Vidu S3 on Ascend 910B4

## Summary

[`GensPI/Vidu-S3`](https://modelscope.cn/models/GensPI/Vidu-S3) provides
Avatar for audio-driven character video and Editing for reference-guided
editing of a source video. The profiles below use four Ascend 910B4 devices
with 32 GiB each and run one offline request at a time through `Omni`.

| Variants | Backbone | Parallelism | T5Gemma text encoder |
| --- | --- | --- | --- |
| `avatar-mini`, `editing-mini` | Dense INT8 | `ulysses_degree=4` | CPU |
| `avatar-pro`, `editing-pro` | MoE W4A8 | `tensor_parallel_size=4` | Sharded across the four TP ranks |

## Environment

Follow the [NPU installation guide](../../docs/getting_started/installation/npu.md)
to expose four 910B4 devices to the Ascend A2 ARM64 container. The smoke tests
used the vLLM-Omni 0.34.0 image with vLLM 0.34.0, CANN 9.3, and this checkout
of vLLM-Omni. Make `av` and `soundfile` available inside the container. Editing
also requires `ffmpeg` on `PATH`.

## Prepare a local snapshot

Use the quantized weights from the [ModelScope repository](https://modelscope.cn/models/GensPI/Vidu-S3).
The Mini smoke tests used revision `595ba31bc58e21a986de7093737e90f0488a8b99`.
Review the [Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt)
before downloading.

Assemble the snapshot with the shared files and the paths for your task.

| Scope | Required paths |
| --- | --- |
| Both tasks | `model_index.json`, `lightvae/decoder.safetensors`, `local/video_vae/Wan2.2_VAE.pth`, `local/text_encoder/` |
| Avatar | `avatar-<size>/backbone/quantized/`, `refiner/avatar/quantized/`, `audio_vae/`, `local/wav2vec/` |
| Editing | `editing-<size>/backbone/quantized/`, `refiner/editing/quantized/` |

Replace `<size>` with `mini` or `pro` and include all shards for the selected
backbone. Each Pro export contains the weights for all four TP ranks.

For an offline run, use the Wan2.2 VAE from
[`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B),
the text encoder from [`google/t5gemma-9b-9b-prefixlm-it`](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it),
and, for Avatar, [`facebook/wav2vec2-base-960h`](https://huggingface.co/facebook/wav2vec2-base-960h).
Place them under the `local/` paths in the table. Before downloading T5Gemma,
accept the Gemma terms on its model page and authenticate with `hf auth login`.

Check `config.json` and `export_manifest.json` for both the backbone and
refiner. If either local file declares `gemm_backend` and omits `precision`,
copy that value into `precision`. The expected values are `int8` for Mini
backbones and both refiners, and `w4a8` for Pro backbones.

## Generate a video

Set `model` to the local snapshot directory. Choose the task and size and
replace the media paths in the example. For a 25-frame smoke test, supply
driving audio of at least one second for Avatar or a source with at least 25
frames at 24 fps for Editing. The Editing reference images follow their order
in the prompt.

```python
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


if __name__ == "__main__":
    task = "editing"  # Use "avatar" for audio-driven video.
    size = "pro"  # Use "mini" for the INT8 backbone.
    if task == "avatar":
        prompt = "The person looks toward the camera and speaks naturally with small head movements."
        media = {"image_path": "portrait.png", "audio_path": "speech.wav"}
    else:
        prompt = (
            "# Multimodal Input Description\n"
            "<Video1>: Source performance and camera movement.\n"
            "<Image1>: Appearance reference for <Subject1>, a stylized 3D woman "
            "with a chin-length black bob, dark eyes, and a black crew-neck shirt.\n"
            "<Image2>: Background reference for <Scene1>, a sunny sandy beach "
            "with turquoise water, white foam, and a clear blue sky.\n\n"
            "# Shot Overview\n"
            "Replace the main person in <Video1> with <Subject1> from <Image1>. "
            "Replace the garden background across the shot with <Scene1> from <Image2>. "
            "Keep the source person's movement, pose, timing, position, and framing. "
            "Match the beach lighting to the character and blend the edges naturally."
        )
        media = {
            "video_path": "source.mp4",
            "reference_image_paths": ["subject.png", "background.png"],
        }

    model_config = {"model_variant": f"{task}-{size}"}
    if size == "mini":
        model_config["text_encoder_device"] = "cpu"
        parallelism = {"ulysses_degree": 4}
    else:
        parallelism = {"tensor_parallel_size": 4}

    omni = Omni(
        model="/path/to/Vidu-S3",
        model_config=model_config,
        task_type=task,
        enforce_eager=True,
        init_timeout=1800,
        **parallelism,
    )
    try:
        params = OmniDiffusionSamplingParams(num_frames=25, seed=42)
        params.extra_args = {"backbone_resolution": "384", **media}
        output = omni.generate(prompt, params, use_tqdm=False)
        Path(f"{task}.mp4").write_bytes(output[0].images[0])
    finally:
        omni.close()
```

## Verify the output

Run `ffprobe` on the resulting MP4. Use `avatar.mp4` for an Avatar run.

```bash
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,codec_name,avg_frame_rate,nb_read_frames,sample_rate \
  -of json editing.mp4
ffmpeg -v error -xerror -i editing.mp4 -f null -
```

## Validated output

The Mini and Pro smoke tests used real quantized checkpoints, the `384`
backbone preset, and seed `42`. Each run produced a decodable MP4 with 25
H.264 frames at 24 fps, or about 1.04 seconds of video.

| Task | Output size | Audio | Pro output inspection |
| --- | --- | --- | --- |
| Avatar | 576 × 1024 | 48 kHz AAC | The portrait keeps its appearance and background while the mouth moves and the head shifts slightly. |
| Editing | 640 × 928 | Video only | The reference character and beach appear in the sampled frames. The hands-in-pockets pose, framing, and closing eye movement follow the source. |

These runs cover short offline generation. Longer clips and real-time
interaction require separate validation.

## Avatar acceleration on 910B4

Avatar selects the accelerated path on 910B4. It uses BF16 activations with
the checkpoint's groupwise INT8 weights, runs AdaLN precomputation on the
device, and overlaps MP4 encoding with generation.
The optional Pro packed layout also uses BF16 activations with the original
4-bit weights and G16 scales. Outputs can differ from the original W8A8 and
W4A8 paths.

For Mini, set `task = "avatar"`, `size = "mini"`, and change the example
to `model_config["text_encoder_device"] = "npu:1"` and `parallelism = {}`.
Expose two 910B4 devices. One runs video generation and the other runs
T5Gemma and DAC audio conditioning.

When DAC and Wav2Vec2 share an NPU, the pipeline loads Wav2Vec2 first.
If DAC runs out of NPU memory while loading or encoding, it retries once
on CPU and stays there for subsequent requests. Wav2Vec2 stays on its
configured device and its errors propagate.

For Pro, expose four 910B4 devices and keep TP4. To enable the native G16
backbone, prepare its cache once from the local, indexed Avatar Pro
checkpoint. Run from the repository root with Python and NumPy.

```bash
python tools/vidu_s3/prepack.py \
  /path/to/Vidu-S3/avatar-pro/backbone/quantized
```

The tool creates an `ascend_g16/` directory next to the backbone's safetensors
index. Pro discovers that cache at load time. Without a cache, the backbone
uses the original W4A8 projection path. The cache needs approximately 67 GB
for the released weights and can be reused across process starts. Rebuild the
cache for a different checkpoint. Set `--workers` to change the default of
16 CPU threads.

To reproduce the long Avatar benchmark with the
[official example assets](https://github.com/shengshu-ai/Vidu-S3/tree/main/assets),
use `avatar_example_image.png`, `avatar_example_audio.wav`, and
`json.loads(Path("avatar_example_prompt.json").read_text())` as the image,
audio, and prompt. Set `num_frames=241`, `seed=42`, and
`backbone_resolution="512"`. Time `omni.generate` after engine startup and
validate the completed MP4 with both commands above. The resulting
768 × 1376 video has 241 frames at 24 fps and 48 kHz AAC.

## Streaming on Ascend 950DT (A5)

For Avatar and Editing over WebSocket, see the
[Ascend 950DT streaming recipe](./Vidu-S3-NPU-950DT.md).

## Optional CANNBot DSL kernels on Ascend 950DT

Install `cannbot-dsl` and a working CANN compiler in the runtime environment
(tested with `cannbot-dsl` 0.8.2 and CANN 9.3.0). Both kernel paths are
opt-in and import the package only when selected. The first call for a new
shape and dtype may compile a program. Warm up each target resolution
before serving requests.

### Fused QKV normalization and RoPE

Set `VLLM_OMNI_VIDU_S3_CANNBOT_NORM_ROPE=1` to fuse Q/K RMSNorm and
RoPE in Mini and Pro independently of the W8A8 switch. Warm up each shape before
timing or capturing a graph. The kernel consumes contiguous BF16
`[tokens, local_heads, 3, 128]` QKV, BF16 gains and FP32 phase tables.
It pairs channels separately within the video groups (32, 48, 48).
Audio rotates only the first 32 channels. The refiner uses this path for
batch size one and keeps FP32 through the rotation. Unsupported layouts,
other devices, and separate history or segment rotations use the default path.

The kernel also writes V and the backbone history key. Pro Avatar saves
the original K. Mini and Pro Editing save the normalized K before rotation.
The existing sink selection and identity additions run outside the kernel.

For any positive video token count and 8 or 32 local heads, the backbone uses
`cannbotdsl.export_device` to compile the same kernel for the input shape.
The process caches up to 32 launchers keyed by token count, local head count,
Pro and raw-key flags, and vector core count. A cache miss requires `bisheng`
on PATH. Each call uses the current TorchNPU stream, the caller's input
addresses, and fresh outputs.
During graph capture, for unsupported layouts, or if the device export
cannot be compiled, the standard DSL provider handles the call. To force
the provider, set `VLLM_OMNI_VIDU_S3_CANNBOT_NORM_ROPE_DIRECT=0`.

Run the benchmark from the repository root on one 950DT. For each token count
it checks that direct launch and the DSL provider produce identical outputs
and reports both alongside the default NPU implementation. It measures
median NPU event time and host submission time for packed QKV through the
history output, excluding projection, attention, communication and initial
compilation. Submission and device execution can overlap.

```bash
python -m benchmarks.diffusion.bench_vidu_s3_norm_rope --tokens 4128 16512 --rounds 9 --iters 20
```

### W8A8 projections

Set `VLLM_OMNI_VIDU_S3_CANNBOT_MATMUL=1` to use the DSL row quantizer and
INT8 matrix multiplication with per-group scales on Ascend 950DT. This
requires contiguous inputs, weights and scales with a group width of 64 or
128. Other projections keep the default implementation.

For repeated BF16 inputs of shape `[4128, 4096]`, the optional
`VLLM_OMNI_VIDU_S3_CANNBOT_QUANT_GRAPH=1` switch captures just the
quantization kernel. Use it with `VLLM_OMNI_VIDU_S3_CANNBOT_MATMUL=1`.
The graph runner captures at most two signatures per thread. Each signature
retains an input and both outputs (about 49–50 MiB plus graph overhead).
First capture includes device synchronization. Replay includes copying the
new input and cloning both outputs. Other input shapes, an active outer
capture and signatures beyond the cache limit use eager DSL execution.

Run the single-device comparison from the repository root with one available
950DT visible to the process. No model checkpoint is needed.

```bash
python -m benchmarks.diffusion.bench_vidu_s3_w8a8 --output vidu-w8a8.json
VLLM_OMNI_VIDU_S3_CANNBOT_QUANT_GRAPH=1 python -m benchmarks.diffusion.bench_vidu_s3_w8a8 \
    --short-only --output vidu-w8a8-short-graph.json
```

The benchmark compares the native Ascend path with CANNBot DSL using
seeded BF16 inputs. It checks INT8 values and scales exactly and allows
rounding differences from FP32 reduction order for matrix and linear
outputs. Timings use NPU events after warmup and include scale layout
conversion and padding. Speedup is the native median divided by the DSL median.
