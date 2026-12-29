"""Offline Pro Avatar request. Use an unmodified Omni tree selected by PYTHONPATH."""
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter


def main():
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    tree, media, out = [Path(os.environ[key]) for key in ("TREE", "ASSETS", "OUT")]
    assert Path(sys.modules["vllm_omni"].__file__).resolve().is_relative_to(tree)
    prompt = "A woman speaks to the camera in a warmly lit room."
    frames = int(os.getenv("NUM_FRAMES", "241"))
    warmup, repeat = map(int, sys.argv[1:3])
    config = {"model_variant": "avatar-pro", "backbone_precision": "bf16", "refiner_precision": "int8"}
    sources = {"image_path": media / "avatar_example_image.png", "audio_path": media / "avatar_example_audio.wav"}
    inputs = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in sources.items()}
    revision = (tree / "commit-id").read_text().strip()
    print("start", revision, config, frames, "SD already imported", "mindiesd" in sys.modules, flush=True)
    start = perf_counter()
    omni = Omni(
        model=os.environ["MODEL"],
        model_config=config,
        task_type="avatar",
        enforce_eager=True,
        init_timeout=1800,
        tensor_parallel_size=4,
    )
    ready = perf_counter() - start
    try:
        for i in range(warmup + repeat):
            params = OmniDiffusionSamplingParams(num_frames=frames, seed=42)
            params.extra_args = dict(backbone_resolution="512", **{k: str(path) for k, path in sources.items()})
            t0 = perf_counter()
            result = omni.generate(prompt, params, use_tqdm=False)
            blob = result[0].images[0]
            elapsed = perf_counter() - t0
            assert isinstance(blob, (bytes, bytearray)) and len(blob)
            record = dict(arm=os.environ["ARM"], revision=revision, config=config, prompt=prompt, inputs=inputs,
                          frames=frames, seed=42, preset="512", request=i, warmup=i < warmup, init_s=ready,
                          wall_s=elapsed, size=len(blob), sha256=hashlib.sha256(blob).hexdigest())
            with (out / f"sample-{i}.mp4").open("xb") as f:
                f.write(blob)
            with (out / "requests.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
            print("request", i, "warmup" if i < warmup else "measured", elapsed, record["sha256"], flush=True)
            del result, blob
    finally:
        omni.close()


if __name__ == "__main__":
    main()
