"""List identifying checkpoint metadata. The model bytes and private paths stay on the worker."""
import hashlib
import json
import os
from pathlib import Path

root = Path(os.environ["MODEL"])
stages = ("avatar-pro/backbone/bf16", "refiner/avatar/quantized", "lightvae", "audio_vae",
          "local/video_vae", "local/text_encoder", "local/wav2vec")
summary = {}
for name in stages:
    folder = root / name
    files = sorted(p for p in folder.iterdir() if p.is_file())
    config = {}
    weights = []
    for p in files:
        if p.name in ("config.json", "model.safetensors.index.json", "export_manifest.json", "tokenizer_config.json"):
            config[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        elif p.suffix in (".safetensors", ".bin", ".pth", ".pt"):
            weights.append(p.stat().st_size)
    info = dict(weight_files=len(weights), total_bytes=sum(weights), metadata_sha256=config)
    if name in stages[:2]:
        params = json.loads((folder / "config.json").read_text())
        info["config"] = {k: params[k] for k in ("num_layers", "num_attention_heads", "hidden_size", "gemm_backend")}
        assert weights
    summary[name] = info
print(json.dumps(summary, indent=2))
