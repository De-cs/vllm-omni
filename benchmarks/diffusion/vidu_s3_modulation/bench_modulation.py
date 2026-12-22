# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audit and profile a fixed Vidu S3 512 denoising step on Ascend A5."""

import argparse
import os
from pathlib import Path

WORLD_SIZES = {"avatar_pro": 4, "avatar_mini": 1, "pro": 4, "mini": 1, "refiner": 1}


def worker(rank):
    from model_run import run_step

    mode = os.environ["VIDU_MODE"]
    run_step(rank, WORLD_SIZES[mode], mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=WORLD_SIZES, help="Pro uses four devices, other modes one")
    parser.add_argument("--model", required=True, type=Path, help="Vidu S3 checkpoint directory")
    parser.add_argument("--portrait", required=True, type=Path, help="Avatar portrait or Editing reference")
    parser.add_argument("--audio", type=Path, help="Input audio for Avatar")
    parser.add_argument("--video", type=Path, help="Source video for Editing, including Refiner")
    parser.add_argument("--output", required=True, type=Path, help="New directory for profiler captures")
    args = parser.parse_args()

    if not args.model.is_dir():
        parser.error("--model must be an existing checkpoint directory")
    required_media = "audio" if args.mode.startswith("avatar_") else "video"
    if getattr(args, required_media) is None:
        parser.error(f"--{required_media} is required for {args.mode}")
    for name in ("portrait", "audio", "video"):
        path = getattr(args, name)
        if path is not None and not path.is_file():
            parser.error(f"--{name} must be an existing file")
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(f"--output must be a new writable directory: {exc}")

    # Profile modules read these values at import time in each spawned process.
    world = WORLD_SIZES[args.mode]
    os.environ.update(
        VIDU_MODE=args.mode,
        WORLD_SIZE=str(world),
        VIDU_MODEL=str(args.model.resolve()),
        VIDU_PORTRAIT=str(args.portrait.resolve()),
        VIDU_AUDIO=str(args.audio.resolve()) if args.audio else "",
        VIDU_VIDEO=str(args.video.resolve()) if args.video else "",
        VIDU_OUTPUT=str(args.output.resolve()),
    )
    import torch

    torch.multiprocessing.spawn(worker, nprocs=world)


if __name__ == "__main__":
    main()
