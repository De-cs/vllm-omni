# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One fixed Pro TP4 step: native and video + audio fusion."""

import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu
from av_modulation import ProPairs, audio_pair
from check_exact import check, inputs

from vllm_omni.diffusion.models.vidu_s3 import moe_backbone


class GotStepError(Exception):
    """Stop the pipeline immediately before the first body denoising step."""


def prepare_step(pipe, rollout):
    model = pipe.backbone
    forward = model.forward_step
    state = {}

    def intercept(video, prompt, step, **kwargs):
        if video.shape[2] == 1:
            # Populate the normal first-frame history, outside the profiler.
            return forward(video, prompt, step, **kwargs)
        state.update(video=video, prompt=prompt, step=step, kwargs=kwargs)
        raise GotStepError

    model.reset()
    with patch.object(model, "forward_step", intercept):
        try:
            pipe._denoise_window(rollout, 0)
        except GotStepError:
            pass
    if not state or state["kwargs"]["save_kv"] or state["kwargs"]["paged"] is not None:
        raise RuntimeError("Expected a read-only body step")
    t = state["video"].flatten(2).size(2) // dist.get_world_size()
    if t != 774 or len(model.history) != 29 or not all(len(x) == 1 for x in model.history):
        raise RuntimeError("Unexpected history or shape")
    print(
        f"STEP rank={dist.get_rank()} T={t} step={state['step']} history=1 save_kv=0 "
        f"video={tuple(state['video'].shape)} caption_cache={len(state['kwargs']['caption_kv'] or [])} "
        f"refs={len(state['kwargs']['references'])}",
        flush=True,
    )
    return state


def same_bits(actual, expected, label):
    a = actual.detach().cpu().contiguous()
    b = expected.detach().cpu().contiguous()
    if (
        a.shape != b.shape
        or a.dtype != b.dtype
        or not torch.isfinite(a).all()
        or not torch.equal(a.view(torch.int16), b.view(torch.int16))
    ):
        raise AssertionError(f"{label} bits differ")


def synthetic(rank):
    # Use the real Pro norm, including its BF16 cast before gate / scale.
    norm = moe_backbone.RMSNorm(4096, affine=False)
    for rows in (6, 7):
        for i in range(8):
            v, a, g, s, _ = inputs("pro", rows)
            if i % 2:
                a[0].zero_()
                a[1].fill_(1)
                a[2].mul_(1e-4)
                v[3].copy_(-(norm(a) * g)[3])
            u = v + norm(a) * g
            check(audio_pair(v, a, g, s), (u, norm(u) * s))
        print(f"SYNTH rank={rank} T={rows} pairs=8 unequal_bits=0", flush=True)


def measure(model, state, sync_group):
    rank = dist.get_rank()
    cls = moe_backbone.MoEBlock
    original = cls.avatar
    baseline = {}
    synthetic(rank)
    av = ProPairs(audio=True)
    variants = {"native": (original, None), "av": (av.rewrite(original), av)}

    def forward(label, phase, trial=0):
        method, pairs = variants[label]
        capture = phase == "profile"
        audit = phase == "warmup"
        if pairs is not None:
            pairs.calls.clear()
            pairs.check = check if audit else None
        last_audio = []

        def observed(block, *args, **kwargs):
            result = method(block, *args, **kwargs)
            if block.last:
                last_audio.append(result[1])
            return result

        kwargs = state["kwargs"].copy()
        for key in ("caption_pending", "reference_pending"):
            if kwargs[key] is not None:
                kwargs[key] = []
        with ExitStack() as stack:
            stack.enter_context(patch.object(cls, "avatar", observed if audit else method))
            torch.npu.synchronize()
            dist.barrier(group=sync_group)
            if capture:
                p = torch_npu.profiler
                target = Path(os.environ["VIDU_OUTPUT"]) / label / f"rank{rank}"
                target.mkdir(parents=True, exist_ok=False)
                config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1, data_simplification=False)
                stack.enter_context(
                    p.profile(
                        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                        record_shapes=True,
                        profile_memory=False,
                        with_stack=False,
                        experimental_config=config,
                        on_trace_ready=p.tensorboard_trace_handler(str(target), analyse_flag=False),
                    )
                )
                dist.barrier(group=sync_group)
                stack.enter_context(torch.profiler.record_function(f"AV_STEP_{label}"))
            start = perf_counter_ns()
            output, pending = model.forward_step(state["video"], state["prompt"], state["step"], **kwargs)
            torch.npu.synchronize()
            elapsed = (perf_counter_ns() - start) / 1e6
        counts = (
            tuple(pairs.calls[stream, site] for stream in ("video", "audio") for site in ("mid", "cross"))
            if pairs
            else (0,) * 4
        )
        expected = {"native": (0, 0, 0, 0), "av": (29, 28, 29, 28)}
        if pending or counts != expected[label] or output.numel() != 148608:
            raise AssertionError((rank, label, counts, output.shape))
        if audit and label == "native":
            baseline["velocity"] = output.clone()
            baseline["audio"] = last_audio[0].clone()
        same_bits(output, baseline["velocity"], "velocity")
        if audit:
            rows = 7 if rank == 0 else 6
            if len(last_audio) != 1 or last_audio[0].shape != (rows, 4096):
                raise AssertionError("Unexpected final audio shape")
            same_bits(last_audio[0], baseline["audio"], "final audio")
            print(
                f"AUDIT rank={rank} label={label} T_audio={rows} pairs={sum(counts)} "
                f"audio_elements={last_audio[0].numel()} unequal_bits=0",
                flush=True,
            )
        if phase == "timed":
            print(f"TIMED rank={rank} label={label} trial={trial} wall_ms={elapsed:.6f}", flush=True)
        else:
            print(
                f"RESULT rank={rank} label={label} capture={int(capture)} wall_ms={elapsed:.6f} "
                f"mid={counts[0]} cross={counts[1]} audio_mid={counts[2]} audio_cross={counts[3]} "
                f"output={output.numel()} unequal=0",
                flush=True,
            )

    for label in variants:
        forward(label, "warmup")
    # Same input + read-only history. Six alternating trials, no profiler overhead.
    from itertools import permutations

    for trial, order in enumerate(list(permutations(variants)) * 3, 1):
        for label in order:
            forward(label, "timed", trial)
    for label in variants:
        forward(label, "profile")
    dist.barrier(group=sync_group)
    print(f"DONE rank={rank}", flush=True)


def evaluate(pipe, payload, group, pro):
    if not pro or dist.get_world_size() != 4:
        raise RuntimeError("Expected Pro TP4")
    torch.manual_seed(42)
    sync_group = dist.new_group(backend="gloo")
    rollout = pipe._prepare_rollout(payload, group)
    print(f"LOADING rank={dist.get_rank()}", flush=True)
    pipe.backbone = pipe.load_backbone()
    try:
        state = prepare_step(pipe, rollout)
        measure(pipe.backbone, state, sync_group)
    finally:
        pipe.backbone.reset()
        pipe.backbone = None
        pipe.release()
        dist.destroy_process_group(sync_group)
