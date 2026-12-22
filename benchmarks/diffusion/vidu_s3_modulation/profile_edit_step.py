# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One Editing decode step under native vs exact paired modulation on A5."""

import os
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import edit_refiner
import torch
import torch.distributed as dist
import torch_npu
from check_exact import check
from edit_pairs import EditPairs

from vllm_omni.diffusion.models.vidu_s3 import dense_backbone, dense_refiner, moe_backbone

KIND = os.environ["VIDU_MODE"]
WORLD = int(os.environ["WORLD_SIZE"])


def log(event, **items):
    fields = dict(rank=dist.get_rank(), kind=KIND, **items)
    os.write(1, (event + " " + " ".join(f"{k}={v}" for k, v in fields.items()) + "\n").encode())


def same(x, ref):
    if x.shape != ref.shape or x.dtype != ref.dtype:
        raise AssertionError((x.shape, ref.shape, x.dtype, ref.dtype))
    a, b = x.detach().cpu().contiguous(), ref.detach().cpu().contiguous()
    if not torch.isfinite(a).all() or not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        raise AssertionError((x.shape, (a.float() - b.float()).abs().max().item()))


def measure(setup, reference, count, trials):
    group = dist.new_group(backend="gloo")
    rank = dist.get_rank()

    def once(label, trial=None, capture=False):
        with setup(label == "exact") as (forward, calls):
            torch.npu.synchronize()
            dist.barrier(group=group)
            with ExitStack() as stack:
                if capture:
                    p = torch_npu.profiler
                    config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1, data_simplification=False)
                    stack.enter_context(
                        p.profile(
                            activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                            record_shapes=True,
                            profile_memory=False,
                            with_stack=False,
                            experimental_config=config,
                            on_trace_ready=p.tensorboard_trace_handler(
                                str(Path(os.environ["VIDU_OUTPUT"]) / label / f"rank{rank}"), analyse_flag=False
                            ),
                        )
                    )
                    dist.barrier(group=group)
                    stack.enter_context(torch.profiler.record_function(f"EDIT_STEP_{label}"))
                begin = time.perf_counter()
                out = forward()
                torch.npu.synchronize()
                ms = (time.perf_counter() - begin) * 1000
            same(out, reference)
            pairs = calls()
            if pairs != (count if label == "exact" else 0):
                raise AssertionError((pairs, count, label))
            if capture:
                log("RESULT", label=label, capture=1, wall_ms=f"{ms:.6f}", pairs=pairs, output=out.numel(), unequal=0)
            elif trial:
                log("TIMED", label=label, trial=trial, wall_ms=f"{ms:.6f}")

    labels = ("native", "exact")
    for label in labels:
        once(label)
    for i in range(trials):
        for label in labels if i % 2 == 0 else labels[::-1]:
            once(label, i + 1)
    for label in labels:
        once(label, capture=True)
    dist.barrier(group=group)
    log("DONE", unequal=0)


def backbone(pipe, rollout, pro):
    model = pipe.backbone
    cls, name, attr = (
        (moe_backbone.MoEBlock, "editing", "forward_step")
        if pro
        else (dense_backbone.DenseBlock, "forward_editing", "editing_step")
    )
    pairs = EditPairs(pro, check=check)
    patched = pairs.rewrite(getattr(cls, name))
    original = getattr(model, attr)
    target, source = (57, 56) if pro else (47, 47)
    reference, latents = [], []

    for exact in (False, True):
        model.reset()
        for i in range(2):
            step = []

            def observe(*args, **kwargs):
                pairs.calls.clear()
                result = original(*args, **kwargs)
                step.append(result[0].clone())
                if exact:
                    x = sum(v for (s, _), v in pairs.calls.items() if s == "target")
                    y = sum(v for (s, _), v in pairs.calls.items() if s == "source")
                    if x != target or y != (source if len(step) == 1 else 0):
                        raise AssertionError(pairs.calls)
                    same(step[-1], reference[i][len(step) - 1])
                    log("AUDIT", window=i, evaluation=len(step), target=x, source=y, unequal=0)
                return result

            with patch.object(model, attr, observe), patch.object(cls, name, patched) if exact else nullcontext():
                result = pipe._denoise_window(rollout, i)
            if len(step) != 2:
                raise AssertionError(len(step))
            if exact:
                same(result, latents[i])
                log("AUDIT", window=i, latent=result.numel(), unequal=0)
            else:
                reference.append(step)
                latents.append(result.clone())

    # Rebuild history once, then stop just before the first evaluation of the second window.
    model.reset()
    pipe._denoise_window(rollout, 0)
    captured = []

    class StopAtStepError(Exception):
        pass

    def stop(*args, **kwargs):
        captured.append((args, kwargs))
        raise StopAtStepError

    with patch.object(model, attr, stop):
        try:
            pipe._denoise_window(rollout, 1)
        except StopAtStepError:
            pass
    ((args, kwargs),) = captured
    if pro:
        win = kwargs["editing_window"]
        assert kwargs["source"] is not None and not kwargs["save_kv"] and win is not None
    else:
        assert args[1] is not None and kwargs["source_kv"] is None and not kwargs["write"]
    (rows,) = {n for _, _, n in pairs.verified}
    log("STEP", T=rows, window=1, evaluation=1, target=target, source=source, world=WORLD)
    pairs.check = None

    @contextmanager
    def setup(exact):
        kw = kwargs.copy()
        if pro:
            kw["editing_window"] = win._replace(layers=tuple({} for _ in win.layers))
        pairs.calls.clear()
        with patch.object(cls, name, patched) if exact else nullcontext():
            yield lambda: original(*args, **kw)[0], lambda: sum(pairs.calls.values())

    measure(setup, reference[1][0], target + source, 6)


def refiner(pipe, rollout):
    pipe.backbone.reset()
    windows = [pipe._denoise_window(rollout, i).cpu() for i in range(2)]
    pipe.backbone = None
    pipe.release()
    log("LOADING", stage="refiner")
    model = pipe.refiner = pipe.load_refiner()
    pipe.vae = pipe.load_vae()
    model.reset()
    reference = None
    original = model.forward_with_positions
    for i, lr in enumerate(windows):
        saved = []

        def observe(state, audio, positions):
            assert audio is None
            x = state.clone()
            out = original(state, audio, positions)
            saved.append((x, positions, out.clone()))
            return out

        req = dense_refiner.ViduS3EditingRefinerRequest(
            video_latent=lr, reference_latent=reference, latent_start=i, seed=rollout.seed
        )
        with patch.object(model, "forward_with_positions", observe):
            latent = model.infer(req)
        ((state, positions, velocity),) = saved
        with edit_refiner.install(model, positions=positions, audit=True) as records:
            out = model.forward_with_positions(state, None, positions)
        same(out, velocity)
        updated = state[:, :, i:].clone()
        updated.sub_(0.5 * out[:, :, i:])
        same(updated, latent)
        log("AUDIT", window=i, **records[0], latent=latent.numel(), unequal=0)
        if i == 0:
            frames = pipe.vae.decode_chunk(latent)
            reference = pipe.vae.encode(frames[:, :, -1:], image=True)

    log("STEP", T=records[0]["rows"], window=1, split=records[0]["split"], world=WORLD)

    @contextmanager
    def setup(exact):
        with edit_refiner.install(model, positions=positions, audit=False) if exact else nullcontext([]) as calls:
            yield (
                lambda: model.forward_with_positions(state, None, positions),
                lambda: sum(item["intra"] + item["cross"] for item in calls),
            )

    measure(setup, velocity, 47, 4)


def evaluate(pipe, payload, group, pro):
    if payload["resolution"] != "512" or payload["num_frames"] != 9 or payload["seed"] != 42:
        raise ValueError("Expected the 512 Editing benchmark with nine frames and seed 42")
    log("LOADING", stage="conditioning", resolution=payload["resolution"])
    rollout = pipe._prepare_rollout(payload, group)
    # 384 x 672 canvas (width x height) after Editing's round-down to 16 pixels.
    # This gives 252 rows per TP4 rank, 1008 for Mini and 4032 per HR frame.
    if tuple(rollout.cond.shape) != (1, 48, 3, 42, 24):
        raise ValueError(f"Unexpected Editing 512 latent shape: {tuple(rollout.cond.shape)}")
    log("LOADING", stage="backbone", shape="x".join(map(str, rollout.cond.shape)))
    pipe.backbone = pipe.load_backbone()
    if KIND == "refiner":
        refiner(pipe, rollout)
    else:
        backbone(pipe, rollout, pro)
