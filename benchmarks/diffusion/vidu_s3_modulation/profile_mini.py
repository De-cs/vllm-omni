# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Avatar Mini 512 single-device audit and replay, with paired modulation."""

import inspect
import textwrap
from contextlib import contextmanager
from unittest.mock import patch

import profile_edit_step as bench
import tuned
import vector_exact
from check_exact import check
from cross_block import Pending

from vllm_omni.diffusion.models.vidu_s3 import dense_backbone

ROWS = 3 * 43 * 24
SITES = ["middle", "cross"] * 23 + ["middle"]


def rewrite(pair):
    def start(norm, video, scale):
        if isinstance(video, Pending):
            return pair("cross", norm, *video, scale)
        return video, norm(video) * scale

    def finish(norm, video, out, gate, last):
        return video + norm(out) * gate if last else Pending(video, out, gate)

    cls, name = dense_backbone.DenseBlock, "forward_avatar"
    original = getattr(cls, name)
    code = textwrap.dedent(inspect.getsource(original))
    marker = "    attended, kv ="
    replacements = [
        (marker, "    video, attn_in = start(self.norm, video, scale)\n" + marker),
        ("self.norm(video) * scale,", "attn_in,"),
        (
            "video = video + self.norm(attended) * gate",
            'video, mlp_in = pair("middle", self.norm, video, attended, gate, mlp_scale)',
        ),
        (
            "video = video + self.norm(self.x_mlp(self.norm(video) * mlp_scale)) * mlp_gate",
            "video = finish(self.norm, video, self.x_mlp(mlp_in), mlp_gate, self.c_mlp is None)",
        ),
    ]
    for src, dst in replacements:
        if code.count(src) != 1:
            raise RuntimeError("Unexpected model source: " + src)
        code = code.replace(src, dst)
    scope = dict(original.__globals__, start=start, finish=finish, pair=pair)
    exec(compile(code, "<avatar-benchmark>", "exec"), scope)
    return cls, name, original, scope[name]


def capture_step(pipe, rollout):
    """Complete prefill and condition preparation, then stop before the first noisy step."""
    model = pipe.backbone
    original = model.forward

    class CapturedError(Exception):
        pass

    def intercept(video, step, conditions, cache, *ropes, write):
        if step == 0:
            return original(video, step, conditions, cache, *ropes, write=write)
        if step != 3 or write or video.shape != (ROWS, 48) or len(conditions) != 24 or len(cache) != 1:
            raise ValueError(
                f"Unexpected Mini body step: {video.shape}, {step=}, {write=}, "
                f"conditions={len(conditions)}, history={len(cache)}"
            )
        raise CapturedError(video, step, conditions, cache, *ropes)

    with patch.object(model, "forward", intercept):
        try:
            pipe._denoise_window(rollout, 0)
        except CapturedError as capture:
            args = capture.args
        else:
            raise RuntimeError("Mini eager forward was not reached")
    bench.log("STEP", T=ROWS, window=0, step=args[1], world=1)

    def forward():
        return original(*args, write=False)[0]

    return forward


def evaluate(pipe, payload, group, pro):
    if pro or bench.WORLD != 1 or payload["task"] != "avatar" or payload["resolution"] != "512":
        raise ValueError("Expected a single-card Avatar Mini 512 run")
    bench.log("LOADING", stage="conditions")
    rollout = pipe._prepare_rollout(payload, group)
    bench.log("LOADING", stage="backbone")
    model = pipe.backbone = pipe.stage_model("backbone")
    if model.gemm_backend != "bf16" or len(model.vidu_blocks) != 24 or model.avatar_graph is not None:
        raise ValueError("Expected a 24-layer eager BF16 Mini backbone")
    forward = capture_step(pipe, rollout)
    reference = forward().clone()
    if reference.shape != (ROWS, 48):
        raise ValueError(f"Unexpected velocity shape: {reference.shape}")

    calls = []
    audit = True

    def pair(site, norm, v, a, g, s):
        # Only this experiment admits 3096 rows. Timings require the complete native audit.
        vector_exact._check_target(v, (ROWS,))
        actual = tuned.fused(v, a, g, s, True, vector_exact.compile_op)
        if audit:
            u = v + norm(a) * g
            try:
                check(actual, (u, norm(u) * s))
            except AssertionError as exc:
                raise AssertionError(f"Mini 512 pair {len(calls) + 1} ({site}) failed") from exc
        calls.append(site)
        return actual

    cls, name, native, fused = rewrite(pair)

    @contextmanager
    def setup(exact):
        calls.clear()
        with patch.object(cls, name, fused if exact else native):
            yield forward, lambda: len(calls)

    with setup(True) as (fn, count):
        bench.same(fn(), reference)
        if calls != SITES:
            raise AssertionError(f"Unexpected Mini pair sequence: {calls}")
        bench.log("AUDIT", pairs=count(), unequal=0)
    audit = False
    bench.measure(setup, reference, len(SITES), 6)
