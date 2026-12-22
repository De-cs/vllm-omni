# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in Avatar Pro TP4 paired modulation on Ascend A5."""

import inspect
import textwrap
from collections import Counter

import tuned
import vector_exact
from cross_block import Pending


def audio_pair(x, branch, gate, scale):
    # Pro uses BF16 tables and rounds before multiplying. The Refiner wrapper
    # takes FP32 tables. Reuse exactly the video compiler and queue instead.
    vector_exact._check_target(x, (6, 7))
    return tuned.fused(x, branch, gate, scale, True, vector_exact.compile_op)


class ProPairs:
    """Install only around a body forward. No changes to the checkpoint or KV."""

    def __init__(self, *, audio, check=None):
        self.audio = audio
        self.check = check
        self.calls = Counter()

    def pair(self, stream, site, norm, residual, branch, gate, scale):
        fn = audio_pair if stream == "audio" else vector_exact.fused
        result = fn(residual, branch, gate, scale)
        if self.check is not None:
            u = residual + norm(branch) * gate
            self.check(result, (u, norm(u) * scale))
        self.calls[stream, site] += 1
        return result

    def start(self, stream, norm, state, scale):
        if isinstance(state, Pending):
            return self.pair(stream, "cross", norm, *state, scale)
        return state, norm(state) * scale

    @staticmethod
    def finish(norm, x, out, gate, last):
        if last:
            return x + norm(out) * gate
        return Pending(x, out, gate)

    def rewrite(self, original):
        # Both variants transform the identical source, using the same video code.
        code = textwrap.dedent(inspect.getsource(original))
        streams = [("video", "x_mlp", "vx", "xs", "xg", "xms", "xmg")]
        if self.audio:
            streams.append(("audio", "a_mlp", "ax", "audio_attn_scale", "ag", "ams", "amg"))
        marker = "    vx, ax, rx, cx, current ="
        for x, mlp, out, scale, gate, ms, mg in streams:
            replacements = [
                (marker, f"    {x}, {x}_in = pairs.start('{x}', self.norm, {x}, {scale})\n" + marker),
                (f"self.norm({x}) * {scale},", f"{x}_in,"),
                (
                    f"{x} = {x} + self.norm({out}) * {gate}",
                    f"{x}, {x}_mlp_in = pairs.pair('{x}', 'mid', self.norm, {x}, {out}, {gate}, {ms})",
                ),
                (
                    f"{x} = {x} + self.norm(self.{mlp}(self.norm({x}) * {ms}, counts)) * {mg}",
                    f"{x} = pairs.finish(self.norm, {x}, self.{mlp}({x}_mlp_in, counts), {mg}, self.last)",
                ),
            ]
            for before, after in replacements:
                if code.count(before) != 1:
                    raise ValueError("Unexpected Avatar Pro source: " + before)
                code = code.replace(before, after)
        scope = dict(original.__globals__, pairs=self)
        exec(compile(code, "<avatar-pro-pairs>", "exec"), scope)
        return scope[original.__name__]
