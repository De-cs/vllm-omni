# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in dual-stream Editing modulation for the Pro and Mini blocks."""

import inspect
import textwrap
from collections import Counter

import tuned
import vector_exact
from cross_block import Pending


class EditPairs:
    """Audit the actual local rows, then reuse this instance for profiling."""

    def __init__(self, pro: bool, check=None):
        self.pro = pro
        self.check = check
        self.calls = Counter()
        self.verified = set()

    def pair(self, stream, site, norm, x, branch, gate, scale):
        # The original Pro/Mini BF16 path rounds before multiplication. Audits
        # can test a new row count without relaxing the global video whitelist.
        key = stream, site, len(x)
        if self.check is None and key not in self.verified:
            raise ValueError(f"Run the Editing pair audit first: {key}")
        vector_exact._check_target(x, (len(x),))
        result = tuned.fused(x, branch, gate, scale, True, vector_exact.compile_op)
        if self.check is not None:
            u = x + norm(branch) * gate
            self.check(result, (u, norm(u) * scale))
            self.verified.add(key)
        self.calls[stream, site] += 1
        return result

    def start(self, stream, norm, x, scale):
        if isinstance(x, Pending):
            return self.pair(stream, "cross", norm, *x, scale)
        return x, norm(x) * scale

    @staticmethod
    def finish(norm, x, out, gate, last):
        return x + norm(out) * gate if last else Pending(x, out, gate)

    def rewrite(self, original):
        name = "editing" if self.pro else "forward_editing"
        if original.__name__ != name:
            raise ValueError(f"Expected {name}")
        code = textwrap.dedent(inspect.getsource(original))

        def replace(before, after, n=1):
            nonlocal code
            if code.count(before) != n:
                raise ValueError("Unexpected Editing block source: " + before)
            code = code.replace(before, after)

        # Keep native attention, KV workspace, concat/split and expert routing.
        # Only carry the residual as far as the next block of the same stream.
        if self.pro:
            marker = "    vx, sx, current = self.self_attention.editing("
            replace(
                marker,
                "    video, x_attn = pairs.start('target', self.norm, video, xs)\n"
                "    if source is not None:\n"
                "        source, s_attn = pairs.start('source', self.norm, source, ss)\n" + marker,
            )
            replace("self.norm(video) * xs,", "x_attn,")
            replace(
                "self.norm(source) * ss if source is not None else None,", "s_attn if source is not None else None,"
            )
            replace(
                "video = video + self.norm(vx) * xg",
                "video, x_in = pairs.pair('target', 'mid', self.norm, video, vx, xg, xms)",
            )
            replace("self.x_mlp(self.norm(video) * xms, counts)", "self.x_mlp(x_in, counts)")
            replace("        x_in = self.norm(video) * xms\n", "")
            replace(
                "source = source + self.norm(sx) * sg\n"
                "        x_in, s_in = self.norm(video) * xms, self.norm(source) * sms",
                "source, s_in = pairs.pair('source', 'mid', self.norm, source, sx, sg, sms)",
            )
            # These returns are both non-final. The last block consumes the
            # pending source for attention K/V but has no source update.
            replace("video = video + self.norm(x_out) * xmg", "video = Pending(video, x_out, xmg)", 2)
            replace("source = source + self.norm(s_out) * smg", "source = Pending(source, s_out, smg)")
        else:
            marker = "    if source_kv is not None:"
            replace(marker, "    target, x_attn = pairs.start('target', self.norm, target, xs)\n" + marker)
            replace("self.norm(target) * xs,", "x_attn,", 2)
            marker = "    vx, nx, video_kv, source_kv = self.self_attention.forward_editing("
            replace(marker, "    source, s_attn = pairs.start('source', self.norm, source, ns)\n" + marker)
            replace("self.norm(source) * ns,", "s_attn,")
            replace(
                "target = target + self.norm(vx) * xg",
                "target, target_in = pairs.pair('target', 'mid', self.norm, target, vx, xg, xms)",
                2,
            )
            replace(
                "target = target + self.norm(self.x_mlp(self.norm(target) * xms)) * xmg",
                "target = pairs.finish(self.norm, target, self.x_mlp(target_in), xmg, self.c_mlp is None)",
            )
            replace(
                "source = source + self.norm(nx) * ng\n"
                "    target_in, source_in = self.norm(target) * xms, self.norm(source) * nms",
                "source, source_in = pairs.pair('source', 'mid', self.norm, source, nx, ng, nms)",
            )
            for stream, gate in (("target", "xmg"), ("source", "nmg")):
                replace(
                    f"{stream} = {stream} + self.norm({stream}_out) * {gate}",
                    f"{stream} = pairs.finish(self.norm, {stream}, {stream}_out, {gate}, self.c_mlp is None)",
                )
        scope = dict(original.__globals__, pairs=self, Pending=Pending)
        exec(compile(code, "<editing-pairs>", "exec"), scope)
        return scope[name]
