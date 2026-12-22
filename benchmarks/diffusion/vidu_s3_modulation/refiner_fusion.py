# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Inference-only Vidu-S3 Refiner stack. Keep the real attention, MLP and projection modules."""

from collections import Counter

import torch


def selector_split(selector, rows):
    """Validate a static selector once outside capture. Rebuild the graph when the split changes."""
    if type(selector) is int:
        if selector not in (0, 1):
            raise ValueError("Invalid scalar selector")
        return None
    if selector.ndim != 1 or selector.numel() != rows or selector.dtype != torch.int64:
        raise ValueError("Expected an int64 row selector")
    ids = selector.detach().cpu()
    split = int((ids == 0).sum())
    if not torch.equal(ids, (torch.arange(rows) >= split).long()):
        raise ValueError("Expected one contiguous prefix of zeros followed by ones")
    return split


def fused_stack(
    model, video, audio, selector, video_rope, audio_rope, *, affine, split, cross, pair, calls=None, observer=None
):
    """Fuse attention -> MLP, and optionally MLP -> next attention, separately per stream.

    Only local variables carry pending updates. The original input affine and final
    residual stay native. An observer can measure both outputs using the *same*
    inputs as the native pair, outside any timed path.
    """
    blocks = model.vidu_blocks
    video_selector = None if isinstance(selector, int) else selector

    def combine(index, stream, site, residual, update, gate, scale):
        boundary = split if stream == "video" else None
        if calls is not None:
            calls[stream + "_" + site] += 1
        result = pair(residual, update, gate, scale, boundary)
        if observer is not None:
            ids = video_selector if stream == "video" else None
            u = affine(update, gate, residual, selector=ids)
            expected = u, affine(u, scale, selector=ids)
            observer(index, stream, site, result, expected, (residual, update, gate, scale, boundary))
            return expected
        return result

    def start(index, stream, residual, pending, scale):
        if pending is None:
            ids = video_selector if stream == "video" else None
            return residual, affine(residual, scale, selector=ids)
        update, gate = pending
        return combine(index, stream, "cross", residual, update, gate, scale)

    def finish(index, stream, residual, attended, gate, mlp_scale, mlp_gate, mlp):
        u, scaled = combine(index, stream, "intra", residual, attended, gate, mlp_scale)
        update = mlp(scaled)
        if cross and index + 1 < len(blocks):
            return u, (update, mlp_gate)
        ids = video_selector if stream == "video" else None
        return affine(update, mlp_gate, u, selector=ids), None

    vp = ap = None
    for index, block in enumerate(blocks):
        if video_selector is None:
            xs, xg, xms, xmg = block.x_modulation[selector].unbind(0)
        else:
            xs, xg, xms, xmg = block.x_modulation.unbind(1)
        video, vi = start(index, "video", video, vp, xs)
        ai = None
        if audio is not None:
            sa, ag, ams, amg = block.a_modulation.unbind(0)
            audio, ai = start(index, "audio", audio, ap, sa)
        vx, ax = block.self_attention(vi, ai, video_rope, audio_rope)
        video, vp = finish(index, "video", video, vx, xg, xms, xmg, block.x_mlp)
        if audio is not None:
            audio, ap = finish(index, "audio", audio, ax, ag, ams, amg, block.a_mlp)
    assert vp is None and ap is None
    return model.final_layer(video, selector)


def expected_calls(depth, audio, cross):
    result = Counter()
    for stream in ("video", "audio") if audio else ("video",):
        result[stream + "_intra"] = depth
        if cross:
            result[stream + "_cross"] = depth - 1
    return result
