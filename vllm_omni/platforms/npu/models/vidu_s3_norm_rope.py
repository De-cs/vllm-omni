# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Vidu S3 Q/K RMSNorm and video or audio RoPE on Ascend 950."""

import logging
import os
from functools import lru_cache

import cannbotdsl as cbd
import torch
from cannbotdsl import Buffer, MemLoc, RingBuffer, TensorSpec, dtypes, make_layout, mem_copy, reg, tile_slice
from torch import Tensor


@cbd.kernel
def _kernel(
    x,
    qw,
    kw,
    cos,
    sin,
    indices,
    q,
    k,
    v,
    cache,
    block,
    grid: cbd.Constexpr[int],
    heads: cbd.Constexpr[int],
    pro: cbd.Constexpr[int],
    raw: cbd.Constexpr[int],
    refiner: cbd.Constexpr[int],
    width: cbd.Constexpr[int],
):
    weight = make_layout((128,))
    wq = Buffer(MemLoc.UB, qw.dtype, weight)
    wk = Buffer(MemLoc.UB, kw.dtype, weight)
    idx = Buffer(MemLoc.UB, indices.dtype, make_layout((256,)))
    mem_copy(wq, qw)
    mem_copy(wk, kw)
    mem_copy(idx, indices)
    xs = RingBuffer(MemLoc.UB, x.dtype, make_layout((heads, 384)), depth=2)
    cs = RingBuffer(MemLoc.UB, cos.dtype, make_layout((1, width)), depth=2)
    ss = RingBuffer(MemLoc.UB, sin.dtype, make_layout((1, width)), depth=2)
    layout = make_layout((heads, 128))
    qs = RingBuffer(MemLoc.UB, x.dtype, layout, depth=2)
    ks = RingBuffer(MemLoc.UB, x.dtype, layout, depth=2)
    vs = RingBuffer(MemLoc.UB, x.dtype, layout, depth=2)
    saved = RingBuffer(MemLoc.UB, x.dtype, layout, depth=2)
    # The standalone device function receives its block ID from its caller.
    if cbd.const_expr(grid == 0):
        first = cbd.get_block_idx()
        step = cbd.get_block_num()
    else:
        first = block
        step = grid
    for token in range(first, cos.shape[0], step):
        mem_copy(xs.next_write(), tile_slice(x, (heads, 384), (token, 0)))
        mem_copy(cs.next_write(), tile_slice(cos, (1, width), (token, 0)))
        mem_copy(ss.next_write(), tile_slice(sin, (1, width), (token, 0)))
        src = xs.next_read()
        c = cs.next_read()
        s = ss.next_read()
        out_q = qs.next_write()
        out_k = ks.next_write()
        out_v = vs.next_write()
        if cbd.const_expr(refiner == 0):
            out_cache = saved.next_write()
        with cbd.vf(mode="simd"):
            m = reg.create_mask("all", elem_bits=32)
            b = reg.create_mask("all", elem_bits=16)
            pairs = reg.vreinterpret(reg.vload(idx, 0), dtypes.uint16)
            restore = reg.vreinterpret(reg.vload(idx, 128), dtypes.uint16)
            one = reg.vdups(1.0, dtypes.float32, mask=m)
            if cbd.const_expr(width == 16):
                # Audio rotates the first 32 channels, leaving the rest normalized.
                active = reg.create_mask("vl16", elem_bits=32)
                lanes = reg.varange(0, dtypes.uint32)
                cosine = reg.vselect(reg.vgather(c, lanes, mask=active), one, cond_mask=active)
                sine = reg.vselect(
                    reg.vgather(s, lanes, mask=active), reg.vdups(0.0, dtypes.float32, mask=m), cond_mask=active
                )
            else:
                cosine = reg.vload(c, 0)
                sine = reg.vload(s, 0)
            for part in cbd.range_constexpr(2):
                if cbd.const_expr(part == 0):
                    gain = reg.vgather_reg(reg.vload(wq, 0), pairs)
                else:
                    gain = reg.vgather_reg(reg.vload(wk, 0), pairs)
                gl = reg.vcast(gain, dtypes.float32, mask=b, reg_layout=reg.RegLayout.ZERO)
                gr = reg.vcast(gain, dtypes.float32, mask=b, reg_layout=reg.RegLayout.ONE)
                for h in range(heads):
                    offset = h * 384
                    dest = h * 128
                    data = reg.vload(src, offset + part * 128)
                    paired = reg.vgather_reg(data, pairs)
                    left = reg.vcast(paired, dtypes.float32, mask=b, reg_layout=reg.RegLayout.ZERO)
                    right = reg.vcast(paired, dtypes.float32, mask=b, reg_layout=reg.RegLayout.ONE)
                    squares = reg.vadd(reg.vmul(left, left, mask=m), reg.vmul(right, right, mask=m), mask=m)
                    total = reg.vdup(reg.vreduce_sum(squares, mask=m), mask=m)
                    mean = reg.vmuls(total, 0.0078125, mask=m)
                    rms = reg.vsqrt(reg.vadds(mean, 1e-6, mask=m), mask=m)
                    scale = reg.vdiv(one, rms, mask=m)
                    a = reg.vmul(left, scale, mask=m)
                    z = reg.vmul(right, scale, mask=m)
                    if cbd.const_expr(pro == 1):
                        # Pro rounds to BF16 before applying the gain.
                        a = reg.vcast(
                            reg.vcast(a, x.dtype, mask=m, rounding=reg.RoundingMode.RN), dtypes.float32, mask=m
                        )
                        z = reg.vcast(
                            reg.vcast(z, x.dtype, mask=m, rounding=reg.RoundingMode.RN), dtypes.float32, mask=m
                        )
                    lval = reg.vmul(a, gl, mask=m)
                    rval = reg.vmul(z, gr, mask=m)
                    # Only the refiner keeps FP32 through the rotation.
                    if cbd.const_expr(refiner == 0):
                        nl = reg.vcast(
                            lval,
                            x.dtype,
                            mask=m,
                            rounding=reg.RoundingMode.RN,
                            reg_layout=reg.RegLayout.ZERO,
                        )
                        nr = reg.vcast(
                            rval,
                            x.dtype,
                            mask=m,
                            rounding=reg.RoundingMode.RN,
                            reg_layout=reg.RegLayout.ONE,
                        )
                        norm = reg.vbitwise_or(nl, nr, mask=b)
                        if cbd.const_expr(part == 1):
                            if cbd.const_expr(raw == 1):
                                reg.vstore(out_cache, dest, data, b)
                            else:
                                reg.vstore(out_cache, dest, reg.vgather_reg(norm, restore), b)
                        lval = reg.vcast(norm, dtypes.float32, mask=b, reg_layout=reg.RegLayout.ZERO)
                        rval = reg.vcast(norm, dtypes.float32, mask=b, reg_layout=reg.RegLayout.ONE)
                    lo = reg.vsub(reg.vmul(lval, cosine, mask=m), reg.vmul(rval, sine, mask=m), mask=m)
                    hi = reg.vadd(reg.vmul(rval, cosine, mask=m), reg.vmul(lval, sine, mask=m), mask=m)
                    rl = reg.vcast(lo, x.dtype, mask=m, rounding=reg.RoundingMode.RN, reg_layout=reg.RegLayout.ZERO)
                    rr = reg.vcast(hi, x.dtype, mask=m, rounding=reg.RoundingMode.RN, reg_layout=reg.RegLayout.ONE)
                    rotated = reg.vgather_reg(reg.vbitwise_or(rl, rr, mask=b), restore)
                    if cbd.const_expr(part == 0):
                        reg.vstore(out_q, dest, rotated, b)
                    else:
                        reg.vstore(out_k, dest, rotated, b)
                        reg.vstore(out_v, dest, reg.vload(src, offset + 256), b)
        mem_copy(tile_slice(q, (heads, 128), (token, 0)), qs.next_read())
        mem_copy(tile_slice(k, (heads, 128), (token, 0)), ks.next_read())
        mem_copy(tile_slice(v, (heads, 128), (token, 0)), vs.next_read())
        if cbd.const_expr(refiner == 0):
            mem_copy(tile_slice(cache, (heads, 128), (token, 0)), saved.next_read())


@cbd.host
def _launch(
    x,
    qw,
    kw,
    cos,
    sin,
    indices,
    q,
    k,
    v,
    cache,
    heads: cbd.Constexpr[int],
    pro: cbd.Constexpr[int],
    raw: cbd.Constexpr[int],
    refiner: cbd.Constexpr[int],
    width: cbd.Constexpr[int],
    blocks: cbd.Constexpr[int],
):
    _kernel[blocks](x, qw, kw, cos, sin, indices, q, k, v, cache, 0, 0, heads, pro, raw, refiner, width)


def _specs(tokens, heads, refiner, width):
    x = TensorSpec((tokens * heads, 384), dtypes.bfloat16)
    gain = TensorSpec((128,), dtypes.bfloat16)
    phase = TensorSpec((tokens, width), dtypes.float32)
    idx = TensorSpec((256,), dtypes.int16)
    out = TensorSpec((tokens * heads, 128), dtypes.bfloat16)
    history = TensorSpec((1,), dtypes.bfloat16) if refiner else out
    return x, gain, gain, phase, phase, idx, out, out, out, history


@lru_cache(maxsize=64)
def _program(tokens, heads, pro, raw, refiner, width, blocks):
    return cbd.compile(_launch, *_specs(tokens, heads, refiner, width), heads, pro, raw, refiner, width, blocks)


@lru_cache(maxsize=32)
def _direct_program(tokens, heads, pro, raw, blocks):
    from .vidu_s3_norm_rope_launch import build_launcher

    try:
        export = cbd.export_device(_kernel, *_specs(tokens, heads, 0, 64), dtypes.int32, blocks, heads, pro, raw, 0, 64)
        return build_launcher(export)
    except Exception:
        logging.getLogger(__name__).warning(
            "Cannot compile %d-token launch adapter, using the DSL provider", tokens, exc_info=True
        )
        return None


@lru_cache(maxsize=16)
def _indices(device):
    # Pair the two halves *within* each of the T, H, W groups. A single
    # register then holds 64 adjacent pairs in the order of the phase table.
    pairs = [
        j for start, half in ((0, 16), (32, 24), (80, 24)) for i in range(start, start + half) for j in (i, i + half)
    ]
    return torch.tensor(pairs + [pairs.index(i) for i in range(128)], device=device, dtype=torch.int16)


def norm_rope(
    x: Tensor, qw: Tensor, kw: Tensor, cos: Tensor, sin: Tensor, *, pro: bool, raw: bool, refiner: bool = False
):
    tokens, heads = x.shape[:2]
    shape = (tokens, heads, 128)
    q, k, v = (x.new_empty(shape) for _ in range(3))
    history = x.new_empty((1,) if refiner else shape)
    idx = _indices(x.device)
    qw, kw = qw.detach(), kw.detach()
    if (
        tokens > 0
        and heads in (8, 32)
        and not refiner
        and x.shape[2:] == (3, 128)
        and x.dtype == torch.bfloat16
        and qw.shape == kw.shape == (128,)
        and qw.dtype == kw.dtype == torch.bfloat16
        and cos.shape == sin.shape == (tokens, 64)
        and cos.dtype == sin.dtype == torch.float32
        and os.environ.get("VLLM_OMNI_VIDU_S3_CANNBOT_NORM_ROPE_DIRECT", "1") == "1"
        and hasattr(cbd, "export_device")
        and x.device.type == "npu"
        and x.device.index == torch.npu.current_device()
        and not torch.npu.is_current_stream_capturing()
    ):
        from .vidu_s3_norm_rope_launch import try_launch

        # Resolve the current stream once. The vector quota can change even
        # when the same stream is reused, so query it at each submission.
        owner = torch.npu.current_stream(x.device.index)
        blocks = cbd.get_platform_info(stream=owner).vector_core_num
        launch = _direct_program(tokens, heads, int(pro), int(raw), blocks)
        if launch is not None and try_launch(launch, blocks, owner, (x, qw, kw, cos, sin, idx), (q, k, v, history)):
            return q, k, v, history
    else:
        blocks = cbd.get_platform_info().vector_core_num

    program = _program(tokens, heads, int(pro), int(raw), int(refiner), cos.shape[-1], blocks)
    program(
        x.view(-1, 384),
        qw,
        kw,
        cos,
        sin,
        idx,
        q.view(-1, 128),
        k.view(-1, 128),
        v.view(-1, 128),
        history if refiner else history.view(-1, 128),
    )
    return q, k, v, None if refiner else history
