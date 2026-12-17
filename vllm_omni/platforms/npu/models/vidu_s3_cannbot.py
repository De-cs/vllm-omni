# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional CANNBot-DSL kernels for Vidu S3 W8A8 projections on Ascend 950."""

import os
import threading
from functools import lru_cache

import cannbotdsl as cbd
import torch
from cannbotdsl import Buffer, MemLoc, RingBuffer, TensorSpec, dtypes, make_layout, mem_copy, reg, tile_slice
from torch import Tensor

_DTYPES = {torch.bfloat16: dtypes.bfloat16, torch.float16: dtypes.float16, torch.float32: dtypes.float32}


@cbd.kernel
def _quant_kernel(x, packed, width: cbd.Constexpr[int], floor: cbd.Constexpr[float]):
    q = cbd.from_tensor(packed, layout=make_layout((x.shape[0], width)))
    scales = cbd.from_tensor(packed, dtype=dtypes.float32, layout=make_layout((x.shape[0],)), offset=x.shape[0] * width)
    layout = make_layout((32, width))
    xs = RingBuffer(MemLoc.UB, x.dtype, layout, depth=2)
    qs = RingBuffer(MemLoc.UB, q.dtype, layout, depth=2)
    ss = RingBuffer(MemLoc.UB, scales.dtype, make_layout((32,)), depth=2)
    for tile in range(cbd.get_block_idx(), x.shape[0] // 32, cbd.get_block_num()):
        mem_copy(xs.next_write(), tile_slice(x, (32, width), (tile, 0)))
        src = xs.next_read()
        dst = qs.next_write()
        scale_out = ss.next_write()
        with cbd.vf(mode="simd"):
            mask = reg.create_mask("all", elem_bits=32)
            for row in range(32):
                start = row * width
                if cbd.const_expr(x.dtype == dtypes.float32):
                    x0 = reg.vload(src, start)
                else:
                    a = reg.vload_unpack(src, start, unpack_mode=reg.UnpackMode.B16_TO_B32)
                    x0 = reg.vcast(a, dtypes.float32, mask=mask)
                mag = reg.vabs(x0, mask=mask)
                x1 = x0
                if cbd.const_expr(width == 128):
                    if cbd.const_expr(x.dtype == dtypes.float32):
                        x1 = reg.vload(src, start + 64)
                    else:
                        b = reg.vload_unpack(src, start + 64, unpack_mode=reg.UnpackMode.B16_TO_B32)
                        x1 = reg.vcast(b, dtypes.float32, mask=mask)
                    mag = reg.vmax(mag, reg.vabs(x1, mask=mask), mask=mask)
                peak = reg.vdup(reg.vreduce_max(mag, mask=mask), mask=mask)
                scale = reg.vmuls(reg.vmaxs(peak, floor, mask=mask), 1.0 / 127.0, mask=mask)
                reg.vstore_first(scale_out, row, scale)
                hi = reg.vcast(scale, dtypes.bfloat16, mask=mask, rounding=reg.RoundingMode.RN)
                high = reg.vcast(hi, dtypes.float32, mask=mask)
                low = reg.vsub(scale, high, mask=mask)
                for part in cbd.range_constexpr(width // 64):
                    if cbd.const_expr(part == 0):
                        value = x0
                    else:
                        value = x1
                    # Reconstruct the residual around the nearest INT8 half step.
                    ratio = reg.vdiv(value, scale, mask=mask)
                    base = reg.vfloor(reg.vabs(ratio, mask=mask), mask=mask)
                    mid = reg.vadds(reg.vmins(base, 126.0, mask=mask), 0.5, mask=mask)
                    mid = reg.vselect(reg.vneg(mid, mask=mask), mid, cond_mask=reg.vlts(value, 0.0, mask=mask))
                    residual = reg.vsub(value, reg.vmul(mid, high, mask=mask), mask=mask)
                    residual = reg.vsub(residual, reg.vmul(mid, low, mask=mask), mask=mask)
                    scaled = reg.vadd(mid, reg.vdiv(residual, scale, mask=mask), mask=mask)
                    zero = reg.vdups(0.0, dtypes.float32, mask=mask)
                    scaled = reg.vselect(scaled, zero, cond_mask=reg.veq(scaled, scaled, mask=mask))
                    clipped = reg.vmins(reg.vmaxs(scaled, -127.0, mask=mask), 127.0, mask=mask)
                    rounded = reg.vcast(clipped, dtypes.int32, mask=mask, rounding=reg.RoundingMode.RN)
                    reg.vstore_pack(dst, start + part * 64, rounded, mask, pack_mode=reg.PackMode.B32_TO_B8)
        mem_copy(tile_slice(q, (32, width), (tile, 0)), qs.next_read())
        mem_copy(tile_slice(scales, (32,), (tile,)), ss.next_read())


@cbd.host
def _launch_quant(x, packed, width: cbd.Constexpr[int], floor: cbd.Constexpr[float], blocks: cbd.Constexpr[int]):
    _quant_kernel[blocks](x, packed, width, floor)


# Reuse the compiled provider, without retaining activations or weights.
@lru_cache(maxsize=64)
def _quant_program(rows, width, dtype, min_amax, blocks):
    return cbd.compile(
        _launch_quant,
        TensorSpec((rows, width), _DTYPES[dtype]),
        TensorSpec((rows * (width + 4),), dtypes.int8),
        width,
        min_amax,
        blocks,
    )


def _quantize_eager(flat: Tensor, group_width: int, min_amax: float) -> tuple[Tensor, Tensor]:
    m, k = flat.shape
    groups = k // group_width
    rows = m * groups
    values = flat.view(rows, group_width)
    if rows % 32:
        values = torch.nn.functional.pad(values, (0, 0, 0, 32 - rows % 32))
    # Store INT8 values and aligned FP32 scales in one allocation. This saves
    # one tensor binding at the provider boundary on small projections.
    count = values.shape[0]
    packed = torch.empty(count * (group_width + 4), device=flat.device, dtype=torch.int8)
    if rows:
        blocks = cbd.get_platform_info().vector_core_num
        program = _quant_program(count, group_width, flat.dtype, min_amax, blocks)
        program(values, packed)
    q = packed.narrow(0, 0, rows * group_width)
    scales = packed.narrow(0, count * group_width, rows * 4).view(torch.float32)
    return q.view(m, groups, group_width), scales.view(m, groups)


_graph_state = threading.local()


def _quantize_rows(flat: Tensor, group_width: int, min_amax: float) -> tuple[Tensor, Tensor]:
    if (
        flat.shape == (4128, 4096)
        and flat.dtype == torch.bfloat16
        and os.environ.get("VLLM_OMNI_VIDU_S3_CANNBOT_QUANT_GRAPH") == "1"
    ):
        from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

        # Isolate mutable staging buffers by thread and stream. The runner
        # clones outputs on replay and bypasses capture inside an outer graph.
        if not hasattr(_graph_state, "runner"):
            _graph_state.runner = NPUExactGraphRunner(
                max_graphs=2,
                component_name="Vidu S3 W8A8 quantization",
                disable_config_hint="unset VLLM_OMNI_VIDU_S3_CANNBOT_QUANT_GRAPH",
                use_shared_pool=False,
            )
        return _graph_state.runner.run(
            "quantize_rows",
            (flat,),
            (group_width, min_amax, torch.npu.current_stream().npu_stream),
            lambda x: _quantize_eager(x, group_width, min_amax),
        )
    return _quantize_eager(flat, group_width, min_amax)


@cbd.kernel
def _matmul_kernel(a, sa, b, sb, out, width: cbd.Constexpr[int], bm: cbd.Constexpr[int]):
    # One Cube feeds two Vector subblocks. Each keeps half of the
    # running FP32 result in UB for the entire K loop.
    ab = make_layout((bm, width))
    bb = make_layout((128, width))
    l1a = RingBuffer(MemLoc.L1, a.dtype, ab, depth=2)
    l1b = RingBuffer(MemLoc.L1, b.dtype, bb, depth=2)
    l0a = RingBuffer(MemLoc.L0A, a.dtype, ab, depth=2)
    l0b = RingBuffer(MemLoc.L0B, b.dtype, bb, depth=2)
    l0c = RingBuffer(MemLoc.L0C, dtypes.int32, make_layout((bm, 128)), depth=2)
    half = make_layout((bm // 2, 128))
    partials = RingBuffer(MemLoc.UB, dtypes.int32, half, depth=2)
    acc = Buffer(MemLoc.UB, dtypes.float32, half)
    result = Buffer(MemLoc.UB, out.dtype, half)
    rows = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, bm // 2)), depth=2)
    cols = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, 128)), depth=2)
    nt = out.shape[1] // 128
    for tile in range(cbd.get_block_idx(), (out.shape[0] // bm) * nt, cbd.get_block_num()):
        i = tile // nt
        j = tile % nt
        with cbd.vf(mode="simd"):
            mask = reg.create_mask("all", elem_bits=32)
            zero = reg.vdups(0.0, dtypes.float32, mask=mask)
            for p in range(bm):
                reg.vstore(acc, p * 64, zero, mask)
        for g in range(sa.shape[0]):
            mem_copy(l1a.next_write(), tile_slice(a, (bm, width), (i, g)))
            mem_copy(l1b.next_write(), tile_slice(b, (128, width), (j, g)))
            mem_copy(l0a.next_write(), l1a.next_read())
            mem_copy(l0b.next_write(), l1b.next_read())
            cbd.matmul(l0c.next_write(), l0a.next_read(), l0b.next_read(), init=True, unit_flag=3)
            mem_copy(partials.next_write(), l0c.next_read().partition(dim=0), cbd.copy_options(unit_flag=3))
            mem_copy(rows.next_write(), tile_slice(sa, (1, bm // 2), (g, i * 2 + cbd.get_subblock_id())))
            mem_copy(cols.next_write(), tile_slice(sb, (1, 128), (g, j)))
            dots = partials.next_read()
            row_scale = rows.next_read()
            col_scale = cols.next_read()
            with cbd.vf(mode="simd"):
                full = reg.create_mask("all", elem_bits=32)
                left = reg.vload(col_scale, 0)
                right = reg.vload(col_scale, 64)
                for row in range(bm // 2):
                    sx = reg.vload_broadcast(row_scale, row)
                    for col in cbd.range_constexpr(2):
                        offset = row * 128 + col * 64
                        if cbd.const_expr(col == 0):
                            scale = reg.vmul(sx, left, mask=full)
                        else:
                            scale = reg.vmul(sx, right, mask=full)
                        dot = reg.vcast(reg.vload(dots, offset), dtypes.float32, mask=full)
                        # Round the scale product before accumulation near BF16 ties.
                        product = reg.vmul(dot, scale, mask=full)
                        total = reg.vadd(reg.vload(acc, offset), product, mask=full)
                        reg.vstore(acc, offset, total, full)
        with cbd.vf(mode="simd"):
            pack = reg.create_mask("all", elem_bits=32)
            for chunk in range(bm):
                value = reg.vload(acc, chunk * 64)
                if cbd.const_expr(out.dtype == dtypes.float32):
                    reg.vstore(result, chunk * 64, value, pack)
                else:
                    y = reg.vcast(value, out.dtype, mask=pack, rounding=reg.RoundingMode.RN)
                    reg.vstore_pack(result, chunk * 64, y, pack, pack_mode=reg.PackMode.B32_TO_B16)
        mem_copy(tile_slice(out, (bm, 128), (i, j)).partition(dim=0, part_id=cbd.get_subblock_id()), result)


@cbd.host
def _launch_mm(a, sa, b, sb, out, width: cbd.Constexpr[int], bm: cbd.Constexpr[int], blocks: cbd.Constexpr[int]):
    _matmul_kernel[blocks](a, sa, b, sb, out, width, bm)


@lru_cache(maxsize=64)
def _mm_program(m, n, groups, width, dtype, blocks, bm):
    k = groups * width
    return cbd.compile(
        _launch_mm,
        TensorSpec((m, k), dtypes.int8),
        TensorSpec((groups, m), dtypes.float32),
        TensorSpec((n, k), dtypes.int8),
        TensorSpec((groups, n), dtypes.float32),
        TensorSpec((m, n), _DTYPES[dtype]),
        width,
        bm,
        blocks,
    )


def _int8_matmul(
    quantized: Tensor, activation_scale: Tensor, weight: Tensor, weight_scale: Tensor, output: Tensor
) -> None:
    m, groups, width = quantized.shape
    n = weight.shape[0]
    if not m or not n:
        return
    a = quantized.view(m, groups * width)
    b = weight.view(n, groups * width)
    # Keep scales contiguous along the dimension consumed by the vector cores.
    # 4128 = 43 * 96. Prefer an exact tile to padding and copying a wide output.
    bm = 96 if m % 128 and m % 96 == 0 else 128
    pad_m, pad_n = -m % bm, -n % 128
    if pad_m:
        a = torch.nn.functional.pad(a, (0, 0, 0, pad_m))
        activation_scale = torch.nn.functional.pad(activation_scale, (0, 0, 0, pad_m))
    if pad_n:
        b = torch.nn.functional.pad(b, (0, 0, 0, pad_n))
        weight_scale = torch.nn.functional.pad(weight_scale, (0, 0, 0, pad_n))
    out = output.new_empty((m + pad_m, n + pad_n)) if pad_m or pad_n else output
    blocks = cbd.get_platform_info().cube_core_num
    program = _mm_program(m + pad_m, n + pad_n, groups, width, out.dtype, blocks, bm)
    program(a, activation_scale.T.contiguous(), b, weight_scale.T.contiguous(), out)
    if pad_m or pad_n:
        output.copy_(out[:m, :n])


def groupwise_int8_linear(flat: Tensor, weight: Tensor, weight_scale: Tensor, *, min_amax: float) -> Tensor:
    with torch.npu.device(flat.device):
        output = flat.new_empty((flat.shape[0], weight.shape[0]))
        quantized, scales = _quantize_rows(flat, weight.shape[-1], min_amax)
        _int8_matmul(quantized, scales, weight, weight_scale, output)
        return output
