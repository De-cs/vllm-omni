# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lossless Vidu-S3 inference pair for measured Ascend 950 / CANN 9.3.0 layouts."""

from functools import lru_cache, partial

from cannbotdsl import Buffer, MemLoc, Tensor, TensorSpec, const_expr, dtypes, jit, make_layout, reg, vf
from cannbotdsl import compile as build
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ring_buffer import RingBuffer
from vector_rows import load, narrow, run_refiner_pair, store, widen


@jit
def square(x, pos, mask):
    a = load(x, pos, mask)
    return reg.vmul(a, a, mask=mask)


@jit
def four(x, i, mask):
    # Pair column bits 9, then 8. Products of widened BF16 inputs fit in FP32.
    a = reg.vadd(square(x, i, mask), square(x, i + 512, mask), mask=mask)
    b = reg.vadd(square(x, i + 256, mask), square(x, i + 768, mask), mask=mask)
    return reg.vadd(a, b, mask=mask)


@jit
def group(x, i, mask):
    # Bits 7, 6 finish one group of 1024 columns.
    a = reg.vadd(four(x, i, mask), four(x, i + 128, mask), mask=mask)
    b = reg.vadd(four(x, i + 64, mask), four(x, i + 192, mask), mask=mask)
    return reg.vadd(a, b, mask=mask)


@jit
def total4096(x, mask):
    # Bits 11, 10 and finally the adjacent lane reduction (bits 0 through 5).
    a = reg.vadd(group(x, 0, mask), group(x, 2048, mask), mask=mask)
    b = reg.vadd(group(x, 1024, mask), group(x, 3072, mask), mask=mask)
    return reg.vreduce_sum(reg.vadd(a, b, mask=mask), mask=mask)


@jit
def tile272(x, pos, mask, tail):
    # Fold the 16 extra columns into the first vector before merging halves.
    head = reg.vadd(square(x, pos, mask), square(x, pos + 256, tail), mask=mask)
    a = reg.vadd(head, square(x, pos + 128, mask), mask=mask)
    b = reg.vadd(square(x, pos + 64, mask), square(x, pos + 192, mask), mask=mask)
    return reg.vreduce_sum(reg.vadd(a, b, mask=mask), mask=mask)


@jit
def tiles4(x, pos, mask, tail):
    a = reg.vadd(tile272(x, pos, mask, tail), tile272(x, pos + 2176, mask, tail), mask=mask)
    b = reg.vadd(tile272(x, pos + 1088, mask, tail), tile272(x, pos + 3264, mask, tail), mask=mask)
    return reg.vadd(a, b, mask=mask)


@jit
def audio_total(x, mask):
    # T=25/27 uses 15 partials of size 272, followed by a 16-element tail.
    # The last two unpack loads lie within the padded UB allocation.
    tail, _ = reg.update_mask(16, elem_bits=32)
    last = reg.vreduce_sum(square(x, 4080, tail), mask=tail)
    a = reg.vadd(tile272(x, 816, mask, tail), tile272(x, 2992, mask, tail), mask=mask)
    b = reg.vadd(tile272(x, 1904, mask, tail), last, mask=mask)
    odd = reg.vadd(tiles4(x, 272, mask, tail), reg.vadd(a, b, mask=mask), mask=mask)
    even = reg.vadd(tiles4(x, 0, mask, tail), tiles4(x, 544, mask, tail), mask=mask)
    return reg.vadd(even, odd, mask=mask)


@jit
def inverse(total, mask):
    mean = reg.vmuls(reg.vdup(total, mask=mask), 0.000244140625, mask=mask)
    root = reg.vsqrt(reg.vadds(mean, 1e-6, mask=mask), mask=mask)
    return reg.vdiv(reg.vdups(1.0, dtypes.float32), root, mask=mask, precision_mode=True)


@jit
def modulate(x, weight, factor, pos, mask):
    z = reg.vmul(load(x, pos, mask), factor, mask=mask)
    if const_expr(weight.dtype == dtypes.float32):
        out = narrow(reg.vmul(z, reg.vload(weight, pos), mask=mask), mask)
    else:
        rounded = widen(narrow(z, mask), mask)
        out = narrow(reg.vmul(rounded, load(weight, pos, mask), mask=mask), mask)
    return out


@jit
def calculate(v, a, g, s, u, m):
    with vf():
        mask = reg.full_mask(32)
        if const_expr(a.shape[1] == 4160):
            ia = inverse(audio_total(a, mask), mask)
        else:
            ia = inverse(total4096(a, mask), mask)
        # Only independent elementwise work is unrolled. Never stripe the sum.
        for j in range(16):
            delta0 = modulate(a, g, ia, j * 256, mask)
            delta1 = modulate(a, g, ia, j * 256 + 64, mask)
            delta2 = modulate(a, g, ia, j * 256 + 128, mask)
            delta3 = modulate(a, g, ia, j * 256 + 192, mask)
            y0 = narrow(reg.vadd(load(v, j * 256, mask), widen(delta0, mask), mask=mask), mask)
            y1 = narrow(reg.vadd(load(v, j * 256 + 64, mask), widen(delta1, mask), mask=mask), mask)
            y2 = narrow(reg.vadd(load(v, j * 256 + 128, mask), widen(delta2, mask), mask=mask), mask)
            y3 = narrow(reg.vadd(load(v, j * 256 + 192, mask), widen(delta3, mask), mask=mask), mask)
            store(u, j * 256, y0, mask)
            store(u, j * 256 + 64, y1, mask)
            store(u, j * 256 + 128, y2, mask)
            store(u, j * 256 + 192, y3, mask)
        reg.vmem_bar()
        if const_expr(u.shape[1] == 4160):
            iu = inverse(audio_total(u, mask), mask)
        else:
            iu = inverse(total4096(u, mask), mask)
        for k in range(16):
            result0 = modulate(u, s, iu, k * 256, mask)
            result1 = modulate(u, s, iu, k * 256 + 64, mask)
            result2 = modulate(u, s, iu, k * 256 + 128, mask)
            result3 = modulate(u, s, iu, k * 256 + 192, mask)
            store(m, k * 256, result0, mask)
            store(m, k * 256 + 64, result1, mask)
            store(m, k * 256 + 128, result2, mask)
            store(m, k * 256 + 192, result3, mask)


@kernel
class Rows:
    def __init__(self, rows, blocks, width):
        self.rows = rows
        self.blocks = blocks
        self.width = width

    def __call__(self, v: Tensor, a: Tensor, g: Tensor, s: Tensor, u: Tensor, m: Tensor):
        block = get_block_idx()
        layout = make_layout((1, 4096))
        gate = Buffer(MemLoc.UB, g.dtype, layout)
        scale = Buffer(MemLoc.UB, s.dtype, layout)
        video = RingBuffer(MemLoc.UB, dtypes.bfloat16, layout, depth=2)
        padded = make_layout((1, self.width))
        attn = RingBuffer(MemLoc.UB, dtypes.bfloat16, padded, depth=2)
        updated = RingBuffer(MemLoc.UB, dtypes.bfloat16, padded, depth=2)
        mlp = RingBuffer(MemLoc.UB, dtypes.bfloat16, layout, depth=2)
        mem_copy(gate, g.view(1, 4096))
        mem_copy(scale, s.view(1, 4096))
        count = (self.rows + self.blocks - 1 - block) // self.blocks
        for step in range(count + 2):
            if step < count:
                r = block + step * self.blocks
                vi = video.next_write()
                ai = attn.next_write()
                mem_copy(vi, v[r : r + 1, 0:4096])
                mem_copy(ai[0:1, 0:4096], a[r : r + 1, 0:4096])
            if 0 < step <= count:
                calculate(video.next_read(), attn.next_read(), gate, scale, updated.next_write(), mlp.next_write())
            if step >= 2:
                r_out = block + (step - 2) * self.blocks
                ui = updated.next_read()
                mem_copy(u[r_out : r_out + 1, 0:4096], ui[0:1, 0:4096])
                mem_copy(m[r_out : r_out + 1, 0:4096], mlp.next_read())


class Launcher:
    def __init__(self, rows, short):
        self.rows = rows
        self.blocks = min(64, rows)
        self.width = 4160 if short else 4096

    @host
    def run(self, v: Tensor, a: Tensor, g: Tensor, s: Tensor, u: Tensor, m: Tensor):
        op = Rows(self.rows, self.blocks, self.width)
        op[self.blocks](v, a, g, s, u, m)


@lru_cache(64)
def compile_op(t, sv, sa, refiner=False, *, short=False):
    if sv != 4096 or sa != 4096:
        raise ValueError("Expected contiguous matrices")
    matrix = TensorSpec((t, 4096), dtypes.bfloat16, stride=(4096, 1))
    vec = TensorSpec((4096,), dtypes.float32 if refiner else dtypes.bfloat16, stride=(1,))
    return build(Launcher(t, short).run, matrix, matrix, vec, vec, matrix, matrix)


@lru_cache(None)
def _verified_build(index):
    import torch
    import torch_npu

    return (
        torch.npu.get_device_name(index) == "Ascend950PR_958d"
        and torch.__version__.split("+")[0] == "2.10.0"
        and torch_npu.__version__ == "2.10.0.post7"
    )


def _check_target(v, lengths):
    if v.ndim != 2 or v.size(0) not in lengths:
        raise ValueError("Unverified native mean tiling for this shape, use original modulation")
    if v.device.type != "npu" or not _verified_build(v.device.index):
        raise ValueError("Unverified device or PyTorch build, use original modulation")


def fused(v, a, g, s):
    """Pro and Mini use the same measured reduction and BF16 rounding boundary."""
    import tuned

    _check_target(v, (144, 432, 576, 774, 1728))
    return tuned.fused(v, a, g, s, True, compile_op)


def refiner_pair(v, a, g, s, *, split=None):
    """Use the original row count for tiling, never the selector span length."""
    _check_target(v, (6, 7, 25, 27, 774, 2304, 9216))
    compiler = partial(compile_op, short=len(v) in (25, 27))
    return run_refiner_pair(compiler, v, a, g, s, split=split)
