# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register operations for Rows and FP32 Refiner selector handling."""

from cannbotdsl import dtypes, jit, reg


@jit
def widen(x, mask):
    return reg.vcast(x, dtypes.float32, mask=mask, reg_layout=reg.RegLayout.ZERO)


@jit
def narrow(x, mask):
    return reg.vcast(x, dtypes.bfloat16, mask=mask, reg_layout=reg.RegLayout.ZERO)


@jit
def load(x, i, mask):
    return widen(reg.vload_unpack(x, i, unpack_mode=reg.UnpackMode.UNPACK2), mask)


@jit
def store(x, i, value, mask):
    reg.vstore_pack(x, i, value, mask, pack_mode=reg.PackMode.PACK_HALF)


def fused(v, a, g, s):
    """Use the same exact kernel as the Pro video stream."""
    import vector_exact

    return vector_exact.fused(v, a, g, s)


def run_refiner_pair(compiler, v, a, g, s, *, split=None):
    """Use one FP32 vector or a monotone 0->1 selector with a known local boundary.

    split is the number of local tokens from table row zero, computed from
    positions on the host. Never read back a device selector on the hot path.
    """
    import torch

    if (
        v.device.type != "npu"
        or v.ndim != 2
        or v.shape != a.shape
        or v.size(1) != 4096
        or not 0 < v.numel() < 2**31
        or v.dtype != torch.bfloat16
        or v.dtype != a.dtype
        or not v.is_contiguous()
        or not a.is_contiguous()
        or g.dtype != torch.float32
        or s.dtype != torch.float32
        or g.shape != s.shape
        or any(x.requires_grad or x.device != v.device or x.stride(-1) != 1 for x in (v, a, g, s))
    ):
        raise ValueError("Expected two contiguous BF16 matrices and FP32 modulation vectors")
    if split is None:
        if g.shape != (4096,):
            raise ValueError("Expected one vector per parameter")
        spans = [(0, len(v), g, s)]
    else:
        if type(split) is not int or not 0 <= split <= len(v) or g.shape != (2, 4096):
            raise ValueError("Expected two rows and a valid local boundary")
        spans = [(0, split, g[0], s[0]), (split, len(v), g[1], s[1])]
    with torch.npu.device(v.device):
        u, m = torch.empty_like(v), torch.empty_like(v)
        for lo, hi, gate, scale in spans:
            if hi > lo:
                op = compiler(hi - lo, 4096, 4096, True)
                op(v[lo:hi], a[lo:hi], gate, scale, u[lo:hi], m[lo:hi])
    return u, m
