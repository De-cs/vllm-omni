# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact dual-output tests against each Vidu native normalization entry point."""

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401 - register the NPU device before running synthetic checks
import vector_exact as exact


def native(mode, v, a, g, s, selector):
    def scale(x, weight):
        f = x.float()
        if mode == "mini":
            z = F.rms_norm(f, (4096,), eps=1e-6)
        else:
            z = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)
        if mode == "refiner":
            return (z * (weight if selector is None else weight[selector])).to(x.dtype)
        return z.to(x.dtype) * weight

    u = v + scale(a, g)
    return u, scale(u, s)


def inputs(mode, t, split=None):
    shape = (1, t, 4096) if mode == "refiner" else (t, 4096)
    v, a = [torch.randn(shape).bfloat16().npu() for _ in range(2)]
    selector = None
    if mode == "refiner":
        table = torch.randn(2, 4, 4096)
        table[:, 1] = table[:, 1].tanh().bfloat16().float()
        table[:, 2] += 1
        table = table.npu()
        if split is None:
            g, s = table[0, 1:3]
        else:
            g, s = table[:, 1], table[:, 2]
            selector = (torch.arange(t) >= split).long().npu()
    else:
        table = torch.randn(4, 4096).bfloat16()
        table[1].tanh_()
        table[2].add_(1)
        g, s = table.npu()[1:3]
    return v, a, g, s, selector


def candidate(mode, split, v, a, g, s, selector):
    if mode != "refiner":
        return exact.fused(v, a, g, s)
    if v.ndim != 3 or v.shape[0] != 1 or v.shape != a.shape:
        raise ValueError("Expected Refiner batch size one")
    u, m = exact.refiner_pair(v[0], a[0], g, s, split=split)
    return u[None], m[None]


def check(actual, expected):
    for name, x, y in zip(("updated", "mlp_input"), actual, expected, strict=True):
        if x.shape != y.shape or x.dtype != torch.bfloat16 or y.dtype != x.dtype or x.device != y.device:
            raise AssertionError((name, x.shape, y.shape, x.dtype, y.dtype))
        if not torch.equal(x, y):
            raise AssertionError((name, int((x != y).sum()), float((x.float() - y.float()).abs().max())))
        if not torch.equal(x.view(torch.int16), y.view(torch.int16)):
            raise AssertionError(f"BF16 bits differ in {name}")


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    for mode, t, split in (
        ("refiner", 25, None),
        ("refiner", 27, None),
        ("pro", 774, None),
        ("mini", 774, None),
        ("refiner", 774, None),
        ("refiner", 2304, 576),
    ):
        print("START", mode, t, split)
        for _ in range(100 if t < 64 else 3):
            args = inputs(mode, t, split)
            check(candidate(mode, split, *args), native(mode, *args))
        print("EXACT", mode, t, split)
    print("PASS")


if __name__ == "__main__":
    main()
