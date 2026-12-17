# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure the packed QKV to rotated Q/K, V and K history path on one Ascend 950."""

import argparse
import os
import statistics
import time
from unittest.mock import patch

import torch

from vllm_omni.diffusion.models.vidu_s3.kernels.rope import qkv_norm_rope, video_rotary
from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm
from vllm_omni.diffusion.models.vidu_s3.moe_backbone import RMSNorm as ProRMSNorm
from vllm_omni.platforms.npu.models import vidu_s3_norm_rope

_SWITCH = "VLLM_OMNI_VIDU_S3_CANNBOT_NORM_ROPE"


def measure(tokens: int, heads: int, pro: bool, raw: bool, args) -> None:
    x = torch.randn(tokens, heads, 3, 128, device="npu", dtype=torch.bfloat16)
    phases = video_rotary([(1, 1, tokens)], 3, 128, x.device, mode="exp" if pro else "exp2")
    norms = [ProRMSNorm(128) if pro else RMSNorm(128, dtype=torch.bfloat16) for _ in range(2)]
    for norm in norms:
        norm.weight.uniform_(0.5, 1.5)
        norm.to(x.device)

    def run():
        return qkv_norm_rope(x, *norms, phases, pro=pro, raw=raw, fused=pro and not raw)

    os.environ[_SWITCH] = "0"
    expected = run()
    os.environ[_SWITCH] = "1"
    os.environ[_SWITCH + "_DIRECT"] = "0"
    with patch.object(vidu_s3_norm_rope, "norm_rope", wraps=vidu_s3_norm_rope.norm_rope) as op:
        actual = run()
        op.assert_called_once()
    errors = []
    for i, (ref, got) in enumerate(zip(expected, actual, strict=True)):
        delta = ref.float() - got.float()
        errors.append((delta.abs().max().item(), delta.square().mean().sqrt().item(), (ref != got).sum().item()))
        if i == 2 or (raw and i == 3):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
    del expected, delta, ref, got
    os.environ[_SWITCH + "_DIRECT"] = "1"
    with patch.object(vidu_s3_norm_rope, "_program", side_effect=AssertionError("direct path missed")):
        direct = run()
    for old, new in zip(actual, direct, strict=True):
        torch.testing.assert_close(new, old, atol=0, rtol=0)
    del actual, direct, old, new
    variants = ["baseline", "provider", "direct"]
    print(f"{tokens=} {heads=} {pro=} {raw=} (max_abs, RMSE, different) Q/K/V/cache {errors}", flush=True)
    event_us = {key: [] for key in variants}
    host_us = {key: [] for key in variants}
    for r in range(args.rounds + 1):
        start = r % len(variants)
        for key in variants[start:] + variants[:start]:
            os.environ[_SWITCH] = "0" if key == "baseline" else "1"
            os.environ[_SWITCH + "_DIRECT"] = "1" if key == "direct" else "0"
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            begin.record()
            before = time.perf_counter_ns()
            for _ in range(args.iters):
                run()
            host = (time.perf_counter_ns() - before) / 1000 / args.iters
            end.record()
            end.synchronize()
            if r:
                event_us[key].append(begin.elapsed_time(end) * 1000 / args.iters)
                host_us[key].append(host)
    for key in variants:
        event = statistics.median(event_us[key])
        host = statistics.median(host_us[key])
        print(f"{key} event {event:.2f} us, host {host:.2f} us", flush=True)
    speedup = statistics.median(event_us["baseline"]) / statistics.median(event_us[variants[-1]])
    print(f"speedup over baseline {speedup:.2f}x", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4128, 16512])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    if min(*args.tokens, args.rounds, args.iters) < 1:
        parser.error("All counts must be positive")
    torch.npu.set_device(0)
    torch.manual_seed(431)
    for tokens in args.tokens:
        for heads, pro, raw in [(32, False, False), (8, True, True), (8, True, False)]:
            measure(tokens, heads, pro, raw, args)


if __name__ == "__main__":
    main()
