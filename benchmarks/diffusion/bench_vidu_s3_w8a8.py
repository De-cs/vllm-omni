# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare Vidu S3 W8A8 kernels on a single Ascend 950, without model loading."""

import argparse
import json
import os
import statistics
from functools import partial
from pathlib import Path

import cannbotdsl
import torch
import torch_npu

from vllm_omni.platforms.npu.models import vidu_s3 as baseline
from vllm_omni.platforms.npu.models import vidu_s3_cannbot as dsl

PROJECTIONS = [(12288, 4096, 64), (4096, 4096, 64), (21760, 4096, 128), (4096, 10880, 64)]
MIN_AMAX = 1e-6


def measure(pair, args):
    samples = {"native": [], "cannbot": []}
    for fn in pair:
        for _ in range(args.warmup):
            fn()
    torch.npu.synchronize()
    for rep in range(args.rounds):
        for index in (rep % 2, 1 - rep % 2):
            fn = pair[index]
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                fn()
            end.record()
            end.synchronize()
            samples[("native", "cannbot")[index]].append(start.elapsed_time(end) / args.iters)
    median = {k: statistics.median(v) for k, v in samples.items()}
    return {"samples_ms": samples, "median_ms": median, "speedup": median["native"] / median["cannbot"]}


def errors(ref, actual):
    return {"different": (ref != actual).sum().item(), "max_abs": (ref.float() - actual.float()).abs().max().item()}


def native_quantize(x, width, min_amax):
    rows = x.view(x.shape[0], -1, width).float()
    scales = rows.abs().amax(dim=-1).clamp_min(min_amax) * (1.0 / 127.0)
    return baseline._quantize_int8(rows, scales.unsqueeze(-1)), scales


def native_matmul(q, sa, weight, ws, out):
    acc = torch.zeros(out.shape, device=out.device, dtype=torch.float32)
    baseline._a5_groupwise_int8(q, sa, weight, ws, acc)
    out.copy_(acc)


def bench(m, n, k, width, args):
    g = k // width
    x = torch.randn((m, k), dtype=torch.bfloat16, device="npu")
    x[0].zero_()
    weight = torch.randint(-127, 128, (n, g, width), dtype=torch.int8, device="npu")
    ws = torch.rand((n, g), dtype=torch.float32, device="npu") * 0.01
    ops = (baseline, dsl)
    quant = [partial(fn, x, width, MIN_AMAX) for fn in (native_quantize, dsl._quantize_rows)]
    q, sa = quant[0]()
    q2, sa2 = quant[1]()
    checks = {"int8": errors(q, q2), "scale": errors(sa, sa2)}
    # Both matrix implementations consume exactly the same quantized activations.
    outs = [x.new_empty((m, n)) for _ in ops]
    mm = [partial(fn, q, sa, weight, ws, out) for fn, out in zip((native_matmul, dsl._int8_matmul), outs, strict=True)]
    for fn in mm:
        fn()
    checks["matmul"] = errors(*outs)
    linear = [partial(op.groupwise_int8_linear, x, weight, ws, min_amax=MIN_AMAX) for op in ops]
    expected, actual = linear[0](), linear[1]()
    checks["linear"] = errors(expected, actual)
    for ref, got in (outs, (expected, actual)):
        # Limit temporary FP32 comparisons for the large FFN projection.
        for a, b in zip(ref.split(512), got.split(512), strict=True):
            torch.testing.assert_close(a, b, rtol=0.008, atol=0.02)
    del expected, actual
    print((m, n, k, width), checks, flush=True)
    result = {"m": m, "n": n, "k": k, "group_width": width, "accuracy": checks}
    for name, pair in (("quantize", quant), ("matmul", mm), ("linear", linear)):
        result[name] = measure(pair, args)
        print(name, result[name]["median_ms"], flush=True)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("vidu-w8a8.json"))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--short-only", action="store_true", help="Only measure M=4128 and K=4096")
    args = parser.parse_args()
    if min(args.iters, args.rounds, args.warmup) < 1:
        parser.error("Warmup, rounds and iters must all be positive")
    # Always use the mainline ACLNN implementation as the reference.
    os.environ.pop("VLLM_OMNI_VIDU_S3_CANNBOT_MATMUL", None)
    torch.npu.set_device(0)
    torch.manual_seed(args.seed)
    report = {
        "device": torch.npu.get_device_name(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "cannbot": cannbotdsl.__version__,
        "quant_graph_requested": os.environ.get("VLLM_OMNI_VIDU_S3_CANNBOT_QUANT_GRAPH") == "1",
        "config": vars(args),
        "cases": [],
    }
    for n, k, width in PROJECTIONS:
        for m in (16512, 4128):
            if args.short_only and (m, k) != (4128, 4096):
                continue
            report["cases"].append(bench(m, n, k, width, args))
            if hasattr(dsl._graph_state, "runner"):
                report["quant_graph_stats"] = dsl._graph_state.runner.stats
            args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    if any(case["accuracy"][key]["different"] for case in report["cases"] for key in ("int8", "scale")):
        raise SystemExit("Quantization differs from the native NPU implementation.")


if __name__ == "__main__":
    main()
