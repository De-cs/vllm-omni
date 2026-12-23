# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Same-stream, fixed-size Avatar Pro modulation microbenchmark on one A5."""

import argparse
import csv
import ctypes as ct
import hashlib
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch_npu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("VIDU_DSL_DIR", str(HERE.parent)))
import tuned  # noqa: E402
import vector_exact  # noqa: E402

N, D = 774, 4096
npu = torch.npu


def sample(i):
    x, a = [torch.randn(N, D).bfloat16() for _ in range(2)]
    g, s = torch.randn(2, D).bfloat16()
    g.tanh_()
    s.add_(1)
    if i == 1:
        a[:2].zero_()
        x[0].zero_()
    if i == 2:
        a[::2].mul_(1e-4)
        x[1::2].mul_(32)
    return tuple(p.contiguous().npu() for p in (x, a, g, s))


def native(x, a, gate, scale):
    def norm(t):
        f = t.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()

    u = x + norm(a) * gate
    return u, norm(u) * scale


def bind_asc(lib, mode):
    launch = lib.launch_rows
    launch.argtypes = [ct.c_int] + [ct.c_void_p] * 7
    launch.restype = ct.c_int

    def call(*args):
        stream = torch_npu._C._npu_getCurrentRawStream(args[0].device.index)
        if launch(mode, stream, *(t.data_ptr() for t in args)):
            raise RuntimeError("invalid kernel variant")

    return call


def verify(name, cases, golden):
    totals = [0, 0]
    for args, expected in zip(cases, golden, strict=True):
        for j, (y, ref) in enumerate(zip(args[-2:], expected, strict=True)):
            totals[j] += (y.cpu().view(torch.int16) != ref.view(torch.int16)).sum().item()
    print("CHECK", name, "cases", len(cases), "mismatch_u_m", *totals, flush=True)
    if any(totals):
        raise AssertionError(f"{name} differs from native, refuse timing")


def capture(name, fn, cases, golden, calls):
    for args in cases:
        fn(*args)
    npu.synchronize()
    verify(name + "/direct", cases, golden)
    graph = npu.NPUGraph()
    with npu.graph(graph):
        for i in range(calls):
            fn(*cases[i % len(cases)])
    for args in cases:
        for out in args[-2:]:
            out.fill_(float("nan"))
    npu.synchronize()
    graph.replay()
    npu.synchronize()
    verify(name + "/graph", cases, golden)
    return graph


def measure(graph, calls, repeats):
    for _ in range(5):
        graph.replay()
    npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeats):
        graph.replay()
    npu.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * calls * repeats)


def parse_profile(root, labels, calls):
    """Only accept a complete sequence of device tasks, sorted by device time."""
    paths = list(root.rglob("op_summary_*.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one op_summary, found {len(paths)}")
    with paths[0].open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if "Rows" in r["Op Name"]]
    rows.sort(key=lambda r: float(r["Task Start Time(us)"]))
    if len(rows) != len(labels) * calls:
        raise RuntimeError(f"unexpected Rows count {len(rows)}, expected {len(labels) * calls}")
    for i, tag in enumerate(labels):
        chunk = rows[i * calls : (i + 1) * calls]
        names = {r["Op Name"] for r in chunk}
        if len(names) != 1 or ("cannbot" in chunk[0]["Op Name"].lower()) != tag.endswith("dsl"):
            raise RuntimeError(f"unexpected task order for {tag}")
        us = [float(r["Task Duration(us)"]) for r in chunk]
        print(
            "PROFILE",
            tag,
            "count",
            calls,
            "median_us",
            statistics.median(us),
            "mean_us",
            round(statistics.mean(us), 4),
            "range_us",
            min(us),
            max(us),
            flush=True,
        )


def profile(groups, calls):
    """Replay in a separate, untimed pass and export the raw device tasks with msprof."""
    p = torch_npu.profiler
    repeats = 8
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(os.environ.get("VIDU_CAPTURE", tmp))
        (out / "sequence.txt").write_text("\n".join(groups) + "\n")
        config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1, data_simplification=False)
        with p.profile(
            activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
            experimental_config=config,
            on_trace_ready=p.tensorboard_trace_handler(str(out), analyse_flag=False),
        ):
            for tag, graph in groups.items():
                with torch.profiler.record_function(tag):
                    for _ in range(repeats):
                        graph.replay()
                    npu.synchronize()
        dirs = [d for d in out.rglob("PROF_*") if d.is_dir()]
        if len(dirs) != 1:
            raise RuntimeError(f"expected one CANN trace, found {len(dirs)}")
        with (out / "export.log").open("w") as log:
            subprocess.run(
                ["msprof", "--export=on", f"--output={dirs[0]}"], stdout=log, stderr=subprocess.STDOUT, check=True
            )
        parse_profile(out, groups, calls * repeats)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--profile", action="store_true")
    opts = parser.parse_args()
    if os.getenv("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Set TASK_QUEUE_ENABLE=0 before importing torch_npu for direct stream launches")
    if min(opts.trials, opts.repeats) < 1:
        parser.error("use positive trials and repeats")
    npu.set_device(0)
    torch.manual_seed(42)
    print("DEVICE", npu.get_device_name(0), torch.__version__, torch_npu.__version__, flush=True)
    for p in [HERE / "rows.asc", Path(vector_exact.__file__), HERE / "compare.py"]:
        print("SOURCE", p.name, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
    lib = ct.CDLL(str(HERE / "libvidu_rows.so"))
    dsl = vector_exact.compile_op(N, D, D)
    funcs = {"dsl": tuned.bind(dsl, N, queued=False), "serial": bind_asc(lib, 0), "fold": bind_asc(lib, 1)}
    inputs = [sample(i) for i in range(8)]
    golden = [tuple(v.cpu() for v in native(*args)) for args in inputs]
    cases = [(*args, torch.empty_like(args[0]), torch.empty_like(args[0])) for args in inputs]
    # First test all distinct values on both paths. Capture may alter the output buffers.
    calls = 8
    for k, f in funcs.items():
        capture(k, f, cases, golden, calls)
    # Copy the SAME values into the eight addresses to isolate the working set.
    for dst in inputs[1:]:
        for x, y in zip(dst, inputs[0], strict=True):
            x.copy_(y)
    npu.synchronize()
    all_graphs = {}
    for reads, writes in ((8, 8), (1, 8), (8, 1), (1, 1)):
        tag = f"in{reads}_out{writes}"
        schedule = [(*inputs[i % reads], *cases[i % writes][-2:]) for i in range(calls)]
        graphs = {k: capture(k, f, schedule, golden[:1] * calls, calls) for k, f in funcs.items()}
        all_graphs.update({tag + "/" + k: v for k, v in graphs.items()})
        samples = {k: [] for k in funcs}
        keys = list(graphs)
        for i in range(opts.trials):
            start = i % len(keys)
            for k in keys[start:] + keys[:start]:
                samples[k].append(measure(graphs[k], calls, opts.repeats))
        for k, values in samples.items():
            print(
                "RESULT",
                tag,
                k,
                "median_us",
                round(statistics.median(values), 4),
                "trials_us",
                ",".join(f"{t:.4f}" for t in values),
                flush=True,
            )
    if opts.profile:
        profile(all_graphs, calls)
    print("PASS")


if __name__ == "__main__":
    main()
