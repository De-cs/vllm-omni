# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Align Avatar Pro 512 video Rows across two single-request, TP4 Omni profiles.

Use one capture per directory. The serving experiment must dispatch only 774-row
video bodies to 64-block Rows and use identical DSL audio kernels on both runs.
The ordinal identifies a body forward, not a denoising step or a frame.
"""

import argparse
import csv
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

PAIRS = 57
METRICS = ("task", "vec", "mte2", "mte3")
VARIANTS = ("dsl", "ascendc")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    if value.strip().lower() in ("", "n/a", "nan", "-", "--"):
        return None
    result = float(value)
    require(math.isfinite(result) and result >= 0, f"Invalid duration: {value}")
    return result


def read_trace(path, variant):
    events = []
    devices = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            name = row.get("Op Name") or row.get("Name", "")
            dsl = name.startswith(("cannbot_dsl_kernel_Rows___call__", "Rows___call__"))
            if not dsl and "VideoRows" not in name:
                continue
            blocks = int(row["Block Num"])
            audio = dsl and blocks in (6, 7)
            if not audio:
                serial = any(s in name.replace(" ", "") for s in ("VideoRowsILb0", "VideoRows<false>", "VideoRows<0>"))
                require(blocks == 64 and (dsl if variant == "dsl" else serial), f"{path}:{line} unexpected {name}")
            device = (row.get("Device_id") or row.get("Device ID") or "").strip()
            if device.isdecimal():
                devices.add(int(device))
            stamp = Decimal(row.get("Task Start Time(us)") or row["Start Time(us)"])
            task = number(row.get("Task Duration(us)") or row["Duration(us)"])
            require(stamp.is_finite() and task is not None and task > 0, f"{path}:{line} invalid timing")
            pipes = tuple(number(row.get(f"aiv_{key}_time(us)", "")) for key in METRICS[1:])
            events.append((stamp, blocks, line, (task, *pipes)))

    events.sort()
    require(len(devices) <= 1, f"{path}: mixed devices")
    require(events and len(events) % (2 * PAIRS) == 0, f"{path}: incomplete body, {len(events)} Rows tasks")
    require(len({e[0] for e in events}) == len(events), f"{path}: ambiguous Rows timestamps")
    audio_blocks = events[1][1]
    require(audio_blocks in (6, 7), f"{path}: missing audio")
    for i, (_, blocks, line, _) in enumerate(events):
        require(blocks == (audio_blocks if i % 2 else 64), f"{path}:{line} video/audio order mismatch")
    return next(iter(devices), None), audio_blocks, events[::2]


def read_run(root, variant, pattern):
    traces = {}
    for path in sorted(root.rglob(pattern)):
        device, audio, video = read_trace(path, variant)
        suffixes = [p[4:].lstrip("_-") for p in path.relative_to(root).parts if p.startswith("rank")]
        ranks = {int(n) for n in suffixes if n.isdecimal()}
        require(len(ranks) <= 1 and (ranks or device is not None), f"{path}: ambiguous rank or device")
        if ranks:
            rank = ranks.pop()
            require(rank < 4 and audio == (7 if rank == 0 else 6), f"{path}: unexpected audio shard")
            key = f"rank{rank}"
        else:
            key = f"device{device}"
        require(key not in traces, f"{root}: duplicate {key}, select a single capture")
        traces[key] = (device, audio, video)
    require(len(traces) == 4 and len({k.rstrip("0123456789") for k in traces}) == 1, f"{root}: expected TP4")
    require(sorted(t[1] for t in traces.values()) == [6, 6, 6, 7], f"{root}: invalid audio split")
    require(len({len(t[2]) for t in traces.values()}) == 1, f"{root}: different numbers of body forwards")
    return traces


def align(dsl, ascendc):
    for pattern in ("op_summary*.csv", "kernel_details.csv"):
        if any(dsl.rglob(pattern)) and any(ascendc.rglob(pattern)):
            break
    else:
        raise ValueError("Both runs need the same export format: op_summary*.csv or kernel_details.csv")
    a = read_run(dsl, "dsl", pattern)
    b = read_run(ascendc, "ascendc", pattern)
    require(a.keys() == b.keys(), "Rank/device sets differ")
    for card in sorted(a):
        require(a[card][:2] == b[card][:2], f"{card}: device or audio shard changed")
        for i, (x, y) in enumerate(zip(a[card][2], b[card][2], strict=True)):
            body, position = divmod(i, PAIRS)
            yield {
                "card": card,
                "body": body + 1,
                "source_layer": position // 2 + 1,
                "site": "cross" if position % 2 else "intra",
                "dsl_line": x[2],
                "ascendc_line": y[2],
                **{f"{v}_{k}_us": t for v, e in zip(VARIANTS, (x, y)) for k, t in zip(METRICS, e[3])},
            }


def summary(pairs):
    groups = defaultdict(list)
    for row in pairs:
        for card in (row["card"], "TP4"):
            for site in (row["site"], "all"):
                groups[card, site].append(row)
    for (card, site), rows in groups.items():
        result = {"card": card, "site": site, "video_calls": len(rows)}
        for variant in VARIANTS:
            for key in METRICS:
                data = [r[f"{variant}_{key}_us"] for r in rows]
                if key == "task":
                    result[f"{variant}_mean_us"] = mean(data)
                # No imputation of optional hardware counters.
                result[f"{variant}_{key}_median_us"] = median(data) if None not in data else None
        result["dsl_over_ascendc"] = result["dsl_mean_us"] / result["ascendc_mean_us"]
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dsl_dir", type=Path)
    parser.add_argument("ascendc_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = list(align(args.dsl_dir, args.ascendc_dir))
    stats = list(summary(pairs))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs", pairs), ("summary", stats)):
        with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(pairs) // (4 * PAIRS)} body forwards per card, {len(pairs)} matched video tasks")
    for row in stats:
        if row["card"] == "TP4":
            print(
                f"{row['site']}: mean DSL {row['dsl_mean_us']:.3f} us, "
                f"AscendC {row['ascendc_mean_us']:.3f} us, DSL/AscendC {row['dsl_over_ascendc']:.3f}x"
            )


if __name__ == "__main__":
    main()
