# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check Vidu S3 512 modulation captures and summarize paired trials offline.

For each selected module read BASE/<kind>/profiles/capture.log and one
op_summary_*.csv under <variant>/rankN/ for each rank. Compare native with
av for Avatar Pro and with exact elsewhere. No NPU or model imports required.
"""

import argparse
import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

SIGNATURE = ("Cast", "Square", "ReduceMean", "Add", "Rsqrt", "Mul", "Cast", "Mul")
FUSED = ("cannbot_dsl_kernel_Rows___call__", "Rows___call__")
EDIT_PAIRS = {"pro": 113, "mini": 94, "refiner": 47}
# Per-device token counts in the profiled 512 step, including both
# 4,032-token frames in the second Refiner window.
VIDEO_ROWS = {"avatar_pro": 774, "avatar_mini": 3096, "pro": 252, "mini": 1008, "refiner": 8064}
NAMES = {
    "avatar_pro": "Avatar Pro",
    "avatar_mini": "Avatar Mini",
    "pro": "Editing Pro",
    "mini": "Editing Mini",
    "refiner": "Editing Refiner",
}
PAIRS_PER_RANK = {**EDIT_PAIRS, "avatar_pro": 114, "avatar_mini": 47}
HCCL = {"avatar_pro": 261, "pro": 200}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def one(directory, filename):
    matches = list(directory.rglob(filename))
    if len(matches) != 1:
        raise ValueError((directory, filename, len(matches)))
    return matches[0]


def ns(x):
    return int(Decimal(str(x).strip()) * 1000)


@dataclass
class Task:
    name: str
    op: str
    core: str
    start: int
    dt: int
    shapes: str
    blocks: str
    category: str = ""

    @property
    def end(self):
        return self.start + self.dt


def tasks(path):
    with one(path, "op_summary_*.csv").open(encoding="utf-8-sig", newline="") as f:
        result = [
            Task(
                row["Op Name"].strip(),
                row["OP Type"].strip(),
                row["Task Type"].strip(),
                ns(row["Task Start Time(us)"]),
                ns(row["Task Duration(us)"]),
                row["Input Shapes"].strip('"'),
                blocks=row["Block Num"].strip(),
            )
            for row in csv.DictReader(f)
        ]
    return sorted(result, key=lambda k: k.start)


def elapsed(group):
    return sum(k.dt for k in group)


def union(spans):
    out = []
    for start, end in sorted(spans):
        if end < start:
            raise ValueError("Negative duration")
        if not out or start > out[-1][1]:
            out.append((start, end))
        elif end > out[-1][1]:
            out[-1] = out[-1][0], end
    return out


def length(spans):
    return sum(b - a for a, b in union(spans))


def dump(path, headers, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(records)


@dataclass
class Segment:
    site: int
    pairs: int
    native_count: int
    exact_count: int
    native_ns: int
    exact_ns: int

    def row(self, rank):
        return [
            rank,
            self.site,
            (self.site + 1) // 2,
            "intra" if self.site % 2 else "cross",
            self.pairs,
            self.native_count,
            self.exact_count,
            self.native_ns / 1000,
            self.exact_ns / 1000,
            (self.native_ns - self.exact_ns) / 1000,
        ]


def validate_norm(group, kind):
    ops = tuple(k.op for k in group)
    if kind == "pro":
        require(ops == SIGNATURE, f"Unexpected Pro sequence {ops}")
    else:
        # Mini uses F.rms_norm. Refiner indexes FP32 modulation tables with
        # a token selector before casting its multiplication result to BF16.
        require(
            any("rmsnorm" in op.lower() or op == "Rsqrt" for op in ops) and "Mul" in ops and "Cast" in ops,
            f"Unexpected {kind} sequence {ops}",
        )
    return ops


def match(kind, native, exact):
    """Validate each changed interval and all intervening op/shape signatures.

    The incoming activation and terminal update stay native. Interleaved
    branches are emitted as target gate, source gate, target scale, source
    scale, but each Rows call consumes a gate and scale on one branch.
    """
    pairs = EDIT_PAIRS[kind]
    launches = sum(k.op.startswith(FUSED) for k in exact)
    replaced, extra = divmod(len(native) - len(exact) + launches, pairs)
    require(extra == 0 and replaced >= 5 and replaced % 2, "Inconsistent kernel count per native pair")
    width = (replaced - 1) // 2
    i = j = 0
    groups = []
    while j < len(exact):
        if not exact[j].op.startswith(FUSED):
            require(
                i < len(native) and (native[i].op, native[i].shapes) == (exact[j].op, exact[j].shapes),
                f"Unmatched compute kernel at native {i + 1}, exact {j + 1}",
            )
            i += 1
            j += 1
            continue
        site = len(groups) + 1
        n = 1 if kind == "refiner" or (kind == "pro" and site == 57) else 2
        k = 2 if kind == "refiner" else n
        before, after = native[i : i + n * replaced], exact[j : j + k]
        require(
            len(before) == n * replaced and len(after) == k and all(x.op.startswith(FUSED) for x in after),
            f"Unexpected launch group at site {site}",
        )
        for stream in range(n):
            start = stream * (width + 1)
            scale = n * (width + 1) + stream * width
            g, s = before[start : start + width], before[scale : scale + width]
            add = before[start + width]
            require(
                add.op == "Add" and validate_norm(g, kind) == validate_norm(s, kind),
                f"Missing gate, residual or scale at site {site}",
            )
        groups.append(Segment(site, n, len(before), len(after), elapsed(before), elapsed(after)))
        i += len(before)
        j += len(after)
    require(i == len(native) and sum(g.pairs for g in groups) == pairs, "Incomplete step alignment")
    return groups


def editing_audit(kind, step, audits, world):
    """Check both windows, including source KV miss/hit and Refiner selector."""
    require(int(step["window"]) == 1 and int(step["world"]) == world, f"{kind}: unexpected window or world size")
    if kind != "refiner":
        require(step["evaluation"] == "1", "Expected Editing source KV miss")
    require(len(audits) == (2 if kind == "refiner" else 6), f"{kind}: unexpected audit count")
    count = 0
    for window in (0, 1):
        checks = [x for x in audits if int(x["window"]) == window]
        (latent,) = [x for x in checks if "latent" in x]
        require(int(latent["latent"]) > 0, f"{kind}: empty latent")
        if kind == "refiner":
            require(
                len(checks) == 1 and (int(latent["intra"]), int(latent["cross"])) == (24, 23),
                "Refiner: missing pair audit",
            )
            frame_rows = int(step["split"])
            require(
                frame_rows > 0
                and int(step["T"]) == 2 * frame_rows
                and int(latent["split"]) == window * frame_rows
                and int(latent["rows"]) == (1 + window) * frame_rows,
                "Refiner: wrong selector",
            )
            count += int(latent["intra"]) + int(latent["cross"])
        else:
            target, source = (57, 56) if kind == "pro" else (47, 47)
            observed = sorted(
                (int(x["evaluation"]), int(x["target"]), int(x["source"])) for x in checks if "evaluation" in x
            )
            require(
                len(checks) == 3 and observed == [(1, target, source), (2, target, 0)],
                f"{kind}: incomplete source KV miss/hit audit",
            )
            count += sum(t + s for _, t, s in observed)
    return count


def records(path, kind, modes, ranks, rows):
    """Require successful model audits and a complete set of paired replays."""
    data = defaultdict(list)

    def single(tag, rank, **expected):
        found = [x for x in data[tag, rank] if all(x.get(k) == v for k, v in expected.items())]
        require(len(found) == 1, f"rank {rank}: expected one {tag} {expected}, found {len(found)}")
        return found[0]

    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            tag = line.partition(" ")[0]
            if tag not in ("BUILD", "STEP", "AUDIT", "RESULT", "TIMED", "DONE", "SYNTH"):
                continue
            x = dict(re.findall(r"(\w+)=(\S+)", line))
            require(x.get("kind", kind) == kind and int(x["rank"]) in ranks, f"{tag}: unexpected kind or rank")
            require(
                x.get("unequal", "0") == x.get("unequal_bits", "0") == "0",
                f"{tag}: bitwise check failed on rank {x['rank']}",
            )
            data[tag, int(x["rank"])].append(x)
    audited = 0
    samples = {}
    trial_count = 4 if kind == "refiner" else 6
    for r in ranks:
        single("BUILD", r, kind=kind, resolution="512")
        step = single("STEP", r)
        done = single("DONE", r)
        require(int(step["T"]) == rows, f"rank {r}: STEP T={step['T']}, expected {rows}")
        for m in modes:
            result = single("RESULT", r, label=m, capture="1")
            require(
                result["unequal"] == "0" and int(result["output"]) == 48 * rows * len(ranks),
                f"{m}/{r}: unexpected velocity size or values",
            )
            if kind in EDIT_PAIRS:
                require(
                    int(result["pairs"]) == (EDIT_PAIRS[kind] if m == "exact" else 0),
                    f"{kind}/{m}/{r}: unexpected logical pair count",
                )
        for x in data["TIMED", r]:
            key = int(x["trial"]), x["label"], r
            require(key not in samples and 1 <= key[0] <= trial_count and key[1] in modes, f"Bad trial {key}")
            samples[key] = float(x["wall_ms"])
        checks = data["AUDIT", r]
        if kind in EDIT_PAIRS:
            require(all(x["unequal"] == "0" for x in [*checks, done]), f"{kind}: failed bitwise audit")
            audited += editing_audit(kind, step, checks, len(ranks))
            continue
        audited += sum(int(x["pairs"]) for x in checks)
        require(step["step"] == "3", f"rank {r}: unexpected Avatar step")
        if kind == "avatar_pro":
            require(step["history"] == "1" and step["save_kv"] == "0", "Unexpected Avatar history")
            require(len(checks) == 2, f"rank {r}: expected two AV audits")
            synth = sorted((int(x["T"]), int(x["pairs"]), int(x["unequal_bits"])) for x in data["SYNTH", r])
            require(synth == [(6, 8, 0), (7, 8, 0)], f"rank {r}: missing audio checks")
            audio = 7 if r == 0 else 6
            for m in modes:
                audit = single("AUDIT", r, label=m)
                require(
                    [int(audit[k]) for k in ("T_audio", "audio_elements", "pairs", "unequal_bits")]
                    == [audio, audio * 4096, 0 if m == "native" else 114, 0],
                    f"{m}/{r}: bad AV audit",
                )
                group = [x for x in data["RESULT", r] if x["label"] == m]
                require(sorted(x["capture"] for x in group) == ["0", "1"], f"{m}/{r}: warmup or capture missing")
                for x in group:
                    actual = [int(x[k]) for k in ("mid", "cross", "audio_mid", "audio_cross")]
                    require(actual == ([0] * 4 if m == "native" else [29, 28] * 2), f"{m}/{r}: AV counts {actual}")
        else:
            audit = single("AUDIT", r)
            require(
                step["window"] == "0"
                and step["world"] == "1"
                and audit["pairs"] == "47"
                and done["unequal"] == audit["unequal"] == "0",
                "Bad Avatar Mini audit",
            )
            require(
                sorted((x["label"], int(x["pairs"])) for x in data["RESULT", r]) == [("exact", 47), ("native", 0)],
                "Unexpected Avatar Mini pair count",
            )
    require(len(samples) == 2 * trial_count * len(ranks), "Incomplete paired trials")
    # Take the slowest rank in each replay before computing the two medians.
    trials = [[i, *(max(samples[i, m, r] for r in ranks) for m in modes)] for i in range(1, trial_count + 1)]
    return trials + [["median", *(median(t[j] for t in trials) for j in (1, 2))]], audited


def avatar_groups(kind, rank, rows, native, fused):
    """Align gate/Add and scale by stream, even when another stream intervenes."""
    streams = {"video": rows}
    if kind == "avatar_pro":
        streams["audio"] = 7 if rank == 0 else 6
    count = PAIRS_PER_RANK[kind] // len(streams)
    groups = []
    for stream, t in streams.items():
        for dev, expected in ((native, 2 * count), (fused, 0)):
            centers = [i for i, k in enumerate(dev) if k.op == "Rsqrt" and k.shapes == f"{t},1"]
            # Embedding, initial scale and final gate remain native, as does the video head.
            require(
                len(centers) == expected + 3 + int(stream == "video"),
                f"{stream}: unexpected norm count {len(centers)} for T={t}",
            )
            # The Mini embedding applies its affine weight before the final cast.
            for i in centers[1:]:
                require(
                    tuple(k.op for k in dev[i - 4 : i + 4]) == SIGNATURE
                    and dev[i - 4].shapes == dev[i + 2].shapes == f"{t},4096",
                    f"{stream}: invalid RMSNorm at compute row {i + 1}",
                )
            if dev is native:
                old = centers[2 : 2 + 2 * count]
        new = [k for k in fused if k.op.startswith(FUSED) and int(k.blocks) == min(t, 64)]
        require(len(new) == count, f"{stream}: {len(new)} Rows, expected {count}")
        for i, (g, s, launch) in enumerate(zip(old[::2], old[1::2], new, strict=True), 1):
            before = native[g - 4 : g + 5] + native[s - 4 : s + 4]
            require(
                before[8].op == "Add" and before[8].shapes == f"{t * 4096};{t * 4096}",
                f"{stream} pair {i}: residual mismatch",
            )
            for k in before + [launch]:
                require(not k.category, f"{stream} pair {i}: overlapping assignments")
                k.category = stream
            groups.append((stream, Segment(i, 1, 17, 1, elapsed(before), launch.dt)))
    common = [[(k.op, k.shapes) for k in dev if not k.category] for dev in (native, fused)]
    require(common[0] == common[1], "Remaining Avatar compute op/shape sequence changed")
    return groups


def profile(path, count):
    rows = tasks(path)
    dev = [k for k in rows if k.core not in ("AI_CPU", "COMMUNICATION")]
    comm = [k for k in rows if k.core == "COMMUNICATION"]
    calls = {(k.name, k.op): k.dt for k in comm}
    require(
        len(calls) == len(comm) == len({k.name for k in comm}) == count,
        f"{path}: expected {count} unique HCCL events, found {len(comm)}",
    )
    active = length((k.start, k.end) for k in dev)
    if comm:
        busy = length((k.start, k.end) for k in dev + comm)
        require(busy - active == sum(calls.values()), f"{path}: overlapping HCCL, cannot add full durations")
    return dev, active, calls


def compare(kind, profiles, tables):
    name = NAMES[kind]
    rows = VIDEO_ROWS[kind]
    ranks = range(4 if kind in HCCL else 1)
    modes = ("native", "av" if kind == "avatar_pro" else "exact")
    trials, audited = records(profiles / "capture.log", kind, modes, ranks, rows)
    require(all(0 < x < math.inf for _, a, b in trials for x in (a, b)), "Invalid replay time")
    tables["unprofiled_ms"].extend([name, *t] for t in trials)
    timings, samples = [], {}
    pairs = PAIRS_PER_RANK[kind]
    launches = pairs * (2 if kind == "refiner" else 1)
    for r in ranks:
        data = []
        for m in modes:
            dev, active, calls = profile(profiles / m / f"rank{r}", HCCL.get(kind, 0))
            expected = 0 if m == "native" else launches
            actual = sum(k.op.startswith(FUSED) for k in dev)
            require(actual == expected, f"{m}/{r}: {actual} Rows, expected {expected}")
            if samples:
                require(list(calls) == list(samples["native", 0]), f"{m}/{r}: HCCL name/type/order changed")
            samples[m, r] = calls
            data.append((dev, active))
        (before, c0), (after, c1) = data
        if kind in EDIT_PAIRS:
            norm_shape = f"1,{rows},1" if kind == "refiner" else f"{rows},1"
            norms = [sum(k.op == "Rsqrt" and k.shapes == norm_shape for k in dev) for dev in (before, after)]
            require(
                norms[0] - norms[1] == 2 * pairs,
                f"rank {r}: expected {2 * pairs} replaced Rsqrt with shape {norm_shape}",
            )
            stream = "video" if kind == "refiner" else "target+source"
            groups = [("target" if kind == "pro" and g.pairs == 1 else stream, g) for g in match(kind, before, after)]
        else:
            groups = avatar_groups(kind, r, rows, before, after)
        require(sum(g.pairs for _, g in groups) == pairs, f"rank {r}: unmatched logical pairs")
        for stream, g in groups:
            tables["modulation_groups"].append([name, stream, *g.row(r)])
        old_count = sum(g.native_count for _, g in groups)
        require(
            old_count == pairs * (21 if kind == "refiner" else 17) and len(before) - old_count == len(after) - launches,
            f"rank {r}: unexpected kernel counts",
        )
        a = sum(g.native_ns for _, g in groups)
        b = sum(g.exact_ns for _, g in groups)
        timings.append((a, b, c0, c1))
        tables["compute_per_rank"].append([name, r, len(before), len(after), c0 / 1e6, c1 / 1e6, a / 1e6, b / 1e6])
    # Match each collective by name and type. Both variants share the sum
    # of per-call maxima across the two profiles and four ranks.
    fixed = 0
    for key in samples["native", 0]:
        values = [samples[m, r][key] for m in modes for r in ranks]
        fixed += max(values)
        tables["collective_maxima"].append([name, *key, *(v / 1000 for v in values), max(values) / 1000])
    x, y, u, v = [mean(field) / 1e6 for field in zip(*timings, strict=True)]
    h = fixed / 1e6
    _, n, f = trials[-1]
    summary = dict(
        module=name,
        side=512,
        video_rows=rows,
        devices=len(ranks),
        logical_pairs=pairs,
        audited_pairs_all_ranks=audited,
        native_kernels=old_count,
        fused_kernels=launches,
        native_mod_ms=x,
        fused_mod_ms=y,
        saved_mod_ms=x - y,
        mod_speedup=x / y,
        mod_time_reduction_pct=100 * (x - y) / x,
        native_compute_ms=u,
        fused_compute_ms=v,
        saved_compute_ms=u - v,
        compute_time_reduction_pct=100 * (u - v) / u,
        hccl_calls=len(samples["native", 0]),
        fixed_comm_ms=h,
        native_with_comm_ms=u + h,
        fused_with_comm_ms=v + h,
        step_reduction_pct=100 * (u - v) / (u + h),
        mod_only_with_comm_ms=u + h - (x - y),
        mod_contribution_pct=100 * (x - y) / (u + h),
        trials=len(trials) - 1,
        native_unprofiled_ms=n,
        fused_unprofiled_ms=f,
        unprofiled_reduction_pct=100 * (n - f) / n,
    )
    return {k: round(v, 8) if isinstance(v, float) else v for k, v in summary.items()}


HEADERS = {
    "modulation_groups": "module stream rank group source_layer site logical_pairs native_count fused_count "
    "native_us fused_us saved_us",
    "compute_per_rank": "module rank native_count fused_count native_union_ms fused_union_ms "
    "native_mod_ms fused_mod_ms",
    "collective_maxima": "module collective type native_r0_us native_r1_us native_r2_us native_r3_us "
    "fused_r0_us fused_r1_us fused_r2_us fused_r3_us fixed_us",
    "unprofiled_ms": "module trial native fused",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path, help="write CSVs only after all selected modules pass")
    parser.add_argument("--only", nargs="+", choices=NAMES)
    args = parser.parse_args()
    folders = {k: args.base / k for k in NAMES}
    kinds = args.only or [k for k in NAMES if folders[k].is_dir()]
    if not kinds or len(set(kinds)) != len(kinds):
        parser.error("no module directories found or duplicate --only arguments")
    tables, summaries = defaultdict(list), []
    for kind in kinds:
        try:
            row = compare(kind, folders[kind] / "profiles", tables)
        except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError) as exc:
            parser.exit(1, f"UNMATCHED {kind} ({folders[kind]}): {exc}\n")
        summaries.append(row)
        print(
            f"{kind} T={row['video_rows']} {row['mod_speedup']:.2f}x "
            f"HCCL={row['fixed_comm_ms']:.6f}ms fixed={row['step_reduction_pct']:.2f}% "
            f"mod={row['mod_contribution_pct']:.2f}% "
            f"replay={row['native_unprofiled_ms']:.4f}->{row['fused_unprofiled_ms']:.4f}ms",
            flush=True,
        )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        dump(args.out / "summary.csv", list(summaries[0]), (row.values() for row in summaries))
        for table, header in HEADERS.items():
            dump(args.out / (table + ".csv"), header.split(), tables[table])


if __name__ == "__main__":
    main()
