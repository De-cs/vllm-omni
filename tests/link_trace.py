"""Join rank-0 Prof device work to logical QKV ranges through async_npu correlation IDs."""
import argparse
import bisect
import csv
import gzip
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

PREFIX = "VIDU|"
V2 = "EagleSplitNormRopeConcatV2"


def ns(timestamp):
    return int(Decimal(str(timestamp).strip()) * 1000)


def read_trace(folder):
    path = folder / "trace_view.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    with gzip.open(folder / "trace_view.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def kernels(folder):
    data = {}
    with (folder / "kernel_details.csv").open(encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.DictReader(f), 2):
            key = (ns(row["Start Time(us)"]), str(row["Task ID"]).strip(), str(row["Stream ID"]).strip())
            if key in data:
                raise ValueError(("Duplicate kernel", n, key))
            data[key] = (n, row)
    return data


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        dest = csv.DictWriter(f, fieldnames=rows[0].keys())
        dest.writeheader()
        dest.writerows(rows)


def extract(folder, out, stage, arm):
    rows = kernels(folder)
    events = read_trace(folder)
    pid = next(x["pid"] for x in events if x["name"] == "process_name" and x["args"]["name"] == "Ascend Hardware")
    starts = {}
    ends = {}
    ranges = []
    hw = {}
    for x in events:
        phase = x["ph"]
        if phase == "X" and x["name"].startswith(PREFIX):
            start = ns(x["ts"])
            ranges.append((start, start + ns(x["dur"]), x["name"], x["tid"]))
        if x.get("cat") == "async_npu":
            if phase == "s":
                starts[x["id"]] = (ns(x["ts"]), x["tid"])
            if phase == "f" and x["pid"] == pid:
                ends[(ns(x["ts"]), x["tid"])] = x["id"]
        if phase == "X" and x["pid"] == pid and "Task Id" in x.get("args", {}):
            hw[ns(x["ts"]), x["tid"]] = x
    print(arm, stage, "ranges", len(ranges), "flows", len(starts), len(ends), "device", len(hw))
    ranges.sort()
    assert ranges and all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
    lookup = [x[0] for x in ranges]
    tasks = []
    by_marker = defaultdict(list)
    for key, flow in sorted(ends.items()):
        if flow not in starts or key not in hw:
            continue
        host, thread = starts[flow]
        pos = bisect.bisect_right(lookup, host) - 1
        if pos < 0:
            continue
        begin, finish, marker, owner = ranges[pos]
        if not begin <= host < finish or thread != owner:
            continue
        x = hw[key]
        info = x["args"]
        task = str(info["Task Id"])
        timestamp, stream = key
        line, row = rows.get((timestamp, task, str(stream)), (None, {}))
        kind = info.get("Task Type", "")
        if not row and kind not in ("SDMA_SQE", "UBDMA", "SDMA", "MEMCPY"):
            print("Unmatched hardware event", marker, task, stream, x["name"], kind)
            continue
        if row:
            assert abs(ns(row["Duration(us)"]) - ns(x["dur"])) <= 1
        _, segment, step, layer, band, cache, part = marker.split("|")
        assert stage == segment
        item = dict(arm=arm, stage=stage, step=int(step), layer=int(layer), band=band, cache=cache, part=part,
                    marker=marker, range_start_ns=begin, range_end_ns=finish, submit_ns=host, flow_id=flow,
                    device_start_ns=timestamp, stream=stream, task=task, csv_row=line,
                    name=row.get("Type", x["name"]), core=kind, duration_ns=ns(x["dur"]),
                    shape=row.get("Input Shapes", "").split(";")[0].strip('"'))
        tasks.append(item)
        by_marker[marker].append(item)
    print("ops", Counter(t["name"] for t in tasks).most_common(35))
    empty = [e[2] for e in ranges if not by_marker[e[2]]]
    print("empty", len(empty), empty[:3])
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "markers.csv", [dict(marker=n, start_ns=a, end_ns=b, count=len(by_marker[n]))
                                     for a, b, n, _ in ranges])
    if tasks:
        write_csv(out / "task-links.csv", tasks)
    expected = (174 if stage == "backbone" else 48)
    n_parts = 1 if arm == "B" else (3 if stage == "backbone" else 2)
    raw_v2 = sum(r["Type"] == V2 for _, r in rows.values())
    assert len(ranges) == expected * n_parts and not empty
    assert raw_v2 == sum(t["name"] == V2 for t in tasks) == (expected if arm == "B" else 0)
    assert not any(r["Type"] == "EagleNormRope" for _, r in rows.values())
    return tasks


def aggregate(a, b):
    def collect(tasks):
        result = defaultdict(list)
        for t in tasks:
            key = tuple(t[k] for k in ("stage", "band", "cache", "step", "layer"))
            result[key].append(t)
        return result

    before, after = collect(a), collect(b)
    assert set(before) == set(after)
    groups = defaultdict(list)
    for k in sorted(before):
        x, y = before[k], after[k]
        assert {r["part"] for r in x} == ({"split", "q", "k"} if k[0] == "backbone" else {"q", "k"})
        assert {r["part"] for r in y} == {"fused"}
        assert sum(t["name"] == V2 for t in y) == 1
        assert not any(any(word in t["name"].lower() for word in ("matmul", "attention", "hccl")) for t in x + y)
        groups[k[0], k[1], "all"].append((x, y))
        groups[k[0], k[1], k[2]].append((x, y))
    result = []
    for (stage, band, cache), batch in sorted(groups.items()):
        left, right = [[t for pair in batch for t in pair[i]] for i in range(2)]
        native = [t for t in right if t["name"] == V2]
        n = len(batch)
        def us(data):
            return sum(t["duration_ns"] for t in data) / 1000
        result.append(dict(stage=stage, band=band, cache=cache, calls=n,
                           a_kernels=len(left), b_kernels=len(right), a_us=us(left), b_us=us(right),
                           a_us_per_call=us(left)/n, b_us_per_call=us(right)/n, b_v2_calls=len(native),
                           b_v2_us=us(native), b_v2_us_per_call=us(native)/n, speedup=us(left)/us(right),
                           shapes="|".join(sorted({t["shape"] for t in native})),
                           a_types=json.dumps(Counter(t["name"] for t in left), sort_keys=True),
                           b_types=json.dumps(Counter(t["name"] for t in right), sort_keys=True)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="A/backbone, A/refiner, B/backbone, B/refiner trace folders")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    arms = []
    for arm in ("A", "B"):
        rows = []
        for stage in ("backbone", "refiner"):
            rows.extend(extract(args.root / arm / stage, args.out / arm / stage, stage, arm))
        arms.append(rows)
    summary = aggregate(*arms)
    write_csv(args.out / "operators.csv", summary)
    for r in summary:
        if r["cache"] == "all":
            print(r["stage"], r["band"], r["calls"], r["a_us"], r["b_us"], r["b_v2_us"], r["speedup"])


if __name__ == "__main__":
    main()
