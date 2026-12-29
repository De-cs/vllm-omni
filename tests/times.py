"""Summarize A/B, B/A in matched request order, excluding warmups."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def series(folder, batch, label, population):
    requests = rows(folder / "requests.jsonl")
    assert len(requests) == population + 1 and (folder / "rc").read_text().strip() == "0"
    by_rank = []
    for rank in range(4):
        stats = [r for r in rows(folder / f"rank-{rank}.jsonl") if r["event"] == "stats"]
        assert len(stats) == len(requests)
        by_rank.append(stats)
    result = []
    for i, r in enumerate(requests):
        assert r["request"] == i and r["warmup"] == (i == 0)
        assert r["frames"] == 241 and r["seed"] == 42
        ranks = [s[i] for s in by_rank]
        for j, entry in enumerate(ranks):
            assert entry["request"] == i and entry["rank"] == j
            assert not entry["resident"]
            assert len(entry["ms"]["backbone"]) == 21 and len(entry["ms"]["refiner"]) == 20
            assert min(min(values) for values in entry["ms"].values()) > 0
        def stage(name):
            return max(sum(s["ms"][name]) for s in ranks) / 1000
        def host(key):
            return max(sum(s["wall_s"].get(key, [])) for s in ranks)
        pipeline = host("pipeline")
        load = max(sum(sum(ts) for k, ts in s["wall_s"].items() if k.startswith("load_")) for s in ranks)
        assert all(all("load_" + key in s["wall_s"] for key in ("vae", "backbone", "refiner")) for s in ranks)
        data = dict(batch=batch, arm=label, request=i, warmup=int(i == 0), revision=r["revision"],
                    sha256=r["sha256"], e2e_s=r["wall_s"], backbone_s=stage("backbone"),
                    refiner_s=stage("refiner"), allocated_GiB=max(s["allocated"] for s in ranks) / 2**30,
                    reserved_GiB=max(s["reserved"] for s in ranks) / 2**30, pipeline_s=pipeline,
                    outside_worker_s=r["wall_s"] - pipeline,
                    other_s=r["wall_s"] - stage("backbone") - stage("refiner"),
                    stage_load_s=load, remainder_after_load_s=r["wall_s"]-load,
                    load_backbone_s=host("load_backbone"), load_refiner_s=host("load_refiner"),
                    load_vae_s=host("load_vae"), push_s=host("push"), finish_s=host("finish"))
        result.append(data)
    return result


def summarize(data):
    return dict(min=min(data), p50=median(data), p100=max(data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs=4, help="Run folders in launch order")
    parser.add_argument("--replication", action="store_true", help="B3 A3 A4 B4, two measured requests per launch")
    args = parser.parse_args()
    order = "BAAB" if args.replication else "ABBA"
    table = []
    identity = set()
    for i, (arm, folder) in enumerate(zip(order, args.folders)):
        batch = (3 if args.replication else 1) + i // 2
        table.extend(series(folder, batch, arm, 3 if batch == 1 else 2))
        for r in rows(folder / "requests.jsonl"):
            identity.add(json.dumps({k: r[k] for k in ("prompt", "inputs", "config", "frames", "seed", "preset")},
                                    sort_keys=True))
    assert len(identity) == 1
    report = {}
    for k in ("e2e_s", "backbone_s", "refiner_s", "allocated_GiB", "reserved_GiB", "other_s", "pipeline_s",
              "outside_worker_s", "stage_load_s", "remainder_after_load_s",
              "load_backbone_s", "load_refiner_s", "load_vae_s", "push_s", "finish_s"):
        a, b = ([r[k] for r in table if not r["warmup"] and r["arm"] == arm] for arm in "AB")
        assert len(a) == len(b)
        report[k] = dict(a=summarize(a), b=summarize(b), paired_a_minus_b=[x - y for x, y in zip(a, b)],
                         median_reduction_pct=(1 - median(b) / median(a)) * 100 if median(a) else None)
        print(k, round(median(a), 6), round(median(b), 6), round(report[k]["median_reduction_pct"] or 0, 3))
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "times.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (args.out / "timings.json").open("x") as f:
        json.dump(report, f, indent=2)
    print("All output digests", sorted({r["sha256"] for r in table}))


if __name__ == "__main__":
    main()
