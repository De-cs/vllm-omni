"""Verify the public manifest and replay every derived comparison from the included raw files."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify_manifest(root):
    recorded = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, key = line.split("  ", 1)
        assert key not in recorded and re.fullmatch(r"[a-zA-Z0-9._/-]+", key)
        recorded[key] = checksum
    files = list(root.rglob("*"))
    assert not any(p.is_symlink() for p in files)
    data = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files if p.is_file() and p != root / "SHA256SUMS" and ".git" not in p.relative_to(root).parts}
    assert data == recorded
    print("Verified", len(data), "file hashes", flush=True)


def verify_identity(root):
    env = read(root / "identity/environment.json")
    dirs = root / "runs"
    clips, conditions = set(), set()
    total = 0
    for arm, role, checkout in (("a", "baseline", "a"), ("b", "candidate", "c")):
        rev = env[role]
        src = read(root / "identity" / ("source-" + rev[:9] + ".json"))
        assert src["revision"] == rev and not src["missing_or_changed"] and not src["extra_python"]
        for mode, suffix, warmups, measured in (("audit", "", 0, 1), ("prof", "", 1, 1),
                                               ("perf", "1", 1, 3), ("perf", "2", 1, 2),
                                               ("perf", "3", 1, 2), ("perf", "4", 1, 2)):
            run = dirs / (mode + "-" + arm + suffix)
            cmd = [mode, checkout, "sd341", str(warmups), str(measured), "kit" if mode == "audit" else "kit2"]
            assert (run / "command").read_text().split() == cmd
            assert (run / "rc").read_text().strip() == "0"
            reqs = rows(run / "requests.jsonl")
            assert len(reqs) == warmups + measured
            total += len(reqs)
            for i, req in enumerate(reqs):
                assert (req["arm"], req["revision"], req["request"], req["warmup"]) == (checkout, rev, i, i < warmups)
                assert req["frames"] == 241 and req["seed"] == 42
                assert req["prompt"] == env["inputs"]["prompt"] and req["preset"] == "512"
                assert all(env["settings"][k] == v for k, v in req["config"].items())
                conditions.add(json.dumps(req["inputs"], sort_keys=True))
                clips.add((req["sha256"], req["size"]))
            for rank in range(4):
                entries = rows(run / f"rank-{rank}.jsonl")
                assert all(s["rank"] == rank for s in entries)
                stats = [s for s in entries if s["event"] == "stats"]
                assert [s["request"] for s in stats] == list(range(len(reqs)))
                assert all(len(s["ms"]["backbone"]) == 21 and len(s["ms"]["refiner"]) == 20 for s in stats)
                if mode != "perf":
                    loaded = [s for s in entries if s["event"] == "loaded"]
                    assert len(loaded) == 1 and loaded[0]["versions"]["mindiesd"] == env["mindiesd"]
                    assert loaded[0]["modules"]["mindiesd"].startswith("sd341/")
                    assert loaded[0]["modules"]["vllm_omni"].startswith(checkout + "/")
                if mode == "prof" and rank == 0:
                    windows = [s for s in entries if s["event"] == "profiled"]
                    assert [w["phase"] for w in windows] == ["backbone", "refiner"]
                    assert all(w["window"] == 10 and w["request"] == 1 and w["pending"] == 0 for w in windows)
    assert len(conditions) == len(clips) == 1 and total == 32
    print("Verified request identity, four-rank coverage and equal output digests for", total, "requests", flush=True)


def replay(root, dest):
    dest.mkdir(parents=True, exist_ok=False)
    commands = [
        ["tests/compare.py", "runs/audit-a", "runs/audit-b", dest / "parity"],
        ["tests/times.py", dest / "timing", *["runs/perf-" + k for k in ("a1", "b1", "b2", "a2")]],
        ["tests/times.py", "--replication", dest / "replication", *["runs/perf-" + k for k in ("b3", "a3", "a4", "b4")]],
        ["tests/link_trace.py", "profile", dest / "operators"],
    ]
    for i, args in enumerate(commands):
        with (dest / f"replay-{i}.log").open("xb") as log:
            subprocess.run([sys.executable, "-B", *args], cwd=root, stdout=log, check=True)
    count = 0
    for group in ("parity", "timing", "replication", "operators"):
        keys = [p.relative_to(root) for p in (root / group).rglob("*") if p.is_file()]
        assert keys
        for key in keys:
            a, b = root / key, dest / key
            if key.suffix == ".json":
                assert read(a) == read(b), key
            else:
                assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8"), key
            count += 1
    print("Reproduced", count, "derived files from the bundle", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("bundle", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    verify_manifest(args.bundle.resolve())
    verify_identity(args.bundle.resolve())
    replay(args.bundle.resolve(), args.output.resolve())
