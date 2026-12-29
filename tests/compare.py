"""Validate two complete Avatar requests, decoded video + audio, and rank-local raw tensors."""
import argparse
import hashlib
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def records(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def probe(path):
    def read(*args):
        return json.loads(subprocess.check_output(["ffprobe", "-v", "error", *args, "-of", "json", str(path)]))

    meta = read("-show_entries", "stream=codec_type,codec_name,width,height,sample_rate,channels,start_time,"
                "duration,r_frame_rate,nb_frames,time_base")
    streams = {s["codec_type"]: s for s in meta["streams"]}
    video, audio = streams["video"], streams["audio"]
    packets = read("-show_entries", "packet=stream_index,pts,duration")
    timing = {}
    for i, s in enumerate(meta["streams"]):
        kind = s["codec_type"]
        pts = sorted((int(p["pts"]), int(p["duration"])) for p in packets["packets"] if p["stream_index"] == i)
        assert all(t + d == nt for (t, d), (nt, _) in zip(pts, pts[1:])), (kind, "PTS gap")
        timing[kind] = {"first_pts": pts[0][0], "end_pts": sum(pts[-1]), "packets": len(pts),
                        "pts_duration_sha256": digest(json.dumps(pts).encode()), "gaps": 0}
    assert Fraction(video["r_frame_rate"]) == 24
    assert float(video["start_time"]) == float(audio["start_time"])
    delta = abs(float(video["duration"]) - float(audio["duration"]))
    assert delta <= 1 / int(audio["sample_rate"]) + 1e-6
    return {"video": video, "audio": audio, "timing": timing, "av_duration_delta_s": delta}


def decode(paths, fmt, args, frame_bytes):
    def start(path):
        return subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-threads", "4", "-i", str(path), *args,
                                 "-f", fmt, "-"], stdout=subprocess.PIPE)

    total = err = squared = peak = changed = 0
    hashes = [hashlib.sha256(), hashlib.sha256()]
    frames = []
    with start(paths[0]) as pa, start(paths[1]) as pb:
        while True:
            a, b = pa.stdout.read(frame_bytes), pb.stdout.read(frame_bytes)
            assert len(a) == len(b)
            if not a:
                break
            if fmt == "rawvideo":
                assert len(a) == frame_bytes
            hashes[0].update(a)
            hashes[1].update(b)
            frames.append((digest(a), digest(b)))
            dtype = np.uint8 if fmt == "rawvideo" else "<i2"
            total += len(a) // np.dtype(dtype).itemsize
            if a != b:
                diff = np.frombuffer(a, dtype=dtype).astype(np.int32) - np.frombuffer(b, dtype=dtype)
                changed += int(np.count_nonzero(diff))
                err += int(np.abs(diff).sum())
                squared += int(np.square(diff, dtype=np.int64).sum())
                peak = max(peak, int(np.abs(diff).max()))
        assert pa.wait() == pb.wait() == 0
    assert total > 0
    metrics = dict(sha256=[h.hexdigest() for h in hashes], elements=total, different=changed,
                   max_abs=peak, mae=err / total, rmse=math.sqrt(squared / total))
    if fmt == "rawvideo":
        metrics.update(frames=len(frames), changed_frames=sum(x != y for x, y in frames),
                       psnr_db="infinite" if not squared else 10 * math.log10(255**2 * total / squared))
    return metrics, frames


def audit(pa, pb):
    def parse(path):
        rows = records(path)
        assert all(x["request"] == 0 for x in rows)
        events = {r["event"]: r for r in rows if r["event"] in ("loaded", "counts", "stats")}
        assert len(events) == 3
        tensors = {}
        for r in rows:
            if r["event"] == "tensor":
                key = (r["phase"], r["index"], r["layer"], r["tag"])
                assert key not in tensors
                tensors[key] = (r["dtype"], r["shape"], r["sha256"])
        return tensors, events

    data, runtime = zip(parse(pa), parse(pb))
    a, b = data
    assert set(a) == set(b) and a
    diffs = [k for k in a if a[k] != b[k]]
    base, candidate = [e["counts"]["counts"] for e in runtime]
    for counter in (base, candidate):
        assert counter.get("single", 0) == 0
        assert counter["avatar"] == 62 * 29 and counter["attend"] == 20 * 24
        assert counter["step_raw"] == 21 and counter["step_none"] == 41
    assert base.get("v2", 0) == 0
    target = {"backbone.video.raw": 21 * 29, "backbone.video.none": 41 * 29, "refiner.video": 20 * 24}
    target.update({k.replace("video", "audio"): v for k, v in target.items()})
    for group, expected in target.items():
        for stage in ("logical", "try", "native", "returned", "adopted"):
            assert candidate.get(group + "." + stage, 0) == expected, (group, stage, candidate)
        assert candidate.get(group + ".fallback", 0) == 0
    assert candidate["v2"] == sum(target.values())
    assert all(x["loaded"]["versions"]["mindiesd"] == "3.4.1" for x in runtime)
    return dict(tensors=len(a), mismatches=diffs, per_module={p: sum(k[0] == p for k in a)
                for p in ("backbone", "refiner")}, v2=candidate["v2"], adopted=target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    dirs = (args.baseline, args.candidate)
    paths = [p / "sample-0.mp4" for p in dirs]
    requests = [records(p / "requests.jsonl")[0] for p in dirs]
    for k in ["config", "prompt", "inputs", "frames", "seed", "preset"]:
        assert requests[0][k] == requests[1][k]
    for s, p in zip(requests, paths):
        assert s["sha256"] == digest(p.read_bytes()) and s["size"] == p.stat().st_size
    streams = [probe(p) for p in paths]
    assert streams[0] == streams[1]
    v = streams[0]["video"]
    rgb, frames = decode(paths, "rawvideo", ["-map", "0:v:0", "-pix_fmt", "rgb24", "-vsync", "0"],
                         int(v["width"]) * int(v["height"]) * 3)
    assert rgb["frames"] == int(v["nb_frames"]) == requests[0]["frames"]
    pcm, _ = decode(paths, "s16le", ["-map", "0:a:0", "-acodec", "pcm_s16le"], 65536)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "frame-sha256.csv").open("x") as f:
        print("frame,baseline_rgb24,candidate_rgb24", file=f)
        for i, pair in enumerate(frames):
            print(i, *pair, sep=",", file=f)
    summary = dict(revisions=[s["revision"] for s in requests], mp4=[s["sha256"] for s in requests],
                   streams=streams[0], rgb24=rgb, pcm_s16le=pcm)
    print(json.dumps(summary, indent=2))
    with (args.out / "decoded.json").open("x") as f:
        json.dump(summary, f, indent=2)
    ranks = [audit(*(p / f"rank-{r}.jsonl" for p in dirs)) for r in range(4)]
    with (args.out / "tensors.json").open("x") as f:
        json.dump(ranks, f, indent=2)
    print("ranks", [(r["tensors"], len(r["mismatches"]), r["v2"]) for r in ranks])
    assert not any(r["mismatches"] for r in ranks) and rgb["different"] == pcm["different"] == 0


if __name__ == "__main__":
    main()
