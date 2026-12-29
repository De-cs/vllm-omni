"""Retain original QKV annotation, flow and device timing fields without process metadata."""
import gzip
import json
import sys
from pathlib import Path

from link_trace import PREFIX, read_trace


def trim(source, target):
    events = read_trace(Path(source))
    hw = next(e["pid"] for e in events if e["name"] == "process_name" and e["args"]["name"] == "Ascend Hardware")
    count = 0
    with Path(target).open("xb") as dest, gzip.GzipFile(fileobj=dest, mode="wb", mtime=0) as out:
        out.write(b"[")
        for e in events:
            if e["name"] == "process_name" and e["pid"] == hw:
                args = {"name": "Ascend Hardware"}
            elif e["ph"] == "X" and e["pid"] == hw and "Task Id" in e.get("args", {}):
                args = {k: e["args"][k] for k in ("Task Id", "Task Type") if k in e["args"]}
            elif e.get("cat") == "async_npu" or e["name"].startswith(PREFIX):
                args = {}
            else:
                continue
            row = {k: e[k] for k in ("name", "pid", "tid", "ph", "ts", "dur", "cat", "id") if k in e}
            if args:
                row["args"] = args
            if count:
                out.write(b",\n")
            out.write(json.dumps(row, separators=(",", ":")).encode())
            count += 1
        out.write(b"]")
    print(source, len(events), count)


if __name__ == "__main__":
    trim(*sys.argv[1:])
