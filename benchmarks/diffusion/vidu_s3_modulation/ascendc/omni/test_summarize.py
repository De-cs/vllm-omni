# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline TP4 fixtures. Run python -B test_summarize.py, no torch or NPU required."""

import csv
import runpy
import tempfile
import unittest
from pathlib import Path

api = runpy.run_path(str(Path(__file__).with_name("summarize.py")))


def fixture(root, kind, *, details=False, bodies=1, swap=False):
    for rank in range(4):
        path = root / (f"worker{rank}/kernel_details.csv" if details else f"rank{rank}/op_summary_1.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            write = csv.writer(f).writerow
            timing = ("Name", "Start Time(us)", "Duration(us)")
            if not details:
                timing = ("Op Name", "Task Start Time(us)", "Task Duration(us)")
            write([*timing, "Block Num", "Device_id", "aiv_vec_time(us)"])
            video_duration = 20 if kind == "dsl" else 10
            # Use unsorted rows and sub-us timestamps to catch file-order or float-time pairing bugs.
            for i in reversed(range(114 * bodies)):
                audio = (i % 2 == 1) ^ (swap and i < 2)
                dsl = "Rows___call___0_example" if details else "cannbot_dsl_kernel_Rows___call___0_example"
                video = "VideoRows<false>" if details else "_ZN4vidu9VideoRowsILb0EEEvPh"
                name = dsl if audio or kind == "dsl" else video
                blocks = (7 if rank == 0 else 6) if audio else 64
                write([name, f"1798013241000000.{i:03}", 3 if audio else video_duration, blocks, 4 + rank, "5.0"])


class TestSummary(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dsl = Path(work.name) / "dsl"
        self.asc = Path(work.name) / "asc"

    def pairs(self):
        return list(api["align"](self.dsl, self.asc))

    def test_repeated_bodies_and_pipeline_counters(self):
        for root in (self.dsl, self.asc):
            fixture(root, root.name, bodies=2)
            fixture(root, root.name, details=True)
        pairs = self.pairs()
        self.assertEqual(len(pairs), 456)
        self.assertEqual((pairs[56]["source_layer"], pairs[57]["body"], pairs[57]["site"]), (29, 2, "intra"))
        stats = {r["site"]: r for r in api["summary"](pairs) if r["card"] == "TP4"}
        self.assertEqual(stats["intra"]["video_calls"], 232)
        self.assertEqual(stats["cross"]["video_calls"], 224)
        self.assertEqual(stats["all"]["dsl_over_ascendc"], 2)
        self.assertEqual(stats["all"]["ascendc_vec_median_us"], 5)
        self.assertIsNone(stats["all"]["dsl_mte2_median_us"])

    def test_device_fallback_and_misalignment(self):
        fixture(self.dsl, "dsl", details=True)
        fixture(self.asc, "asc", details=True)
        self.assertEqual({p["card"] for p in self.pairs()}, {"device4", "device5", "device6", "device7"})
        fixture(self.asc, "asc", details=True, swap=True)
        with self.assertRaises(ValueError):
            self.pairs()

    def test_incomplete_or_wrong_run(self):
        fixture(self.dsl, "dsl")
        fixture(self.asc, "dsl")
        with self.assertRaises(ValueError):
            self.pairs()
        fixture(self.asc, "asc", bodies=2)
        with self.assertRaises(ValueError):
            self.pairs()
        (self.asc / "rank0/op_summary_1.csv").unlink()
        with self.assertRaises(ValueError):
            self.pairs()


if __name__ == "__main__":
    unittest.main()
