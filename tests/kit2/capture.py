"""Mark equal work on a single prewarmed decode window, keeping projections outside."""
import linecache
from collections import Counter

import torch
from torch_npu import profiler as p


class Capture:
    def __init__(self, out, stage, mon, tool, baseline, log):
        self.out = out / ("profile-" + stage)
        self.stage = stage
        self.mon = mon
        self.tool = tool
        self.baseline = baseline
        self.log = log
        self.markers = {}
        self.counts = Counter()
        self.step = 0
        self.cache = "na"
        self.layer = -1
        self.rotary = 0

    def start(self):
        torch.npu.synchronize()
        self.prof = p.profile(
            activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
            record_shapes=True, with_stack=False, profile_memory=False,
            experimental_config=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                                       data_simplification=False),
            on_trace_ready=p.tensorboard_trace_handler(str(self.out), analyse_flag=False),
        )
        self.prof.start()
        self.log("profiling", phase=self.stage, window=10)

    def mark(self, code, band, part):
        assert code not in self.markers
        key = f"VIDU|{self.stage}|{self.step}|{self.layer:02}|{band}|{self.cache}|{part}"
        ctx = torch.profiler.record_function(key)
        self.mon.set_local_events(self.tool, code, self.mon.events.PY_RETURN)
        self.markers[code] = ctx
        self.counts[(band, self.cache, part)] += 1
        ctx.__enter__()

    def begin(self, code, frame):
        if "/vidu_s3/" not in code.co_filename:
            return self.mon.DISABLE
        q = code.co_qualname
        if q == "ViduS3MoEBackbone.forward_step":
            self.cache = "raw" if frame.f_locals["save_kv"] else "none"
            self.step += 1
            self.layer = -1
        elif q in ("MoEAttention.avatar", "RefinerAttention.forward"):
            self.layer += 1
            self.rotary = 0
        elif self.baseline and q == "MoEAttention.avatar.<locals>.<genexpr>":
            line = linecache.getline(code.co_filename, code.co_firstlineno)
            if "raw_k," in line:
                self.mark(code, "video", "split")
            elif "raw_ak," in line:
                self.mark(code, "audio", "split")
        elif self.baseline and q == "apply_rotary":
            if self.rotary < 4 and frame.f_back.f_code.co_qualname in ("MoEAttention.avatar", "RefinerAttention.forward"):
                band = "video" if self.rotary < 2 else "audio"
                self.mark(code, band, "q" if self.rotary % 2 == 0 else "k")
                self.rotary += 1
        elif not self.baseline and q in ("apply_avatar_qkv", "apply_refiner_qkv"):
            band = "audio" if tuple(frame.f_locals["phases"].widths) == (32,) else "video"
            self.mark(code, band, "fused")
        else:
            return self.mon.DISABLE

    def end(self, code):
        ctx = self.markers.pop(code, None)
        if ctx is not None:
            ctx.__exit__(None, None, None)

    def stop(self):
        torch.npu.synchronize()
        self.prof.stop()
        self.log("profiled", phase=self.stage, window=10, pending=len(self.markers),
                 markers={".".join(key): n for key, n in self.counts.items()})
        assert not self.markers
