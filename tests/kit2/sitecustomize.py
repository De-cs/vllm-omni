"""Read-only worker observations via CPython 3.12 monitoring. No eager torch or SD imports."""

import os
import sys


def install(mode, out):
    import hashlib
    import json
    from collections import Counter
    from pathlib import Path
    from time import perf_counter

    mon = sys.monitoring
    tool = next(i for i in (3, 4) if mon.get_tool(i) is None)
    mon.use_tool_id(tool, "avatar_v2")
    events = mon.events
    out = Path(out)
    model = "vllm_omni.diffusion.models.vidu_s3."
    watched = {
        "ViduS3Pipeline.run": (model + "pipeline_vidu_s3", "pipeline"),
        "ViduS3MoEBackbone.infer": (model + "moe_backbone", "backbone"),
        "ViduS3DenseRefiner.infer": (model + "dense_refiner", "refiner"),
    }
    if mode == "perf":
        watched.update({
            "ViduS3Pipeline.stage_model": (model + "pipeline_vidu_s3", "load"),
            "ChunkedMP4Encoder.finish": ("vllm_omni.diffusion.utils.media_utils", "finish"),
            "ChunkedMP4Encoder.push": ("vllm_omni.diffusion.utils.media_utils", "push"),
        })
    if mode == "audit":
        watched.update({
            "ViduS3MoEBackbone.forward_step": (model + "moe_backbone", "step"),
            "MoEAttention.avatar": (model + "moe_backbone", "avatar"),
            "RefinerAttention.attend": (model + "dense_refiner", "attend"),
            "apply_avatar_qkv": (model + "kernels.rope", "apply_b"),
            "apply_refiner_qkv": (model + "kernels.rope", "apply_r"),
            "try_eagle_avatar_qkv": ("vllm_omni.platforms.npu.models.vidu_s3", "try_b"),
            "try_eagle_refiner_qkv": ("vllm_omni.platforms.npu.models.vidu_s3", "try_r"),
            "eagle_split_norm_rope_concat_v2": ("mindiesd.layers._custom_ops", "v2"),
            "eagle_norm_rope": ("mindiesd.layers._custom_ops", "single"),
        })
    names, by_code = set(watched), {}
    owner = None
    request = -1
    active = False
    counts = Counter()
    shapes = Counter()
    stages = {}
    wall = {}
    host_starts = {}
    step = layer = 0
    save = False
    pending = None
    capture = None
    sd_before_set_device = []
    is_main = os.environ["ARM"] == "a"

    def log(event, **fields):
        with (out / f"rank-{owner}.jsonl").open("a") as f:
            print(json.dumps(dict(request=request, rank=owner, event=event, **fields)), file=f)

    def source_info():
        import importlib.metadata as meta

        root = Path(os.environ["JOB"])
        mods = {}
        for name in ("vllm_omni", model + "pipeline_vidu_s3", model + "dense_refiner", model + "moe_backbone",
                     model + "kernels.rope", "vllm_omni.platforms.npu.models.vidu_s3", "vllm",
                     "vllm_ascend", "mindiesd", "mindiesd.layers._custom_ops", "cache_dit"):
            path = getattr(sys.modules.get(name), "__file__", None)
            if path:
                p = Path(path).resolve()
                mods[name] = str(p.relative_to(root)) if p.is_relative_to(root) else "installed/" + p.name
        libs = set()
        for line in Path("/proc/self/maps").read_text().splitlines():
            if "mindiesd/" in line or "libPTAExtensionOPS" in line:
                p = Path(line.split()[-1])
                libs.add(str(p.relative_to(root)) if p.is_relative_to(root) else "external/" + p.name)
        versions = {pkg: meta.version(pkg) for pkg in ("vllm", "mindiesd", "torch", "torch-npu", "cache-dit")}
        log("loaded", modules=mods, libs=sorted(libs), versions=versions, sd_before_set_device=sd_before_set_device)

    def fp(tag, x, phase, n, idx=-1):
        if x is None:
            return
        raw = x.detach().cpu().contiguous().view(sys.modules["torch"].uint8).numpy()
        log("tensor", phase=phase, index=n, layer=idx, tag=tag, shape=list(x.shape),
            dtype=str(x.dtype), sha256=hashlib.sha256(raw).hexdigest())

    def stamp():
        evt = sys.modules["torch"].npu.Event(enable_timing=True)
        evt.record()
        return evt

    def begin(code, offset):
        nonlocal owner, active, request, step, layer, save, pending, capture
        qual = code.co_qualname
        if qual not in names:
            if mode == "audit" and code.co_name == "set_device" and "platforms/npu/platform.py" in code.co_filename:
                sd_before_set_device.append("mindiesd" in sys.modules)
            if capture is not None:
                return capture.begin(code, sys._getframe(1))
            if mode == "prof" and code.co_name in ("apply_avatar_qkv", "apply_refiner_qkv", "apply_rotary",
                                                  "<genexpr>", "avatar", "forward", "forward_step"):
                if "/vidu_s3/" in code.co_filename:
                    return
            return mon.DISABLE
        frame = sys._getframe(1)
        module, name = watched[qual]
        if frame.f_globals.get("__name__") != module:
            return mon.DISABLE
        if name == "pipeline":
            wall.clear()
            host_starts[name] = perf_counter()
            torch = sys.modules["torch"]
            owner = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            active = True
            request += 1
            counts.clear()
            shapes.clear()
            stages.clear()
            stages.update(backbone=[], refiner=[])
            step = layer = 0
            torch.npu.reset_peak_memory_stats()
            if mode == "audit":
                log("start", task=frame.f_locals["self"].task)
        if not active:
            return
        if code not in by_code:
            by_code[code] = name
            mon.set_local_events(tool, code, events.PY_RETURN)
        if name in ("load", "finish", "push"):
            host_starts[name] = perf_counter()
        elif name in stages:
            stages[name].append([stamp()])
            n = len(stages[name])
            if mode == "audit":
                log("enter", phase=name, index=n)
            if mode == "prof" and request == 1 and owner == 0 and n == (11 if name == "backbone" else 10):
                from capture import Capture

                capture = Capture(out, name, mon, tool, is_main, log)
                capture.start()
            if name == "refiner":
                layer = 0
        elif name == "step":
            step += 1
            layer = 0
            save = bool(frame.f_locals["save_kv"])
            counts["step_raw" if save else "step_none"] += 1
        elif name == "avatar":
            layer += 1
            counts["avatar"] += 1
        elif name == "attend":
            layer += 1
            counts["attend"] += 1
            n = len(stages["refiner"])
            if layer in (1, 24) and n in (1, 2, 10, 20):
                for key in ("q", "k", "v"):
                    fp(key, frame.f_locals[key], "refiner", n, layer - 1)
        elif name.startswith("apply_"):
            loc = frame.f_locals
            band = "audio" if tuple(loc["phases"].widths) == (32,) else "video"
            group = ("backbone." + band + (".raw" if save else ".none")
                     if name == "apply_b" else "refiner." + band)
            x = loc["packed"]
            signature = group, tuple(x.shape), tuple(x.stride()), str(x.dtype), tuple(loc["phases"].widths)
            shapes[signature] += 1
            counts[group + ".logical"] += 1
            pending = dict(group=group, native=None, adapter=None)
        elif name.startswith("try_"):
            counts[pending["group"] + ".try"] += 1
        elif name in ("v2", "single"):
            counts[name] += 1

    def end(code, offset, value):
        nonlocal active, pending, capture
        if not active:
            return
        name = by_code.get(code)
        if name is None:
            if capture is not None:
                capture.end(code)
            return
        if name == "pipeline":
            torch = sys.modules["torch"]
            torch.npu.synchronize()
            wall["pipeline"] = [perf_counter() - host_starts[name]]
            ms = {k: [a.elapsed_time(b) for a, b in pairs] for k, pairs in stages.items()}
            log("stats", ms=ms, allocated=torch.npu.max_memory_allocated(), reserved=torch.npu.max_memory_reserved(),
                wall_s=wall, resident=sys._getframe(1).f_locals["self"].keep_models_resident)
            if request == 0 and mode != "perf":
                source_info()
            if mode == "audit":
                log("counts", counts=dict(counts), shapes=[dict(group=g, shape=s, stride=t, dtype=d, widths=w, calls=c)
                    for (g, s, t, d, w), c in shapes.items()])
            active = False
        elif name in ("load", "finish", "push"):
            key = "load_" + sys._getframe(1).f_locals["name"] if name == "load" else name
            wall.setdefault(key, []).append(perf_counter() - host_starts[name])
        elif name in stages:
            stages[name][-1].append(stamp())
            if capture is not None:
                capture.stop()
                capture = None
            if mode == "audit" and name == "refiner":
                fp("latent", value, name, len(stages[name]))
        elif name == "step":
            fp("velocity", value[0], "backbone", step)
        elif name == "avatar":
            if step in (1, 2, 5, 8, 32, 62) and layer in (1, 29):
                loc = sys._getframe(1).f_locals
                for key in ("q", "k", "v", "aq", "ak", "av") + (("raw_k", "raw_ak") if save else ()):
                    fp(key, loc[key], "backbone", step, layer - 1)
        elif name == "v2" and value is not None and pending is not None:
            assert all(x is None or x.device.type == "npu" for x in value)
            pending["native"] = id(value)
            counts[pending["group"] + ".native"] += 1
        elif name.startswith("try_") and value is not None:
            pending["adapter"] = id(value)
            counts[pending["group"] + ".returned"] += 1
        elif name.startswith("apply_"):
            hit = pending["adapter"] == pending["native"] == id(value)
            counts[pending["group"] + (".adopted" if hit else ".fallback")] += 1
            pending = None

    mon.register_callback(tool, events.PY_START, begin)
    mon.register_callback(tool, events.PY_RETURN, end)
    mon.set_events(tool, events.PY_START)


if os.getenv("MODE") in ("audit", "perf", "prof") and os.getenv("OUT"):
    install(os.environ["MODE"], os.environ["OUT"])
