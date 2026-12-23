# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in worker hook for the temporary package created by serve.sh."""

import ctypes
import os
from functools import lru_cache, wraps
from pathlib import Path

import torch
import torch_npu
import tuned
import vector_exact
from ascendc.compare import bind_asc
from av_modulation import ProPairs
from cross_block import Pending


@lru_cache(maxsize=1)
def _ascendc():
    lib = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "libvidu_rows.so"))
    return bind_asc(lib, 0)


def _run(backend, stream, x, a, g, s):
    rows = x.shape[0]
    if (stream == "video" and rows != 774) or (stream == "audio" and rows not in (6, 7)):
        raise ValueError(f"Unexpected {stream} row count: {rows}")
    # The microbenchmark uses the same raw-stream ABI. Do not mix this with queued torch operations.
    if x.device.type != "npu" or torch.npu.current_device() != x.device.index:
        raise ValueError("Expected tensors on the current NPU")
    if x.shape != (rows, 4096) or a.shape != x.shape or any(t.shape not in ((4096,), (1, 4096)) for t in (g, s)):
        raise ValueError("Expected Pro modulation matrices and two 4096-element weights")
    for t in (x, a, g, s):
        if t.device != x.device or t.dtype != torch.bfloat16 or t.requires_grad:
            raise ValueError("Expected inference-only BF16 tensors on the same NPU")
        if not t.is_contiguous() or torch_npu.get_npu_format(t) not in (0, 2):
            raise ValueError("Expected contiguous ND inputs")
    if backend == "ascendc" and stream == "video":
        launch = _ascendc()
    else:
        launch = tuned.bind(vector_exact.compile_op(rows, 4096, 4096), rows, queued=False)
    u, m = torch.empty_like(x), torch.empty_like(x)
    launch(x, a, g, s, u, m)
    return u, m


class OnlinePairs(ProPairs):
    def __init__(self, backend):
        super().__init__(audio=True)
        self.backend = backend
        self.checked = set()

    def pair(self, stream, site, norm, residual, branch, gate, scale):
        result = _run(self.backend, stream, residual, branch, gate, scale)
        key = stream, site, residual.shape[0]
        if key not in self.checked:
            u = residual + norm(branch) * gate
            for actual, expected in zip(result, (u, norm(u) * scale), strict=True):
                if not torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16)):
                    raise RuntimeError(f"Vidu Rows bitwise check failed: {self.backend} {key}")
            self.checked.add(key)
            print(f"Vidu Rows checked device={residual.device} video_backend={self.backend} pair={key}", flush=True)
        return result


def install(block_cls):
    backend = os.environ["VIDU_ROWS_BACKEND"]
    if backend not in ("dsl", "ascendc") or os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Use the benchmark's serve.sh to select the raw-stream backend")
    original = block_cls.avatar
    paired = OnlinePairs(backend).rewrite(original)

    @wraps(original)
    def avatar(block, video, audio, *args, **kwargs):
        # Only patch full 512 video bodies. Keep prefill, short requests and KV handling intact.
        x = video.residual if isinstance(video, Pending) else video
        if x.shape != (774, 4096):
            if isinstance(video, Pending) or isinstance(audio, Pending):
                raise RuntimeError("Pending residual cannot enter a native block")
            return original(block, video, audio, *args, **kwargs)
        return paired(block, video, audio, *args, **kwargs)

    block_cls.avatar = avatar
