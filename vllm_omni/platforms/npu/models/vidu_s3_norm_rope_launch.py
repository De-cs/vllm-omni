# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed-shape Ascend 950 launcher for the CANNBot DSL norm/RoPE device export."""

import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cannbotdsl as cbd
import torch
import torch_npu

# The device export contains the entire vector kernel. Only the grid, tensor
# pointers and stream cross this boundary. Compile each export separately.
_WRAPPER = r"""
#include "device_callable.hpp"
#include <acl/acl_rt.h>

extern "C" __global__ __aicore__ void vidu_norm_rope(
    GM_ADDR x, GM_ADDR qw, GM_ADDR kw, GM_ADDR c, GM_ADDR s,
    GM_ADDR idx, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR cache) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using bf = __gm__ bfloat16_t*;
    DSL_ENTRY({(bf)x}, {(bf)qw}, {(bf)kw}, {(__gm__ float*)c}, {(__gm__ float*)s},
                   {(__gm__ int16_t*)idx}, {(bf)q}, {(bf)k}, {(bf)v}, {(bf)cache},
                   (int32_t)AscendC::GetBlockIdx());
}

extern "C" int launch_vidu(void* stream, uint32_t blocks, uint8_t* x, uint8_t* qw,
                            uint8_t* kw, uint8_t* c, uint8_t* s, uint8_t* idx, uint8_t* q,
                            uint8_t* k, uint8_t* v, uint8_t* cache) {
    vidu_norm_rope<<<blocks, nullptr, stream>>>(x, qw, kw, c, s, idx, q, k, v, cache);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
"""


def build_launcher(export):
    manifest = export.manifest
    symbol = manifest["symbol"]
    if manifest["core_type"] != "aiv" or manifest["arch"] != "dav-3510" or not symbol.isidentifier():
        raise ValueError("Unexpected norm/RoPE device export")
    with TemporaryDirectory(prefix="vidu_norm_rope_") as tmp:
        root = Path(tmp)
        export.write(root)
        (root / "launch.asc").write_text(_WRAPPER.replace("DSL_ENTRY", symbol))
        compiler = ["bisheng", "-fPIC", "--npu-arch=dav-3510"]
        for flags in (
            ["-O3", "-std=c++17", "-x", "asc", "-c", "launch.asc", "-I", cbd.get_include(), "-o", "op.o"],
            ["-shared", "-o", "op.so", "op.o", "-lm"],
        ):
            subprocess.run(compiler + flags, cwd=root, check=True, capture_output=True)
        launch = ctypes.CDLL(str(root / "op.so")).launch_vidu
    launch.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p] * 10
    launch.restype = ctypes.c_int
    return launch


@lru_cache(maxsize=1)
def _plain_formats():
    # Public torch_npu formats with dense, non-fractal storage.
    return tuple(
        getattr(torch_npu.Format, name)
        for name in ("ND", "NCHW", "NHWC", "NCDHW", "NDHWC", "HWCN", "NC", "NCL")
        if hasattr(torch_npu.Format, name)
    )


def try_launch(launch, blocks, owner, inputs, outputs):
    """Submit on TorchNPU's active stream, preserving asynchronous storage lifetimes."""
    raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
    if raw_stream is None:
        return False
    device = inputs[0].device
    formats = _plain_formats()
    if any(
        type(t) is not torch.Tensor
        or not t.is_contiguous()
        or t.device != device
        or t.is_neg()
        or torch_npu.get_npu_format(t) not in formats
        for t in inputs
    ):
        return False
    addresses = [t.data_ptr() for t in (*inputs, *outputs)]
    if any(addr % 32 for addr in addresses):
        return False

    # Only inputs can come from another stream. The caller allocates all
    # four dense outputs on the current stream immediately before launch.
    for t in inputs:
        t.record_stream(owner)
    # Drain enqueued TorchNPU producers before issuing the native launch.
    handle = raw_stream(device.index)
    if not handle or handle != owner.npu_stream:
        return False
    status = launch(handle, blocks, *addresses)
    if status:
        raise RuntimeError(f"Ascend norm/RoPE launch failed with ACL error {status}")
    return True
