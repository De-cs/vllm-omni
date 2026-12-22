# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Launch static BF16 Rows via the CANNBot DSL 0.8.5 HostABI."""

import ctypes as ct
import struct
from functools import lru_cache

import torch
import torch_npu
from queue_bridge import build_queue


# Cache the binding to keep the compiled artifact alive while NPU work is queued.
@lru_cache(None)
def bind(op, t, queued=False):
    lib = ct.CDLL(op.so_path)
    schema = getattr(lib, op.symbol_name + "__cannbot_schema_v2")
    schema.restype = ct.c_void_p
    addr = schema()
    hdr = ct.string_at(addr, 64)
    if struct.unpack_from("<IHHIIQQ", hdr) != (0x43425332, 9, 2, 6, 0, 264, 8):
        raise RuntimeError("Unsupported DSL host schema")
    slots = ct.c_void_p.from_address(addr + 64).value
    frame = bytearray(struct.pack("<IHHIIQ", 0x43424639, 9, 2, 6, 0, 264) + hdr[32:])
    offsets = []
    for i in range(6):
        rank = 1 if i in (2, 3) else 2
        size = 8 + 16 * rank
        desc = struct.unpack("<8I8Q", ct.string_at(slots + i * 128, 96))
        if desc != (1, 1, 4, 16, 1, 0, rank, rank, len(frame), size, 8, 0, 8, 8 + 8 * rank, 8, 8 + 8 * rank):
            raise RuntimeError(f"Unexpected slot {i}: {desc}")
        offsets.append(len(frame))
        frame.extend(struct.pack("<3Q", 0, 4096, 1) if rank == 1 else struct.pack("<5Q", 0, t, 4096, 4096, 1))
    invoke = getattr(lib, op.symbol_name + "__cannbot_invoke_v9")
    invoke.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint64]
    invoke.restype = ct.c_int

    enqueue = build_queue() if queued else None

    def launch(v, a, g, s, u, m):
        buf = ct.create_string_buffer(bytes(frame), 264)
        for off, x in zip(offsets, (v, a, g, s, u, m)):
            struct.pack_into("<Q", buf, off, x.data_ptr())
        if enqueue is not None:
            status = enqueue(invoke, buf)
        else:
            stream = torch_npu._C._npu_getCurrentRawStream(v.device.index)
            status = invoke(stream, buf, 264)
        if status:
            raise RuntimeError(f"DSL invoke failed {status}")

    return launch


def fused(v, a, g, s, queued, compiler):
    t = len(v)
    if (
        v.device.type != "npu"
        or v.shape != (t, 4096)
        or a.shape != v.shape
        or t <= 0
        or t * 4096 >= 2**31
        or any(x.shape not in ((4096,), (1, 4096)) for x in (g, s))
        or any(
            type(x) is not torch.Tensor
            or x.device != v.device
            or x.dtype != torch.bfloat16
            or x.requires_grad
            or not x.is_contiguous()
            or torch_npu.get_npu_format(x) not in (0, 2)
            for x in (v, a, g, s)
        )
        or torch.npu.current_device() != v.device.index
    ):
        raise ValueError("Expected contiguous BF16 ND tensors on current NPU")
    u = torch.empty_like(v)
    m = torch.empty_like(v)
    bind(compiler(t, 4096, 4096), t, queued)(v, a, g, s, u, m)
    return u, m
