# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build the torch_npu queue bridge once per process."""

import ctypes as ct
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu


@lru_cache(None)
def build_queue():
    root = Path(torch_npu.__file__).parent
    inc = root / "include"
    ti = Path(torch.__file__).parent / "include"
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.3.0"))
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "queue.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-I" + str(inc),
                "-I" + str(ti),
                "-I" + str(ti / "torch/csrc/api/include"),
                "-I" + str(cann / "include"),
                str(Path(__file__).with_name("enqueue.cpp")),
                "-L" + str(root / "lib"),
                "-ltorch_npu",
                "-o",
                str(so),
            ],
            check=True,
        )
        fn = ct.CDLL(str(so)).enqueue_dsl
        fn.argtypes = [ct.c_void_p, ct.c_void_p]
        fn.restype = ct.c_int
        return fn
