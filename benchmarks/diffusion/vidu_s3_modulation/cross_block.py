# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Carry the unfinished video residual only between adjacent blocks of one step."""

from typing import NamedTuple

import torch


class Pending(NamedTuple):
    residual: torch.Tensor
    mlp_out: torch.Tensor
    gate: torch.Tensor
