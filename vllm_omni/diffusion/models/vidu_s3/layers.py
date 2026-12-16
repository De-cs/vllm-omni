# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/modules/layers.py).
"""PyTorch layers and tensor operations shared by the transformer models."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .utils import ascend_fast_mode, is_gpu_tensor

if TYPE_CHECKING:
    from .kernels.moe_gemm import ExpertRouting


def move_adaln_to_device(device: torch.device, timestep_embed: nn.Module, blocks: Iterable[nn.Module]) -> None:
    """Stage the modulation weights before computing their short timestep tables."""
    timestep_embed.to(device, non_blocking=True)
    for block in blocks:
        for name in ("x_adamod", "a_adamod", "c_adamod", "adaln_modulation"):
            modulation = getattr(block, name, None)
            if modulation is not None:
                modulation.to(device, non_blocking=True)


def vidu_attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Unmasked, noncausal attention on [batch, head, token, channel] tensors."""
    if query.device.type == "npu":
        from vllm_omni.platforms.npu.models import vidu_s3

        return vidu_s3.fused_attention_bnsd(query, key, value, fast=ascend_fast_mode(query.device))
    return F.scaled_dot_product_attention(query, key, value)


class ViduS3BackboneBlock(nn.Module):
    def forward(self, operation, *args, **kwargs):
        return operation(*args, **kwargs)


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> Tensor:
        index = torch.arange(128, device=time.device, dtype=torch.float32)
        frequency = torch.exp(-math.log(10000) * index / 128)
        phase = (time * 1000).float()[:, None] * frequency
        features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.linear1.weight)
        hidden = self.linear1(features)
        hidden = F.silu(hidden.float()).to(hidden.dtype) if self.fp32_silu else F.silu(hidden)
        return self.linear2(hidden)


class AdaLN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden_size, 4 * hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        time = F.silu(time.float()).to(time.dtype) if self.fp32_silu else F.silu(time)
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(time).chunk(4, dim=-1)
        return 1 + attn_scale, attn_gate.tanh(), 1 + mlp_scale, mlp_gate.tanh()


class GatedMLP(nn.Module):
    """Two-layer MLP with a SwiGLU gate."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        *,
        quantized: bool = False,
        tp_group=None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            import torch.distributed as dist

            full_width = ffn_hidden_size
            alignment = 64 if quantized else 1
            groups, tail = divmod(full_width, alignment)
            tp_world = dist.get_world_size(tp_group)
            if tail or groups < tp_world:
                raise ValueError("Cannot split the Vidu FFN into whole quantization groups")
            rank = dist.get_rank(tp_group)
            base, extra = divmod(groups, tp_world)
            start = (base * rank + min(rank, extra)) * alignment
            ffn_hidden_size = (base + int(rank < extra)) * alignment
        if quantized:
            self.linear_fc1 = Int8Linear(hidden_size, 2 * ffn_hidden_size, group_size=128)
            self.linear_fc2 = Int8Linear(ffn_hidden_size, hidden_size, group_size=64)
        else:
            self.linear_fc1 = nn.Linear(hidden_size, 2 * ffn_hidden_size, bias=False, dtype=dtype)
            self.linear_fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=False, dtype=dtype)
        if tp_group is not None:
            self.linear_fc1.checkpoint_slices = {"weight": (0, 2, full_width, start)}
            self.linear_fc2.checkpoint_slices = {"weight": (1, 1, full_width, start)}
            if quantized:
                self.linear_fc1.checkpoint_slices["weight_scale"] = (
                    0,
                    2,
                    full_width,
                    start,
                )
                self.linear_fc2.checkpoint_slices["weight_scale"] = (
                    1,
                    1,
                    full_width // alignment,
                    start // alignment,
                )

    def forward(self, x: Tensor) -> Tensor:
        projected = self.linear_fc1(x)
        if (
            self.tp_group is None
            and isinstance(self.linear_fc2, Int8Linear)
            and self.linear_fc2._fp8_weight_t is not None
            and projected.device.type == "cuda"
        ):
            return self.linear_fc2(projected, swiglu=True)
        if ascend_fast_mode(projected.device):
            from vllm_omni.platforms.npu.models.vidu_s3 import fused_swiglu

            hidden = fused_swiglu(projected).to(x.dtype)
        elif (
            isinstance(self.linear_fc2, Int8Linear)
            and self.linear_fc2.bias is None
            and self.linear_fc2._native_weight_scale is None
            and self.linear_fc2._fp8_weight_t is None
            and is_gpu_tensor(projected)
        ):
            from .kernels.gemm import swiglu_int8_linear

            result = swiglu_int8_linear(
                projected,
                self.linear_fc2.weight,
                self.linear_fc2.weight_scale,
                output_dtype=x.dtype,
                cast_intermediate=True,
                use_sm90=self.linear_fc2._use_sm90_int8,
            )
            if self.tp_group is not None:
                import torch.distributed as dist

                dist.all_reduce(result, group=self.tp_group)
            return result
        elif is_gpu_tensor(projected):
            from .kernels.fused import swiglu

            hidden = swiglu(projected)
        else:
            gate, up = projected.chunk(2, dim=-1)
            hidden = (F.silu(gate.float()) * up.float()).to(x.dtype)
        if self.tp_group is None:
            return self.linear_fc2(hidden)
        if isinstance(self.linear_fc2, Int8Linear) and self.linear_fc2.npu_w8a8_backend is None:
            hidden = hidden.float()
        import torch.distributed as dist

        result = self.linear_fc2(hidden).to(x.dtype)
        dist.all_reduce(result, group=self.tp_group)
        return result


class CaptionEmbedding(nn.Module):
    def __init__(
        self,
        text_dim: int,
        hidden_size: int,
        caption_length: int,
        *,
        dtype: torch.dtype | None = None,
        buffer_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.register_buffer("y_embedding", torch.empty(caption_length, text_dim, dtype=buffer_dtype))
        self.y_proj = nn.Linear(text_dim, hidden_size, dtype=dtype)

    def forward(self, prompt: Tensor) -> Tensor:
        return self.y_proj(prompt)


class RMSNorm(nn.Module):
    def __init__(self, width: int, *, affine: bool = True, dtype: torch.dtype | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight.float() if self.weight is not None else None
        return F.rms_norm(x.float(), (x.shape[-1],), weight, eps=1e-6).to(x.dtype)


class Int8Linear(nn.Module):
    """Groupwise W8A8 with [out_features, in_features / group_size] FP32 scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or group_size <= 0 or in_features % group_size:
            raise ValueError("INT8 dimensions must be positive and in_features divisible by group_size")
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer(
            "weight_scale",
            torch.empty(out_features, in_features // group_size, dtype=torch.float32),
        )
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        self.group_size = group_size
        self.npu_w8a8_backend: str | None = None
        self.register_buffer("_native_weight_scale", None, persistent=False)
        self.register_buffer("_fp8_weight_t", None, persistent=False)
        self.register_buffer("_fp8_weight_scale_t", None, persistent=False)
        self.register_buffer("_mxfp8_weight", None, persistent=False)
        self.register_buffer("_mxfp8_weight_scale", None, persistent=False)
        self._use_sm90_int8 = False

    def prepare_mxfp8(self, device: torch.device) -> None:
        """One-way destructive conversion from loaded INT8 weights to NPU MXFP8 buffers.

        Subsequent device moves (e.g. CPU offload) should use ``.to(device)``.
        """
        device = torch.device(device)
        if self.npu_w8a8_backend == "mxfp8":
            if self._mxfp8_weight is None or self._mxfp8_weight_scale is None:
                raise RuntimeError("Int8Linear is in an inconsistent MXFP8 state")
            if self._mxfp8_weight.dtype != torch.float8_e4m3fn:
                raise RuntimeError(f"Expected float8_e4m3fn packed weight, got {self._mxfp8_weight.dtype}")
            if self._mxfp8_weight.device != device or self._mxfp8_weight_scale.device != device:
                self._mxfp8_weight = self._mxfp8_weight.to(device=device)
                self._mxfp8_weight_scale = self._mxfp8_weight_scale.to(device=device)
            if self.bias is not None and self.bias.device != device:
                self.bias = nn.Parameter(self.bias.data.to(device=device), requires_grad=self.bias.requires_grad)
            return
        if self.weight is None or self.weight_scale is None:
            raise RuntimeError("Int8Linear cannot prepare MXFP8 without loaded INT8 weights")
        if self.weight.is_meta or self.weight_scale.is_meta:
            raise RuntimeError("Int8Linear cannot prepare MXFP8 from meta tensors")
        from vllm_omni.platforms.npu.models.vidu_s3 import prepare_mxfp8_weight

        w_mx, w_mx_scale = prepare_mxfp8_weight(self.weight, self.weight_scale, self.group_size, device)
        self._mxfp8_weight = w_mx
        self._mxfp8_weight_scale = w_mx_scale
        self.weight = None
        self.weight_scale = None
        self._native_weight_scale = None
        if self.bias is not None and self.bias.device != device:
            self.bias = nn.Parameter(self.bias.data.to(device=device), requires_grad=self.bias.requires_grad)
        self.npu_w8a8_backend = "mxfp8"

    def _apply(self, fn, recurse: bool = True):
        # Preserve packed FP8/E8M0 dtypes when callers invoke .to(dtype=...) while
        # still allowing device migration such as CPU offload (.to("cpu") / .to("npu:0")).
        if self.npu_w8a8_backend != "mxfp8":
            return super()._apply(fn, recurse=recurse)
        w_mx, s_mx = self._mxfp8_weight, self._mxfp8_weight_scale
        self._mxfp8_weight = None
        self._mxfp8_weight_scale = None
        try:
            super()._apply(fn, recurse=recurse)
            if w_mx is not None:
                probe = fn(torch.empty(0, dtype=torch.bfloat16, device=w_mx.device))
                if probe.device != w_mx.device:
                    w_mx = w_mx.to(device=probe.device)
            if s_mx is not None:
                probe = fn(torch.empty(0, dtype=torch.bfloat16, device=s_mx.device))
                if probe.device != s_mx.device:
                    s_mx = s_mx.to(device=probe.device)
        finally:
            self._mxfp8_weight = w_mx
            self._mxfp8_weight_scale = s_mx
        return self

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.npu_w8a8_backend == "mxfp8":
            raise RuntimeError("Cannot serialize Int8Linear after one-way MXFP8 packing")
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        if self.npu_w8a8_backend == "mxfp8":
            raise RuntimeError("Cannot load state_dict into Int8Linear after one-way MXFP8 packing")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def enable_sm90_int8(self) -> None:
        """Enable the preloaded SM90 TMA+WGMMA INT8 GEMM path for this layer."""
        if self._fp8_weight_t is None:
            self._use_sm90_int8 = True

    @torch.no_grad()
    def enable_fp8_linear(self) -> None:
        """Convert groupwise INT8 weights to per-channel FP8 (e4m3fn) for W8A8 FP8 matmul."""
        if self._fp8_weight_t is not None or self.weight is None or self.weight_scale is None:
            return
        n, k = self.weight.shape
        groups = self.weight_scale.shape[1]
        gs = k // groups
        w_fp32 = (self.weight.float().view(n, groups, gs) * self.weight_scale.unsqueeze(-1)).view(n, k)
        w_scale = (w_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).contiguous()
        w_fp8 = (w_fp32 / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self._fp8_weight_t = w_fp8.t()
        self._fp8_weight_scale_t = w_scale.t().contiguous()
        self.weight = None
        self.weight_scale = None
        self._use_sm90_int8 = False

    def forward(self, x: Tensor, *, swiglu: bool = False) -> Tensor:
        if self.npu_w8a8_backend == "mxfp8":
            if swiglu:
                raise ValueError("swiglu=True on Int8Linear is not supported with npu_w8a8_backend='mxfp8'")
            if self._mxfp8_weight is None or self._mxfp8_weight_scale is None:
                raise RuntimeError("Int8Linear MXFP8 weights are not prepared")
            from vllm_omni.platforms.npu.models.vidu_s3 import mxfp8_linear

            out = mxfp8_linear(x, self._mxfp8_weight, self._mxfp8_weight_scale)
            return out if self.bias is None else out + self.bias
        if self._fp8_weight_t is not None:
            from .kernels.gemm import fp8_linear

            out = fp8_linear(x, self._fp8_weight_t, self._fp8_weight_scale_t, swiglu=swiglu)
            return out if self.bias is None else out + self.bias
        if swiglu:
            raise ValueError("swiglu=True on Int8Linear requires enable_fp8_linear()")
        from .kernels.gemm import int8_linear

        if (
            ascend_fast_mode(x.device)
            and x.dtype in (torch.bfloat16, torch.float32)
            and x.numel()
            and self.group_size in (64, 128)
            and self.weight.shape[0] % 32 == 0
        ):
            from vllm_omni.platforms.npu.models.vidu_s3 import native_int8_linear

            if self._native_weight_scale is None:
                # Keep the logical checkpoint shape while storing [K, N] contiguously.
                self.weight = self.weight.T.contiguous().T
                self._native_weight_scale = self.weight_scale.T.contiguous().bfloat16()
            out = native_int8_linear(x, self.weight.T, self._native_weight_scale, self.group_size)
        else:
            weight = self.weight if self._native_weight_scale is None else self.weight.contiguous()
            out = int8_linear(x, weight, self.weight_scale, use_sm90=self._use_sm90_int8)
        return out if self.bias is None else out + self.bias


class W4A8Linear(nn.Module):
    """Sign-magnitude W4, G16 integer scales, per-channel scale and input smoothing.

    Each K128 block stores its first 64 columns in low nibbles and the next
    64 columns in high nibbles. The input dimension is padded to 128 in storage.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer("group_scale", torch.empty(out_features, padded // 16, dtype=torch.uint8))
        self.register_buffer("channel_scale", torch.empty(out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(padded, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        from .kernels.gemm import w4a8_linear

        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        if self.weight.dtype == torch.int32:
            from vllm_omni.platforms.npu.models.vidu_s3 import native_g16_linear

            out_channels = self.group_scale.shape[-2]
            flat = x.reshape(-1, self.in_features)
            out = (
                native_g16_linear(flat, self.weight, self.group_scale, self.channel_scale, self.inv_smooth)
                if flat.shape[0]
                else x.new_empty((0, out_channels))
            ).reshape(*x.shape[:-1], out_channels)
        else:
            out = w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth)
        return out if self.bias is None else out + self.bias


class GroupedW4A8Linear(nn.Module):
    """Complete expert matrices with a leading expert axis in the final state dict."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        if min(num_experts, in_features, out_features) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(num_experts, out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer(
            "group_scale",
            torch.empty(num_experts, out_features, padded // 16, dtype=torch.uint8),
        )
        self.register_buffer("channel_scale", torch.empty(num_experts, out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(num_experts, padded, dtype=torch.float32))

    def forward(self, x: Tensor, routing: ExpertRouting, *, gather: bool = False) -> Tensor:
        from .kernels.moe_gemm import grouped_w4a8_linear

        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        if self.weight.dtype == torch.int32:
            from vllm_omni.platforms.npu.models.vidu_s3 import native_g16_moe

            return native_g16_moe(
                x,
                self.weight,
                self.group_scale,
                self.channel_scale,
                self.inv_smooth,
                routing,
                gather=gather,
            )
        return grouped_w4a8_linear(
            x,
            self.weight,
            self.group_scale,
            self.channel_scale,
            self.inv_smooth,
            routing,
            gather=gather,
        )
