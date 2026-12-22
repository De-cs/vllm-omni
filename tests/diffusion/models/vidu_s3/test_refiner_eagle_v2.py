# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.vidu_s3 import dense_refiner as refiner
from vllm_omni.platforms import npu

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


class _NpuTensor(torch.Tensor):
    """Keep storage on CPU while exercising the NPU dispatch guards."""

    device = SimpleNamespace(type="npu")


def _phases(tokens, widths):
    angle = torch.arange(tokens * (sum(widths) // 2), dtype=torch.float32).view(tokens, -1)
    return refiner.RotaryPhases(angle.cos().as_subclass(_NpuTensor), angle.sin().as_subclass(_NpuTensor), widths)


def _norm(gain):
    return SimpleNamespace(weight=torch.full((128,), gain, dtype=torch.bfloat16).as_subclass(_NpuTensor))


@pytest.mark.cpu
@pytest.mark.parametrize("case", ["default", "non_a5", "missing_package", "missing_plugin", "old_v2"])
def test_refiner_requires_dedicated_overload(monkeypatch, case):
    monkeypatch.setattr(npu, "is_a5", lambda _: case != "non_a5")
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mindiesd.layers._custom_ops", None if case == "missing_package" else object())
    ops = SimpleNamespace()
    overload = Mock()
    if case != "missing_plugin":
        ops.eagle_split_norm_rope_concat_v2 = object() if case == "old_v2" else SimpleNamespace(s3_refiner=overload)
    monkeypatch.setattr(torch.ops, "mindiesd", ops)
    assert refiner._refiner_eagle_v2(_NpuTensor.device) is (overload if case == "default" else None)


@pytest.mark.cpu
@pytest.mark.parametrize("avatar", [False, True])
def test_refiner_video_and_local_audio_heads(monkeypatch, avatar):
    generator = torch.Generator().manual_seed(1195)
    video = torch.randn(5, 2, 3, 128, generator=generator, dtype=torch.bfloat16).as_subclass(_NpuTensor)
    audio = torch.randn(1, 3, 4, 3, 128, generator=generator, dtype=torch.bfloat16).as_subclass(_NpuTensor)
    video_rope, audio_rope = _phases(5, (32, 48, 48)), _phases(3, (32,))
    # Simulate rank 1 of two CP ranks. Video has already passed through all-to-all.
    local_audio = audio[0, :, 2:]
    assert not local_audio.is_contiguous()
    attention = SimpleNamespace(
        cp_group=None,
        heads=4,
        local_heads=2,
        head_start=2,
        head_dim=128,
        q_layernorm=_norm(1),
        k_layernorm=_norm(2),
        a_q_layernorm=_norm(3),
        a_k_layernorm=_norm(4),
        x_qkv=None,
        x_proj=None,
        project_qkv=lambda *_: video.unsqueeze(2),
        project_output=lambda x, *_: x,
        a_qkv=lambda x: x,
        a_proj=lambda x: x,
        attend=Mock(side_effect=lambda q, k, v: q.permute(2, 1, 0, 3)),
    )
    expected = [(video, video_rope, 1)]
    if avatar:
        expected.append((local_audio, audio_rope, 3))

    def overload(packed, qw, kw, cos, sin, widths):
        source, phases, gain = expected.pop(0)
        assert packed.is_contiguous() and torch.equal(packed, source)
        assert torch.equal(cos, phases.cos) and torch.equal(sin, phases.sin) and widths == list(phases.widths)
        assert torch.equal(qw, _norm(gain).weight) and torch.equal(kw, _norm(gain + 1).weight)
        return packed.transpose(0, 1).unsqueeze(0).unbind(-2)

    monkeypatch.setattr(refiner, "_refiner_eagle_v2", lambda _: overload)
    refiner.RefinerAttention.forward(attention, video, audio.flatten(2) if avatar else None, video_rope, audio_rope)
    assert not expected
    joint = torch.cat((video, local_audio)) if avatar else video
    for result, part in zip(attention.attend.call_args.args, joint.unbind(-2), strict=True):
        assert torch.equal(result, part.transpose(0, 1).unsqueeze(0))


@pytest.mark.cpu
@pytest.mark.parametrize(("batch", "widths"), [(1, (32,)), (2, (32, 48, 48)), (1, (128,))])
def test_refiner_fallback_keeps_fp32_until_rotation(monkeypatch, batch, widths):
    packed = torch.randn(batch, 2, 5, 3, 128, dtype=torch.bfloat16).as_subclass(_NpuTensor)
    phases = _phases(5, widths)
    q_norm, k_norm = _norm(1), _norm(2)
    lookup = Mock(return_value=None)
    rotate = Mock(side_effect=lambda x, *_args, **_kwargs: x + 1)
    monkeypatch.setattr(refiner, "_refiner_eagle_v2", lookup)
    monkeypatch.setattr(refiner, "apply_rotary", rotate)
    q, k, v = refiner._refiner_qkv(packed, q_norm, k_norm, phases)
    assert lookup.call_count == int(batch == 1 and widths == (32,))
    assert torch.equal(v, packed[..., 2, :])
    for i, (call, norm, result) in enumerate(zip(rotate.call_args_list, (q_norm, k_norm), (q, k), strict=True)):
        assert call.args[1] is phases and torch.equal(call.args[0], packed[..., i, :])
        assert call.kwargs["norm_weight"] is norm.weight
        assert call.kwargs["apply_norm"] and not call.kwargs["intermediate_cast"]
        assert call.kwargs["output_dtype"] == torch.bfloat16
        assert torch.equal(result, packed[..., i, :] + 1)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize(("tokens", "widths"), [(9216, (32, 48, 48)), (25, (32,)), (27, (32,))])
@torch.inference_mode()
def test_refiner_eagle_v2_matches_reference(monkeypatch, tokens, widths):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    device = torch.device("npu", 0)
    op = refiner._refiner_eagle_v2(device)
    if op is None:
        pytest.skip("Requires Ascend 950 and the MindIE-SD s3_refiner overload")

    generator = torch.Generator().manual_seed(1195)
    heads = 8 if len(widths) == 3 else 32
    packed = torch.randn(tokens, heads, 3, 128, generator=generator, dtype=torch.bfloat16).to(device)
    # On CP rank 1 the audio head band is a non-contiguous view of a replicated projection.
    local = packed if heads == 8 else packed[:, 8:16]
    qkv = local.transpose(0, 1).unsqueeze(0)
    qn, kn = (refiner.RMSNorm(128, dtype=torch.bfloat16).to(device) for _ in range(2))
    for norm in (qn, kn):
        norm.weight.copy_(torch.randn(128, generator=generator, dtype=torch.bfloat16).to(device))
    angles = torch.randn(tokens, sum(widths) // 2, generator=generator)
    phases = refiner.RotaryPhases(angles.cos().to(device), angles.sin().to(device), widths)
    monkeypatch.setattr(refiner, "_refiner_eagle_v2", lambda _: None)
    expected = refiner._refiner_qkv(qkv, qn, kn, phases)
    tracked = Mock(wraps=op)
    monkeypatch.setattr(refiner, "_refiner_eagle_v2", lambda _: tracked)
    actual = refiner._refiner_qkv(qkv, qn, kn, phases)
    tracked.assert_called_once()
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape
        assert torch.equal(a.cpu().contiguous().view(torch.int16), b.cpu().contiguous().view(torch.int16))
