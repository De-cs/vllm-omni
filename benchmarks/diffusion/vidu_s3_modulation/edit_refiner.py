# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in Editing Refiner experiment, with a fixed positions tuple.

Enter install() before timing or profiling and pass the same positions to
forward_with_positions(). Audit the actual local shape before benchmarking.
Only the paired modulation sites are replaced for the lifetime of the context.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.distributed as dist
import vector_exact
from check_exact import check
from refiner_fusion import expected_calls, fused_stack, selector_split
from vector_rows import run_refiner_pair

from vllm_omni.diffusion.models.vidu_s3 import dense_refiner as ref


@contextmanager
def install(model, *, positions, audit=True):
    """Yield one record per forward. split always counts local tokens using table 0."""
    if model.task != "editing" or len(model.vidu_blocks) != 24 or model.gemm_backend != "int8":
        raise ValueError("Expected a 24-layer INT8 Editing Refiner")
    for block in model.vidu_blocks:
        table = block.x_modulation
        if table.shape != (2, 4, 4096) or table.dtype != torch.float32:
            raise ValueError("Unexpected Editing Refiner modulation table")
    selector, video_rope, audio_rope = positions
    if audio_rope is not None:
        raise ValueError("Editing Refiner must not carry audio positions")
    group = model.cp_group
    counts = ref.sequence_counts(video_rope.cos.shape[0], group)
    rank = dist.get_rank(group) if group is not None else 0
    start, rows = sum(counts[:rank]), counts[rank]
    if rows < 64 or not vector_exact._verified_build(torch.npu.current_device()):
        raise ValueError("Expected full-width video rows on the tested A5 build")

    # A scalar directly selects one FP32 vector. A tensor uses a prefix of
    # table 0 followed by table 1. Read it only once, outside the timed path.
    boundary = selector_split(selector, rows)
    ids = None if boundary is None else selector
    split = boundary if boundary is not None else (rows if selector == 0 else 0)
    expected = expected_calls(24, audio=False, cross=True)
    records = []

    def forward(state, audio_ref, positions):
        if (
            audio_ref is not None
            or positions[0] is not selector
            or positions[1] is not video_rope
            or positions[2] is not None
        ):
            raise ValueError("Pass the same Editing positions used to install the experiment")
        batch, _, frames, height, width = state.shape
        if batch != 1 or frames not in (1, 2) or frames * height * width != sum(counts):
            raise ValueError("Expected one new frame with at most one history frame")
        if split != min(rows, max(0, (frames - 1) * height * width - start)):
            raise ValueError("Editing selector must select table 1 for the new frame only")

        # Match the checkpoint's forward_with_positions around the 24 blocks.
        video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(model.dtype)
        video = model.patch_embed(ref.split_sequence(video, group).transpose(0, 1))
        if video.shape != (1, rows, 4096):
            raise ValueError(f"Unexpected video activation {video.shape}")
        calls = Counter()

        def pair(residual, update, gate, scale, local_split):
            # Both spans use the video reduction, including a suffix whose
            # length alone might otherwise suggest a short audio reduction.
            u, m = run_refiner_pair(vector_exact.compile_op, residual[0], update[0], gate, scale, split=local_split)
            actual = u[None], m[None]
            if audit:
                native = ref.refiner_affine(update, gate, residual, selector=ids)
                try:
                    check(actual, (native, ref.refiner_affine(native, scale, selector=ids)))
                except AssertionError as exc:
                    raise AssertionError(f"Editing pair failed: rows={rows} split={split} calls={dict(calls)}") from exc
            # Always propagate the candidate outputs, even during the audit.
            return actual

        velocity = fused_stack(
            model,
            video,
            None,
            selector,
            video_rope,
            None,
            affine=ref.refiner_affine,
            split=boundary,
            cross=True,
            pair=pair,
            calls=calls,
        )
        if calls != expected:
            raise AssertionError(f"Unexpected Editing Refiner pair counts: {calls}")
        velocity = ref.gather_sequence(velocity.transpose(0, 1), counts, group)
        result = velocity.reshape(frames, height, width, batch, -1).permute(3, 4, 0, 1, 2).float()
        records.append(dict(rows=rows, split=split, intra=calls["video_intra"], cross=calls["video_cross"]))
        return result

    with patch.object(model, "forward_with_positions", forward):
        yield records
