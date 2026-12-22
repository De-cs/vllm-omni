# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build a real Vidu S3 request and run one paired benchmark in each worker."""

import json
import os
from pathlib import Path

import torch
import torch_npu
from vllm.config import set_current_vllm_config

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_world_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.models.vidu_s3 import dense_backbone, moe_backbone
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline, build_payload
from vllm_omni.diffusion.models.vidu_s3.weights import ViduS3Checkpoint
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform


def config(pro, world, task):
    parallel = dict(tensor_parallel_size=world) if pro else dict(ulysses_degree=world, sequence_parallel_size=world)
    variant = task + ("-pro" if pro else "-mini")
    precision = dict(backbone_precision="bf16", refiner_precision="int8")
    model = os.environ["VIDU_MODEL"]
    if task == "avatar":
        precision_config = dict(avatar_cuda_graph=False)
    else:
        precision_config = {}
    od = OmniDiffusionConfig.from_kwargs(
        model=model,
        model_class_name="ViduS3Pipeline",
        task_type=task,
        dtype="bfloat16",
        enforce_eager=True,
        step_execution=False,
        model_config=dict(model_variant=variant, **precision_config, **precision),
        parallel_config=DiffusionParallelConfig(**parallel),
    )
    ckpt = ViduS3Checkpoint.from_snapshot(Path(model), variant, validate=True, **precision)
    return od, parallel, ckpt


def avatar_payload(group, cache):
    sampling = OmniDiffusionSamplingParams(
        num_frames=25,
        seed=42,
        extra_args={
            "image_path": os.environ["VIDU_PORTRAIT"],
            "audio_path": os.environ["VIDU_AUDIO"],
            "backbone_resolution": "512",
        },
    )
    request = OmniDiffusionRequest(
        prompt="The person looks toward the camera and speaks naturally with small head movements.",
        sampling_params=sampling,
        request_id="vidu-probe",
    )
    return group.broadcast_object(
        build_payload(DiffusionRequestBatch(requests=[request]), "avatar", cache=cache)
        if group.rank_in_group == 0
        else None,
        src=0,
    )


def editing_payload(group, cache):
    sampling = OmniDiffusionSamplingParams(
        num_frames=9,
        seed=42,
        extra_args={
            "video_path": os.environ["VIDU_VIDEO"],
            "reference_image_paths": [os.environ["VIDU_PORTRAIT"]],
            "backbone_resolution": "512",
        },
    )
    request = OmniDiffusionRequest(
        prompt="Use the reference portrait for the speaker and keep the motion of the source video.",
        sampling_params=sampling,
        request_id="edit-step",
    )
    return group.broadcast_object(
        build_payload(DiffusionRequestBatch(requests=[request]), "editing", cache=cache)
        if group.rank_in_group == 0
        else None,
        src=0,
    )


def run_step(rank, world, mode):
    print(
        f"BUILD rank={rank} kind={mode} resolution=512 torch={torch.__version__} "
        f"npu={torch_npu.__version__} source={moe_backbone.__file__}",
        flush=True,
    )
    pro = world == 4
    task = "avatar" if mode.startswith("avatar_") else "editing"
    if mode == "avatar_pro":
        from profile_av_step import evaluate
    elif mode == "avatar_mini":
        from profile_mini import evaluate
    else:
        from profile_edit_step import evaluate
    port = os.environ.get("MASTER_PORT", "29537")
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=port, RANK=str(rank), LOCAL_RANK=str(rank))
    torch.npu.set_device(rank)
    if torch.ones(4096, device=f"npu:{rank}").square().sum().item() != 4096:
        raise RuntimeError("A5 preflight failed")
    dev = torch.device("npu", rank)
    if "950" not in torch.npu.get_device_name(rank):
        raise RuntimeError("Expected A5")
    od, parallel, checkpoint = config(pro, world, task)
    if not pro:
        # The snapshot defaults to INT8 even when the explicit checkpoint is BF16.
        # Select the exported backend before constructing a Mini backbone.
        cfg = json.loads((checkpoint.backbone / "config.json").read_text())
        if cfg["gemm_backend"] != "bf16":
            raise ValueError("Expected BF16 Mini checkpoint")
        dense_backbone.ViduS3DenseBackbone.DEFAULT_GEMM_BACKEND = cfg["gemm_backend"]
    vcfg = create_diffusion_vllm_config(dev, od)
    current_omni_platform.init_diffusion_worker_vllm_config(vcfg)
    with set_forward_context(vllm_config=vcfg, omni_diffusion_config=od), set_current_vllm_config(vcfg):
        init_distributed_environment(
            world_size=world, rank=rank, distributed_init_method=f"tcp://127.0.0.1:{port}", local_rank=rank
        )
        initialize_model_parallel(**parallel)
        try:
            group = get_world_group()
            pipe = ViduS3Pipeline(od_config=od)
            pipe.checkpoint = checkpoint
            pipe.ensure_loaded()
            with torch.inference_mode():
                # Use the pipeline's media cache when building conditions, as in forward().
                payload_for = avatar_payload if task == "avatar" else editing_payload
                evaluate(pipe, payload_for(group, pipe.conditioning), group, pro)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
