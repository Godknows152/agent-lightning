# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The concrete Engine implementation using PyTorch FullyShardedDataParallel (FSDP)
"""

import gc
import logging
import os
import warnings
from contextlib import nullcontext
from typing import Callable, ContextManager, Optional

import torch
import torch.distributed
from peft import LoraConfig, TaskType, get_peft_model
from tensordict import TensorDict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.api import FullStateDictConfig, ShardedStateDictConfig, StateDictType
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.trainer.config import CheckpointConfig
from verl.trainer.ppo.restoration_action_entropy import action_sequence_entropies
from verl.utils import tensordict_utils as tu
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    apply_fsdp2,
    collect_lora_params,
    fsdp2_clip_grad_norm_,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    merged_lora_context,
    normalize_peft_param_name,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
    replace_lora_wrapper,
)
from verl.utils.model import convert_weight_keys, extract_multi_modal_inputs
from verl.utils.metric import Metric
from verl.utils.py_functional import convert_to_regular_types
from verl.utils.restoration_profile import replay_timer
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import (
    gather_outputs_and_unpad,
    get_ulysses_sequence_parallel_group,
    set_ulysses_sequence_parallel_group,
    ulysses_pad,
    ulysses_pad_and_slice_inputs,
)
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import enable_full_determinism, postprocess_batch_func, prepare_micro_batches
from .utils import create_device_mesh, get_sharding_strategy

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()


def _decision_prediction_offsets(data: TensorDict, packed: bool) -> torch.Tensor:
    """Logit row predicting response token zero, with left padding removed."""
    offsets = data["input_ids"].offsets()
    prompt_width = data["prompts"].shape[1]
    response_lengths = data["attention_mask"][:, prompt_width:].sum(-1).long()
    base = offsets.diff() - response_lengths - 1
    return base + offsets[:-1] if packed else base


def _decision_coordinates(data, samples, positions, packed):
    if "restoration_logit_rows" in data:
        rows = data["restoration_logit_rows"][samples, positions]
        if (rows < 0).any():
            raise ValueError("Branch position points outside the generated answer")
        return torch.zeros_like(samples), rows
    rows = _decision_prediction_offsets(data, packed)[samples] + positions
    return (torch.zeros_like(samples) if packed else samples), rows


@torch.no_grad()
def _max_entropy_mentions(data: TensorDict, logits: torch.Tensor) -> torch.Tensor:
    """Choose one mention per turn by raw entropy over unique legal root tokens.

    Use only sparse legal-token logits (not a [mentions, vocabulary] copy).
    Sites are in text order; argmax breaks exact ties at the earliest valid site.
    An empty turn uses slot zero with its node mask still entirely false.
    """
    valid = data["decision_branch_found"][..., 0]
    if valid.size(-1) == 1:
        return valid.new_zeros(valid.shape[:2], dtype=torch.long)
    packed = tu.get_non_tensor_data(data=data, key="use_remove_padding", default=True)
    batch, turn, site = valid.nonzero(as_tuple=True)
    positions = data["decision_branch_response_index"][batch, turn, site, 0]
    sequences, rows = _decision_coordinates(data, batch, positions, packed)
    ids = data["decision_branch_candidate_token_ids"][batch, turn, site, 0].long()
    mask = data["decision_branch_candidate_mask"][batch, turn, site, 0].bool()
    values = logits[sequences[:, None], rows[:, None], ids]
    log_p = values.float().masked_fill(~mask, -torch.inf).log_softmax(-1)
    entropy = -(log_p.exp() * log_p.masked_fill(~mask, 0.0)).sum(-1)
    scores = entropy.new_full(valid.shape, -torch.inf)
    scores[batch, turn, site] = entropy
    return scores.argmax(-1)


def _build_decision_action_candidate_chunk(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    sequence_indices: torch.Tensor,
    action_token_ids: torch.Tensor,
    action_token_mask: torch.Tensor,
    flat_candidate_indices: list[int],
    *,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Build left-padded candidate branches ending at complete action strings."""

    num_actions = action_token_ids.shape[1]
    candidate_input_ids = []
    candidate_position_ids = []
    candidate_targets = []
    action_lengths = []
    sample_indices = []

    for flat_index in flat_candidate_indices:
        sample_index, action_index = divmod(flat_index, num_actions)
        prefix_length = int(sequence_indices[sample_index].item())
        sample_input_ids = input_ids[sample_index]
        sample_position_ids = position_ids[sample_index]
        if prefix_length < 1 or prefix_length > sample_input_ids.shape[-1]:
            raise RuntimeError(
                f"invalid decision prefix length {prefix_length} for sequence length {sample_input_ids.shape[-1]}"
            )

        token_count = int(action_token_mask[sample_index, action_index].sum().item())
        if token_count < 1:
            raise RuntimeError(f"decision action {action_index} has no tokens")
        target_ids = action_token_ids[sample_index, action_index, :token_count]

        prefix_ids = sample_input_ids[:prefix_length]
        prefix_positions = sample_position_ids[..., :prefix_length]
        position_delta = torch.arange(
            1,
            token_count + 1,
            dtype=prefix_positions.dtype,
            device=prefix_positions.device,
        )
        appended_positions = prefix_positions[..., -1:] + position_delta

        candidate_input_ids.append(torch.cat((prefix_ids, target_ids), dim=-1))
        candidate_position_ids.append(torch.cat((prefix_positions, appended_positions), dim=-1))
        candidate_targets.append(target_ids)
        action_lengths.append(token_count)
        sample_indices.append(sample_index)

    max_sequence_length = max(candidate.shape[-1] for candidate in candidate_input_ids)
    max_action_length = max(action_lengths)
    batch_size = len(candidate_input_ids)
    padded_input_ids = input_ids.values().new_full((batch_size, max_sequence_length), pad_token_id)
    attention_mask = torch.zeros(
        batch_size,
        max_sequence_length,
        dtype=torch.int32,
        device=padded_input_ids.device,
    )

    position_rank = candidate_position_ids[0].dim()
    if position_rank == 1:
        padded_position_ids = position_ids.values().new_zeros((batch_size, max_sequence_length))
    else:
        position_dims = candidate_position_ids[0].shape[:-1]
        padded_position_ids = position_ids.values().new_zeros((batch_size, *position_dims, max_sequence_length))
    padded_targets = action_token_ids.new_zeros((batch_size, max_action_length))

    for row, (candidate_ids, candidate_positions, target_ids) in enumerate(
        zip(candidate_input_ids, candidate_position_ids, candidate_targets, strict=True)
    ):
        sequence_length = candidate_ids.shape[-1]
        target_length = target_ids.shape[-1]
        padded_input_ids[row, -sequence_length:] = candidate_ids
        attention_mask[row, -sequence_length:] = 1
        padded_position_ids[row, ..., -sequence_length:] = candidate_positions
        padded_targets[row, :target_length] = target_ids

    if position_rank > 1:
        padded_position_ids = padded_position_ids.transpose(0, 1)
    return (
        padded_input_ids,
        attention_mask,
        padded_position_ids,
        padded_targets,
        action_lengths,
        sample_indices,
    )


def _cast_frozen_lora_model_to_dtype(
    module: torch.nn.Module,
    *,
    forward_only: bool,
    model_dtype: str | torch.dtype | None,
) -> None:
    """Align a frozen LoRA model with its configured dtype before FSDP wrapping."""
    if not forward_only:
        return

    from verl.utils.torch_dtypes import PrecisionType

    target_dtype = PrecisionType.to_dtype(model_dtype or torch.bfloat16)
    module.to(dtype=target_dtype)
    logger.info("Cast frozen LoRA model parameters to %s before FSDP wrapping.", target_dtype)


class FSDPEngine(BaseEngine):
    """
    Concrete Engine implementation using PyTorch FullyShardedDataParallel (FSDP).

    Supports model sharding, activation/optimizer offloading, LoRA, and sequence parallelism.
    """

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        """
        Initialize the FSDPEngine.

        Sets up distributed device meshes, LoRA, and offload policies based on config.

        Args:
            config: Configuration object with FSDP and model settings.
        """
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config

        self.mode = None

        self.rank = torch.distributed.get_rank()

        # Apply NPU patches for FSDP backend
        from .utils import apply_npu_fsdp_patches

        apply_npu_fsdp_patches()

        # build device mesh for Ulysses Sequence Parallel

        self.use_remove_padding = self.model_config.use_remove_padding

        self._init_device_mesh()

        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)

        # set FSDP offload params
        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload
        self._is_lora = self.model_config.lora_rank > 0

        # QAT (Quantization-Aware Training)
        self._qat_config = getattr(self.engine_config, "qat", None)
        self._qat_enabled = self._qat_config is not None and getattr(self._qat_config, "enable", False)
        if self._qat_enabled:
            logger.info(f"QAT enabled: mode={self._qat_config.mode}, group_size={self._qat_config.group_size}")

        if self.engine_config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.engine_config.use_torch_compile  #  use torch compile by default
            else entropy_from_logits
        )

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def is_mp_src_rank_with_outputs(self):
        if self.ulysses_device_mesh is not None:
            is_collect = self.ulysses_device_mesh["sp"].get_local_rank() == 0
        else:
            is_collect = True
        return is_collect

    def initialize(self):
        """
        Build the model, optimizer, and learning rate scheduler under FSDP.

        Applies device, dtype, and precision configurations, including mixed precision.
        Sets up checkpoint manager and FLOPs counter.
        """
        # This is used to import external_lib into the huggingface systems
        self._build_model_optimizer()

        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.module,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            processing_class=self.model_config.get_processor(),
            checkpoint_config=self.checkpoint_config,
            trust_remote_code=self.model_config.trust_remote_code,
        )

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)

    def _init_device_mesh(self):
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.engine_config.fsdp_size

        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)
        self.ulysses_device_mesh = None
        self.ulysses_parallel_group = None
        self.ulysses_sequence_parallel_size = self.engine_config.ulysses_sequence_parallel_size
        dp_size = self.get_data_parallel_size()
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(
                device_name, mesh_shape=(dp_size, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"]
            )
            self.ulysses_parallel_group = self.ulysses_device_mesh["sp"].get_group()

        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

    def _build_module(self):
        from verl.utils.model import get_hf_auto_model_class
        from verl.utils.torch_dtypes import PrecisionType

        torch_dtype = self.engine_config.model_dtype

        if torch_dtype is None:
            # if it is training, we force torch_dtype to fp32
            torch_dtype = torch.float32 if not self.engine_config.forward_only else torch.bfloat16

        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        init_context = get_init_weight_context_manager(
            use_meta_tensor=not self.model_config.hf_config.tie_word_embeddings, mesh=self.device_mesh
        )

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if self.model_config.model_type == "language_model":
                auto_class = get_hf_auto_model_class(hf_config=self.model_config.hf_config)

                module = auto_class.from_pretrained(
                    pretrained_model_name_or_path=self.model_config.local_path,
                    torch_dtype=torch_dtype,
                    config=self.model_config.hf_config,
                    trust_remote_code=self.model_config.trust_remote_code,
                )
            else:
                from verl.utils.model import load_valuehead_model

                assert self.model_config.model_type == "value_model", (
                    f"Unsupported model type: {self.model_config.model_type}"
                )
                self.model_config.hf_config.num_labels = 1
                self.model_config.hf_config.classifier_dropout = 0.0
                self.model_config.hf_config.hidden_dropout = "0"
                self.model_config.hf_config.summary_dropout_prob = 0.0
                module = load_valuehead_model(
                    local_path=self.model_config.local_path,
                    torch_dtype=torch_dtype,
                    model_config=self.model_config.hf_config,
                    trust_remote_code=self.model_config.trust_remote_code,
                )

            if os.getenv("VERL_REQUIRE_QWEN35_FAST") == "1" and module.config.model_type == "qwen3_5":
                from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

                blocks = [b for b in module.modules() if isinstance(b, q35.Qwen3_5GatedDeltaNet)]
                expected = module.config.text_config.layer_types.count("linear_attention")
                active = sum(
                    b.causal_conv1d_fn is not None
                    and b.chunk_gated_delta_rule is q35.chunk_gated_delta_rule
                    and b.causal_conv1d_fn is q35.causal_conv1d_fn
                    for b in blocks
                )
                if not q35.is_fast_path_available or not expected or active != len(blocks) or active != expected:
                    raise RuntimeError(f"Qwen3.5 fast linear attention required: {active}/{expected} layers active")
                print(f"Qwen3.5 FLA + causal-conv1d verified: {active}/{expected}, ref={self.engine_config.forward_only}")

            use_liger = self.model_config.use_liger
            # Apply Liger kernel; disable fused_linear_cross_entropy (conflicts with verl's forward patching)
            if use_liger:
                from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

                _apply_liger_kernel_to_instance(
                    model=module,
                    fused_linear_cross_entropy=False,
                    swiglu=True,
                )

            fused_kernel_options = self.model_config.fused_kernel_options
            fused_kernels_backend = (
                fused_kernel_options.get("impl_backend", None) if fused_kernel_options is not None else None
            )

            use_fused_kernels = self.model_config.use_fused_kernels
            apply_monkey_patch(
                model=module,
                use_remove_padding=self.use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_fused_kernels=use_fused_kernels,
                fused_kernels_backend=fused_kernels_backend,
            )

            # some parameters may not in torch_dtype
            module.to(torch_dtype)

            if self.model_config.enable_gradient_checkpointing:
                module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return module

    def _build_lora_module(self, module):
        module.enable_input_require_grads()

        lora_adapter_path = getattr(self.model_config, "lora_adapter_path", None)
        if lora_adapter_path is not None:
            from peft import PeftModel

            from verl.utils.fs import copy_to_local

            print(f"Loading pre-trained LoRA adapter to from: {lora_adapter_path}")
            # Copy adapter to local if needed
            local_adapter_path = copy_to_local(lora_adapter_path, use_shm=self.model_config.use_shm)
            is_trainable = not self.engine_config.forward_only
            peft_load_kwargs = {
                "is_trainable": is_trainable,
                # Keep trainable adapters in FP32 for optimizer stability. Frozen
                # references are explicitly aligned with model_dtype below.
                "autocast_adapter_dtype": is_trainable,
            }

            if os.environ.get("OLD_VERL_SHOW_KNOWN_WARNINGS") == "1":
                module = PeftModel.from_pretrained(module, local_adapter_path, **peft_load_kwargs)
            else:
                # PEFT loads the adapter correctly, but torch reports one no-op
                # copy for every LoRA tensor while the base model is still meta-initialized.
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r".*copying from a non-meta parameter in the checkpoint to a meta parameter.*",
                        category=UserWarning,
                        module=r"torch\.nn\.modules\.module",
                    )
                    module = PeftModel.from_pretrained(module, local_adapter_path, **peft_load_kwargs)
            peft_config = module.peft_config["default"]
            # Ensure task_type is TaskType enum, not string
            if isinstance(peft_config.task_type, str):
                peft_config.task_type = TaskType.CAUSAL_LM
        else:
            # Convert config to regular Python types before creating PEFT model
            lora_config = {
                "task_type": TaskType.CAUSAL_LM,
                "r": self.model_config.lora_rank,
                "lora_alpha": self.model_config.lora_alpha,
                "target_modules": convert_to_regular_types(self.model_config.target_modules),
                "target_parameters": convert_to_regular_types(self.model_config.target_parameters),
                "exclude_modules": convert_to_regular_types(self.model_config.exclude_modules),
                "bias": "none",
                "inference_mode": self.engine_config.forward_only,
            }
            module = get_peft_model(module, LoraConfig(**lora_config))

        _cast_frozen_lora_model_to_dtype(
            module,
            forward_only=self.engine_config.forward_only,
            model_dtype=self.engine_config.model_dtype,
        )
        return module

    def _build_fsdp_module(self, module):
        # TODO(ziheng): need to improve
        from torch.distributed.fsdp import CPUOffload, MixedPrecision

        from verl.utils.torch_dtypes import PrecisionType

        mixed_precision_config = self.engine_config.mixed_precision
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(
            module=module,
            config=self.engine_config.wrap_policy,
            is_lora=self.model_config.lora_rank > 0,
        )

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # Note: We force turn off CPUOffload because it causes incorrect results when using grad accumulation
        if self.engine_config.strategy == "fsdp":
            # cpu_offload:
            # - actor: None
            # - critic: None
            # - ref: CPUOffload(offload_params=True)

            # Opt in to moving whole reference shards at eval boundaries when
            # native FSDP offload fails to pin CPU shards during lazy init.
            # We force turn off CPUOffload for actor because it causes incorrect results when using grad accumulation
            cpu_offload = None
            if self.engine_config.forward_only:
                if os.getenv("VERL_FSDP_MANUAL_REF_OFFLOAD") == "1":
                    self._is_offload_param = True
                    logger.warning("Using manual FSDP reference offload at eval boundaries")
                else:
                    cpu_offload = CPUOffload(offload_params=True)
                    self._is_offload_param = False
                self._is_offload_optimizer = False

            module = FSDP(
                module,
                param_init_fn=init_fn,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_device_id(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                device_mesh=self.device_mesh,
                forward_prefetch=self.engine_config.forward_prefetch,
                use_orig_params=self.engine_config.use_orig_params,
                cpu_offload=cpu_offload,
            )
        elif self.engine_config.strategy == "fsdp2":
            # - actor: offload_policy
            # - critic: offload_policy
            # - ref: CPUOffloadPolicy(pin_memory=True)
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(
                param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True
            )
            offload_policy = None
            if self.engine_config.offload_policy or self.engine_config.forward_only:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": self.engine_config.reshard_after_forward,
            }
            full_state = module.state_dict()
            apply_fsdp2(module, fsdp_kwargs, self.engine_config)
            fsdp2_load_full_state_dict(module, full_state, fsdp_mesh, offload_policy)
        else:
            raise NotImplementedError(f"Unknown strategy {self.engine_config.strategy}")

        if self.model_config.enable_activation_offload:
            enable_gradient_checkpointing = self.model_config.enable_gradient_checkpointing
            enable_activation_offloading(module, self.engine_config.strategy, enable_gradient_checkpointing)

        if torch.distributed.get_world_size() == 1 and fsdp_version(module) == 1:
            FSDP.set_state_dict_type(
                module,
                state_dict_type=StateDictType.FULL_STATE_DICT,
                state_dict_config=FullStateDictConfig(),
            )
        elif fsdp_version(module) == 1:
            FSDP.set_state_dict_type(
                module,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )

        return module

    def _build_optimizer(self, module):
        from verl.workers.config.optimizer import build_optimizer

        optimizer = build_optimizer(module.parameters(), self.optimizer_config)

        return optimizer

    def _build_lr_scheduler(self, optimizer):
        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        optim_config = self.optimizer_config

        total_steps = optim_config.total_training_steps
        num_warmup_steps = optim_config.lr_warmup_steps
        lr_scheduler_type = optim_config.lr_scheduler_type
        min_lr_ratio = optim_config.min_lr_ratio
        num_cycles = optim_config.num_cycles
        zero_indexed_step = optim_config.zero_indexed_step
        if num_warmup_steps <= 0:
            num_warmup_steps_ratio = optim_config.lr_warmup_steps_ratio
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        if self.rank == 0:
            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        if lr_scheduler_type == "constant":
            lr_scheduler = get_constant_schedule_with_warmup(optimizer=optimizer, num_warmup_steps=num_warmup_steps)
        elif lr_scheduler_type == "cosine":
            lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
                num_cycles=num_cycles,
                zero_indexed_step=zero_indexed_step,
            )
        else:
            raise NotImplementedError(f"LR scheduler type {lr_scheduler_type} is not supported")
        return lr_scheduler

    def _apply_qat(self, module):
        """Apply QAT transformations to the model before FSDP wrapping."""
        from verl.utils.qat.core import apply_qat, enable_qat_fuse

        module = apply_qat(
            module,
            {
                "enable": self._qat_config.enable,
                "mode": self._qat_config.mode,
                "group_size": self._qat_config.group_size,
                "ignore_patterns": list(self._qat_config.ignore_patterns),
                "activation_observer": self._qat_config.activation_observer,
            },
        )
        enable_qat_fuse(module)

        if self._qat_config.mode == "w4a4":
            self._restore_w4a4_input_scales(module, self.model_config.local_path)

        return module

    def _restore_w4a4_input_scales(self, model, model_path):
        """Restore input_global_scale and input_amax from checkpoint for W4A4 mode."""
        import glob

        from safetensors import safe_open

        safetensor_files = glob.glob(f"{model_path}/model*.safetensors")
        loaded_count = 0

        for sf_path in safetensor_files:
            with safe_open(sf_path, framework="pt") as f:
                for key in f.keys():
                    if "input_global_scale" in key:
                        module_path = key.replace(".input_global_scale", "")
                        amax_key = f"{module_path}.input_amax"

                        module = model
                        for part in module_path.split("."):
                            module = module[int(part)] if part.isdigit() else getattr(module, part)

                        scale_val = f.get_tensor(key)
                        val = scale_val.item() if scale_val.numel() == 1 else scale_val.max().item()
                        module.input_global_scale.fill_(val)

                        amax_val = f.get_tensor(amax_key)
                        amax = amax_val.item() if amax_val.numel() == 1 else amax_val.max().item()
                        module.input_amax.fill_(amax)
                        loaded_count += 1

        logger.info(f"[QAT W4A4] Restored {loaded_count} input_global_scale/input_amax from {model_path}")

    def _build_model_optimizer(self):
        from verl.utils.model import print_model_size

        # Load base model with specified configuration and dtype
        module = self._build_module()
        # Apply LoRA adapters if low-rank adaptation is enabled
        if self._is_lora:
            module = self._build_lora_module(module)

        # Apply QAT before FSDP wrapping (training only)
        if self._qat_enabled and not self.engine_config.forward_only:
            module = self._apply_qat(module)

        # Synchronize all distributed processes before proceeding
        torch.distributed.barrier()
        if self.rank == 0:
            print_model_size(module)
        log_gpu_memory_usage("After init model from HF AutoModel", logger=logger)

        # Wrap model with FSDP for distributed training (sharding, mixed precision, etc.)
        log_gpu_memory_usage("Before FSDP", logger=None)
        module = self._build_fsdp_module(module)
        log_gpu_memory_usage("After FSDP", logger=None)

        if not self.engine_config.forward_only:
            # Initialize optimizer with model parameters and config settings
            optimizer = self._build_optimizer(module)
            # Create learning rate scheduler with warmup and decay settings
            lr_scheduler = self._build_lr_scheduler(optimizer)
        else:
            optimizer = None
            lr_scheduler = None

        self.module = module
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def train_mode(self, **kwargs):
        """
        Return a context manager that switches to training mode with FSDP-specific handling.

        Includes parameter and optimizer offload entry/exit.
        """
        return EngineTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        """
        Return a context manager that switches to evaluation mode with FSDP-specific handling.

        Includes activation offload entry/exit.
        """
        return EngineEvalModeCtx(self, **kwargs)

    def get_data_parallel_rank(self):
        if self.ulysses_device_mesh is not None:
            return self.ulysses_device_mesh["dp"].get_local_rank()
        else:
            return torch.distributed.get_rank()

    def get_data_parallel_size(self):
        return torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size

    def get_data_parallel_group(self):
        if self.ulysses_device_mesh is not None:
            return self.ulysses_device_mesh.get_group(mesh_dim="dp")
        else:
            return torch.distributed.group.WORLD

    def get_model_parallel_group(self):
        raise NotImplementedError

    def get_context_parallel_group(self):
        raise NotImplementedError

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> list[TensorDict]:
        # note that the global_batch_size should include data on all the dp
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)

        # compute num_tokens in global batch for loss normalization
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        torch.distributed.all_reduce(
            batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
        )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        if "decision_point_mask" in data:
            batch_num_decision_points = data["decision_point_mask"].sum().to(get_device_id())
            torch.distributed.all_reduce(
                batch_num_decision_points, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
            )
            tu.assign_non_tensor(data, batch_num_decision_points=int(batch_num_decision_points.item()))
        if "decision_branch_found" in data and "decision_action_token_ids" not in data:
            branch_found = data["decision_branch_found"]
            batch_num_branch_trajectories = branch_found.flatten(1).any(dim=1).sum().to(get_device_id())
            torch.distributed.all_reduce(
                batch_num_branch_trajectories,
                op=torch.distributed.ReduceOp.SUM,
                group=self.get_data_parallel_group(),
            )
            tu.assign_non_tensor(data, batch_num_branch_trajectories=int(batch_num_branch_trajectories.item()))
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        if "restoration_turn_contexts" in data:
            prefix = "VERL_REPLAY_INFER" if forward_only else "VERL_REPLAY_ACTOR"
            token_limit = int(os.getenv(f"{prefix}_TOKENS", "0"))
            if token_limit:
                from .restoration_buckets import run_buckets

                target_limit = int(os.getenv(f"{prefix}_TARGETS", str(token_limit)))
                result = run_buckets(self, data, loss_function, forward_only, token_limit, target_limit, get_device_id())
                return postprocess_batch_func(output_lst=[result], indices=None, data=data)

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        output_lst = []

        ctx = torch.no_grad() if forward_only else nullcontext()

        for micro_batch in micro_batches:
            with ctx:
                loss, meta_info = self.forward_step(micro_batch, loss_function=loss_function, forward_only=forward_only)

                if not forward_only and not meta_info.pop("_loss_already_backwarded", False):
                    with replay_timer("model_backward"):
                        loss.backward()

            output_lst.append(meta_info)

        # postprocess and return
        return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        raise NotImplementedError("forward_step must be implemented in subclass")

    def optimizer_zero_grad(self):
        """
        Zero gradients and enforce FSDP grad-clipping logic.
        """
        self.optimizer.zero_grad()

    def optimizer_step(self):
        """
        Clip gradients, skip update if non-finite, and step optimizer.

        Returns:
            grad_norm (float): Norm of gradients before clipping.
        """
        with replay_timer("optimizer"):
            assert self.optimizer_config.clip_grad is not None

            if isinstance(self.module, FSDP):
                grad_norm = self.module.clip_grad_norm_(self.optimizer_config.clip_grad)
            elif isinstance(self.module, FSDPModule):
                grad_norm = fsdp2_clip_grad_norm_(self.module.parameters(), max_norm=self.optimizer_config.clip_grad)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.module.parameters(), max_norm=self.optimizer_config.clip_grad
                )

            if isinstance(grad_norm, DTensor):
                grad_norm = grad_norm.full_tensor()

            # if grad_norm is not finite, skip the update
            if not torch.isfinite(grad_norm):
                print(f"WARN: grad_norm is not finite: {grad_norm}")
                self.optimizer.zero_grad()
            else:
                self.optimizer.step()

        if self._qat_enabled:
            from verl.utils.qat.core import invalidate_all_scales

            invalidate_all_scales(self.module)

        return grad_norm.item()

    def lr_scheduler_step(self):
        """
        Advance FSDP scheduler and return updated learning rate.
        """
        self.lr_scheduler.step()
        lr = self.lr_scheduler.get_last_lr()[0]  # only return the first group
        return lr

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """
        Move FSDP model and/or optimizer to CPU or GPU with offload support.
        Note that this function executes irrespective of offload config. It serves as manual control
        """
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        if self.engine_config.forward_only and not self._is_offload_param:
            # Native FSDP offload owns device placement.
            return

        device_name = get_device_name()

        assert device in (device_name, "cpu")
        if device == device_name:
            with replay_timer("fsdp_load"):
                if model:
                    load_fsdp_model_to_gpu(self.module)
                if optimizer and self.optimizer is not None:
                    load_fsdp_optimizer(self.optimizer, device)
                gc.collect()
        elif device == "cpu":
            with replay_timer("fsdp_offload"):
                if model:
                    offload_fsdp_model_to_cpu(self.module)
                if optimizer and self.optimizer is not None:
                    offload_fsdp_optimizer(self.optimizer)
        else:
            raise ValueError(f"Invalid device type: {device}")

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        """
        Save FSDP checkpoint, handling parameter offload as needed.
        """
        origin_module_device = next(self.module.parameters()).device.type
        if self._is_offload_param or origin_module_device == "cpu":
            load_fsdp_model_to_gpu(self.module)

        self.checkpoint_manager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        """
        Load FSDP checkpoint, restoring parameters and optimizer state.
        """
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.module)

        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.optimizer)

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        log_gpu_memory_usage("Before load_fsdp_model_to_gpu", logger=logger)

        load_fsdp_model_to_gpu(self.module)

        log_gpu_memory_usage("After load_fsdp_model_to_gpu", logger=logger)

        peft_config = None
        merge_lora = self.model_config.lora.get("merge", False)

        peft_model = getattr(self.module, "_fsdp_wrapped_module", self.module)
        if hasattr(peft_model, "peft_config"):  # LoRA
            if not merge_lora:
                peft_config = peft_model.peft_config.get("default", None)
                params = collect_lora_params(
                    module=self.module,
                    layered_summon=layered_summon,
                    base_sync_done=base_sync_done,
                )
                if not base_sync_done:
                    params = {replace_lora_wrapper(k, peft_config): v for k, v in params.items()}
            else:  # merge lora
                with merged_lora_context(self.module, backup_adapters=True):
                    params = self.module.state_dict()
                    params = normalize_peft_param_name(params)
        else:
            params = self.module.state_dict()

        params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))

        log_gpu_memory_usage("Before offload_fsdp_model_to_cpu", logger=logger)
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)
        log_gpu_memory_usage("After offload_fsdp_model_to_cpu", logger=logger)

        if peft_config is not None and base_sync_done:
            per_tensor_param = params.items()
        else:
            device = get_device_id()  # used when fsdp2 set cpu_offload_policy
            # TODO: cast fp32 to bf16 to reduce weight sync overhead, need more fine-grained control, e.g MoE gate
            per_tensor_param = (
                (
                    name,
                    (
                        param.to(device, non_blocking=True).full_tensor().to(torch.bfloat16, non_blocking=True)
                        if isinstance(param, DTensor)
                        else param
                    ),
                )
                for name, param in params.items()
            )

        if self._qat_enabled:
            from verl.utils.qat.quantizer import QATQuantizer
            from verl.utils.torch_dtypes import PrecisionType

            mixed_precision_config = self.engine_config.mixed_precision
            if mixed_precision_config is not None:
                param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            else:
                param_dtype = torch.bfloat16

            quantizer = QATQuantizer(
                mode=self._qat_config.mode,
                group_size=self._qat_config.group_size,
                ignore_patterns=list(self._qat_config.ignore_patterns),
                device=torch.device(get_device_id()),
                param_dtype=param_dtype,
            )
            per_tensor_param = quantizer.quantize_with_fusion(
                per_tensor_param,
                target_device=torch.device("cpu"),
            )

        peft_config_dict = peft_config.to_dict() if peft_config is not None else None
        return per_tensor_param, peft_config_dict

    def disable_adapter(self) -> ContextManager:
        return self.module.disable_adapter()


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: FSDPEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, FSDPEngine)
        super().__enter__()
        self.prev_sp_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(self.engine.ulysses_parallel_group)
        self.engine.module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, FSDPEngine)
        set_ulysses_sequence_parallel_group(self.prev_sp_group)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.engine.engine_config.fsdp_size > 1:
            if fsdp_version(self.engine.module) == 1:
                self.engine.module._handle.reshard(True)
            elif fsdp_version(self.engine.module) == 2:
                self.engine.module.reshard()

        super().__exit__(exc_type, exc_value, traceback)


class EngineTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: FSDPEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, FSDPEngine)
        super().__enter__()
        self.prev_sp_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(self.engine.ulysses_parallel_group)
        self.engine.module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, FSDPEngine)
        set_ulysses_sequence_parallel_group(self.prev_sp_group)
        self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


@EngineRegistry.register(model_type="language_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu"])
class FSDPEngineWithLMHead(FSDPEngine):
    def prepare_model_inputs(self, micro_batch: TensorDict):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        temperature = micro_batch["temperature"]
        temperature_item = temperature
        if use_fused_kernels:
            assert not isinstance(temperature, torch.Tensor), (
                "use_fused_kernels does not support per sample temperature yet"
            )
        assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not supported"

        multi_modal_inputs = extract_multi_modal_inputs(micro_batch.get("multi_modal_inputs", []))
        input_ids = micro_batch["input_ids"]
        position_ids = micro_batch["position_ids"]

        if not isinstance(temperature, torch.Tensor):
            temperature = torch.tensor([temperature] * input_ids.shape[0], device=input_ids.device)

        temperature = temperature.to(torch.float32)
        assert temperature.shape[0] == input_ids.shape[0]

        # args used to get outputs
        output_args = {}

        if use_remove_padding:
            # support per sample temperature
            # temperature (bsz,)
            # input_ids (bsz, j1)
            temperature_rmpad = verl_F.expand_as_nested(temperature, input_ids).values()  # (total_nnz,)
            temperature_rmpad = temperature_rmpad.unsqueeze(0)  # (1, total_nnz)

            if pad_mode == DatasetPadMode.NO_PADDING:
                input_ids_rmpad = input_ids.values().unsqueeze(0)  # (1, total_nnz)
                if position_ids.dim() == 3:
                    position_ids_rmpad = position_ids.values().unsqueeze(1)  # (4, 1, total_nnz)
                else:
                    position_ids_rmpad = position_ids.values().unsqueeze(0)  # (1, total_nnz)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

            # for compute the log_prob
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

            # pad and slice the inputs if sp > 1
            if self.use_ulysses_sp:
                is_vlm_model = hasattr(getattr(self.module, "module", self.module).config, "vision_config")
                if is_vlm_model:
                    # vlm model's inputs will be sliced after embedding
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )
                else:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                        skip_position_ids_rmpad=True if self.__class__.__name__ == "VeOmniEngineWithLMHead" else False,
                    )
                input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad_rolled,
                    position_ids_rmpad=None,
                    sp_size=self.ulysses_sequence_parallel_size,
                )

                temperature_rmpad, _, _ = ulysses_pad_and_slice_inputs(
                    temperature_rmpad, position_ids_rmpad=None, sp_size=self.ulysses_sequence_parallel_size, pad_value=1
                )

                output_args["pad_size"] = pad_size

            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)
            temperature_rmpad = temperature_rmpad.squeeze(0)
            output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
            output_args["temperature_rmpad"] = temperature_rmpad

            # only pass input_ids and position_ids to enable flash_attn_varlen

            model_inputs = {
                "input_ids": input_ids_rmpad,
                "attention_mask": None,
                "position_ids": position_ids_rmpad,
            }

        else:
            if pad_mode == DatasetPadMode.NO_PADDING:
                input_ids = micro_batch["input_ids"]
                position_ids = micro_batch["position_ids"]
                loss_mask = micro_batch["loss_mask"]

                pad_token_id = tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0)
                batch_size = micro_batch.batch_size[0]
                seq_len_effective = input_ids.offsets().diff()
                max_seq_len = max(seq_len_effective)

                input_ids_rmpad_rolled = torch.roll(input_ids.values(), shifts=-1, dims=0)
                output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
                # we store the per sample temperature
                output_args["temperature"] = temperature

                input_ids = torch.nested.to_padded_tensor(
                    input_ids, padding=pad_token_id, output_size=(batch_size, max_seq_len)
                )

                if position_ids.dim() == 3:
                    position_ids = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, 4, max_seq_len)
                    ).transpose(0, 1)  # (4, batch_size, max_seq_len)
                else:
                    position_ids = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, max_seq_len)
                    )

                attention_mask_list = [torch.ones_like(t, dtype=torch.int32) for t in loss_mask]
                attention_mask = torch.nested.as_nested_tensor(attention_mask_list, layout=torch.jagged)
                attention_mask = torch.nested.to_padded_tensor(
                    attention_mask, padding=0, output_size=(batch_size, max_seq_len)
                )

                model_inputs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                }

            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        extra_args = {}
        if use_fused_kernels:
            extra_args["temperature"] = temperature_item
            extra_args["return_dict"] = True

        model_inputs.update(multi_modal_inputs)
        model_inputs.update(extra_args)

        return model_inputs, output_args

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict, logits_processor_func):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        calculate_entropy = tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False)
        calculate_decision_branch_entropy = "decision_branch_candidate_token_ids" in micro_batch
        distillation_use_topk = tu.get_non_tensor_data(data=micro_batch, key="distillation_use_topk", default=False)

        model_output = {}

        input_ids = micro_batch["input_ids"]

        if use_remove_padding:
            input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
            temperature_rmpad = output_args["temperature_rmpad"]

            if use_fused_kernels:
                # temperature is singleton
                log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)
            else:
                logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                logits_rmpad.div_(temperature_rmpad.clamp(min=1e-8).unsqueeze(-1).to(logits_rmpad.dtype))

                # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                inplace_backward = True
                if calculate_entropy or calculate_decision_branch_entropy:
                    inplace_backward = False
                log_probs = logprobs_from_logits(
                    logits=logits_rmpad,
                    labels=input_ids_rmpad_rolled,
                    inplace_backward=inplace_backward,
                )

                # compute entropy
                if calculate_entropy:
                    if not self.engine_config.entropy_checkpointing:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                    else:
                        entropy_rmpad = torch.utils.checkpoint.checkpoint(
                            self.compute_entropy_from_logits, logits_rmpad
                        )

                # logits_processor_func return tensors with shape (1, total_nnz/sp_size)
                if distillation_use_topk:
                    outputs = logits_processor_func(student_logits=logits_rmpad.unsqueeze(0), data=micro_batch)
                    cu_seqlens = input_ids.offsets()
                    for k, v in outputs.items():
                        v = v.squeeze(0)
                        assert v.shape == log_probs.shape, f"log_probs shape: {log_probs.shape}, {k} shape: {v.shape}"
                        if self.use_ulysses_sp:
                            pad_size = output_args["pad_size"]
                            v = gather_outputs_and_unpad(v, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                        model_output[k] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)

            # gather log_prob if sp > 1
            if self.use_ulysses_sp:
                pad_size = output_args["pad_size"]

                # gather and unpad for the ulysses sp
                log_probs = gather_outputs_and_unpad(
                    log_probs,
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=pad_size,
                )
                if calculate_entropy:
                    entropy_rmpad = gather_outputs_and_unpad(
                        entropy_rmpad,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                # (bsz, j1), for each sample, is the length of each sample: [real_prompt length + real_response length]
                log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                if calculate_entropy:
                    entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        else:  # not using rmpad and no ulysses sp
            response_length = tu.get_non_tensor_data(data=micro_batch, key="max_response_length", default=1024)
            if use_fused_kernels:
                log_probs = output.log_probs[:, -response_length - 1 : -1]
                entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:
                logits = output.logits  # (bsz, response_length, vocab_size)
                temperature = output_args["temperature"]  # (bsz,)
                temperature = temperature.unsqueeze(-1).unsqueeze(-1)
                logits.div_(temperature.clamp(min=1e-8).to(logits.dtype))

                if calculate_entropy:
                    if not self.engine_config.entropy_checkpointing:
                        entropy = verl_F.entropy_from_logits(logits)
                    else:
                        entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

                if pad_mode == DatasetPadMode.NO_PADDING:
                    cu_seqlens = input_ids.offsets()
                    seq_lengths = cu_seqlens.diff()
                    starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                    logits = torch.nested.narrow(logits, 1, starts, seq_lengths, layout=torch.jagged)
                    logits_rmpad = torch.cat([t for t in logits.unbind()])
                    input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=not (calculate_entropy or calculate_decision_branch_entropy),
                    )
                    # (bsz, j1), for each sample, length of each sample: [real_prompt_length + real_response_length]
                    log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                    if calculate_entropy:
                        entropy = torch.nested.narrow(entropy, 1, starts, seq_lengths, layout=torch.jagged)
                        entropy_rmpad = torch.cat([t for t in entropy.unbind()])
                        entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
                else:
                    raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        model_output["log_probs"] = log_probs
        if calculate_entropy:
            model_output["entropy"] = entropy

        return model_output

    def _compute_decision_branch_entropies(
        self,
        micro_batch: TensorDict,
        model_logits: torch.Tensor,
        standard_log_probs: torch.Tensor,
        *,
        grad_output: dict | None = None,
        replay_labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute differentiable legal-token entropy at sampled trie branches."""

        if self.use_ulysses_sp:
            raise NotImplementedError("decision branch entropy does not support Ulysses sequence parallelism")
        if tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False):
            raise NotImplementedError("decision branch entropy does not support fused model outputs")
        winners = _max_entropy_mentions(micro_batch, model_logits)
        samples = torch.arange(winners.size(0), device=winners.device)[:, None]
        turns = torch.arange(winners.size(1), device=winners.device)[None, :]
        chosen = (samples, turns, winners)
        response_indices = micro_batch["decision_branch_response_index"][chosen]
        candidate_ids = micro_batch["decision_branch_candidate_token_ids"][chosen].long()
        candidate_mask = micro_batch["decision_branch_candidate_mask"][chosen].bool()
        found = micro_batch["decision_branch_found"][chosen].bool()
        batch_size, max_turns, max_nodes = found.shape
        zero = standard_log_probs.values().sum() * 0.0
        output_shape = (batch_size, max_turns, max_nodes)
        empty = zero.expand(output_shape)
        if grad_output is not None:
            # One winner per turn; disjoint turns sum cleanly across replay buckets.
            grad_output["branch_logit_moments"] = zero.detach().new_zeros((*output_shape, 3), dtype=torch.float32)
            grad_output["branch_logit_positions"] = response_indices.masked_fill(~found, 0).long()
        if not found.any():
            return empty, empty.clone(), empty.clone(), found

        sample_indices, turn_indices, node_indices = found.nonzero(as_tuple=True)
        selected_response_indices = response_indices[sample_indices, turn_indices, node_indices]
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        sequences, prediction_indices = _decision_coordinates(
            micro_batch, sample_indices, selected_response_indices, use_remove_padding
        )
        branch_logits = model_logits[sequences, prediction_indices]

        selected_candidate_ids = candidate_ids[sample_indices, turn_indices, node_indices]
        selected_candidate_mask = candidate_mask[sample_indices, turn_indices, node_indices]
        candidate_logits = branch_logits.gather(dim=-1, index=selected_candidate_ids)
        candidate_logits = candidate_logits.float().masked_fill(~selected_candidate_mask, -torch.inf)
        log_normalizer = torch.logsumexp(candidate_logits, dim=-1, keepdim=True)
        probabilities = torch.exp(candidate_logits - log_normalizer).masked_fill(~selected_candidate_mask, 0.0)
        log_probabilities = torch.where(selected_candidate_mask, candidate_logits - log_normalizer, 0.0)
        raw_entropy = -(probabilities * log_probabilities).sum(dim=-1)
        candidate_counts = selected_candidate_mask.sum(dim=-1).clamp(min=2)
        normalized_entropy = raw_entropy / candidate_counts.float().log()
        legal_mass = (log_normalizer.squeeze(-1) - torch.logsumexp(branch_logits.float(), dim=-1)).exp()
        if grad_output is not None:
            from verl.workers.utils.branch_grad import logit_moments

            if replay_labels is None:
                raise ValueError("Decision gradient diagnostics require compact restoration replay labels")
            grad_output["branch_logit_moments"][found] = logit_moments(
                probabilities, log_probabilities, raw_entropy, candidate_counts, legal_mass,
                selected_candidate_ids, selected_candidate_mask, replay_labels[prediction_indices],
            )

        def scatter(values: torch.Tensor) -> torch.Tensor:
            return empty.clone().index_put((sample_indices, turn_indices, node_indices), values)

        return scatter(raw_entropy), scatter(normalized_entropy), scatter(legal_mass), found

    def _compute_decision_action_entropies(
        self,
        micro_batch: TensorDict,
        standard_log_probs: torch.Tensor,
        model_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-force all legal action strings and keep their entropy differentiable."""

        if self.use_ulysses_sp:
            raise NotImplementedError("decision action-sequence entropy does not support Ulysses sequence parallelism")
        if tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False):
            raise NotImplementedError("decision action-sequence entropy does not support fused model outputs")

        input_ids = micro_batch["input_ids"]
        position_ids = micro_batch["position_ids"]
        sequence_indices = micro_batch["decision_point_sequence_index"]
        action_token_ids = micro_batch["decision_action_token_ids"]
        action_token_mask = micro_batch["decision_action_token_mask"]
        found = micro_batch["decision_action_found"].to(torch.float32)
        if action_token_ids.ndim == 4:
            if model_logits is None:
                raise ValueError("current Actor logits required for full-action mention selection")
            winners = _max_entropy_mentions(micro_batch, model_logits)[:, 0]
            samples = torch.arange(winners.size(0), device=winners.device)
            sequence_indices = sequence_indices[samples, winners]
            action_token_ids = action_token_ids[samples, winners]
            action_token_mask = action_token_mask[samples, winners]
        batch_size, num_actions, _ = action_token_ids.shape
        if num_actions < 2:
            raise RuntimeError(f"expected at least two legal decision actions, got {num_actions}")

        global_decision_count = tu.get_non_tensor_data(
            data=micro_batch,
            key="batch_num_decision_points",
            default=None,
        )
        if global_decision_count is None:
            raise ValueError("batch_num_decision_points is required for decision action-sequence entropy")
        if global_decision_count == 0:
            zero = standard_log_probs.values().sum() * 0.0
            raw_entropy = zero.repeat(batch_size)
            normalized_entropy = zero.repeat(batch_size)
        else:
            candidate_micro_batch_size = int(
                tu.get_non_tensor_data(
                    data=micro_batch,
                    key="decision_point_entropy_candidate_micro_batch_size",
                    default=2,
                )
            )
            if candidate_micro_batch_size < 1:
                raise ValueError("decision_point_entropy_candidate_micro_batch_size must be positive")

            pad_token_id = int(tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0))
            multi_modal_inputs = micro_batch.get("multi_modal_inputs", [])
            temperature = micro_batch["temperature"]
            sequence_scores = []
            total_candidates = batch_size * num_actions
            for chunk_start in range(0, total_candidates, candidate_micro_batch_size):
                flat_candidate_indices = list(
                    range(chunk_start, min(chunk_start + candidate_micro_batch_size, total_candidates))
                )
                (
                    candidate_input_ids,
                    candidate_attention_mask,
                    candidate_position_ids,
                    candidate_targets,
                    action_lengths,
                    sample_indices,
                ) = _build_decision_action_candidate_chunk(
                    input_ids,
                    position_ids,
                    sequence_indices,
                    action_token_ids,
                    action_token_mask,
                    flat_candidate_indices,
                    pad_token_id=pad_token_id,
                )

                candidate_model_inputs = {
                    "input_ids": candidate_input_ids,
                    "attention_mask": candidate_attention_mask,
                    "position_ids": candidate_position_ids,
                }
                candidate_model_inputs.update(extract_multi_modal_inputs(multi_modal_inputs, indices=sample_indices))
                logits_to_keep = max(action_lengths) + 1
                candidate_output = self.module(
                    **candidate_model_inputs,
                    use_cache=False,
                    logits_to_keep=logits_to_keep,
                )
                candidate_logits = candidate_output.logits
                if candidate_logits.shape[1] != logits_to_keep:
                    raise RuntimeError(
                        f"expected {logits_to_keep} candidate logit positions, got {candidate_logits.shape[1]}"
                    )

                if isinstance(temperature, torch.Tensor):
                    candidate_temperatures = temperature[sample_indices].to(torch.float32)
                else:
                    candidate_temperatures = torch.full(
                        (len(sample_indices),),
                        float(temperature),
                        dtype=torch.float32,
                        device=candidate_logits.device,
                    )
                if (candidate_temperatures <= 0).any():
                    raise ValueError("temperature must be positive for decision action-sequence entropy")

                for row, action_length in enumerate(action_lengths):
                    prediction_start = logits_to_keep - action_length - 1
                    prediction_end = logits_to_keep - 1
                    action_logits = candidate_logits[row, prediction_start:prediction_end].float()
                    action_logits = action_logits / candidate_temperatures[row]
                    action_log_probs = torch.nn.functional.log_softmax(action_logits, dim=-1)
                    target_ids = candidate_targets[row, :action_length].long()
                    token_log_probs = action_log_probs.gather(1, target_ids.unsqueeze(1)).squeeze(1)
                    sequence_scores.append(token_log_probs.sum())

            sequence_score_tensor = torch.stack(sequence_scores).reshape(batch_size, num_actions)
            raw_entropy, normalized_entropy = action_sequence_entropies(sequence_score_tensor)
            raw_entropy = raw_entropy * found
            normalized_entropy = normalized_entropy * found

        offsets = torch.arange(batch_size + 1, dtype=torch.int64, device=raw_entropy.device)
        return (
            torch.nested.nested_tensor_from_jagged(raw_entropy, offsets),
            torch.nested.nested_tensor_from_jagged(normalized_entropy, offsets),
        )

    def _forward_turn_context_chunks(self, micro_batch: TensorDict, loss_function, forward_only):
        """Run ALFWorld replay in bounded turn chunks and accumulate gradients eagerly.

        Every data-parallel rank must execute the same number of FSDP forwards
        and backwards.  ALFWorld trajectories have rank-local context lengths,
        so their local chunk counts may differ.  Missing local chunks therefore
        run a differentiable zero-loss placeholder using the final valid chunk.
        """

        from .turn_context import chunk_response_mask, iter_turn_context_chunks, restore_trajectory_outputs

        if any(
            key in micro_batch
            for key in (
                "decision_action_token_ids",
                "decision_point_mask",
            )
        ):
            raise ValueError("Turn-context chunking does not support decision-level entropy metadata")

        chunk_tokens = tu.get_non_tensor_data(micro_batch, "turn_context_chunk_tokens", None)
        chunks = iter_turn_context_chunks(micro_batch, chunk_tokens)
        local_chunk_count = len(chunks)
        chunk_count = torch.tensor(local_chunk_count, dtype=torch.int64, device=get_device_id())
        torch.distributed.all_reduce(
            chunk_count,
            op=torch.distributed.ReduceOp.MAX,
            group=self.get_data_parallel_group(),
        )
        max_chunk_count = int(chunk_count.item())
        if max_chunk_count < 1:
            raise RuntimeError("ALFWorld turn-context replay produced no chunks")

        combined_values: dict[str, torch.Tensor] = {}
        original_offsets = micro_batch["input_ids"].offsets()
        total_loss = 0.0
        aggregated_metrics: dict[str, Metric] = {}

        for chunk_index in range(max_chunk_count):
            has_local_chunk = chunk_index < local_chunk_count
            if has_local_chunk:
                forward_batch, replay_source, replay_target = chunks[chunk_index]
            else:
                # Reuse a valid local input only to preserve FSDP's collective
                # schedule.  Its output is excluded from replay and metrics.
                forward_batch, _, _ = chunks[-1]

            model_inputs, output_args = self.prepare_model_inputs(micro_batch=forward_batch)
            with torch.autocast(device_type=get_device_name(), dtype=torch.bfloat16):
                raw_output = self.module(
                    **model_inputs,
                    use_cache=False,
                )

                if has_local_chunk:
                    model_output = self.prepare_model_outputs(
                        output=raw_output,
                        output_args=output_args,
                        micro_batch=forward_batch,
                        logits_processor_func=loss_function,
                    )

            if has_local_chunk:
                restored_output = restore_trajectory_outputs(
                    model_output,
                    micro_batch,
                    replay_source,
                    replay_target,
                )
                if loss_function is not None:
                    chunk_data = micro_batch.clone()
                    chunk_data["response_mask"] = chunk_response_mask(micro_batch, replay_target)
                    loss, metrics = loss_function(
                        model_output=restored_output,
                        data=chunk_data,
                        dp_group=self.get_data_parallel_group(),
                    )
                    total_loss += float(loss.detach().item())
                    for key, value in metrics.items():
                        if isinstance(value, Metric):
                            aggregated_metrics.setdefault(key, Metric(aggregation=value.aggregation)).extend(value)
                        else:
                            # Keep compatibility with custom loss functions returning raw scalars.
                            aggregated_metrics.setdefault(key, Metric(aggregation="mean")).append(value)

                if forward_only:
                    for key, value in restored_output.items():
                        if not isinstance(value, torch.Tensor) or not value.is_nested:
                            raise ValueError(f"Unsupported turn-context output: {key}")
                        flat = value.values().detach()
                        if key not in combined_values:
                            combined_values[key] = torch.zeros(
                                (micro_batch["input_ids"].values().numel(), *flat.shape[1:]),
                                dtype=flat.dtype,
                                device=flat.device,
                            )
                        combined_values[key] += flat
            elif not forward_only:
                # Fused Qwen PPO heads may return log_probs instead of logits.
                # The placeholder output is never used for metrics or replay;
                # it only keeps the FSDP collective and autograd schedules
                # identical on ranks with fewer local chunks.
                placeholder_tensor = None
                for output_key in ("logits", "log_probs"):
                    candidate = getattr(raw_output, output_key, None)
                    if isinstance(candidate, torch.Tensor):
                        placeholder_tensor = candidate
                        break
                if placeholder_tensor is None and isinstance(raw_output, dict):
                    for output_key in ("logits", "log_probs"):
                        candidate = raw_output.get(output_key)
                        if isinstance(candidate, torch.Tensor):
                            placeholder_tensor = candidate
                            break
                if not isinstance(placeholder_tensor, torch.Tensor):
                    raise RuntimeError(
                        "FSDP placeholder replay forward did not return differentiable logits or log_probs"
                    )
                placeholder_values = (
                    placeholder_tensor.values() if placeholder_tensor.is_nested else placeholder_tensor
                )
                loss = placeholder_values.sum() * 0.0

            if not forward_only:
                # Only the final *global* chunk may synchronize gradients.
                # This remains valid when the final chunk is a placeholder.
                backward_context = (
                    nullcontext() if chunk_index == max_chunk_count - 1 else self.module.no_sync()
                )
                with backward_context:
                    loss.backward()

            if has_local_chunk:
                del model_output, restored_output
            del raw_output, model_inputs, output_args

        combined_output = {
            key: torch.nested.nested_tensor_from_jagged(value, original_offsets)
            for key, value in combined_values.items()
        }
        return (
            torch.tensor(total_loss if loss_function is not None else 1.0, device=get_device_name()),
            {
                "model_output": combined_output,
                "loss": total_loss,
                "metrics": aggregated_metrics,
                "_loss_already_backwarded": not forward_only,
            },
        )

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only, restoration_chunk=None):
        device_name = get_device_name()
        with replay_timer("replay_prepare"):
            micro_batch = micro_batch.to(get_device_id())
            restoration = None
            if "restoration_turn_contexts" in micro_batch:
                from .restoration_replay import prepare_restoration_replay

                if self.use_ulysses_sp or "alfworld_turn_contexts" in micro_batch:
                    raise ValueError("Restoration replay requires independent rows and sequence parallel size 1")
                restoration = prepare_restoration_replay(micro_batch, restoration_chunk)
                micro_batch["restoration_logit_rows"] = restoration.rows
                if restoration_chunk is not None and "decision_branch_found" in micro_batch:
                    # Matched turns are compacted: use response coordinates, not raw turn ordinals.
                    found = micro_batch["decision_branch_found"]
                    positions = micro_batch["decision_branch_response_index"]
                    rows = restoration.rows.gather(1, positions.flatten(1)).view_as(found)
                    here = found & rows.ge(0)
                    members = here.flatten(2).any(-1)
                    if not torch.equal(here, found & members[..., None, None]):
                        raise ValueError("A matched action turn was split across replay buckets")
                    micro_batch["restoration_turn_counts"] = found.flatten(2).any(-1).sum(-1)
                    micro_batch["decision_branch_found"] = here
        replay_contexts = "alfworld_turn_contexts" in micro_batch
        if replay_contexts and tu.get_non_tensor_data(micro_batch, "turn_context_chunk_tokens", None):
            return self._forward_turn_context_chunks(micro_batch, loss_function, forward_only)
        forward_batch = micro_batch
        if replay_contexts:
            from .turn_context import expand_turn_contexts, restore_trajectory_outputs

            if self.use_ulysses_sp:
                raise ValueError("ALFWorld turn-context replay requires sequence parallel size 1")
            forward_batch, replay_source, replay_target = expand_turn_contexts(micro_batch)
        if restoration is not None:
            model_inputs = restoration.model_inputs
        else:
            model_inputs, output_args = self.prepare_model_inputs(micro_batch=forward_batch)

        with torch.autocast(device_type=device_name, dtype=torch.bfloat16):
            with replay_timer("model_forward"):
                raw_output = self.module(
                    **model_inputs,
                    use_cache=False,
                )  # prevent model thinks we are generating

            if restoration is not None:
                with replay_timer("log_prob_entropy"):
                    logits = raw_output.logits.squeeze(0)
                    if logits.ndim != 2 or logits.size(0) != restoration.labels.numel():
                        raise ValueError("Expected one compact Qwen3.5 prediction per generated token")
                    logits = logits / restoration.temperature[:, None].clamp(min=1e-8).to(logits.dtype)
                    decision_logits = logits.unsqueeze(0)
                    logp = logprobs_from_logits(logits=logits, labels=restoration.labels, inplace_backward=False)
                    model_output = {"log_probs": restoration.restore(logp, micro_batch)}
                    if tu.get_non_tensor_data(micro_batch, "calculate_entropy", False):
                        if self.engine_config.entropy_checkpointing and not forward_only:
                            entropy = torch.utils.checkpoint.checkpoint(
                                verl_F.entropy_from_logits, logits, use_reentrant=False
                            )
                        else:
                            entropy = verl_F.entropy_from_logits(logits)
                        model_output["entropy"] = restoration.restore(entropy, micro_batch)
            else:
                model_output = self.prepare_model_outputs(
                    output=raw_output, output_args=output_args, micro_batch=forward_batch,
                    logits_processor_func=loss_function,
                )
                decision_logits = getattr(raw_output, "logits", None)
            if replay_contexts:
                model_output = restore_trajectory_outputs(model_output, micro_batch, replay_source, replay_target)
            if "decision_action_token_ids" in micro_batch:
                raw_action_entropy, normalized_action_entropy = self._compute_decision_action_entropies(
                    micro_batch,
                    model_output["log_probs"],
                    decision_logits,
                )
                model_output["decision_action_sequence_entropy"] = raw_action_entropy
                model_output["decision_action_normalized_entropy"] = normalized_action_entropy
            elif "decision_branch_candidate_token_ids" in micro_batch:
                with replay_timer("branch_entropy"):
                    monitor = tu.get_non_tensor_data(micro_batch, "decision_branch_grad_monitor", False)
                    branch_entropy, normalized_branch_entropy, branch_legal_mass, selected = (
                        self._compute_decision_branch_entropies(
                            micro_batch, decision_logits, model_output["log_probs"],
                            grad_output=model_output if monitor else None,
                            replay_labels=restoration.labels if restoration is not None else None,
                        )
                    )
                model_output["decision_branch_selected"] = selected
                model_output["decision_branch_entropy"] = branch_entropy
                model_output["decision_branch_entropy_normalized"] = normalized_branch_entropy
                model_output["decision_branch_legal_mass"] = branch_legal_mass

            if restoration_chunk is not None:
                return None, {"model_output": model_output}
            if loss_function is not None:
                with replay_timer("loss"):
                    loss, metrics = loss_function(
                        model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
                    )
            else:
                assert forward_only, "forward_only must be True when loss_function is None"
                loss = torch.tensor(1.0, device=device_name)
                metrics = {}

            output = {
                "model_output": model_output,
                "loss": loss.detach().item(),
                "metrics": metrics,
            }

            return loss, output


@EngineRegistry.register(model_type="value_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu"])
class FSDPEngineWithValueHead(FSDPEngineWithLMHead):
    """
    The only difference between critic and actor is how the raw model output is processed
    """

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict, logits_processor_func):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)

        input_ids = micro_batch["input_ids"]
        if use_remove_padding:
            if hasattr(self.module, "v_head"):
                # For trl.AutoModelForCausalLMWithValueHead
                values_rmpad = output[2].squeeze(0)
            else:
                values_rmpad = output.logits
                values_rmpad = values_rmpad.squeeze(0)  # (total_nnz, 1)
                # critic model arch is like Qwen3ForTokenClassfication and num_labels=1
                # so we squeeze the last dimension here to get the value for each token
                values_rmpad = values_rmpad.squeeze(-1)

            # gather output if sp > 1
            if self.use_ulysses_sp:
                pad_size = output_args["pad_size"]
                values_rmpad = gather_outputs_and_unpad(values_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                # (bsz, j1), for each sample, is the length of each sample: [real_prompt length + real_response length]
                values = torch.nested.nested_tensor_from_jagged(values_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        else:
            if hasattr(self.module, "v_head"):
                # For trl.AutoModelForCausalLMWithValueHead
                values = output[2]
            else:
                values = output.logits.squeeze(-1)

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                seq_lengths = cu_seqlens.diff()
                starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                values = torch.nested.narrow(values, 1, starts, seq_lengths, layout=torch.jagged)
                values_rmpad = torch.cat([t for t in values.unbind()])
                # (bsz, j1), for each sample, length of each sample: [real_prompt_length + real_response_length]
                values = torch.nested.nested_tensor_from_jagged(values_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        return {"values": values}
