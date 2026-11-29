# Copyright (c) 2026 NVIDIA CORPORATION. All rights reserved.

"""Qwen3.5 text-only boundaries for the combined 1F1B schedule."""

from dataclasses import fields, replace

from megatron.core.models.common.model_chunk_schedule_plan import TransformerModelChunkSchedulePlan
from megatron.core.models.gpt.fine_grained_callables import weak_method
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.pipeline_parallel.utils import ScheduleNode
from megatron.core.tensor_observation import observe_tensor
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import float16_to_fp32
from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules
from megatron.core.utils import make_viewless_tensor


class _ScheduledIdentity(IdentityOp):
    """A weightless attention or MLP slot in the combined schedule."""

    def backward_dw(self):
        """Leave deferred gradient computation empty for this weightless slot."""


class _ScheduledHybridStack(HybridStack):
    """Expose the final normalization boundary to the layer scheduler."""

    def postprocess_for_layer_schedule(self, hidden_states, *, return_mhc_multistream=False):
        """Normalize the final scheduled states and return a viewless tensor."""
        if self.post_process and self.post_layer_norm:
            hidden_states = self.final_norm(hidden_states)
        hidden_states = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )
        return (hidden_states, None) if return_mhc_multistream else hidden_states


def get_ep_overlap_stack_spec(stack_spec):
    """Select scheduled implementations without changing the shared Hybrid spec."""
    submodules = stack_spec.submodules
    overrides = {}
    for field in fields(submodules):
        layer = getattr(submodules, field.name)
        layer_submodules = getattr(layer, "submodules", None)
        if not isinstance(layer_submodules, TransformerLayerSubmodules):
            continue
        weightless_slots = {
            name: _ScheduledIdentity
            for name in ("self_attention", "mlp")
            if getattr(layer_submodules, name) is IdentityOp
        }
        if weightless_slots:
            overrides[field.name] = replace(
                layer, submodules=replace(layer_submodules, **weightless_slots)
            )
    return replace(
        stack_spec, module=_ScheduledHybridStack, submodules=replace(submodules, **overrides)
    )


class HybridPreProcessNode(ScheduleNode):
    """Prepare embeddings and rotary frequencies on the scheduled compute stream."""

    def __init__(self, model, chunk_state, event, stream):
        super().__init__(weak_method(self.forward_impl), stream, event, name="pre_process")
        self.model = model
        self.chunk_state = chunk_state

    def forward_impl(self):
        state = self.chunk_state
        model = self.model
        hidden_states = model.embedding(input_ids=state.input_ids, position_ids=state.position_ids)
        config = model.config
        use_raw_freqs = (
            config.apply_rope_fusion
            and not config.rotary_interleaved
            and not config.fused_single_qkv_rope
            and model._fused_mrope_available
        )
        state.rotary_pos_emb = model.rotary_pos_emb(
            state.position_ids, model.mrope_section, return_raw_freqs=use_raw_freqs
        )
        state.rotary_pos_cos = None
        state.rotary_pos_sin = None
        state.sequence_len_offset = None
        return hidden_states


class HybridPostProcessNode(ScheduleNode):
    """Project the scheduled decoder's normalized states into logits or loss."""

    def __init__(self, model, chunk_state, event, stream):
        super().__init__(weak_method(self.forward_impl), stream, event, name="post_process")
        self.model = model
        self.chunk_state = chunk_state

    def forward_impl(self, hidden_states):
        model = self.model
        if not model.decoder.layers:
            hidden_states = model.decoder.postprocess_for_layer_schedule(hidden_states)
        output_weight = (
            model.shared_embedding_or_output_weight()
            if model.share_embeddings_and_output_weights
            else None
        )
        labels = self.chunk_state.labels
        config = model.config
        if config.cross_entropy_loss_fusion and config.cross_entropy_fusion_impl == "linear":
            loss = model.output_layer(
                model._scale_fused_cross_entropy_input(hidden_states),
                weight=output_weight,
                output_cross_entropy_loss=True,
                labels=labels,
            )
        else:
            logits, _ = model.output_layer(hidden_states, weight=output_weight)
            logits = model._scale_logits(logits)
            observe_tensor(
                model.output_layer,
                "output_logits",
                "output_logits",
                logits,
                tp_shard_dim=None if model.output_layer.gather_output else -1,
                sequence_dim=0,
                batch_dim=1,
            )
            loss = model.compute_language_model_loss(labels, logits)
        return float16_to_fp32(loss)


class Qwen35OverlapSchedulePlan(TransformerModelChunkSchedulePlan):
    """Reuse the Transformer layer schedule with Hybrid model boundaries."""

    PRE_PROCESS_NODE_CLASS = HybridPreProcessNode
    POST_PROCESS_NODE_CLASS = HybridPostProcessNode

    def __init__(self, model, *args, **kwargs):
        config = model.config
        if not isinstance(model.decoder, _ScheduledHybridStack):
            raise ValueError("Qwen3.5 EP overlap must be enabled when the model is built")
        if (
            not model.training
            or not model.pre_process
            or not model.post_process
            or config.tensor_model_parallel_size != 1
            or config.context_parallel_size != 1
            or config.pipeline_model_parallel_size != 1
        ):
            raise ValueError("Hybrid EP overlap requires training with TP=CP=PP=1")

        supported_graph_modules = {
            CudaGraphModule.attn,
            CudaGraphModule.moe_router,
            CudaGraphModule.moe_preprocess,
        }
        graph_supported = config.cuda_graph_impl == "none" or (
            config.cuda_graph_impl == "transformer_engine"
            and bool(config.cuda_graph_modules)
            and set(config.cuda_graph_modules) <= supported_graph_modules
        )
        unsupported = {
            "non-mRoPE attention": model.position_embedding_type != "mrope"
            or config.multi_latent_attention,
            "MTP": config.mtp_num_layers,
            "CUDA Graph outside attention and MoE preprocessing": not graph_supported,
            "recompute": config.recompute_granularity,
            "activation offload": config.fine_grained_activation_offloading,
            "paged stash": config.moe_paged_stash,
            "FP8/FP4": config.fp8 or config.fp4,
            "hyper connections": config.enable_hyper_connections,
            "attention residuals": config.enable_attention_residuals,
            "hash routing": config.moe_num_hash_layers,
            "custom layers": model._has_custom_layers,
            "deferred embedding gradients": config.defer_embedding_wgrad_compute,
        }
        if enabled := [name for name, value in unsupported.items() if value]:
            raise ValueError(f"Hybrid EP overlap does not support {', '.join(enabled)}")

        super().__init__(model, *args, **kwargs)
