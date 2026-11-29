# Copyright (c) 2026 NVIDIA CORPORATION. All rights reserved.

"""Hybrid model boundaries for the combined 1F1B schedule."""

from megatron.core.models.common.model_chunk_schedule_plan import TransformerModelChunkSchedulePlan
from megatron.core.models.gpt.fine_grained_callables import weak_method
from megatron.core.pipeline_parallel.utils import ScheduleNode
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.module import float16_to_fp32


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
        state.rotary_pos_emb = model._compute_rotary_pos_emb(
            state.position_ids, hidden_states, None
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
        output = model._project_language_output(
            hidden_states, self.chunk_state.labels, output_weight
        )
        return float16_to_fp32(output)


class HybridModelChunkSchedulePlan(TransformerModelChunkSchedulePlan):
    """Reuse the Transformer layer schedule with Hybrid model boundaries."""

    PRE_PROCESS_NODE_CLASS = HybridPreProcessNode
    POST_PROCESS_NODE_CLASS = HybridPostProcessNode

    def __init__(self, model, *args, **kwargs):
        config = model.config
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
