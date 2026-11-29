# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""TE CUDA Graph inputs for Qwen3.5's batch-dependent rotary embeddings."""

import torch

from megatron.core.transformer.transformer_layer import TransformerLayer


class Qwen35GraphAttentionLayer(TransformerLayer):
    """Provide the rotary tensor for TE capture and check it before replay."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rotary_input_spec = None

    def _forward_attention(
        self,
        hidden_states,
        /,
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        *args,
        **kwargs,
    ):
        if isinstance(rotary_pos_emb, torch.Tensor):
            spec = (tuple(rotary_pos_emb.shape), rotary_pos_emb.dtype, rotary_pos_emb.device)
            if self._rotary_input_spec is not None and self._rotary_input_spec != spec:
                raise RuntimeError("mRoPE input layout changed. Recapture the TE CUDA graph.")
            self._rotary_input_spec = spec
        return super()._forward_attention(
            hidden_states, attention_mask, context, context_mask, rotary_pos_emb, *args, **kwargs
        )

    def get_layer_static_inputs(self, seq_length, micro_batch_size):
        """Add a rotary capture buffer with the actual warmed-up tensor layout."""
        static_inputs = super().get_layer_static_inputs(seq_length, micro_batch_size)
        if self._rotary_input_spec is None:
            raise RuntimeError(
                "Qwen3.5 mRoPE capture requires an eager attention warmup. "
                "Set CUDA graph warmup steps above zero or exclude attention from capture."
            )
        shape, dtype, device = self._rotary_input_spec
        static_inputs["rotary_pos_emb"] = torch.zeros(shape, dtype=dtype, device=device)
        return static_inputs

    def _get_te_cuda_graph_replay_args(self, hidden_states, **kwargs):
        if self._rotary_input_spec is not None:
            rotary = kwargs.get("rotary_pos_emb")
            if (
                not isinstance(rotary, torch.Tensor)
                or (tuple(rotary.shape), rotary.dtype, rotary.device) != self._rotary_input_spec
            ):
                raise RuntimeError("mRoPE replay input differs from the captured tensor layout.")
        return super()._get_te_cuda_graph_replay_args(hidden_states, **kwargs)
