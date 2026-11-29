# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Qwen3.5-VL multimodal model for standalone FSDP + EP training.

Composes a Megatron-native Qwen3.5 vision encoder with a ``HybridModel``
language decoder using MRoPE and hybrid GatedDeltaNet / full-attention
layers.
"""

from typing import Optional

from torch import Tensor

from examples.multimodal_dev.models.base import MultimodalModel
from examples.multimodal_dev.models.qwen35_vl.configuration import (
    QWEN35_VL_IMAGE_TOKEN_ID,
    QWEN35_VL_VIDEO_TOKEN_ID,
    QWEN35_VL_VISION_START_TOKEN_ID,
    QWEN35_VL_VOCAB_SIZE,
    ROTARY_BASE,
    ROTARY_PERCENT,
    VISION_KWARGS,
)
from examples.multimodal_dev.models.qwen35_vl.mrope import get_rope_index
from examples.multimodal_dev.models.qwen35_vl.specs import get_qwen35_vl_vision_spec
from examples.multimodal_dev.models.qwen35_vl.vision_encoder import Qwen35VLVisionEncoder
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig


class Qwen35VLModel(MultimodalModel):
    """Qwen3.5-VL multimodal model.

    Args:
        language_config: ``TransformerConfig`` for the language decoder.
        hybrid_stack_spec: ``ModuleSpec`` defining HybridModel layer families.
        hybrid_layer_pattern: Ordered HybridModel decoder and MTP layer pattern.
        vision_config: ``TransformerConfig`` for the vision encoder.
        vision_spec: ``ModuleSpec`` for vision encoder layers.
        vocab_size: Vocabulary size.
        max_sequence_length: Maximum sequence length.
        image_token_id: Token ID for image placeholders.
        spatial_merge_size: Vision encoder spatial merge factor.
        position_embedding_type: Decoder position embedding type. Qwen3.5-VL
            only supports ``mrope``; the argument exists so the constructed
            model and the parsed CLI args describe the same decoder.
        parallel_output: Keep outputs split across TP.
        share_embeddings_and_output_weights: Tie embeddings.
        pre_process: First PP stage flag — build the embedding and the
            vision encoder here.
        post_process: Last PP stage flag — build the output layer and
            compute loss here.
        vp_stage: Virtual pipeline stage index, or ``None`` when VPP is
            disabled (selects the non-VPP ``is_pipeline_*_stage`` path).
    """

    def __init__(
        self,
        language_config: TransformerConfig,
        hybrid_stack_spec: ModuleSpec,
        hybrid_layer_pattern: str,
        vision_config: TransformerConfig,
        vision_spec: ModuleSpec = None,
        vocab_size: int = QWEN35_VL_VOCAB_SIZE,
        max_sequence_length: int = 262144,
        image_token_id: int = QWEN35_VL_IMAGE_TOKEN_ID,
        video_token_id: int = QWEN35_VL_VIDEO_TOKEN_ID,
        vision_start_token_id: int = QWEN35_VL_VISION_START_TOKEN_ID,
        spatial_merge_size: int = 2,
        position_embedding_type: str = "mrope",
        parallel_output: bool = True,
        share_embeddings_and_output_weights: bool = False,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: Optional[int] = None,
        enable_vision_cp: bool = False,
        disable_vision_encoder: bool = False,
    ):
        if position_embedding_type != "mrope":
            raise ValueError(
                "Qwen3.5-VL requires --position-embedding-type mrope, but got "
                f"'{position_embedding_type}'. The decoder applies 3D MRoPE, so any "
                "other setting would make the parsed args and checkpoint metadata "
                "describe a different model than the one being trained."
            )

        if vision_spec is None:
            vision_spec = get_qwen35_vl_vision_spec()

        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.spatial_merge_size = spatial_merge_size

        # Vision encoder lives on the first PP stage only.
        if pre_process and not disable_vision_encoder:
            vkw = dict(VISION_KWARGS)
            vkw["spatial_merge_size"] = spatial_merge_size
            vkw["out_hidden_size"] = language_config.hidden_size

            vision_encoder = Qwen35VLVisionEncoder(
                config=vision_config,
                transformer_layer_spec=vision_spec,
                in_channels=vkw["in_channels"],
                patch_size=vkw["patch_size"],
                temporal_patch_size=vkw["temporal_patch_size"],
                spatial_merge_size=vkw["spatial_merge_size"],
                out_hidden_size=vkw["out_hidden_size"],
                max_num_positions=vkw["max_num_positions"],
            )
        else:
            vision_encoder = None

        super().__init__(
            language_config=language_config,
            hybrid_stack_spec=hybrid_stack_spec,
            hybrid_layer_pattern=hybrid_layer_pattern,
            vision_encoder=vision_encoder,
            vocab_size=vocab_size,
            max_sequence_length=max_sequence_length,
            image_token_id=image_token_id,
            position_embedding_type=position_embedding_type,
            rotary_percent=ROTARY_PERCENT,
            rotary_base=ROTARY_BASE,
            parallel_output=parallel_output,
            share_embeddings_and_output_weights=(share_embeddings_and_output_weights),
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
            enable_vision_cp=enable_vision_cp,
            spatial_merge_size=spatial_merge_size,
        )

    def build_schedule_plan(
        self,
        input_ids: Tensor,
        position_ids: Optional[Tensor],
        attention_mask: Optional[Tensor],
        labels: Optional[Tensor],
        loss_mask: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        pixel_values: Optional[Tensor] = None,
        image_grid_thw: Optional[Tensor] = None,
        packed_seq_params=None,
    ):
        """Build the Hybrid plan for a fixed-length text-only microbatch."""
        if (
            self.vision_model is not None
            or (pixel_values is not None and pixel_values.numel() > 0)
            or (image_grid_thw is not None and image_grid_thw.numel() > 0)
            or packed_seq_params is not None
        ):
            raise ValueError("Qwen3.5 EP overlap requires fixed-length text-only batches")
        if labels is None:
            raise ValueError("Qwen3.5 EP overlap requires training labels")
        if position_ids is None:
            position_ids = self.compute_position_ids(input_ids, image_grid_thw=image_grid_thw)
        from examples.multimodal_dev.models.qwen35_vl.ep_overlap import Qwen35OverlapSchedulePlan

        return Qwen35OverlapSchedulePlan(
            self.language_model,
            input_ids,
            position_ids,
            attention_mask,
            labels=labels,
            loss_mask=loss_mask,
            padding_mask=padding_mask,
        )

    def compute_position_ids(
        self,
        input_ids: Tensor,
        image_grid_thw: Optional[Tensor] = None,
        packed_seq_params=None,
    ) -> Tensor:
        """Compute 3D MRoPE position IDs for Qwen3.5-VL.

        In THD mode ``input_ids`` is ``[1, T]`` and ``packed_seq_params``
        supplies per-segment boundaries; positions restart at 0 per
        segment. In BSHD mode ``input_ids`` is ``[B, S]`` and
        ``packed_seq_params`` should be ``None``.

        Returns:
            ``[3, B, S]`` position IDs for MRoPE (``[3, 1, T]`` in THD).
        """
        position_ids, _ = get_rope_index(
            spatial_merge_size=self.spatial_merge_size,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            vision_start_token_id=self.vision_start_token_id,
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            packed_seq_params=packed_seq_params,
        )
        return position_ids
