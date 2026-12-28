// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

#include <torch/extension.h>
#include <optional>

void fused_conv_silu_l2_ppu_fwd_launch(
    torch::Tensor qkv,
    torch::Tensor weight,
    torch::Tensor qk_out,
    torch::Tensor v_out,
    int num_key_heads,
    int tile_t,
    int nt,
    double eps,
    bool use_v8,
    int mode);

void fused_conv_silu_l2_ppu_bwd_launch(
    torch::Tensor qkv,
    torch::Tensor weight,
    torch::Tensor dq,
    torch::Tensor dk,
    torch::Tensor dv,
    torch::Tensor d_qkv,
    std::optional<torch::Tensor> partial_dw,
    torch::Tensor d_weight,
    int tile_t,
    int nt,
    double eps,
    bool is_qk);

void fused_conv_silu_l2_ppu_reduce_dw_launch(
    torch::Tensor partial_dw,
    torch::Tensor d_weight);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "launch_conv_fwd",
        &fused_conv_silu_l2_ppu_fwd_launch,
        "Launch PPU sm_90 fused KDA/GDN Conv1d + SiLU + QK L2Norm forward kernel");
    m.def(
        "launch_conv_bwd",
        &fused_conv_silu_l2_ppu_bwd_launch,
        "Launch PPU sm_90 QK or V fused KDA/GDN Conv1d + SiLU + L2Norm backward kernel");
    m.def(
        "reduce_dw",
        &fused_conv_silu_l2_ppu_reduce_dw_launch,
        "Deterministic 2-stage reduction for PPU fused KDA/GDN Conv1d d_weight");
}
