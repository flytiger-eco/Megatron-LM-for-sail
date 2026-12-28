// Derived from the Sail Recipes SwiGLU kernel (MIT). See the adjacent LICENSE.
// https://github.com/flytiger-eco/sail-train-recipes/blob/66f2973ef565075461958499cae52ca15b24aa9e/dockers/patches/qwen35-swiglu-cudac.patch

#include <torch/extension.h>
#include <optional>
#include <vector>

std::vector<torch::Tensor> swiglu_cuda(
    torch::Tensor y, std::optional<torch::Tensor> g,
    std::optional<torch::Tensor> bias, std::optional<torch::Tensor> weights);

std::vector<torch::Tensor> situlu_cuda(
    torch::Tensor y, std::optional<torch::Tensor> g,
    std::optional<torch::Tensor> weights, double beta1, double beta2);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("swiglu_cuda", &swiglu_cuda, "SwiGLU CUDA C fused forward/backward");
    m.def("situlu_cuda", &situlu_cuda, "SiTU-GLU CUDA C fused forward/backward");
}
