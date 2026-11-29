# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Extra CLI arguments for multimodal_dev standalone training."""


def add_multimodal_args(parser):
    """Add multimodal-specific arguments to the Megatron argument parser."""
    group = parser.add_argument_group(
        "Multimodal", "Multimodal model arguments",
    )

    group.add_argument(
        "--model-arch",
        type=str,
        default="qwen35_vl",
        help="Model architecture. Available: qwen35_vl",
    )
    group.add_argument(
        "--model-variant",
        type=str,
        default="proxy",
        help="Model variant (size). E.g. proxy, 9b, 397b_a17b",
    )
    group.add_argument(
        "--dataset-provider",
        type=str,
        default="mock",
        help="Dataset provider: mock",
    )
    group.add_argument(
        "--image-token-id",
        type=int,
        default=248056,
        help="Token ID for image placeholder tokens",
    )
    group.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Image size (height and width) for mock data",
    )
    group.add_argument(
        "--image-size-w",
        type=int,
        default=None,
        help=(
            "Mock image width in pixels. Overrides --image-size for width; "
            "aspect ratio need not be square."
        ),
    )
    group.add_argument(
        "--image-size-h",
        type=int,
        default=None,
        help=(
            "Mock image height in pixels. Overrides --image-size for height; "
            "aspect ratio need not be square."
        ),
    )
    group.add_argument(
        "--num-images",
        type=int,
        default=1,
        help=(
            "Images per mock sample. 0 produces a text-only sample, which "
            "exercises the pure-language path."
        ),
    )
    group.add_argument(
        "--total-seq-length",
        type=int,
        default=1024,
        help="Total sequence length for mock data",
    )
    group.add_argument(
        "--image-seq-length",
        type=int,
        default=256,
        help="Number of image tokens in mock data",
    )
    group.add_argument(
        "--vision-num-layers",
        type=int,
        default=None,
        help=(
            "Override for vision backbone depth. "
            "Useful for proxy perf runs."
        ),
    )
    group.add_argument(
        "--vision-offload-num-layers",
        type=int,
        default=0,
        help="Number of vision layers whose activations are offloaded to CPU.",
    )
    group.add_argument(
        "--hf-processor-path",
        type=str,
        default=None,
        help=(
            "HuggingFace processor path for real VLM datasets "
            "(e.g. Qwen/Qwen2.5-VL-7B-Instruct)"
        ),
    )
    group.add_argument(
        "--recompute-vision",
        action="store_true",
        default=False,
        help=(
            "Enable full activation recomputation for vision encoder layers. "
            "Uses uniform method and recomputes every layer. "
            "Independent of the decoder --recompute-* flags."
        ),
    )
    group.add_argument(
        "--disable-vision-encoder",
        action="store_true",
        default=False,
        help=(
            "Do not build the vision encoder. Use for text-only training. "
            "Required with Megatron-FSDP when no sample carries an image: an "
            "unused FSDP unit never receives gradients and the job hangs."
        ),
    )
    group.add_argument(
        "--enable-vision-cp",
        action="store_true",
        default=False,
        help=(
            "Split the images in a batch across context-parallel ranks and "
            "all-gather the encoder outputs. Without this flag every CP rank "
            "runs the vision encoder on the full batch redundantly."
        ),
    )
    group.add_argument(
        "--use-packed-sequence",
        action="store_true",
        default=False,
        help=(
            "Pack variable-length sequences into THD format to eliminate "
            "padding waste."
        ),
    )
    group.add_argument(
        "--use-vanilla-collate-fn",
        action="store_true",
        default=False,
        help=(
            "Use vanilla collate function to collate the data."
        ),
    )

    return parser
