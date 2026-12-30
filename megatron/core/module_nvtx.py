# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Opt-in module NVTX for eager training. No tensor wrapping or model mutation."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps

import torch
from torch.utils._pytree import tree_leaves

# One training step per process. DDP can launch collectives on an autograd
# worker, which does not inherit the training thread's context variables.
_CURRENT = None
_OWNER = "megatron.module_nvtx.owner"


def module_tag(path, module):
    """Resolve semantic names once per capture. Prefer specific roles over generic layers."""
    parts = path.split(".")
    role = parts[-1]
    if isinstance(module, torch.nn.Identity) or type(module).__name__ == "IdentityOp":
        return None
    if role in ("vision_model", "vision_encoder"):
        return "vision.encoder"
    if "vision_model" in parts or "vision_encoder" in parts:
        scope = "vision"
        if role in ("patch_embed", "pos_embed", "merger", "rot_pos_emb"):
            return f"vision.{role}"
    else:
        scope = "decoder"
        # Keep attention-internal rotary work inside its owning attention range.
        if (
            role == "rotary_pos_emb"
            and "layers" not in parts
            and "encoder" not in parts
            and type(module).__name__ == "YarnRotaryEmbedding"
        ):
            return "decoder.yarn"
        if parts[-4:-2] == ["decoder", "layers"] and parts[-2].isdecimal():
            if role == "mixer" and type(module).__name__ == "MambaMixer":
                return "decoder.mamba"
            if role == "input_layernorm":
                return "decoder.input_norm"
            if role == "pre_mlp_layernorm":
                return "decoder.pre_mlp_norm"
    if type(module).__name__ == "GatedDeltaNet":
        return "decoder.gdn"
    if role == "embedding":
        return "model.embedding"
    if role == "self_attention":
        return f"{scope}.attention"
    if role == "mlp":
        return f"{scope}.moe" if hasattr(module, "experts") else f"{scope}.mlp"
    if role in ("experts", "megakernel_experts", "shared_experts"):
        return f"{scope}.moe.shared" if role == "shared_experts" else f"{scope}.moe.experts"
    if role in ("final_layernorm", "final_norm"):
        return f"{scope}.final_norm"
    if role == "output_layer":
        return f"{scope}.output_layer"
    if len(parts) >= 2 and parts[-2] == "layers" and role.isdecimal():
        return f"{scope}.layer"
    return None


def _nodes(tree):
    return {
        t.grad_fn
        for t in tree_leaves(tree)
        if isinstance(t, torch.Tensor) and t.grad_fn is not None
    }


def _tag_backward(session, name, inputs, outputs):
    """Tag the nodes this invocation created, stopping at its inputs.

    Each range encloses one autograd node on its execution thread. Shared nodes
    keep their first owner. Leaf accumulation is not part of the module's work.
    """
    pending = list(_nodes(outputs))
    if not pending:
        return
    visited = _nodes(inputs)
    label = "mcore.bwd:" + name

    def begin(grad_outputs):
        if session.active:
            torch.cuda.nvtx.range_push(label)

    def end(grad_inputs, grad_outputs):
        if session.active:
            torch.cuda.nvtx.range_pop()

    while pending:
        node = pending.pop()
        if node in visited or node.name() == "torch::autograd::AccumulateGrad":
            continue
        visited.add(node)
        # Continue through children to reach e.g. the norm before attention.
        pending.extend(parent for parent, _ in node.next_functions if parent is not None)
        if node.metadata.get(_OWNER) is session:
            continue
        node.metadata[_OWNER] = session
        node.register_prehook(begin)
        node.register_hook(end)


class _Session:
    active = True

    def attach(self, module, name, stack):
        def enter(module, args):
            torch.cuda.nvtx.range_push("mcore.module:" + name)

        def leave(module, args, kwargs, result):
            torch.cuda.nvtx.range_pop()
            if result is not None:
                _tag_backward(self, name, (args, kwargs), result)

        stack.enter_context(module.register_forward_pre_hook(enter, prepend=True))
        stack.enter_context(module.register_forward_hook(leave, with_kwargs=True, always_call=True))


@contextmanager
def module_nvtx(models, resolver=module_tag):
    """Install ranges for a single training step, including all virtual chunks."""
    global _CURRENT
    if _CURRENT is not None:
        raise RuntimeError("Module NVTX capture is already active")
    session = _CURRENT = _Session()
    try:
        with ExitStack() as stack:
            seen = set()
            for model in models:
                for path, module in model.named_modules():
                    name = resolver(path, module)
                    if name and module not in seen:
                        seen.add(module)
                        session.attach(module, name, stack)
            yield
    finally:
        session.active = False
        _CURRENT = None


def module_range(name):
    """Open a forward-only range inside the selected step."""
    if _CURRENT is None:
        return nullcontext()
    return torch.cuda.nvtx.range("mcore.module:" + name)


def module_function(name):
    """Mark a functional boundary that is absent from named_modules()."""

    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            session = _CURRENT
            if session is None:
                return function(*args, **kwargs)
            with torch.cuda.nvtx.range("mcore.module:" + name):
                result = function(*args, **kwargs)
            _tag_backward(session, name, (args, kwargs), result)
            return result

        return wrapped

    return decorate
