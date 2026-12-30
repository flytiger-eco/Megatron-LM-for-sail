# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Opt-in module NVTX for eager training. No tensor wrapping or graph changes."""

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
        return "scope.vision.encoder"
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
    if scope == "decoder" and parts[-2:-1] == ["mlp"] and role in ("experts", "shared_experts"):
        return "decoder.moe.shared" if role == "shared_experts" else "decoder.moe.experts"
    if role in ("final_layernorm", "final_norm"):
        return f"{scope}.final_norm"
    if role == "output_layer":
        return f"{scope}.output_layer"
    if len(parts) >= 2 and parts[-2] == "layers" and role.isdecimal():
        return f"scope.{scope}_{type(module).__name__.lower()}.layer"
    return None


def _binding(role, source, *, function=False):
    """Preserve the defining class or callable on both sides of the autograd graph."""
    if function and role in ("training.param_sync", "training.grad_sync"):
        return role
    if role == "training.dataloader.get_batch":
        role = "data.get_batch"
    if "@" in role:
        raise ValueError("Supply a role without a source suffix")
    symbol = f"{source.__module__}.{source.__qualname__}"
    return f"{role}@{symbol}" + ("()" if function else "")


def _moe_stages(module):
    """Partition only a complete, eager MoE call with separate expert modules."""
    dispatcher = getattr(module, "token_dispatcher", None)
    config = getattr(module, "config", None)
    if (
        dispatcher is None
        or getattr(module, "megakernel_experts", None) is not None
        or not isinstance(getattr(module, "experts", None), torch.nn.Module)
        or getattr(module, "shared_expert_overlap", False)
        or getattr(module, "moe_layer_recompute", False)
        or getattr(module, "shared_experts_recompute", False)
        or getattr(config, "overlap_moe_expert_parallel_comm", False)
        or getattr(config, "overlap_dispatch_backward_with_experts_wgrad", False)
        or getattr(config, "delay_wgrad_compute", False)
    ):
        return (), ()
    methods = (
        (module, "route", "decoder.moe.router"),
        (module, "preprocess", "decoder.moe.dispatch"),
        (module, "dispatch", "decoder.moe.dispatch"),
        (dispatcher, "dispatch_postprocess", "decoder.moe.dispatch"),
        (dispatcher, "combine_preprocess", "decoder.moe.combine"),
        (module, "combine", "decoder.moe.combine"),
        (module, "postprocess", "decoder.moe.postprocess"),
    )
    if not all(callable(getattr(obj, key, None)) for obj, key, _ in methods):
        return (), ()
    children = ["router", "dispatch", "experts", "combine", "postprocess"]
    if getattr(module, "shared_experts", None) is not None:
        children.append("shared")
    return tuple("decoder.moe." + child for child in children), methods


def module_plan(path, module, name, groups):
    """Share one traversal plan between offline inspection and step-local instrumentation."""
    parts = path.split(".")
    if len(parts) >= 2 and parts[-2] == "layers" and parts[-1].isdecimal():
        if not (name.startswith("scope.") and name.endswith(".layer")):
            raise ValueError("Layer instances require a scope boundary")
    if name.startswith("decoder.moe.") and name not in groups.get("decoder.moe", ()):
        return None, ()
    methods = ()
    if name.startswith("scope.decoder_"):
        methods = tuple(
            (module, key, role)
            for key, role in (
                ("_apply_self_attn_bda_step", "decoder.attention_residual"),
                ("_apply_mlp_bda_step", "decoder.ffn_residual"),
                ("_apply_mixer_bda", "decoder.mamba_residual"),
            )
            if callable(getattr(module, key, None))
        )
    if name == "decoder.moe":
        children, methods = _moe_stages(module)
        if children and groups.setdefault(name, children) != children:
            raise ValueError("Inconsistent MoE partitions in the same capture")
    return _binding(name, type(module)), methods


def _nodes(tree):
    return {
        t.grad_fn
        for t in tree_leaves(tree)
        if isinstance(t, torch.Tensor) and t.grad_fn is not None
    }


class _BackwardRange:
    """A child is attached first. Only a later graph walk can prove its parent."""

    def __init__(self, session, name) -> None:
        self.session = session
        self.role = name.partition("@")[0]
        self.label = "mcore.bwd:" + name
        self.parent = None

    def begin(self, grad_outputs):
        if self.session.active:
            if self.parent:
                torch.cuda.nvtx.range_push("mcore.parent:" + self.parent)
            torch.cuda.nvtx.range_push(self.label)

    def end(self, grad_inputs, grad_outputs):
        if self.session.active:
            torch.cuda.nvtx.range_pop()
            if self.parent:
                torch.cuda.nvtx.range_pop()


def _tag_backward(session, name, inputs, outputs):
    """Tag the nodes this invocation created, stopping at its inputs.

    Each range encloses one autograd node on its execution thread. Shared nodes
    keep their first owner. Leaf accumulation is not part of the module's work.
    """
    pending = list(_nodes(outputs))
    if not pending:
        return
    visited = _nodes(inputs)
    role = name.partition("@")[0]
    children = session.groups.get(role, ())
    while pending:
        node = pending.pop()
        if node in visited or node.name() == "torch::autograd::AccumulateGrad":
            continue
        visited.add(node)
        # Continue through children to reach e.g. the norm before attention.
        pending.extend(parent for parent, _ in node.next_functions if parent is not None)
        owner = node.metadata.get(_OWNER)
        if owner is not None and owner.session is session:
            if owner.role in children:
                owner.parent = role
            continue
        owner = node.metadata[_OWNER] = _BackwardRange(session, name)
        node.register_prehook(owner.begin)
        node.register_hook(owner.end)


class _Session:
    active = True

    def __init__(self) -> None:
        self.groups = {}
        self.partitioned_moe = None

    def attach(self, path, module, role, stack):
        declared = role in self.groups
        name, methods = module_plan(path, module, role, self.groups)
        if role == "decoder.moe":
            if self.partitioned_moe is not None and self.partitioned_moe != bool(methods):
                raise ValueError("Inconsistent MoE partitions in the same capture")
            self.partitioned_moe = bool(methods)
        if not name:
            return
        # Only shadow instance methods while recording. Restore the original
        # descriptor lookup (or an existing instance override) even on errors.
        for obj, key, child in methods:
            method = getattr(obj, key)
            if hasattr(method, "__module_nvtx_label__"):
                raise ValueError(f"Duplicate module NVTX boundary: {key}")
            wrapped = module_function(child)(method)
            override = key in vars(obj)
            setattr(obj, key, wrapped)
            if override:
                stack.callback(setattr, obj, key, method)
            else:
                stack.callback(delattr, obj, key)
        if not declared and role in self.groups:
            with torch.cuda.nvtx.range("mcore.group:" + role + "=" + ",".join(self.groups[role])):
                pass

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
                        session.attach(path, module, name, stack)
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
        label = _binding(name, function, function=True)

        @wraps(function)
        def wrapped(*args, **kwargs):
            session = _CURRENT
            if session is None:
                return function(*args, **kwargs)
            with torch.cuda.nvtx.range("mcore.module:" + label):
                result = function(*args, **kwargs)
            _tag_backward(session, label, (args, kwargs), result)
            return result

        wrapped.__module_nvtx_label__ = label
        return wrapped

    return decorate
