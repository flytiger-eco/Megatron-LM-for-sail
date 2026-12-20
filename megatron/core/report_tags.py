# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Optional profiling boundary hooks with a pluggable provider.

A provider exposes active() -> bool and must be thread-safe because backward
boundaries may run on autograd worker threads. Its protocol is:

- invoke(name, function, args, kwargs, owner, kind, *, nominal_work=None,
  linear_kind=None, implementation=None): nominal_work is an optional thunk;
  implementation is an optional zero-argument resolver; the provider must
  preserve function return values and exceptions.
- phase_scope(phase, *, microbatch=None, pp_stage=None, vp_stage=None,
  saved=None): phase is forward, recompute, unknown, optimizer, or dataloader.
- phase_snapshot(): returns saved forward identity metadata or None.

Without an active provider every helper is a direct pass-through with no
external import. Backward NVTX hooks are controlled separately by
configure_nvtx_profiling and use megatron.core.utils.nvtx_range_push/pop.

Provider registration is preferred. A loaded module may also expose a
MEGATRON_BOUNDARY_PROVIDER attribute for a one-shot discovery pass; the negative
cache can be cleared with reset_boundary_provider_discovery().
"""

import sys
from contextlib import nullcontext
from functools import wraps
from threading import RLock

_PROVIDER = None
_PROVIDER_LOCK = RLock()
_DISCOVERY_DONE = False


def register_boundary_provider(provider):
    """Install an optional boundary provider; pass None to disable hooks."""
    global _PROVIDER, _DISCOVERY_DONE
    with _PROVIDER_LOCK:
        _PROVIDER = provider
        _DISCOVERY_DONE = True


def reset_boundary_provider_discovery():
    """Clear registration state and allow one fresh module discovery pass."""
    global _PROVIDER, _DISCOVERY_DONE
    with _PROVIDER_LOCK:
        _PROVIDER = None
        _DISCOVERY_DONE = False


def get_boundary_provider():
    """Return the active optional boundary provider, if any."""
    return _provider()


def _provider():
    global _PROVIDER, _DISCOVERY_DONE
    provider = _PROVIDER
    if provider is not None or _DISCOVERY_DONE:
        return provider
    found = None
    for module in tuple(sys.modules.values()):
        try:
            candidate = vars(module).get("MEGATRON_BOUNDARY_PROVIDER")
        except Exception:
            continue
        if candidate is not None:
            found = candidate
            break
    with _PROVIDER_LOCK:
        if _PROVIDER is None and not _DISCOVERY_DONE:
            _PROVIDER = found
            _DISCOVERY_DONE = True
        return _PROVIDER


def _active_provider():
    provider = _provider()
    if provider is None:
        return None
    active = getattr(provider, "active", None)
    if callable(active) and not active():
        return None
    return provider


def report_invoke(
    name,
    function,
    args,
    kwargs,
    owner=None,
    kind="op",
    nominal_work=None,
    *,
    linear_kind=None,
    implementation=None,
):
    """Invoke a boundary callable through the active provider, if any."""
    provider = _active_provider()
    if provider is None:
        return function(*args, **kwargs)
    return provider.invoke(
        name,
        function,
        args,
        kwargs,
        owner,
        kind,
        nominal_work=nominal_work,
        linear_kind=linear_kind,
        implementation=implementation,
    )


def report_phase_scope(
    phase, *, microbatch=None, pp_stage=None, vp_stage=None, saved=None, pp_group=None
):
    """Enter a metadata-only phase scope while an active provider is installed."""
    provider = _active_provider()
    if provider is None:
        return nullcontext()
    if pp_group is not None:
        pp_stage = pp_group.rank()
    return provider.phase_scope(
        phase, microbatch=microbatch, pp_stage=pp_stage, vp_stage=vp_stage, saved=saved
    )


def report_phase_snapshot():
    """Return matching forward metadata from the active provider, if any."""
    provider = _active_provider()
    if provider is None:
        return None
    return provider.phase_snapshot()


def report_stage(name, phase, function, *args, **kwargs):
    """Wrap a training stage call with an explicit phase scope."""
    saved = report_phase_snapshot() if phase == "dataloader" else None
    with report_phase_scope(phase, saved=saved):
        return report_invoke(name, function, args, kwargs, None, "module")


def report_call(name, function, *args, owner=None, implementation=None, **kwargs):
    """Call an operation once, annotating only while an active provider is installed."""
    return report_invoke(name, function, args, kwargs, owner, "op", implementation=implementation)


def report_linear_call(name, function, *args, owner=None, **kwargs):
    """Pass a dense callee to the active provider without changing its execution."""
    return report_invoke(name, function, args, kwargs, owner, "op", linear_kind="linear")


def report_norm_linear_call(name, function, *args, owner=None, **kwargs):
    """Pass a norm+dense callee to the active provider without changing its execution."""
    return report_invoke(name, function, args, kwargs, owner, "op", linear_kind="norm_linear")


def report_module(name):
    """Decorate a module boundary without changing its owner or call semantics."""

    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            return report_invoke(name, function, (self, *args), kwargs, self, "module")

        return wrapped

    return decorate
