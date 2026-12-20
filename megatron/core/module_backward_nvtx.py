# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Module-level backward NVTX ranges using Megatron's NVTX utilities."""

import logging
import sys
import threading
import weakref

from megatron.core.utils import nvtx_range_pop, nvtx_range_push

logger = logging.getLogger(__name__)
_HOOK_LOCK = threading.Lock()
_HOOKS = weakref.WeakKeyDictionary()
_PENDING = weakref.WeakKeyDictionary()


def _profiling_enabled():
    utils = sys.modules.get("megatron.core.utils")
    return bool(getattr(utils, "_nvtx_enabled", False))


def _push(message):
    try:
        nvtx_range_push(message)
    except Exception as exc:
        logger.warning("Backward NVTX range push failed for %s: %s", message, exc)


def _pop(message):
    try:
        nvtx_range_pop(message)
    except Exception as exc:
        logger.warning("Backward NVTX range pop failed for %s: %s", message, exc)


def _install(module, messages, state):
    pre = getattr(module, "register_full_backward_pre_hook", None)
    post = getattr(module, "register_full_backward_hook", None)
    if not callable(pre) or not callable(post):
        return False
    for message in messages:
        if message in state["messages"]:
            continue

        def pre_hook(_module, _grad_output, _message=message):
            _push(_message)

        def post_hook(_module, _grad_input, _grad_output, _message=message):
            _pop(_message)

        pre_handle = None
        try:
            pre_handle = pre(pre_hook)
            post_handle = post(post_hook)
        except Exception as exc:
            logger.warning("Backward NVTX hook installation failed for %s: %s", message, exc)
            if pre_handle is not None:
                remove = getattr(pre_handle, "remove", None)
                if callable(remove):
                    try:
                        remove()
                    except Exception:
                        pass
            return False
        state["messages"].add(message)
        state["handles"].extend((pre_handle, post_handle))
    return True


def activate_registered_backward_nvtx():
    """Install hooks previously deferred until profiling was enabled."""
    if not _profiling_enabled():
        return
    with _HOOK_LOCK:
        for module, messages in list(_PENDING.items()):
            state = _HOOKS.get(module)
            if state is None:
                state = {"messages": set(), "handles": []}
                _HOOKS[module] = state
            before = set(state["messages"])
            _install(module, tuple(messages), state)
            if not state["messages"] and not state["handles"]:
                _HOOKS.pop(module, None)
            installed = state["messages"] - before
            remaining = set(messages) - installed
            if remaining:
                _PENDING[module] = remaining
            else:
                _PENDING.pop(module, None)


def deactivate_registered_backward_nvtx():
    """Remove installed hooks and restore them to the pending set."""
    utils = sys.modules.get("megatron.core.utils")
    if getattr(utils, "_nvtx_enabled", False):
        return 0
    with _HOOK_LOCK:
        count = len(_HOOKS)
        for module, state in list(_HOOKS.items()):
            for handle in state["handles"]:
                remove = getattr(handle, "remove", None)
                if callable(remove):
                    try:
                        remove()
                    except Exception:
                        pass
            if state["messages"]:
                _PENDING.setdefault(module, set()).update(state["messages"])
        _HOOKS.clear()
        return count


def register_module_backward_nvtx(module, message):
    """Register full backward hooks that emit one native NVTX range per module.

    Hooks are deferred while NVTX profiling is disabled so the autograd graph is
    unchanged by default. They are installed when configure_nvtx_profiling(True)
    runs and removed again when it is disabled.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Expected a fixed module NVTX name")
    pre = getattr(module, "register_full_backward_pre_hook", None)
    post = getattr(module, "register_full_backward_hook", None)
    if not callable(pre) or not callable(post):
        return False
    enabled = _profiling_enabled()
    with _HOOK_LOCK:
        try:
            state = _HOOKS.get(module)
            pending = _PENDING.get(module)
        except TypeError:
            return False
        if state is not None and message in state["messages"]:
            return True
        if pending is not None and message in pending:
            if not enabled:
                return True
        else:
            pending = _PENDING.setdefault(module, set())
            pending.add(message)
        if not enabled:
            return True
        if state is None:
            state = {"messages": set(), "handles": []}
            _HOOKS[module] = state
        ok = _install(module, (message,), state)
        if ok:
            pending.discard(message)
            if not pending:
                _PENDING.pop(module, None)
        elif not state["messages"] and not state["handles"]:
            _HOOKS.pop(module, None)
        return ok
