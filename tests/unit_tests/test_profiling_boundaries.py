# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import contextlib
import inspect
import sys
import threading
import types
import weakref

import pytest
import torch

from megatron.core import module_backward_nvtx as backward_nvtx
from megatron.core import report_tags, utils
from megatron.core.transformer.attention import Attention


class _Provider:
    def __init__(self):
        self.active_flag = True
        self.calls = []

    def active(self):
        return self.active_flag

    def invoke(
        self,
        name,
        function,
        args,
        kwargs,
        owner,
        kind,
        *,
        nominal_work=None,
        linear_kind=None,
        implementation=None,
    ):
        self.calls.append((name, kind, owner, linear_kind, implementation, nominal_work))
        return function(*args, **kwargs)

    def phase_scope(self, phase, *, microbatch=None, pp_stage=None, vp_stage=None, saved=None):
        self.calls.append(("scope", phase, microbatch, pp_stage, vp_stage, saved))
        return contextlib.nullcontext()

    def phase_snapshot(self):
        return ("snapshot",)


@pytest.fixture(autouse=True)
def isolated_boundary_state():
    report_tags.register_boundary_provider(None)
    report_tags.reset_boundary_provider_discovery()
    yield
    report_tags.register_boundary_provider(None)
    report_tags.reset_boundary_provider_discovery()


def test_boundary_provider_pass_through_and_metadata():
    value = object()

    def function(arg, *, flag):
        assert flag is value
        return arg

    assert report_tags.report_call("name", function, 3, flag=value) == 3
    provider = _Provider()
    report_tags.register_boundary_provider(provider)
    assert report_tags.report_call("name", function, 4, flag=value) == 4
    assert provider.calls[-1][0:4] == ("name", "op", None, None)

    assert report_tags.report_linear_call("lin", lambda x: x, 5) == 5
    assert provider.calls[-1][3] == "linear"
    assert report_tags.report_norm_linear_call("norm", lambda x: x, 6) == 6
    assert provider.calls[-1][3] == "norm_linear"
    assert report_tags.report_phase_snapshot() == ("snapshot",)
    group = types.SimpleNamespace(rank=lambda: 3)
    with report_tags.report_phase_scope("forward", microbatch=1, pp_group=group):
        pass
    assert provider.calls[-1] == ("scope", "forward", 1, 3, None, None)

    failure = RuntimeError("business failure")

    def raising():
        raise failure

    with pytest.raises(RuntimeError) as caught:
        report_tags.report_call("raise", raising)
    assert caught.value is failure

    provider.active_flag = False
    assert report_tags.report_call("inactive", lambda: 8) == 8
    count = len(provider.calls)
    assert report_tags.report_phase_snapshot() is None
    assert len(provider.calls) == count


def test_report_module_preserves_identity_and_forwards_provider():
    provider = _Provider()
    report_tags.register_boundary_provider(provider)

    class Owner:
        @report_tags.report_module("decoder.layer")
        def run(self, value, *, scale=1):
            return value * scale

    assert Owner.run.__name__ == "run"
    assert list(inspect.signature(Owner.run).parameters) == ["self", "value", "scale"]
    assert Owner().run(3, scale=2) == 6
    assert provider.calls[-1][0:2] == ("decoder.layer", "module")


def test_provider_receives_metadata_thunks():
    provider = _Provider()
    report_tags.register_boundary_provider(provider)
    impl = lambda: "te_rtc_cutlass_grouped_gemm"
    work = lambda: {"flops": 10}
    assert report_tags.report_call("op", lambda: 1, implementation=impl) == 1
    assert provider.calls[-1][4] is impl
    assert report_tags.report_invoke("op", lambda: 2, (), {}, nominal_work=work, kind="op") == 2
    assert provider.calls[-1][5] is work


def test_boundary_discovery_is_safe_and_resettable(monkeypatch):
    provider = _Provider()
    extension = types.ModuleType("test_boundary_extension")
    extension.MEGATRON_BOUNDARY_PROVIDER = provider
    monkeypatch.setitem(sys.modules, extension.__name__, extension)
    report_tags.reset_boundary_provider_discovery()
    assert report_tags.get_boundary_provider() is provider
    report_tags.reset_boundary_provider_discovery()
    assert report_tags.get_boundary_provider() is provider
    monkeypatch.delitem(sys.modules, extension.__name__)

    class RaisingVars:
        def __getattribute__(self, name):
            raise AssertionError("module attribute lookup must not be triggered")

    bad = RaisingVars()
    monkeypatch.setitem(sys.modules, "test_boundary_bad_module", bad)
    report_tags.register_boundary_provider(None)
    report_tags.reset_boundary_provider_discovery()
    assert report_tags.report_call("passthrough", lambda: 9) == 9


def test_nvtx_range_stack_is_thread_local(monkeypatch):
    pushes, pops = [], []
    lock = threading.Lock()
    monkeypatch.setattr(
        utils.torch.cuda.nvtx,
        "range_push",
        lambda msg: (lock.acquire(), pushes.append((msg, threading.get_ident())), lock.release()),
    )
    monkeypatch.setattr(
        utils.torch.cuda.nvtx,
        "range_pop",
        lambda: (lock.acquire(), pops.append(threading.get_ident()), lock.release()),
    )
    utils.configure_nvtx_profiling(True)
    try:
        utils.nvtx_range_push("main")
        errors = []

        def worker():
            try:
                utils.nvtx_range_push("worker")
                utils.nvtx_range_pop("worker")
                utils.nvtx_range_pop("worker")
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
        utils.nvtx_range_pop("main")
    finally:
        utils.configure_nvtx_profiling(False)
    assert [msg for msg, _ in pushes] == ["main", "worker"]
    assert len(pops) == 2


class _FakeModule:
    def __init__(self, post_failure=False):
        self.pre = self.post = None
        self.pre_count = self.post_count = 0
        self.post_failure = post_failure
        self.removed = 0
        self.removed_handles = []

    def _handle(self, name):
        module = self

        class Handle:
            def remove(inner_self):
                module.removed += 1
                module.removed_handles.append(name)

        return Handle()

    def register_full_backward_pre_hook(self, hook):
        self.pre_count += 1
        self.pre = hook
        return self._handle("pre")

    def register_full_backward_hook(self, hook):
        self.post_count += 1
        if self.post_failure:
            raise RuntimeError("post hook registration failed")
        self.post = hook
        return self._handle("post")


def test_backward_nvtx_hooks_deferred_until_profiling_enabled(monkeypatch):
    monkeypatch.setattr(backward_nvtx, "_HOOKS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(backward_nvtx, "_PENDING", weakref.WeakKeyDictionary())
    pushes, pops = [], []
    monkeypatch.setattr(backward_nvtx, "nvtx_range_push", pushes.append)
    monkeypatch.setattr(backward_nvtx, "nvtx_range_pop", pops.append)
    monkeypatch.setattr(utils, "_nvtx_enabled", False)
    module = _FakeModule()
    assert backward_nvtx.register_module_backward_nvtx(module, "decoder.moe")
    assert (module.pre_count, module.post_count) == (0, 0)
    assert backward_nvtx.register_module_backward_nvtx(module, "decoder.moe")
    assert (module.pre_count, module.post_count) == (0, 0)

    utils.configure_nvtx_profiling(True)
    assert (module.pre_count, module.post_count) == (1, 1)
    assert backward_nvtx.register_module_backward_nvtx(module, "decoder.moe")
    assert (module.pre_count, module.post_count) == (1, 1)
    module.pre(module, ())
    module.post(module, (), ())
    assert pushes == ["decoder.moe"]
    assert pops == ["decoder.moe"]

    utils.configure_nvtx_profiling(False)
    assert module.removed_handles == ["pre", "post"]
    assert not backward_nvtx._HOOKS
    assert "decoder.moe" in backward_nvtx._PENDING[module]
    utils.configure_nvtx_profiling(True)
    assert (module.pre_count, module.post_count) == (2, 2)
    utils.configure_nvtx_profiling(False)

    assert not backward_nvtx.register_module_backward_nvtx(object(), "decoder.moe")
    with pytest.raises(ValueError):
        backward_nvtx.register_module_backward_nvtx(_FakeModule(), "")
    failing = _FakeModule(post_failure=True)
    utils.configure_nvtx_profiling(True)
    try:
        assert not backward_nvtx.register_module_backward_nvtx(failing, "decoder.moe")
        assert failing.removed_handles == ["pre"]
        assert "decoder.moe" in backward_nvtx._PENDING[failing]
    finally:
        utils.configure_nvtx_profiling(False)


def test_backward_nvtx_real_autograd_roundtrip(monkeypatch):
    monkeypatch.setattr(backward_nvtx, "_HOOKS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(backward_nvtx, "_PENDING", weakref.WeakKeyDictionary())
    pushes, pops = [], []
    monkeypatch.setattr(utils.torch.cuda.nvtx, "range_push", pushes.append)
    monkeypatch.setattr(utils.torch.cuda.nvtx, "range_pop", lambda: pops.append(None))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 3)

        def forward(self, value):
            return self.linear(value)

    module = Model()
    assert backward_nvtx.register_module_backward_nvtx(module, "decoder.moe")
    utils.configure_nvtx_profiling(True)
    try:
        value = torch.randn(2, 4, requires_grad=True)
        module(value).sum().backward()
    finally:
        utils.configure_nvtx_profiling(False)
    assert pushes == ["decoder.moe"]
    assert len(pops) == 1


def test_backward_nvtx_push_failure_is_non_fatal(monkeypatch):
    monkeypatch.setattr(backward_nvtx, "_HOOKS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(backward_nvtx, "_PENDING", weakref.WeakKeyDictionary())

    def failing_push(message):
        raise RuntimeError("nvtx push failed")

    monkeypatch.setattr(backward_nvtx, "nvtx_range_push", failing_push)
    failed_pop = []
    monkeypatch.setattr(backward_nvtx, "nvtx_range_pop", failed_pop.append)
    utils.configure_nvtx_profiling(True)
    try:
        module = _FakeModule()
        assert backward_nvtx.register_module_backward_nvtx(module, "decoder.moe")
        module.pre(module, ())
        module.post(module, (), ())
        assert failed_pop == ["decoder.moe"]
    finally:
        utils.configure_nvtx_profiling(False)


def test_core_attention_nominal_work_formula_ref_and_reasons():
    owner = types.SimpleNamespace(config=types.SimpleNamespace(context_parallel_size=1))
    query = torch.empty((7, 2, 6, 5), dtype=torch.float32)
    key = torch.empty((7, 2, 2, 5), dtype=torch.float32)
    value = torch.empty((7, 2, 2, 5), dtype=torch.float32)
    mask = types.SimpleNamespace(name="causal")
    result = Attention._core_attention_nominal_work(
        owner, query, key, value, None, mask, None, None
    )
    assert result["status"] == "conditional_nominal_forward"
    assert result["flops"] == 5880
    assert result["formula_ref"].endswith("attn_layer_flops")
    assert result["formula_term"] == "causal_core_attention"
    masked = Attention._core_attention_nominal_work(
        owner, query, key, value, object(), mask, None, None
    )
    assert masked["status"] == "unknown"
    assert masked["reason"] == "mask_bias_or_packed_metadata_present"

    owner.config.context_parallel_size = 2
    result = Attention._core_attention_nominal_work(
        owner, query, key, value, None, mask, None, None
    )
    assert result["status"] == "unknown"
    assert result["reason"] == "context_parallel_size_not_one_or_missing"
    owner.config.context_parallel_size = 1
    owner.config.window_size = (128, 0)
    owner.config.window_attn_skip_freq = None
    owner.layer_number = 1
    result = Attention._core_attention_nominal_work(
        owner, query, key, value, None, mask, None, None
    )
    assert result["status"] == "unknown"
    assert result["reason"] == "sliding_window_not_covered"


def test_moe_implementation_name_priority(monkeypatch):
    from megatron.core.transformer.moe.moe_layer import MoELayer

    grouped = type("TEGroupedMLP", (), {})()
    owner = types.SimpleNamespace(
        config=types.SimpleNamespace(moe_megakernel_backend="te_ppu_rtc"), experts=grouped
    )
    assert MoELayer._moe_implementation_name(owner) == "te_mega_moe"
    owner.config.moe_megakernel_backend = None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("NVTE_USE_CUTLASS_GROUPED_GEMM", raising=False)
    monkeypatch.delenv("NVTE_USE_CUTLASS_GROUPED_GEMM_RTC", raising=False)
    assert MoELayer._moe_implementation_name(owner) == "te_cublas_grouped_gemm"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    assert MoELayer._moe_implementation_name(owner) == "te_rtc_cutlass_grouped_gemm"
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    assert MoELayer._moe_implementation_name(owner) == "te_nvte_cutlass_grouped_gemm"
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "0")
    assert MoELayer._moe_implementation_name(owner) == "te_cublas_grouped_gemm"
    owner.experts = type("SequentialMLP", (), {})()
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")
    assert MoELayer._moe_implementation_name(owner) == "mcore_sequential_mlp"
    owner.experts = None
    assert MoELayer._moe_implementation_name(owner) is None


def test_moe_implementation_resolver_caches_per_instance():
    from megatron.core.transformer.moe.moe_layer import MoELayer

    calls = []

    def impl(self):
        calls.append(1)
        return "te_rtc_cutlass_grouped_gemm"

    class Owner:
        _moe_implementation_name = impl

    owner = Owner()
    resolver = MoELayer._moe_implementation_resolver(owner)
    assert resolver() == "te_rtc_cutlass_grouped_gemm"
    assert resolver() == "te_rtc_cutlass_grouped_gemm"
    assert calls == [1]
    assert MoELayer._moe_implementation_resolver(owner) is resolver
    calls.clear()
    other = Owner()
    resolver2 = MoELayer._moe_implementation_resolver(other)
    assert resolver2() == "te_rtc_cutlass_grouped_gemm"
    assert calls == [1]


def test_core_attention_checkpoint_te_phase_and_graph_capture(monkeypatch):
    from megatron.core.transformer import utils as transformer_utils

    calls = []

    @contextlib.contextmanager
    def scope(phase, **kwargs):
        calls.append((phase, kwargs))
        yield

    monkeypatch.setattr(transformer_utils, "report_phase_snapshot", lambda: ("saved",))
    monkeypatch.setattr(transformer_utils, "report_phase_scope", scope)
    graph = types.ModuleType("megatron.core.transformer.cuda_graphs")
    graph.is_graph_capturing = lambda: False
    monkeypatch.setitem(sys.modules, graph.__name__, graph)
    te = types.ModuleType("megatron.core.extensions.transformer_engine")

    def te_checkpoint(fn, *args, **kwargs):
        fn("forward")
        fn("recompute")
        return "done"

    te.te_checkpoint = te_checkpoint
    monkeypatch.setitem(sys.modules, te.__name__, te)
    config = types.SimpleNamespace(cuda_graph_impl="chunk_wise")
    assert transformer_utils.core_attention_checkpoint(lambda x: x, config, None) == "done"
    assert calls == [("recompute", {"saved": ("saved",)})]
    graph.is_graph_capturing = lambda: True
    calls.clear()
    assert transformer_utils.core_attention_checkpoint(lambda x: x, config, None) == "done"
    assert calls == [("unknown", {"saved": ("saved",)})]


def test_track_checkpoint_phase_distinguishes_forward_and_recompute(monkeypatch):
    from megatron.core.transformer import utils as transformer_utils

    calls = []

    @contextlib.contextmanager
    def scope(phase, **kwargs):
        calls.append((phase, kwargs))
        yield

    monkeypatch.setattr(transformer_utils, "report_phase_snapshot", lambda: ("saved",))
    monkeypatch.setattr(transformer_utils, "report_phase_scope", scope)
    graph = types.ModuleType("megatron.core.transformer.cuda_graphs")
    graph.is_graph_capturing = lambda: False
    monkeypatch.setitem(sys.modules, graph.__name__, graph)
    wrapped = transformer_utils.track_checkpoint_phase(lambda value: value + 1)
    assert wrapped(1) == 2
    assert calls == []
    assert wrapped(1) == 2
    assert calls == [("recompute", {"saved": ("saved",)})]
    graph.is_graph_capturing = lambda: True
    wrapped_capture = transformer_utils.track_checkpoint_phase(lambda value: value)
    assert wrapped_capture(1) == 1
    assert wrapped_capture(1) == 1
    assert calls[-1] == ("unknown", {"saved": ("saved",)})
    calls.clear()
    attempts = []

    def flaky(value):
        attempts.append(value)
        if len(attempts) == 1:
            raise RuntimeError("first forward failed")
        return value

    wrapped_flaky = transformer_utils.track_checkpoint_phase(flaky)
    with pytest.raises(RuntimeError):
        wrapped_flaky(1)
    assert wrapped_flaky(1) == 1
    assert len(attempts) == 2
    assert calls == []  # reset restored forward behavior, no recompute scope
