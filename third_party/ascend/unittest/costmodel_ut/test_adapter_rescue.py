"""Host-only tests for the A5 rescue matrix and TTAdapter estimator."""
from __future__ import annotations

import ast
import builtins
import functools
import importlib.util
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from third_party.ascend.costmodel.ub import adapter as model

pytestmark = pytest.mark.backend("none")
ROOT = Path(__file__).resolve().parents[4]
RUNTIME = ROOT / "third_party/ascend/backend/runtime"
DMA = """
func.func @kernel(%input: memref<?xf32>) {
  %buf = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
  %view = memref.subview %buf[0] [64] [1] : memref<64xf32> to memref<64xf32>
  memref.copy %input, %view : memref<?xf32> to memref<64xf32>
  %other = memref.alloc() : memref<2048xf32, #hivm.address_space<cbuf>>
}
"""
FAILURE = ((512, 256), DMA, {model.DYNAMIC: False, model.STAGES: 2, model.PRELOAD: False})


def test_three_feature_matrix():
    layouts = list(model.cv_variants())
    variants = list(model.backend_variants())
    assert len(layouts) == len(set(map(model.cv_key, layouts))) == 55
    assert len(variants) == len({tuple(v.items()) for v in variants}) == 114
    assert all((model.STAGES in v) != (model.MODE in v) for v in variants)
    assert {v[model.VF] for v in variants} == set(model.VF_MODES)
    assert len({v[model.MODE] for v in variants if model.MODE in v}) == 16
    assert model.tiling_options({"BLOCK": 32, model.STAGES: 3, model.OUTER: True, model.VF: "all-op"}) == {"BLOCK": 32}


def test_dma_aliases_copies_preload_and_dynamic_unknown():
    prepared = model.AdapterModel(DMA)
    assert prepared.peak({model.STAGES: 1, model.PRELOAD: False}) == 256
    assert prepared.peak({model.STAGES: 1, model.PRELOAD: True}) == 512
    assert prepared.peak({model.STAGES: 3}) == 512
    assert prepared.peak({model.MODE: {"ub": 1, "gm": 2, "l1": 2, "l0c": 2}, model.PRELOAD: False}) == 256
    assert model.AdapterModel(DMA.replace("64xf32", "?xf32")).peak({}) is None


def test_vf_single_use_fanout_and_escape():
    vector = """
    %first = arith.addf %a, %b : tensor<64xf32>
    %second = math.exp %first : tensor<64xf32>
    %third = arith.addf %first, %second : tensor<64xf32>
    return %third : tensor<64xf32>
    """
    prepared = model.AdapterModel(vector)
    assert [prepared.peak({model.VF: mode}) for mode in model.VF_MODES] == [512, 256, 768]


def test_cv_uses_real_lowered_shape_and_calibration():
    calls = []

    def lower(cv):
        calls.append(cv)
        return DMA.replace("64xf32", str(64 * cv[model.SLOTS[0]]) + "xf32")

    rows = list(model.predict([model.Failure(*FAILURE[0], *FAILURE[1:])], lower))
    assert len(rows) == 6270 and len(calls) == 54
    assert {peak for opts, _, peak in rows if opts.get(model.SLOTS[0]) == 3} == {768, 1536}
    assert {peak for opts, _, peak in rows if not opts[model.DYNAMIC]} == {256, 512}


def _load_tuner(monkeypatch, config_count, failure):
    # Run the checked-in tuner methods with a fake compiler and timing backend.
    name = "triton.backends.ascend.runtime.ub_rescue"
    spec = importlib.util.spec_from_file_location(name, RUNTIME / "ub_rescue.py")
    rescue_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rescue_module)
    monkeypatch.setattr(rescue_module, "_adapter", lambda: model)
    calls = []
    fake = ModuleType("triton.backends.ascend.runtime.costmodel_runtime")

    def frontend(fn, config, args, launch, *_, adapter_only, adapter_metadata=None):
        assert adapter_only and model.VF not in launch and model.STAGES not in launch
        calls.append(config.kwargs)
        return DMA

    def score(fn, base, named_args, launch, candidates, policy, summary):
        summary["score_calls"] += 1
        return {config: 1.0 for config in candidates}, {}

    fake._materialize_costmodel_input = frontend
    fake.score_rescue_configs = score
    fake.select_costmodel_configs = lambda *a: pytest.fail("100% must not prune")
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    for module, fields in (("triton.compiler.errors", ["CompileTimeAssertionFailure", "MLIRCompilationError"]),
                           ("triton.runtime.errors", ["OutOfResources"]), ("triton.backends.ascend.reuse.context",
                                                                           ["exact_request_scope"])):
        mod = ModuleType(module)
        for field in fields:
            setattr(mod, field, nullcontext if field == "exact_request_scope" else ValueError)
        monkeypatch.setitem(sys.modules, module, mod)

    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(cpu_count=lambda logical: 4))
    async_triton = SimpleNamespace(
        AsyncCompileMode=lambda _: nullcontext(SimpleNamespace(raw_futures=[], future_kernels={})))
    ns = dict(
        vars(rescue_module), builtins=builtins, time=time, math=math, functools=functools,
        ThreadPoolExecutor=ThreadPoolExecutor, triton=async_triton, nullcontext=nullcontext,
        _remove_deprecated_npu_options=dict, knobs=SimpleNamespace(autotuning=SimpleNamespace(print=False),
                                                                   ascend=SimpleNamespace(bench_method="cpu")))
    common = ROOT / "python/triton/runtime/autotuner.py"
    config = next(x for x in ast.parse(common.read_text()).body if getattr(x, "name", "") == "Config")
    exec(compile(ast.Module(body=[config], type_ignores=[]), str(common), "exec"), ns)  # noqa: S102
    path = RUNTIME / "autotuner.py"
    cls = next(x for x in ast.parse(path.read_text()).body if getattr(x, "name", "") == "AutoTilingTuner")
    methods = {
        "_run_autotune", "_tune_and_launch", "_batch_bench", "_handle_compile_failure", "_bench_config",
        "_make_kernel_call", "_default_block_batching", "_get_cached_compile_failure", "_remember_compile_failure",
        "_filter_cached_compile_failures"
    }
    cls.bases = []
    cls.body = [x for x in cls.body if getattr(x, "name", "") in methods]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    tuner = ns["AutoTilingTuner"]()
    configs = [ns["Config"]({"BLOCK": 64, model.PRELOAD: False}, num_stages=s) for s in (2, 3)[:config_count]]

    def original(kwargs):
        tuner._ub_failures = dict.fromkeys(configs)
        return configs

    def run(*args, **kwargs):
        if model.DYNAMIC not in kwargs:
            if failure == "success":
                return "original"
            exc = ValueError("compile")
            if failure != "mixed" or kwargs.get("num_stages") == 2:
                error = RuntimeError("backend")
                error.ascend_ub_failure = FAILURE
                raise exc from error
            raise exc
        assert kwargs["BLOCK"] == 64
        if kwargs[model.PRELOAD] or (kwargs.get("num_stages") != 1 and dict(kwargs.get(model.MODE, ())).get("ub") != 1):
            raise ValueError("simulated vendor overflow")
        assert kwargs.get("num_stages") == 1 or (model.MODE in kwargs and "num_stages" not in kwargs)
        return kwargs[model.VF]

    def noop(*a, **k):
        pass

    def generate(*args, **kwargs):
        tuner.nargs = dict(zip(tuner.arg_names, args))
        return ("one", )

    tuner.__dict__.update(cache={}, arg_names=["input"], _a5_adapter_rescue=True, _user_config_diagnostics=None,
                          _compile_failure_cache={}, _compile_failure_cache_lock=threading.Lock(),
                          _get_jit_compile_cache_key=lambda *a, config, **k: config, costmodel_options=None,
                          _inject_grid_num_tiles=noop, generate_key_and_configs=generate, prune_configs=original,
                          nargs={"input": 0}, cache_results=False, enable_ubtuner=False, compile_parallel=False,
                          _record_user_config=noop, _record_user_timings=noop, pre_hook=noop, post_hook=noop,
                          auto_profile_dir=None, fn=SimpleNamespace(run=run), do_bench=lambda f, **k: 1
                          if f() == "ub-aware-op" else 2)
    return tuner, calls


@pytest.mark.parametrize("count", [1, 2])
def test_rescue_after_all_overflow_only_and_cache(monkeypatch, count):
    tuner, calls = _load_tuner(monkeypatch, count, "overflow")
    for _ in range(2):
        assert tuner._run_autotune(0, vf_fusion_mode="all-op") == "ub-aware-op"
    assert len(calls) == 54
    assert tuner.ub_rescue_stats["candidates"] == 6270
    assert tuner.ub_rescue_stats["retained"] == tuner.ub_rescue_stats["scored"] == 6270
    assert tuner.ub_rescue_stats["score_calls"] == 1
    assert len(tuner.ub_rescue_results) == 6270
    assert all(row["attempted"] and row["predicted_us"] == 1.0 for row in tuner.ub_rescue_results.values())
    assert tuner.ub_rescue_stats["benchmarked"] == 55 * 9 * 3
    # Only the non-DynamicCV route adds a second copy for preload.
    predicted_within = (1 + 54 * 2) * 9 * 3
    assert tuner.ub_rescue_stats["predicted_over"] == 6270 - predicted_within


def test_normal_and_mixed_failures_do_not_expand(monkeypatch):
    tuner, calls = _load_tuner(monkeypatch, 1, "success")
    assert tuner._run_autotune(0) == "original" and not calls
    tuner, calls = _load_tuner(monkeypatch, 2, "mixed")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="No valid triton configs|cached compile failures"):
            tuner._run_autotune(0)
    assert not calls


def test_parallel_submission_and_negative_cache(monkeypatch):
    tuner, calls = _load_tuner(monkeypatch, 2, "overflow")
    tuner.compile_parallel = True
    assert tuner._run_autotune(0) == "ub-aware-op"
    assert len(tuner._compile_failure_cache) == 2
    tuner.cache.clear()
    assert tuner._run_autotune(0) == "ub-aware-op"
    assert len(calls) == 108


def test_no_recursion_after_all_rescue_candidates_fail(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    original = tuner.fn.run

    def fail(*args, **kwargs):
        if model.DYNAMIC not in kwargs:
            return original(*args, **kwargs)
        raise ValueError("rescue compilation failed")

    tuner.fn.run = fail
    with pytest.raises(RuntimeError, match="no valid timings"):
        tuner._run_autotune(0)
    assert tuner.ub_rescue_stats["candidates"] == 6270 and not tuner.cache


@pytest.mark.parametrize("ub,perf", [(True, False), (False, True), (False, False)])
def test_independent_models_do_not_change_the_default_pool(monkeypatch, ub, perf):
    tuner, calls = _load_tuner(monkeypatch, 1, "overflow")
    tuner.costmodel_options = {"enable_ub": ub, "enable_perf": perf}

    def bench(*args, configs, **kwargs):
        return {configs[1]: 1.0} if configs[0].num_stages == 1 and not configs[0].kwargs[model.PRELOAD] else {}

    tuner._batch_bench = bench
    tuner._run_autotune(0)
    assert len(calls) == (54 if ub else 0)
    assert tuner.ub_rescue_stats["scored"] == (6270 if perf else 0)
    assert tuner.ub_rescue_stats["retained"] == 6270
    assert tuner.ub_rescue_stats["unknown"] == (0 if ub else 6270)


def test_lower_ratio_preserves_unscored_and_retries_if_primary_fails(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    tuner.costmodel_options = {"top_k": 0.5}
    mod = sys.modules["triton.backends.ascend.runtime.costmodel_runtime"]
    monkeypatch.setattr(model, "cv_variants", lambda: [{model.DYNAMIC: False}])
    monkeypatch.setattr(model, "backend_variants",
                        lambda: [{model.STAGES: 1, model.PRELOAD: False, model.VF: vf} for vf in model.VF_MODES])

    def score(fn, base, named_args, launch, candidates, policy, summary):
        return {candidates[0]: 1., candidates[1]: 2.}, {}

    def select(configs, scores, keys, ratio):
        assert len(configs) == 2 and ratio == 0.5
        return configs[:1], configs[1:]

    mod.score_rescue_configs = score
    mod.select_costmodel_configs = select
    batches = []

    def bench(*args, configs, **kwargs):
        batches.append([cfg.kwargs[model.VF] for cfg in configs])
        return {configs[0]: float("inf") if len(batches) == 1 else 1.}

    tuner._batch_bench = bench
    assert tuner._run_autotune(0) == "ub-aware-op"
    assert batches == [["max-parallel", "all-op"], ["ub-aware-op"]]
