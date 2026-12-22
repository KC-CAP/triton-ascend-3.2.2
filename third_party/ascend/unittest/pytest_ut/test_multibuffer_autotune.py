# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Exercise structured modes through Config, JSON caches and autotune without a device."""
import ast
import inspect
import itertools
import json
import math
import sys
from collections.abc import Mapping
from enum import IntEnum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

pytestmark = pytest.mark.backend("none")
ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "third_party" / "ascend" / "backend"
MODE = {"gm": 4, "l1": 2, "l0c": 1, "ub": 2}
MODE_PAIRS = tuple(sorted(MODE.items()))


def _load_definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [
        node for node in tree.body if getattr(node, "name", None) in names or (isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names for target in node.targets))
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


@pytest.fixture
def tuning(monkeypatch):
    namespace = dict(Any=Any, Dict=Dict, List=List, Optional=Optional, itertools=itertools,
                     _remove_deprecated_npu_options=lambda value: dict(value))
    _load_definitions(ROOT / "python/triton/runtime/autotuner.py", {"Config"}, namespace)
    utils = ModuleType("triton.backends.ascend.utils")
    _load_definitions(BACKEND / "utils.py", {"_multibuffer_mode_to_tuple"}, utils.__dict__)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    namespace["_multibuffer_mode_to_tuple"] = utils._multibuffer_mode_to_tuple
    runtime = ModuleType("triton.runtime.autotuner")
    runtime.Config = namespace["Config"]
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    _load_definitions(BACKEND / "runtime/__init__.py", {"_patch_config_init"}, namespace)
    namespace["_patch_config_init"]()
    _load_definitions(BACKEND / "ub_recovery.py", {"_RECOVERY_OPTIONS", "adjustable_ub_options"}, namespace)
    namespace.update(IntEnum=IntEnum, auto=auto)
    _load_definitions(BACKEND / "utils.py",
                      {"AscendArchGen", "_ARCH_TABLE", "_match_arch_entry", "_resolve_arch", "is_register_based_arch"},
                      namespace)
    names = {
        "_ALL_PARAMS",
        "_DEFAULTS",
        "_VALID_VALUES",
        "_CUBE_PARAMS",
        "_MIXCV_PARAMS",
        "_VECTOR_PARAMS",
        "_VALIDATION_RULES",
        "_check_boolean_list",
        "_check_string_in_set",
        "_check_int_in_set",
        "_check_multibuffer_mode_list",
        "BaseAutotuner",
        "CubeAutotuner",
        "MixcvAutotuner",
        "VectorAutotuner",
        "get_max_configs",
        "max_autotune",
        "_normalize_config_hints",
        "_multibuffer_to_num_stages",
        "_DEFAULT_HINT_NUM_STAGES",
        "_clone_config_with_kwargs",
        "_expand_configs_with_hints",
        "_expand_automatic_ub_configs",
        "_validate_config_hint_values",
        "_DEFAULT_COMPILE_MODE",
    }
    _load_definitions(BACKEND / "runtime/autotuner.py", names, namespace)
    namespace["autotune"] = lambda **options: lambda fn: options
    namespace["_get_constexpr_candidates_from_fn"] = lambda _fn: []
    namespace["get_byte_per_numel"] = lambda _dtype: 4
    tree = ast.parse((BACKEND / "runtime/autotuner.py").read_text())
    tuner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AutoTilingTuner")
    generate = next(node for node in tuner.body if getattr(node, "name", None) == "generate_key_and_configs")
    exec(compile(ast.Module(body=[generate], type_ignores=[]), str(BACKEND / "runtime/autotuner.py"), "exec"),
         namespace)
    return SimpleNamespace(**namespace)


@pytest.mark.parametrize("entry", ["autotune", "max_autotune"])
def test_950_automatic_space_honors_explicit_values(tuning, entry):
    from third_party.ascend.costmodel.ub import parameters as p

    config = tuning.Config({"BLOCK": 64, p.SLOTS[0]: 1})
    configs = [config] if entry == "autotune" else tuning.get_max_configs(config, "mixcv")
    for candidate in configs:
        json.dumps(candidate.__dict__)
    caps = (True, False, tuple(p.FLAGS.values()))
    expanded = tuning._expand_automatic_ub_configs(configs, {p.VF: "max-parallel"}, {}, caps, "mix")
    assert all(c.kwargs["BLOCK"] == 64 and c.kwargs[p.SLOTS[0]] == 1 for c in expanded)
    assert all(not set((*p.INACTIVE, p.VF, p.DYNAMIC)).intersection(c.kwargs) for c in expanded)
    assert any(p.MODE in c.kwargs for c in expanded)
    assert any(c.kwargs.get(p.PRELOAD) is False for c in expanded)
    assert all(c.num_stages is None for c in expanded if p.MODE in c.kwargs)
    assert len(expanded) == len(set(expanded))


def test_950_ignored_public_axes_are_deduplicated(tuning):
    from third_party.ascend.costmodel.ub import parameters as p
    configs = [tuning.Config({"BLOCK": 64, "tile_mix_vector_loop": n, "vf_merge_level": n % 2}) for n in (1, 2)]
    caps = (True, False, tuple(p.FLAGS.values()))
    expanded = tuning._expand_automatic_ub_configs(configs, {}, {}, caps, "vector")
    assert expanded == tuning._expand_automatic_ub_configs(configs[:1], {}, {}, caps, "vector")
    assert not any(set(p.INACTIVE).intersection(c.kwargs) for c in expanded)
    assert "tile_mix_vector_loop" in configs[0].kwargs


def test_950_auto_vector_and_stage_lock(tuning):
    from third_party.ascend.costmodel.ub import parameters as p

    caps = (True, False, tuple(p.FLAGS.values()))
    configs = [tuning.Config({"BLOCK": 64}, num_stages=2)]
    expanded = tuning._expand_automatic_ub_configs(configs, {}, {}, caps, "vector")
    assert len(expanded) == 4
    assert {c.kwargs.get(p.VF) for c in expanded} == {None, "ub-aware-op", "all-op"}
    assert all(c.num_stages == 2 and p.MODE not in c.kwargs for c in expanded)
    assert {tuple(set(c.kwargs) - {"BLOCK"}) for c in expanded} == {(), (p.PRELOAD, ), (p.VF, )}


def test_multibuffer_dictionary_config_survives_json_cache(tuning):
    config = tuning.Config({"multibuffer_mode": MODE})
    assert config.num_stages is None
    assert "num_stages" not in config.all_kwargs()
    assert config.kwargs["multibuffer_mode"] == MODE_PAIRS
    restored = tuning.Config(**json.loads(json.dumps(config.__dict__)))
    assert restored == config
    assert hash(restored) == hash(config)


@pytest.mark.parametrize("name", ["CubeAutotuner", "MixcvAutotuner", "VectorAutotuner"])
def test_multibuffer_mode_presets_keep_existing_options(tuning, name):
    generator = getattr(tuning, name)
    modes = [MODE, {"future": 0}]
    configs = generator.get_configs(multibuffer_mode=modes)
    assert configs and {config.kwargs["multibuffer_mode"]
                        for config in configs} == {tuple(sorted(mode.items()))
                                                   for mode in modes}
    assert all(config.num_stages is None for config in configs)
    baseline = {tuple(sorted(config.kwargs.items())) for config in generator.get_configs()}
    assert {
        tuple(sorted((key, value)
                     for key, value in config.kwargs.items()
                     if key != "multibuffer_mode"))
        for config in configs
    } == baseline


def test_multibuffer_legacy_presets_keep_their_defaults(tuning):
    configs = tuning.MixcvAutotuner.get_configs()
    assert len(configs) == 8
    assert all(config.num_stages == 2 and "multibuffer_mode" not in config.kwargs for config in configs)
    assert {config.kwargs["set_workspace_multibuffer"] for config in configs} == {2, 4}
    assert all(config.kwargs["limit_auto_multi_buffer_of_local_buffer"] == "no-l0c" for config in configs)
    assert all(config.kwargs["limit_auto_multi_buffer_only_for_local_buffer"] is False for config in configs)


def test_multibuffer_explicit_legacy_preset_values_survive(tuning):
    configs = tuning.MixcvAutotuner.get_configs(multibuffer_mode=[MODE], set_workspace_multibuffer=[2, 4],
                                                limit_auto_multi_buffer_of_local_buffer=["no-l0c"])
    assert configs and {config.kwargs["set_workspace_multibuffer"] for config in configs} == {2, 4}
    assert all(config.kwargs["limit_auto_multi_buffer_of_local_buffer"] == "no-l0c" for config in configs)


@pytest.mark.parametrize("mode_in_base", [False, True])
def test_multibuffer_max_configs_keep_existing_options(tuning, mode_in_base):
    base = tuning.Config({"multibuffer_mode": MODE} if mode_in_base else {}, num_stages=None)
    kwargs = {} if mode_in_base else {"multibuffer_mode": [MODE]}
    configs = tuning.get_max_configs(base, kernel_type="mixcv", **kwargs)
    assert configs and all(config.kwargs["multibuffer_mode"] == MODE_PAIRS for config in configs)
    assert all(config.num_stages is None for config in configs)
    baseline = tuning.get_max_configs(tuning.Config({}, num_stages=2), kernel_type="mixcv")
    assert {
        tuple(sorted((key, value)
                     for key, value in config.kwargs.items()
                     if key != "multibuffer_mode"))
        for config in configs
    } == {tuple(sorted(config.kwargs.items()))
          for config in baseline}


def test_multibuffer_max_configs_preserve_explicit_old_values(tuning):
    base = tuning.Config({"multibuffer_mode": MODE, "limit_auto_multi_buffer_of_local_buffer": "no-l0c"})
    configs = tuning.get_max_configs(base, kernel_type="mixcv", set_workspace_multibuffer=[2, 4])
    assert {config.kwargs["set_workspace_multibuffer"] for config in configs} == {2, 4}
    assert all(config.kwargs["limit_auto_multi_buffer_of_local_buffer"] == "no-l0c" for config in configs)


def test_max_autotune_accepts_tiling_only_configs_and_forwards_ub_policy(tuning):
    policy = {"costmodel": {"top_k": 0.5, "ub_budget_bytes": 200 * 1024}}
    configs = [tuning.Config({"BLOCK": 128}), tuning.Config({"BLOCK": 256})]
    decorated = tuning.max_autotune(configs, ["n"], kernel_type="vector", prune_configs_by=policy)(object())

    assert decorated["prune_configs_by"] is policy
    assert [config.kwargs["BLOCK"] for config in decorated["configs"]] == [128, 256]
    assert all(config.all_kwargs()["enable_ubuf_saving"] is True for config in decorated["configs"])
    assert all(config.num_stages == 3 for config in decorated["configs"])


@pytest.mark.parametrize("mode_in_base", [False, True])
def test_multibuffer_hints_preserve_explicit_switch(tuning, mode_in_base):
    hints = {"multibuffer": [False, True]}
    if not mode_in_base:
        hints["multibuffer_mode"] = [MODE]
    assert tuning._normalize_config_hints(hints, inject_default_num_stages=True,
                                          has_multibuffer_mode=mode_in_base) == hints


def test_multibuffer_legacy_hints_keep_stage_expansion(tuning):
    assert tuning._normalize_config_hints({"multibuffer": [False, True]}) == {"num_stages": [1, 2]}


@pytest.mark.parametrize("value,valid", [
    ([MODE], True),
    ([list(MODE_PAIRS)], True),
    ([{"future": -1}], True),
    ([{}], True),
    (["[(gm,2)]"], False),
    ([{"gm": 2.0}], False),
    ([{"gm": True}], False),
    ([{1: 2}], False),
    ([None], False),
    ([], False),
])
def test_multibuffer_tuning_values_require_string_keys_and_integer_counts(tuning, value, valid):
    assert tuning._VALIDATION_RULES["multibuffer_mode"]["check"](value, "multibuffer_mode") is valid


def test_multibuffer_dictionary_is_copied_for_config_hashing(tuning):
    mode = dict(MODE)
    config = tuning.Config({"multibuffer_mode": mode})
    before = hash(config)
    mode["gm"] = 99
    assert config.kwargs["multibuffer_mode"] == MODE_PAIRS
    assert hash(config) == before


@pytest.mark.parametrize("stages", [0, 1, 2, 3])
@pytest.mark.parametrize("mode", [MODE, {}])
def test_multibuffer_config_rejects_num_stages(tuning, stages, mode):
    with pytest.raises(ValueError, match="num_stages and multibuffer_mode cannot be specified together"):
        tuning.Config({"multibuffer_mode": mode}, num_stages=stages)


def test_multibuffer_config_default_and_explicit_none(tuning):
    assert tuning.Config({}).num_stages == 3
    assert tuning.Config({}, num_stages=None).num_stages is None
    assert tuning.Config({"multibuffer_mode": MODE}, num_stages=None).num_stages is None


@pytest.mark.parametrize("name", ["CubeAutotuner", "MixcvAutotuner", "VectorAutotuner"])
def test_multibuffer_presets_reject_explicit_num_stages(tuning, name):
    with pytest.raises(ValueError, match="num_stages and multibuffer_mode cannot be specified together"):
        getattr(tuning, name).get_configs(multibuffer_mode=[MODE], num_stages=[2])


@pytest.mark.parametrize("mode_in_base", [False, True])
def test_multibuffer_max_configs_reject_explicit_num_stages(tuning, mode_in_base):
    if mode_in_base:
        base = tuning.Config({"multibuffer_mode": MODE})
        kwargs = {"num_stages": [2]}
    else:
        base = tuning.Config({}, num_stages=2)
        kwargs = {"multibuffer_mode": [MODE]}
    with pytest.raises(ValueError, match="num_stages and multibuffer_mode cannot be specified together"):
        tuning.get_max_configs(base, **kwargs)


@pytest.mark.parametrize("mode_in_base", [False, True])
def test_multibuffer_hints_reject_explicit_num_stages(tuning, mode_in_base):
    hints = {"num_stages": [2]}
    if not mode_in_base:
        hints["multibuffer_mode"] = [MODE]
    with pytest.raises(ValueError, match="num_stages and multibuffer_mode cannot be specified together"):
        tuning._normalize_config_hints(hints, has_multibuffer_mode=mode_in_base)


def _auto_tuner(tuning, hints=None, user_configs=(), generated_configs=()):
    tuner = SimpleNamespace(
        arg_names=["x"],
        keys=[],
        fn=object(),
        cache={},
        axis_arg_names={},
        _raw_config_hints=hints or {},
        user_configs=list(user_configs),
        gen_configs=[],
        auto_gen_config=True,
        _automatic_ub_search_key=lambda _kwargs: None,
        _autoparse_axis_params=lambda _args: None,
    )
    tuner._gen_tile_configs = lambda *_args: setattr(tuner, "gen_configs", list(generated_configs))
    return tuner


def test_automatic_ub_expands_default_options_for_autotune_and_max_autotune(tuning):
    base = tuning.Config({"BLOCK": 32})
    via_max = tuning.get_max_configs(base, kernel_type="vector")[0]
    for config, expected in ((base, {None, True}), (via_max, {False, True})):
        expanded = tuning._expand_automatic_ub_configs([config], {}, {}, (True, True))
        assert expanded[0] is config
        assert len(expanded) == 4
        assert {cfg.num_stages for cfg in expanded} == {1, 3}
        assert {cfg.kwargs.get("enable_ubuf_saving") for cfg in expanded} == expected
        assert all(cfg.kwargs["BLOCK"] == 32 for cfg in expanded)


def test_automatic_ub_respects_explicit_configuration_and_tool_support(tuning):
    stage = tuning.Config({"BLOCK": 32}, num_stages=3)
    saved = tuning.Config({"BLOCK": 32, "enable_ubuf_saving": False})
    mode = tuning.Config({"BLOCK": 32, "multibuffer_mode": MODE})
    expand = tuning._expand_automatic_ub_configs
    assert [item.num_stages for item in expand([stage], {}, {}, (True, True))] == [3, 3]
    assert [item.num_stages for item in expand([saved], {}, {}, (True, True))] == [3, 1]
    assert expand([stage], {}, {"enable_ubuf_saving"}, (True, True)) == [stage]
    assert expand([stage], {"enable_ubuf_saving": None}, {}, (True, True)) == [stage]
    assert expand([stage], {}, {}, (True, False)) == [stage]
    assert expand([mode], {}, {}, (True, True)) == [mode]


def test_automatic_ub_selection_has_a_separate_autotune_key(tuning):
    tuner = _auto_tuner(tuning, user_configs=(tuning.Config({"BLOCK": 32}), ))
    args = SimpleNamespace(dtype="float32")
    original = tuning.generate_key_and_configs(tuner, args)
    tuner._automatic_ub_search_key = lambda _: ("Ascend910B2", (True, True), ())
    automatic = tuning.generate_key_and_configs(tuner, args)
    assert automatic[:-1] == original
    assert automatic[-1] == ("automatic_ub", ("Ascend910B2", (True, True), ()))


def test_costmodel_experiments_have_separate_autotune_keys(tuning):
    tuner = _auto_tuner(tuning, user_configs=(tuning.Config({"BLOCK": 32}), ))
    keys = set()
    for ub, perf in itertools.product((True, False), repeat=2):
        tuner.costmodel_options = {"enable_ub": ub, "enable_perf": perf}
        keys.add(tuning.generate_key_and_configs(tuner, SimpleNamespace(dtype="float32")))
    assert len(keys) == 4


def _costmodel_tuner(tuning, monkeypatch, arch, prune_configs_by=None):
    calls = []

    def filter_configs(fn, configs, args, kwargs, policy):
        calls.append((configs, policy))
        return configs[:2], configs[2:]

    backend = SimpleNamespace(prune_configs_by_costmodel=filter_configs)
    target = SimpleNamespace(backend="npu", arch=arch)
    compiler = ModuleType("triton.compiler.compiler")
    compiler.make_backend = lambda current: backend if current is target else None
    monkeypatch.setitem(sys.modules, compiler.__name__, compiler)
    driver = SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: target))
    runtime = SimpleNamespace(driver=driver, JITFunction=SimpleNamespace, Heuristics=type("Heuristics", (), {}))
    knobs = SimpleNamespace(compilation=SimpleNamespace(override=False), autotuning=SimpleNamespace(cache=False),
                            runtime=SimpleNamespace(add_stages_inspection_hook=None, interpret=False))
    backend.help_text = "--mlir-print-ir-before=<pass>\n--enable-auto-multi-buffer\n--enable-ubuf-saving"
    namespace = dict(KernelInterface=object, triton=SimpleNamespace(runtime=runtime), knobs=knobs,
                     AutotunerError=RuntimeError, inspect=inspect, Mapping=Mapping, Dict=Dict, Optional=Optional,
                     driver=driver, math=math, is_register_based_arch=tuning.is_register_based_arch,
                     _probe_bishengir_compile_help=lambda: backend.help_text,
                     _expand_automatic_ub_configs=tuning._expand_automatic_ub_configs)
    base_path = ROOT / "python/triton/runtime/autotuner.py"
    base = next(node for node in ast.parse(base_path.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == "Autotuner")
    base.body = [
        node for node in base.body if getattr(node, "name", None) in
        {"__init__", "_early_prune_configs", "_prune_by_perf_model", "_apply_costmodel"}
    ]
    exec(compile(ast.Module(body=[base], type_ignores=[]), str(base_path), "exec"), namespace)
    path = BACKEND / "runtime/autotuner.py"
    tuner = next(node for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.ClassDef) and node.name == "AutoTilingTuner")
    tuner.body = [
        node for node in tuner.body
        if getattr(node, "name", None) in {"prune_configs", "_automatic_ub_search_key", "_expand_costmodel_configs"}
    ]
    exec(compile(ast.Module(body=[tuner], type_ignores=[]), str(path), "exec"), namespace)
    configs = [tuning.Config({"BLOCK": 32}), tuning.Config({"BLOCK": 64})]
    instance = namespace["AutoTilingTuner"](lambda: None, [], configs, [], None, None,
                                            prune_configs_by=prune_configs_by)
    instance.fn, instance.nargs = SimpleNamespace(pre_run_hooks=()), {}
    instance.enable_ubtuner = False
    instance._raw_config_hints = {}
    instance._automatic_ub_search = instance._automatic_ub_search_key({})
    return instance, backend, calls


@pytest.mark.parametrize("arch,count", [("Ascend910B2", 8), ("Ascend950PR", 4), ("Ascend910_9579", 4)])
def test_ascend_prune_expands_existing_tilings_before_automatic_ub_filter(tuning, monkeypatch, arch, count):
    instance, backend, calls = _costmodel_tuner(tuning, monkeypatch, arch)
    assert instance._automatic_ub_search == (arch, (True, count == 8), ())
    assert instance._automatic_ub_search_key({"compile_mode": "simt_only"}) is None
    assert instance._automatic_ub_search_key({"num_stages": 2}) is None
    instance._raw_config_hints = {}
    assert instance.prune_configs({}, automatic_ub=False) == instance.configs
    assert not calls
    primary = instance.prune_configs({})
    expanded, policy = calls[0]
    assert policy == {"enable_ub": True, "enable_perf": False}
    assert len(expanded) == count and primary == expanded[:2]
    assert {cfg.num_stages for cfg in expanded} == {1, 3}
    if count == 4:
        assert all("enable_ubuf_saving" not in cfg.kwargs for cfg in expanded)
    assert instance._costmodel_fallback_configs == expanded[2:]
    backend.help_text += "\n--multibuffer-mode=<value>\n--enable-preload\n--vf-fusion-mode=<value>"
    instance.parser_mode = "mix"
    instance._automatic_ub_search = instance._automatic_ub_search_key({})
    instance.prune_configs({})
    enhanced, _ = calls[-1]
    if arch.startswith("Ascend910B"):
        assert enhanced == expanded
    else:
        assert len(enhanced) > len(expanded)
        assert any(c.kwargs.get("vf_fusion_mode") == "ub-aware-op" for c in enhanced)
        assert any(c.kwargs.get("buf_slot_num_of_crosscore") == 1 for c in enhanced)
        assert all("set_workspace_multibuffer" not in c.kwargs for c in enhanced)
        assert any("multibuffer_mode" in c.kwargs and c.num_stages is None for c in enhanced)


def test_joint_policy_expands_after_user_pruning_and_calls_backend_once(tuning, monkeypatch):
    early = []

    def prune(configs, args):
        early.append(len(configs))
        return configs[:1]

    policy = {"enable_ub": True, "enable_perf": True, "top_k": 0.5}
    tuner, backend, calls = _costmodel_tuner(tuning, monkeypatch, "Ascend950PR",
                                             {"early_config_prune": prune, "costmodel": policy})
    selected = tuner.prune_configs({})
    assert early == [2] and calls == [(selected, policy)]
    assert len(selected) == 2 and {c.kwargs["BLOCK"] for c in selected} == {32}
    backend.prune_configs_by_costmodel = lambda *args: ([], [])
    with pytest.raises(RuntimeError, match="UB model rejected all"):
        tuner.prune_configs({})


def test_all_costmodel_modes_expand_the_same_a5_candidates(tuning, monkeypatch):
    pools = []
    for policy in [False] + [{"enable_ub": ub, "enable_perf": perf}
                             for ub, perf in itertools.product((False, True), repeat=2)]:
        tuner, backend, calls = _costmodel_tuner(tuning, monkeypatch, "Ascend950PR", {"costmodel": policy})
        backend.help_text += "\n--multibuffer-mode=<value>\n--enable-preload\n--vf-fusion-mode=<value>"
        tuner.parser_mode = "mix"
        tuner._automatic_ub_search = tuner._automatic_ub_search_key({})
        selected = tuner.prune_configs({})
        if policy and any(policy.values()):
            assert len(calls) == 1
            pools.append(calls[0][0])
        else:
            assert not calls
            pools.append(selected)
    assert len(pools[0]) > 4
    assert all(pool == pools[0] for pool in pools)


def test_user_perf_model_is_preserved(tuning, monkeypatch):
    options = {"perf_model": lambda BLOCK, **kw: -BLOCK, "top_k": 1}
    tuner, _, calls = _costmodel_tuner(tuning, monkeypatch, "Ascend950PR", options)
    assert tuner.prune_configs({}) == tuner.configs[1:]
    assert not calls
    with pytest.raises(ValueError, match="mutually exclusive"):
        _costmodel_tuner(tuning, monkeypatch, "Ascend950PR", dict(options, costmodel=True))
    options["costmodel"] = {"enable_perf": False}
    tuner, _, calls = _costmodel_tuner(tuning, monkeypatch, "Ascend950PR", options)
    assert tuner.prune_configs({}) == tuner.configs[:1]
    assert len(calls) == 1


def test_user_perf_model_sees_only_ub_survivors(tuning, monkeypatch):
    seen = []

    def score(BLOCK, num_stages, **kwargs):
        seen.append((BLOCK, num_stages))
        return BLOCK

    options = {"perf_model": score, "top_k": 0.5, "costmodel": {"enable_perf": False}}
    tuner, backend, _ = _costmodel_tuner(tuning, monkeypatch, "Ascend950PR", options)
    backend.prune_configs_by_costmodel = lambda fn, configs, *args: (configs[1:], [])
    assert len(tuner.prune_configs({})) == 2
    assert len(seen) == 3 and (32, 3) not in seen


@pytest.mark.parametrize("key", ["enable_ub", "enable_perf"])
def test_costmodel_switches_require_booleans(tuning, monkeypatch, key):
    with pytest.raises(TypeError, match=key):
        _costmodel_tuner(tuning, monkeypatch, "Ascend950PR", {"costmodel": {key: 1}})


@pytest.mark.parametrize("mode_in_hints", [False, True])
@pytest.mark.parametrize("has_generated_config", [False, True])
def test_multibuffer_auto_configs_drop_generated_stage_defaults(tuning, mode_in_hints, has_generated_config):
    hints = {"multibuffer_mode": [MODE]} if mode_in_hints else {}
    launch = {} if mode_in_hints else {"multibuffer_mode": MODE}
    generated = [tuning.Config({}, num_stages=1)] if has_generated_config else []
    tuner = _auto_tuner(tuning, hints=hints, generated_configs=generated)
    tuning.generate_key_and_configs(tuner, SimpleNamespace(dtype="float32"), **launch)
    assert tuner.configs
    for config in tuner.configs:
        options = dict(config.all_kwargs(), **launch)
        assert dict(options["multibuffer_mode"]) == MODE
        assert "num_stages" not in options


@pytest.mark.parametrize("source", ["launch", "hints", "config_mode", "config_stages"])
def test_multibuffer_auto_configs_reject_explicit_conflicts_before_generation(tuning, source):
    launch, hints, configs = {}, {}, []
    if source == "launch":
        launch = {"num_stages": 2, "multibuffer_mode": MODE}
    elif source == "hints":
        hints = {"num_stages": [2], "multibuffer_mode": [MODE]}
    elif source == "config_mode":
        configs = [tuning.Config({"multibuffer_mode": MODE})]
        launch = {"num_stages": 2}
    else:
        configs = [tuning.Config({}, num_stages=2)]
        launch = {"multibuffer_mode": MODE}
    tuner = _auto_tuner(tuning, hints=hints, user_configs=configs)

    def unexpected_generation(*_args):
        raise AssertionError("Conflicting options reached tile generation")

    tuner._gen_tile_configs = unexpected_generation
    with pytest.raises(ValueError, match="num_stages and multibuffer_mode cannot be specified together"):
        tuning.generate_key_and_configs(tuner, SimpleNamespace(dtype="float32"), **launch)


def test_multibuffer_launch_mode_prevents_default_stage_hints(tuning):
    tuner = _auto_tuner(tuning, hints={"enable_ubuf_saving": [True]}, user_configs=[tuning.Config({}, num_stages=None)])
    tuning.generate_key_and_configs(tuner, SimpleNamespace(dtype="float32"), multibuffer_mode=MODE)
    assert "num_stages" not in tuner.config_hints
    assert all(config.num_stages is None for config in tuner.configs)


def test_multibuffer_dictionary_order_does_not_change_config_hash(tuning):
    config = tuning.Config({"multibuffer_mode": MODE})
    reordered = tuning.Config({"multibuffer_mode": dict(reversed(list(MODE.items())))})
    assert reordered == config
    assert hash(reordered) == hash(config)
    assert {config: "cached"}[reordered] == "cached"


def test_multibuffer_dictionary_order_does_not_change_autotune_key(tuning):
    tuner = _auto_tuner(tuning)
    arg = SimpleNamespace(dtype="float32")
    key = tuning.generate_key_and_configs(tuner, arg, multibuffer_mode=MODE)
    reordered = tuning.generate_key_and_configs(tuner, arg, multibuffer_mode=dict(reversed(list(MODE.items()))))
    assert {key: "cached"}[reordered] == "cached"
    changed = tuning.generate_key_and_configs(tuner, arg, multibuffer_mode={**MODE, "ub": 8})
    assert changed != key
