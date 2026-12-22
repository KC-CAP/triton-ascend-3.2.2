from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional

from triton.runtime.cache import get_cache_manager

try:
    from triton.runtime.cache import triton_key as _triton_key
except ImportError:
    _triton_key = None


def _costmodel_cache_namespace() -> str:
    """Return a stable hex key accepted by triton.runtime.cache manager."""
    if _triton_key is None:
        raw = "costmodel_release322"
    else:
        try:
            raw = f"costmodel_{_triton_key()}"
        except Exception:
            raw = "costmodel_release322"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


_COSTMODEL_MEM_CACHE: Dict[str, float] = {}


def run_costmodel(ttir_or_path, extra_args=None, dump_ir_on_error=False):
    args = list(extra_args or [])
    if "-allow-unregistered-dialect" not in args:
        args.append("-allow-unregistered-dialect")

    from triton._C.libtriton import ascend as ascend_capi

    if os.path.exists(str(ttir_or_path)):
        with open(str(ttir_or_path), "r", encoding="utf-8") as f:
            mlir_text = f.read()
    else:
        mlir_text = ttir_or_path

    try:
        return ascend_capi.run_costmodel_inproc(mlir_text, args)
    except Exception as exc:
        if dump_ir_on_error and os.path.exists(str(ttir_or_path)):
            print(f"IR 文件: {ttir_or_path}")
        print(f"in-process costmodel failed: {exc}")
        return None


def make_costmodel_cache_key(ttir: str, extra_args: Optional[List[str]], hardware_config: str = "") -> str:
    h = hashlib.sha256()
    h.update(ttir.encode("utf-8"))
    h.update(b"|")
    if extra_args:
        h.update(" ".join(extra_args).encode("utf-8"))
    h.update(b"|")
    h.update(b"inproc_costmodel_v4_profile_contents")
    if hardware_config and os.path.isfile(hardware_config):
        h.update(hashlib.sha256(Path(hardware_config).read_bytes()).digest())
    for switch in ("ASCEND_COSTMODEL_TILE_MIX_MODEL", "ASCEND_COSTMODEL_WORKSPACE_MULTIBUFFER_MODEL",
                   "ASCEND_COSTMODEL_DYNAMIC_CV_SEGMENT_DAG_MODEL"):
        h.update(b"|")
        value = os.getenv(switch)
        h.update(b"-" if value is None else b"+" + value.encode("utf-8"))
    return h.hexdigest()


def load_costmodel_latency(cache_key: str) -> Optional[float]:
    cached = _COSTMODEL_MEM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cache_manager = get_cache_manager(_costmodel_cache_namespace())
    file_name = f"{cache_key}.json"
    payload_path = cache_manager.get_file(file_name)
    if payload_path is None:
        return None

    try:
        with open(payload_path, "r", encoding="utf-8") as f:
            parsed = json.load(f)
        latency = float(parsed["latency"])
        _COSTMODEL_MEM_CACHE[cache_key] = latency
        return latency
    except Exception:
        return None


def store_costmodel_latency(cache_key: str, latency: float) -> None:
    _COSTMODEL_MEM_CACHE[cache_key] = latency
    cache_manager = get_cache_manager(_costmodel_cache_namespace())
    file_name = f"{cache_key}.json"
    cache_manager.put(json.dumps({"latency": latency}), file_name, binary=False)


def parse_latency(stdout: str) -> float:
    import re

    match = re.search(r"Estimated Time:\s+([0-9.]+)\s*us", stdout)
    return float(match.group(1)) if match else float("inf")


def _warn_costmodel(msg: str) -> None:
    warnings.warn(f"costmodel_bench: {msg}", RuntimeWarning)


def _resolve_default_hardware_config() -> str:
    candidates = [
        os.path.join(os.path.dirname(__file__), "../../../costmodel/configs/ascend_910b.json"),
        os.path.join(os.path.dirname(__file__), "../../../../third_party/ascend/costmodel/configs/ascend_910b.json"),
        os.path.join(os.path.dirname(__file__), "../../../../../third_party/ascend/costmodel/configs/ascend_910b.json"),
    ]
    for candidate in candidates:
        path = os.path.abspath(candidate)
        if os.path.exists(path):
            return path
    return ""


def _build_costmodel_extra_args(arg_bindings: str, hardware_config: str = "", compile_params: str = ""):
    options = []
    if arg_bindings:
        options.append(f"arg-bindings={arg_bindings}")
    hardware_config = hardware_config or ("" if arg_bindings else _resolve_default_hardware_config())
    if hardware_config:
        options.append(f"hardware-config={hardware_config}")
    if compile_params:
        options.append(f"compile-params={compile_params}")
    return ["-ascend-perf-model", " ".join(options)] if options else ["-ascend-perf-model"]


def _normalize_costmodel_item(item):
    if not isinstance(item, dict):
        return None, float("inf"), None

    config = item.get("config")
    if config is None:
        return None, float("inf"), None

    ttir = item.get("ttir")
    if not ttir:
        return config, float("inf"), None

    arg_bindings = item.get("arg_bindings", "")
    hardware_config = item.get("hardware_config", "")
    compile_params = item.get("compile_params", "")
    return config, None, (config, ttir, arg_bindings, hardware_config, compile_params)


def _eval_one_costmodel_item(item):
    config, ttir, arg_bindings, hardware_config, compile_params = item
    extra_args = _build_costmodel_extra_args(arg_bindings, hardware_config, compile_params)
    cache_key = make_costmodel_cache_key(ttir, extra_args, hardware_config)
    cached = load_costmodel_latency(cache_key)
    if cached is not None:
        return config, cached

    output = run_costmodel(ttir_or_path=ttir, extra_args=extra_args)
    latency = float("inf") if output is None else parse_latency(output)
    if math.isfinite(latency) and latency > 0:
        store_costmodel_latency(cache_key, latency)
    return config, latency


def costmodel_bench(config_ttir_item):
    """Evaluate one candidate config with costmodel from a prebuilt TTIR payload.

    Args:
        config_ttir_item (dict): Per-config payload containing:
            - ``config``: config object returned as the result key.
            - ``ttir`` (str): TTIR text for costmodel evaluation.
            - ``arg_bindings`` (str, optional): Runtime bindings string passed
              to costmodel (for example ``"arg3=98432,pid_x=0"``).
            - ``hardware_config`` (str, optional): Target hardware JSON path.
            - ``compile_params`` (str, optional): Comma-separated scheduling options,
              for example ``"set_workspace_multibuffer=2,multibuffer=true"``.

    Returns:
        tuple: ``(config, latency_us)``. ``latency_us`` is ``float("inf")``
            when TTIR is missing/invalid or evaluation fails. Invalid items
            without a config return ``(None, float("inf"))``.
    """
    try:
        config, fallback_latency, pending_item = _normalize_costmodel_item(config_ttir_item)
        if config is None:
            return None, fallback_latency
        if pending_item is None:
            return config, fallback_latency
        return _eval_one_costmodel_item(pending_item)
    except Exception as exc:
        _warn_costmodel(f"unexpected failure: {exc}")
        if isinstance(config_ttir_item, dict) and config_ttir_item.get("config") is not None:
            return config_ttir_item["config"], float("inf")
        return None, float("inf")


def resolve_autotune_hardware_config(target_arch, override=""):
    if override:
        candidates = [Path(override).expanduser()]
    else:
        arch = re.sub(r"[^a-z0-9]", "", str(target_arch).lower())
        if arch.startswith(("ascend910b", "ascend91093")):
            filename = "ascend_910b.json"
        elif arch.startswith(("ascend91095", "ascend950", "davidv100", "david100", "dv100")):
            filename = "ascend_davidv100.json"
        else:
            raise ValueError(f"no Ascend cost model profile for target {target_arch!r}")
        runtime_dir = Path(__file__).resolve().parent
        candidates = [
            root / "costmodel" / "configs" / filename for root in (runtime_dir.parent, runtime_dir.parent.parent)
        ]
    for path in candidates:
        if path.is_file():
            if not isinstance(json.loads(path.read_bytes()), dict):
                raise ValueError(f"hardware profile must be a JSON object: {path}")
            return str(path.resolve())
    raise FileNotFoundError(f"Ascend cost model profile not found: {candidates[0]}")


def costmodel_compile_params(options):
    # num_stages supplies a local-buffer default. An explicit multibuffer
    # value must win when both are present in the compiler options.
    names = (
        "enable_dynamic_cv_pipeline",
        "compile_on_910_95",
        "buf_slot_num_of_veccore",
        "buf_slot_num_of_crosscore",
        "buf_slot_num_of_gm",
        "enable_buffer_insert_optimization",
        "enable_ub_refine_opt",
        "enable_cube_block_merge",
        "set_workspace_multibuffer",
        "num_stages",
        "multibuffer",
        "limit_auto_multi_buffer_only_for_local_buffer",
        "limit_auto_multi_buffer_of_local_buffer",
        "limit_auto_multi_buffer_buffer",
        "tile_mix_cube_loop",
        "tile_mix_vector_loop",
    )
    params = {name: getattr(options, name, None) for name in names}
    if mode := getattr(options, "multibuffer_mode", None):
        gm_buffers = dict(mode).get("gm", 1)
        if gm_buffers > 1:
            params["set_workspace_multibuffer"] = gm_buffers
        params["limit_auto_multi_buffer_only_for_local_buffer"] = gm_buffers <= 1
    return ",".join(
        f"{key}={str(value).lower() if isinstance(value, bool) else value}" for key, value in params.items()
        if value is not None)


def parse_autotune_ub_peak_bits(stdout):
    peaks = re.findall(r"\[AscendNPU IR\] Allocated UB size\s*=\s*(\d+)\s+bits\b", stdout)
    return max(map(int, peaks), default=None)


def enforce_autotune_ub_budget(stdout, budget_bytes):
    from triton.compiler.errors import CompileTimeAssertionFailure
    from triton.runtime.errors import OutOfResources

    peak_bits = parse_autotune_ub_peak_bits(stdout)
    if peak_bits is None:
        raise CompileTimeAssertionFailure(None, None, "BiSheng did not report the allocated UB size")
    if peak_bits > 8 * budget_bytes:
        raise OutOfResources((peak_bits + 7) // 8, budget_bytes, "autotune UB budget (bytes)")
    return peak_bits


def ub_model_coordinates(options):
    if (not options.enable_dynamic_cv_pipeline or options.vf_merge_level != 0 or not options.multibuffer
            or options.buf_slot_num_of_crosscore != 1 or options.buf_slot_num_of_gm != 1
            or options.set_workspace_multibuffer not in (None, 0) or options.enable_preload is not False
            or options.enable_ubuf_saving):
        return None
    mode = dict(options.multibuffer_mode or ())
    d, m = options.buf_slot_num_of_veccore, mode.pop("ub", None)
    if mode == {"gm": 1, "l1": 1, "l0c": 1} and d in range(1, 4) and m in range(1, 5):
        return d, m
    return None


def _target_ub_coordinates(options, automatic_ub=False):
    if options.ir_override or options.enable_tla_mode or options.is_pure_simt:
        return None
    if coordinates := ub_model_coordinates(options):
        return "dynamic", coordinates, (1, 1), {"buf_slot_num_of_veccore", "multibuffer_mode"}
    if automatic_ub and getattr(options, "compile_on_910_95", False):
        # A preload scope can keep its own marks even with automatic buffering off.
        # Only share an anchor for a controlled local UB-only mode change.
        mode = dict(options.multibuffer_mode or ())
        count = mode.pop("ub", None)
        if (not options.enable_dynamic_cv_pipeline and options.enable_preload is False and options.multibuffer
                and mode == {"gm": 1, "l1": 1, "l0c": 1} and count in (1, 2)):
            return "copies", count, 2, {"multibuffer_mode"}
        return "preplan", None, None, set()
    # Outside DynamicCV, these stage values switch ordinary auto-multibuffer
    # in both vendor command builders. Keep every other option fixed.
    stages = options.num_stages
    if stages == 3:
        # Both command builders enable ordinary auto-multibuffer for stages 2 and 3.
        stages = 2
    if (not options.enable_dynamic_cv_pipeline and options.multibuffer and options.multibuffer_mode is None
            and stages in (1, 2)):
        return "ordinary", stages, 2, {"num_stages", "a2_ub_recovery_options"}
    if automatic_ub:
        # No validated delta model for this combination. Preserve all compiler
        # options and estimate from this candidate's own allocations.
        return "preplan", None, None, set()
    return None


def _materialize_costmodel_input(fn, config, named_args, runtime_kwargs, enable_ub, enable_perf):
    """Run the real launch binder and frontend stages through optimized TTIR."""
    from triton import knobs
    from triton._C.libtriton import ir
    from triton.runtime.autotuner import Heuristics
    from triton.runtime.driver import driver
    from triton.runtime.jit import JITFunction

    kwargs = dict(runtime_kwargs)
    if kwargs.keys() & config.kwargs.keys():
        raise ValueError("launch and configuration both supply a tunable argument")
    kwargs.update(config.all_kwargs())
    kwargs.update(getattr(config, "ubtune_cfg", {}) or {})
    use_ub_budget = "autotune_ub_budget_bytes" in runtime_kwargs
    if use_ub_budget:
        # Evaluate launch-time heuristics before compiling the resolved anchor.
        kwargs["warmup"] = False
    while isinstance(fn, Heuristics):
        for name, heuristic in fn.values.items():
            kwargs[name] = heuristic({**named_args, **kwargs})
        fn = fn.fn
    if not isinstance(fn, JITFunction) or config.pre_hook or fn.pre_run_hooks:
        raise ValueError("launch specialization may change outside the JIT binder")
    if use_ub_budget:
        # Match _make_kernel_call, including options applied after Config expansion.
        for name in ("autotune_ub_budget_bytes", "autotune_ub_vf_merge_level"):
            kwargs[name] = runtime_kwargs[name]
    if "block_batching_factor" not in fn.arg_names:
        kwargs.setdefault("block_batching_factor", 1)
    grid = kwargs.pop("grid", None)
    launch_grid = grid
    kwargs.pop("warmup", None)
    kwargs["debug"] = kwargs.get("debug", fn.debug) or knobs.runtime.debug
    kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode

    device = driver.active.get_current_device()
    _, _, target, backend, binder = fn.device_caches[device]
    bound, specialization, raw_options = binder(*named_args.values(), **kwargs)
    options, signature, constants, attrs = fn._pack_args(backend, kwargs, bound, specialization, raw_options)
    source = fn.ASTSource(fn, signature, constants, attrs)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)
    stages = {}
    backend.add_stages(stages, options, source.language)
    module = stages["ttir"](module, {**vars(options), "target": target})
    ttir = str(module)

    visible = [name for name, ty in signature.items() if ty != "constexpr"]
    entry = module.get_entry_func_name()
    if not entry or module.get_function(entry).get_num_args() != len(visible):
        raise ValueError("TTIR arguments cannot be mapped to launch parameters")
    grid = grid(bound) if callable(grid) else grid
    grid = () if grid is None else tuple(grid)
    bindings = {
        f"arg{index}": int(value) if isinstance(value, bool) else value
        for index, name in enumerate(visible)
        if isinstance(value := bound[name], (bool, int, float))
    }
    for index, dim in enumerate("xyz"):
        if f"tt.get_program_id {dim}" in ttir:
            bindings[f"pid_{dim}"] = 0
        if f"tt.get_num_programs {dim}" in ttir:
            if not grid:
                raise ValueError(f"launch grid is required for num_programs_{dim}")
            bindings[f"num_programs_{dim}"] = int(grid[index]) if index < len(grid) else 1
    item = {
        "config": config,
        "ttir": ttir,
        "arg_bindings": ",".join(f"{name}={value}" for name, value in bindings.items()),
        "compile_params": costmodel_compile_params(options) if enable_perf else "",
    }
    if not enable_ub:
        return item
    if use_ub_budget and (coords := ub_model_coordinates(options)) is not None:
        fixed_options = tuple((name, repr(value))
                              for name, value in sorted(vars(options).items())
                              if name not in {"buf_slot_num_of_veccore", "multibuffer_mode"})
        item["ub_group"] = (ttir, item["arg_bindings"], fixed_options)
        item["ub_coordinates"] = coords
        if coords == (1, 1):
            item["ub_anchor"] = (fn, tuple(named_args.values()), {**kwargs, "grid": launch_grid})
    elif not use_ub_budget and not knobs.compilation.override and knobs.runtime.add_stages_inspection_hook is None:
        if family := _target_ub_coordinates(options, automatic_ub=True):
            strategy, coords, anchor_coords, varied = family
            fixed_options = tuple(
                (name, repr(value)) for name, value in sorted(vars(options).items()) if name not in varied)
            item["target_ub_group"] = (target.arch, strategy, ttir, item["arg_bindings"], fixed_options)
            item["ub_options"] = vars(options)
            item["ub_coordinates"] = coords
            request = (fn, tuple(named_args.values()), {**kwargs, "grid": launch_grid})
            if coords == anchor_coords:
                item["ub_anchor"] = request
            item["ub_request"] = request
    return item


def _shortlist_size(configs, top_k):
    return min(len(configs), math.ceil(len(configs) * top_k) if isinstance(top_k, float) else top_k)


def select_costmodel_configs(configs, scores, equivalence_keys, top_k):
    keep = _shortlist_size(configs, top_k)
    groups = {}
    for config in configs:
        score = scores.get(config, math.inf)
        if math.isfinite(score) and score > 0:
            groups.setdefault(equivalence_keys.get(config, config), []).append(config)
    if not groups:
        return list(configs), []
    ordered_groups = sorted(groups.values(), key=lambda group: min(scores[config] for config in group))
    primary, fallback = [], []
    for group in ordered_groups:
        (primary if len(primary) < keep else fallback).extend(group)
    scored = set(primary) | set(fallback)
    unscored = [config for config in configs if config not in scored]
    remaining = max(0, keep - len(primary))
    return primary + unscored[:remaining], fallback + unscored[remaining:]


def _filter_ub_configs(configs, estimates, budget, margin):
    # Unknown and near-limit estimates stay eligible. Excluded configurations
    # must never enter the performance shortlist or its fallback.
    if budget is None:
        return configs
    return [config for config in configs if (peak := estimates.get(config)) is None or peak <= budget + margin]


def select_ub_budgeted_configs(configs, scores, equivalence_keys, top_k, estimates, budget, margin):
    """Select from precomputed scores using the same UB gate as online tuning."""
    eligible = _filter_ub_configs(configs, estimates, budget, margin)
    return select_costmodel_configs(eligible, scores, equivalence_keys, top_k)


def _estimate_ub_groups(groups):
    if not groups:
        return {}
    try:
        from ..costmodel.ub import UbCostModel
    except ModuleNotFoundError as error:
        if error.name not in ("triton.backends.ascend.costmodel", "triton.backends.ascend.costmodel.ub"):
            raise
        from third_party.ascend.costmodel.ub import UbCostModel
    from ..reuse.context import exact_request_scope

    model = UbCostModel()
    estimates = {}
    for items in groups.values():
        anchor = next((item["ub_anchor"] for item in items if "ub_anchor" in item), None)
        if anchor is None or len({item["ub_coordinates"] for item in items}) < 2:
            continue
        fn, args, kwargs = anchor
        try:
            with exact_request_scope():
                kernel = fn.run(*args, warmup=True, **kwargs)
            if hasattr(kernel, "result"):
                kernel = kernel.result()
            peak_bytes = (kernel.metadata.autotune_ub_peak_bits + 7) // 8
            for item in items:
                if item["ub_coordinates"] == (1, 1):
                    estimates[item["config"]] = peak_bytes
            plan_ir = getattr(kernel.metadata, "autotune_ub_plan_ir", None)
            if not plan_ir:
                continue
            deltas = {(result.intra_cache_num, result.multibuffer_num): result.total_from_11_bytes
                      for result in model.evaluate_all(model.prepare(plan_ir))}
            for item in items:
                delta = deltas.get(item["ub_coordinates"])
                if delta is not None:
                    estimates[item["config"]] = max(0, peak_bytes + delta)
        except Exception as error:
            _warn_costmodel(f"UB baseline unavailable for {items[0]['config']}: {error}")
    return estimates


def _target_ub_probes(groups):
    for (target, strategy, *_), items in groups.items():
        anchor = next((item["ub_anchor"] for item in items if "ub_anchor" in item), None)
        by_coordinate = {}
        for item in items:
            by_coordinate.setdefault(item["ub_coordinates"], []).append(item)
        if anchor is not None and len(by_coordinate) > 1:
            yield target, strategy, items, anchor
        else:
            # Without a usable group baseline, automatic UB can still inspect
            # each distinct candidate without extrapolating across options.
            for same in by_coordinate.values():
                if "ub_request" in same[0]:
                    yield target, "preplan", same, same[0]["ub_request"]


def _ub_prediction_cache(kernel, target, strategy, prediction=None):
    """Keep coordinate predictions alongside the exact A5 binary, outside its metadata group."""
    key = getattr(kernel, "hash", None)
    if not target.startswith(("Ascend950", "Ascend910_95")) or not isinstance(key, str) or not key:
        return None
    # Bump the schema when the placement model or coordinate semantics change.
    name = f"ascend-ub-v1-{strategy}.json"
    try:
        cache = get_cache_manager(key)
        if prediction is not None:
            capacity, values = prediction
            payload = dict(kernel=key, target=target, strategy=strategy, capacity=capacity,
                           peaks={str(coord): peak
                                  for coord, peak in values.items()})
            cache.put(json.dumps(payload), name, binary=False)
            return None
        path = cache.get_file(name)
        if not path:
            return None
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (payload["kernel"], payload["target"], payload["strategy"]) != (key, target, strategy):
            return None
        capacity, peaks = payload["capacity"], payload["peaks"]
        if (type(capacity) is int and capacity > 0 and isinstance(peaks, dict) and peaks
                and all(type(peak) is int and peak >= 0 for peak in peaks.values())):
            return capacity, peaks
    except (OSError, KeyError, RuntimeError, TypeError, ValueError) as error:
        _warn_costmodel(f"UB prediction cache unavailable: {error}")
    return None


def _estimate_target_ub_groups(groups):
    if not groups:
        return {}, None

    from ..reuse.context import exact_request_scope
    from ..ub_probe import capture_ub_probe
    from ..ub_recovery import parse_ub_overflow
    try:
        from ..costmodel.ub import UbCostModel, UnsupportedModelError
        from ..costmodel.ub.parameters import estimate_candidate, project_ub_copies
        from ..costmodel.ub.preplan import preplan_snapshots, read_ub_hardware
        from ..costmodel.ub.preplan import select_ub_snapshot
    except ModuleNotFoundError as error:
        if error.name not in ("triton.backends.ascend.costmodel", "triton.backends.ascend.costmodel.ub"):
            raise
        from third_party.ascend.costmodel.ub import UbCostModel, UnsupportedModelError
        from third_party.ascend.costmodel.ub.parameters import estimate_candidate, project_ub_copies
        from third_party.ascend.costmodel.ub.preplan import preplan_snapshots, read_ub_hardware
        from third_party.ascend.costmodel.ub.preplan import select_ub_snapshot

    model = UbCostModel()
    estimates, limits = {}, set()

    def probes():
        for target, strategy, items, anchor in _target_ub_probes(groups):
            yield target, strategy, items, anchor
            if strategy in ("copies", "dynamic"):
                # A pass can decide against marking any buffer or fall back
                # to another pipeline. Inspect non-anchor candidates directly.
                pending = {}
                for item in items:
                    if item["config"] not in estimates and "ub_request" in item and "ub_anchor" not in item:
                        pending.setdefault(item["ub_coordinates"], []).append(item)
                for same in pending.values():
                    yield target, "preplan", same, same[0]["ub_request"]

    for probe_id, (target, strategy, items, anchor) in enumerate(probes(), 1):
        fn, args, kwargs = anchor
        kernel = None
        trace = {"probe_id": probe_id, "strategy": strategy, "source": "probe"}
        for item in items:
            item.setdefault("ub_traces", []).append(trace)
        with exact_request_scope(), capture_ub_probe() as probe:
            try:
                kernel = fn.run(*args, warmup=True, **kwargs)
                if hasattr(kernel, "result"):
                    kernel = kernel.result()
            except Exception as error:
                # A genuine UB rejection can still supply the first plan IR.
                # The normal compilation path reports other failures if retried.
                kernel = None
                trace["exception"] = type(error).__name__
        trace["vendor_calls"] = probe.get("vendor_calls", 0)
        if (result := probe.get("result")) is None:
            cached = _ub_prediction_cache(kernel, target, strategy)
            if cached is None:
                trace["source"] = "unavailable"
                trace["reason"] = "kernel_without_evidence" if kernel is not None else "no_probe_result"
                continue
            capacity, peaks = cached
            matched = {
                item["config"]: peaks[str(item["ub_coordinates"])]
                for item in items
                if str(item["ub_coordinates"]) in peaks
            }
            if not matched:
                trace.update(source="unavailable", reason="coordinate_mismatch")
                continue
            trace["source"] = "model_cache"
            limits.add(capacity)
            estimates.update(matched)
            continue
        stdout = (result.stdout or b"").decode(errors="replace")
        stderr = (result.stderr or b"").decode(errors="replace")
        diagnostics = stdout + "\n" + stderr
        trace["returncode"] = result.returncode
        if result.returncode:
            trace["snapshot_count"] = sum(1 for _ in preplan_snapshots(diagnostics))
            if not 0 < result.returncode < 128 or parse_ub_overflow(diagnostics) is None:
                trace["reason"] = "unconfirmed_ub_failure"
                continue
            trace["compiler_ub_overflow"] = True
        try:
            if strategy in ("ordinary", "preplan", "copies"):
                ir = select_ub_snapshot(diagnostics)
                if ir is None:
                    if "snapshot_count" not in trace:
                        trace["snapshot_count"] = sum(1 for _ in preplan_snapshots(diagnostics))
                    trace["reason"] = "no_plan_snapshot" if not trace["snapshot_count"] else "unusable_snapshot"
                    continue
                reference = next((item for item in items if "ub_anchor" in item), items[0])
                estimate, _ = estimate_candidate(ir, reference.get("ub_options", {}), expected_target=target)
                hardware = estimate.hardware
                original = estimate.estimated_peak_bytes
                trace.update(single_copy_B=estimate.single_copy_peak_bytes, delta_B=estimate.multibuffer_delta_bytes)
                if strategy == "copies":
                    values = {2: original}
                    marks = {
                        e.fixed_count
                        for fn_entries in estimate.functions
                        for e in fn_entries
                        if e.fixed_count > 1
                    }
                    if marks == {2} and "retrying compilation" not in (stdout + stderr).lower():
                        values[1] = project_ub_copies(estimate, 1)
                elif strategy == "preplan":
                    values = {item["ub_coordinates"]: original for item in items}
                else:
                    measured = (parse_autotune_ub_peak_bits(stdout) if result.returncode == 0
                                and "retrying compilation" not in diagnostics.lower() else None)
                    baseline = (measured + 7) // 8 if measured is not None else original
                    values = {1: max(0, baseline - estimate.multibuffer_delta_bytes), 2: baseline}
            else:
                snapshots = list(preplan_snapshots(diagnostics))
                if not snapshots:
                    trace["reason"] = "no_plan_snapshot"
                    continue
                hardware = read_ub_hardware(snapshots[0], expected_target=target)
                metadata = getattr(kernel, "metadata", None)
                plan = getattr(metadata, "autotune_ub_plan_ir", None)
                measured = parse_autotune_ub_peak_bits(stdout)
                # The DynamicCV estimator assumes AIV sub-block binding.
                if (not plan or measured is None or "hivm.hir.get_sub_block_idx" not in snapshots[-1]
                        or "revert _attn_fwd_mix_aiv" in stderr):
                    trace["reason"] = "dynamic_anchor_unavailable"
                    continue
                prepared = model.prepare(plan)
                if prepared.ub_alignment_bytes != hardware.alignment_bytes:
                    trace["reason"] = "alignment_mismatch"
                    continue
                values = {(row.intra_cache_num, row.multibuffer_num): (measured + 7) // 8 + row.total_from_11_bytes
                          for row in model.evaluate_all(prepared)
                          if row.total_from_11_bytes is not None}
        except (UnsupportedModelError, ValueError) as error:
            trace["reason"] = "unsupported_model_input"
            _warn_costmodel(f"UB estimate unavailable for {items[0]['config']}: {error}")
            continue
        if values and not result.returncode:
            _ub_prediction_cache(kernel, target, strategy, (hardware.capacity_bytes, values))
        limits.add(hardware.capacity_bytes)
        estimates.update(
            (item["config"], values[item["ub_coordinates"]]) for item in items if item["ub_coordinates"] in values)
    if len(limits) != 1:
        return {}, None
    return estimates, next(iter(limits))


def prune_configs_by_costmodel(backend, fn, configs, named_args, runtime_kwargs, policy):
    """Share the frontend, apply UB once, then rank only the remaining candidates."""
    enable_ub = policy.get("enable_ub", True)
    enable_perf = policy.get("enable_perf", not policy.get("automatic_ub", False))
    top_k = policy.get("top_k", 0.25)
    if not enable_ub and (not enable_perf or _shortlist_size(configs, top_k) == len(configs)):
        return configs, []

    items, groups = {}, {}
    budget = policy.get("ub_budget_bytes")
    group_key = "ub_group" if budget is not None else "target_ub_group"
    for config in configs:
        try:
            item = _materialize_costmodel_input(fn, config, named_args, runtime_kwargs, enable_ub, enable_perf)
            items[config] = item
            if enable_ub and group_key in item:
                groups.setdefault(item[group_key], []).append(item)
        except Exception as error:
            _warn_costmodel(f"failed to prepare config {config}: {error}")

    if enable_ub:
        if budget is None:
            estimates, budget = _estimate_target_ub_groups(groups)
            arch = getattr(getattr(backend, "target", None), "arch", "")
            if arch.startswith(("Ascend950", "Ascend910_95")):
                # A missing anchor is not a numerical prediction. Keep risks
                # separate from both predicted overflows and timing fallback.
                risks = [c for c in configs if budget is None or estimates.get(c) is None]
                if risks:
                    _warn_costmodel(f"unknown_overflow_risk: excluding {len(risks)} of {len(configs)} "
                                    f"candidates without a reliable UB decision on {arch}")
                    configs = [c for c in configs if budget is not None and estimates.get(c) is not None]
        else:
            estimates = _estimate_ub_groups(groups)
        configs = _filter_ub_configs(configs, estimates, budget, policy.get("ub_margin_bytes", 0))

    if not enable_perf or _shortlist_size(configs, top_k) == len(configs):
        return configs, []
    try:
        profile = resolve_autotune_hardware_config(backend.target.arch, policy.get("hardware_config", ""))
    except (ValueError, OSError, TypeError) as error:
        _warn_costmodel(f"TTIR timing unavailable: {error}")
        return configs, []

    scores, keys = {}, {}
    for config in configs:
        if (item := items.get(config)) is None:
            continue
        try:
            item["hardware_config"] = profile
            _, scores[config] = costmodel_bench(item)
            keys[config] = (item["ttir"], item["arg_bindings"], item["compile_params"])
        except Exception as error:
            _warn_costmodel(f"failed to score config {config}: {error}")
    valid = [s for s in scores.values() if math.isfinite(s) and s > 0]
    if not valid:
        _warn_costmodel(f"TTIR scoring failed for all {len(configs)} eligible candidates; skipping ranking")
    elif len(valid) == len(configs) and len(set(valid)) == 1:
        _warn_costmodel(f"TTIR scores tied for all {len(configs)} eligible candidates at {valid[0]} us")
    return select_costmodel_configs(configs, scores, keys, top_k)
