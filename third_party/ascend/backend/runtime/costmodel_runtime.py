from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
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


def _adapter_ttir(source, options, target, context, ir, build, cache):
    """A CV schedule changes TTAdapter, not normalized TTIR. Clone before lowering."""
    if (cache is None or getattr(options, "debug", False) or getattr(options, "instrumentation_mode", None)
            or getattr(options, "enable_tla_mode", False) or getattr(options, "block_batching_factor", 1) != 1):
        return build()
    # Rebind every request first. A heuristic may have changed constants,
    # pointer attributes, or unrelated compilation settings.
    layout = {
        "enable_dynamic_cv_pipeline", "enable_outer_main_loop", "buf_slot_num_of_veccore", "buf_slot_num_of_crosscore",
        "buf_slot_num_of_gm"
    }
    key = (source.hash(), target, {k: v for k, v in vars(options).items() if k not in layout})
    if cache.get("key") == key:
        try:
            module = ir.parse_mlir_module(cache["path"], context)
            module.context = context
            cache["hits"] += 1
            return module
        except (OSError, RuntimeError, ValueError):
            cache["key"] = None
    module = build()
    if "path" not in cache:
        try:
            directory = cache["stack"].enter_context(tempfile.TemporaryDirectory(prefix="triton-ub-"))
            path = Path(directory) / "seed.ttir"
            path.write_text(str(module), encoding="utf-8")
            cache.update(key=key, path=str(path), hits=0)
        except OSError:
            pass  # An unwritable temp directory must not disable the baseline.
    return module


def _materialize_costmodel_input(fn, config, named_args, runtime_kwargs, *, adapter_only=False, ttir_cache=None):
    """Stop at TTIR for scoring or at the requested CV layout for UB."""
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
    while isinstance(fn, Heuristics):
        for name, heuristic in fn.values.items():
            kwargs[name] = heuristic({**named_args, **kwargs})
        fn = fn.fn
    if not isinstance(fn, JITFunction) or config.pre_hook or fn.pre_run_hooks:
        raise ValueError("launch specialization may change outside the JIT binder")
    if "block_batching_factor" not in fn.arg_names:
        kwargs.setdefault("block_batching_factor", 1)
    grid = kwargs.pop("grid", None)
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
    stages = {}
    backend.add_stages(stages, options, source.language)
    metadata = {**vars(options), "target": target}

    def build():
        module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                                context)
        return stages["ttir"](module, metadata)

    module = _adapter_ttir(source, options, target, context, ir, build, ttir_cache) if adapter_only else build()
    if adapter_only:
        # The DynamicCV pass may revert its request in metadata.
        text = stages["ttadapter"](module, metadata)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("missing supplemental TTAdapter")
        return text, metadata.get("enable_dynamic_cv_pipeline")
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
    return {
        "config": config,
        "ttir": ttir,
        "arg_bindings": ",".join(f"{name}={value}" for name, value in bindings.items()),
        "options": vars(options),
        "arch": target.arch,
    }


def score_rescue_configs(fn, base, named_args, launch, candidates, policy, summary, *, costs=None):
    """Specialize TTIR once per tiling. Score each distinct scheduling input once."""
    start = time.perf_counter()
    try:
        item = _materialize_costmodel_input(fn, base, named_args, launch)
        profile = resolve_autotune_hardware_config(item["arch"], policy.get("hardware_config", ""))
    except Exception as error:
        _warn_costmodel(f"TTIR timing unavailable for {base}: {error}")
        return {}, {}
    finally:
        if costs is not None and candidates:
            costs[candidates[0]]["ttir_seconds"] = time.perf_counter() - start
    scores, keys, cache = {}, {}, {}
    for config in candidates:
        started = time.perf_counter()
        options = {**item["options"], **config.kwargs, "num_stages": config.num_stages}
        params = costmodel_compile_params(SimpleNamespace(**options))
        keys[config] = (base, params)
        if params not in cache:
            summary["score_calls"] += 1
            _, latency = costmodel_bench(dict(item, config=config, hardware_config=profile, compile_params=params))
            cache[params] = latency
        latency = cache[params]
        if costs is not None:
            costs[config]["score_seconds"] = time.perf_counter() - started
        if math.isfinite(latency) and latency > 0:
            scores[config] = latency
    if not scores:
        _warn_costmodel(f"No valid TTIR timing for {base}. Keeping unscored candidates.")
    return scores, keys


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
