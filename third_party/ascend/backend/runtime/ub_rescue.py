"""Dispatch a single A5 rescue after the original tuning pool has failed."""
from __future__ import annotations

import copy
import math
from collections import Counter


class NoCompiledConfigs(RuntimeError):
    """A batch exhausted its compile candidates before any timing was attempted."""


def overflow_record(exc):
    """Only accept vendor evidence attached by the A5 compiler, including wrapped errors."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        record = getattr(exc, "ascend_ub_failure", None)
        if record is not None:
            return record
        exc = exc.__cause__
    return None


def _candidate(base, values):
    config = copy.copy(base)
    config.kwargs = {**base.kwargs, **values}
    config.num_stages = config.kwargs.pop("num_stages", None)
    return config


def _adapter():
    try:
        from ..costmodel.ub import adapter
    except ModuleNotFoundError as error:
        if error.name not in ("triton.backends.ascend.costmodel", "triton.backends.ascend.costmodel.ub"):
            raise
        from third_party.ascend.costmodel.ub import adapter
    return adapter


def launch_options(options, arg_names):
    # Never strip genuine JIT operands, even when they have option-like names.
    fields = _adapter().FIELDS
    return {k: v for k, v in options.items() if k not in fields or k in arg_names}


def rescue(tuner, args, kwargs):
    records = tuner._ub_failures
    if not tuner._a5_adapter_rescue or not records or any(record is None for record in records.values()):
        return None
    from .costmodel_runtime import _materialize_costmodel_input, score_rescue_configs, select_costmodel_configs

    adapter = _adapter()
    groups = {}
    for config, (overflow, *evidence) in records.items():
        base = copy.copy(config)
        base.kwargs = adapter.tiling_options(config.kwargs)
        base.num_stages = None
        groups.setdefault(base, []).append(adapter.Failure(*overflow, *evidence))
    # Detach the original set before any rescue compilation. Do not recurse
    # or cache the expanded pool's potentially very large failure IRs.
    tuner._ub_failures = {}
    launch = launch_options(kwargs, tuner.arg_names)
    summary = Counter(tilings=len(groups))
    tuner.ub_rescue_stats = summary
    results = tuner.ub_rescue_results = {}
    scores, keys = {}, {}
    policy = tuner.costmodel_options or {}
    for group_id, (base, failures) in enumerate(groups.items()):
        capacities = {f.capacity for f in failures}
        capacity = next(iter(capacities)) if len(capacities) == 1 else None

        def lower(options, base=base):
            summary["adapter_calls"] += 1
            try:
                text, active = _materialize_costmodel_input(tuner.fn, _candidate(base, options), tuner.nargs, launch,
                                                            adapter_only=True)
            except Exception as error:
                summary["adapter_failures"] += 1
                summary["adapter_error_" + type(error).__name__] += 1
                return None
            if active is not options[adapter.DYNAMIC]:
                summary["adapter_route_mismatch"] += 1
            return text, active

        rows = (adapter.predict(failures, lower=lower) if policy.get("enable_ub", True) else
                (({**cv, **back}, None) for cv in adapter.cv_variants() for back in adapter.backend_variants()))
        candidates = []
        for request_id, (values, prediction) in enumerate(rows):
            peak = prediction.peak if prediction else None
            reason = prediction.reason if prediction else "ub_disabled"
            if reason == "alternate_cv_projection":
                summary["alternate_predictions"] += 1
            config = _candidate(base, values)
            candidates.append(config)
            summary["candidates"] += 1
            if peak is None:
                summary["unknown"] += 1
                summary["unknown_" + reason] += 1
            elif peak > capacity:
                summary["predicted_over"] += 1
            results[config] = {
                "candidate_id": (group_id, request_id),
                "baseline_id": (group_id, prediction.source) if prediction and prediction.source is not None else None,
                "reason": reason,
                "direct_bytes": peak,
                "predicted_bytes": peak,
                "capacity_bytes": capacity,
                "predicted_over": None if peak is None else peak > capacity,
            }
        if policy.get("enable_perf", True):
            latency, inputs = score_rescue_configs(tuner.fn, base, tuner.nargs, launch, candidates, policy, summary)
            scores.update(latency)
            keys.update(inputs)

    summary["scored"] = len(scores)
    # At 100% both models remain observable without filtering or reordering.
    primary, fallback = list(results), []
    ratio = policy.get("top_k", 1.0)
    if scores and not (isinstance(ratio, float) and ratio == 1.0):
        primary, fallback = select_costmodel_configs(list(scores), scores, keys, ratio)
        primary.extend(config for config in results if config not in scores)
    summary["retained"] = len(primary)
    for config, row in results.items():
        row["predicted_us"] = scores.get(config)
        row["attempted"] = False
    timings = {}
    # Bound the number of concurrently live compiler futures.
    tuner._in_ub_rescue = True
    try:
        for pool in (primary, fallback):
            if timings:
                break
            for start in range(0, len(pool), 64):
                batch = pool[start:start + 64]
                for config in batch:
                    results[config]["attempted"] = True
                try:
                    measured = tuner._batch_bench(*args, configs=batch, **launch)
                except NoCompiledConfigs:
                    continue
                for config, value in measured.items():
                    first = value[0] if isinstance(value, (list, tuple)) and value else value
                    if isinstance(first, (float, int)) and math.isfinite(first) and first > 0:
                        timings[config] = value
    finally:
        tuner._in_ub_rescue = False
    summary["benchmarked"] = len(timings)
    if not timings:
        raise RuntimeError(f"Dual-IR rescue produced no valid timings: {summary}")
    return timings
