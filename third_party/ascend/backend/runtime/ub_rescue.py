"""Dispatch a single A5 rescue after the original tuning pool has failed."""
from __future__ import annotations

import copy
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager


class TrialExecutor(ThreadPoolExecutor):
    """Propagate only the candidate's timer, never the async compiler context."""

    def submit(self, fn, /, *args, **kwargs):
        from ..ub_capture import trial_cost, timed_stage
        row = trial_cost.get()
        if row is None:
            return super().submit(fn, *args, **kwargs)

        def run():
            token = trial_cost.set(row)
            try:
                with timed_stage("worker_seconds"):
                    return fn(*args, **kwargs)
            finally:
                trial_cost.reset(token)

        return super().submit(run)


@contextmanager
def trial_timer(tuner, config, stage):
    from ..ub_capture import trial_cost, trial_phase, timed_stage
    row = None
    if getattr(tuner, "_in_ub_rescue", False):
        row = tuner.ub_rescue_results.get(config)
    elif trial_phase.get() == "original":
        row = tuner.ub_original_costs.setdefault(config, {"vendor_seconds": None, "plan_replay_seconds": None})
    if row is None:
        yield
        return
    token = trial_cost.set(row)
    try:
        with timed_stage(stage):
            yield
    finally:
        trial_cost.reset(token)


def timed_predictions(rows, summary):
    """Charge shared work once, to the first request that actually needs it."""
    rows = iter(rows)
    while True:
        before = summary["adapter_seconds"]
        start = time.perf_counter()
        try:
            values, prediction = next(rows)
        except StopIteration:
            return
        total = time.perf_counter() - start
        frontend = summary["adapter_seconds"] - before
        vf = getattr(prediction, "vf_seconds", 0.0)
        summary["vf_seconds"] += vf
        summary["prediction_seconds"] += total
        yield values, prediction, {
            "adapter_seconds": frontend,
            "vf_seconds": vf,
            "vf_status": getattr(prediction, "vf_status", ""),
            "ub_seconds": max(0.0, total - frontend - vf),
            "prediction_seconds": total,
            "ttir_seconds": 0.0,
            "score_seconds": 0.0,
            "submit_seconds": None,
            "worker_seconds": None,
            "launch_seconds": None,
            "vendor_seconds": None,
        }


class NoCompiledConfigs(RuntimeError):
    """A batch exhausted its compile candidates before any timing was attempted."""


def overflow_record(exc):
    """Only accept vendor evidence attached by the A5 compiler, including wrapped errors."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        record = getattr(exc, "ascend_ub_failure", None)
        if record is not None:
            if getattr(exc, "ascend_vf_optimizer", None) and getattr(exc, "ascend_before_vf", None):
                return (*record, exc.ascend_before_vf, exc.ascend_vf_optimizer)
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
    tuner.ub_rescue_results = {}

    # A tiling can have several original compiler settings. Rank it by its
    # smallest observed excess. Stable ties preserve the original ordering.
    def excess(group):
        return min((f.required - f.capacity
                    for f in group[1]
                    if f.required is not None and f.capacity and f.required > f.capacity), default=math.inf)

    for group_id, group in enumerate(sorted(groups.items(), key=excess)):
        base, failures = group
        summary["tilings_attempted"] += 1
        timings = _run_tiling(tuner, args, launch, base, failures, group_id, adapter, summary)
        if timings:
            summary["winning_group"] = group_id
            return timings
    raise RuntimeError(f"Dual-IR rescue produced no valid timings: {summary}")


def _can_share_vector(tuner, base, adapter):
    # A hook or heuristic can specialize the request before the JIT sees it.
    if (base.pre_hook or getattr(base, "ubtune_cfg", None) or getattr(tuner, "user_defined_pre_hook", False)
            or getattr(tuner, "user_defined_post_hook", False) or set(tuner.arg_names).intersection(adapter.FIELDS)
            or getattr(tuner.fn, "pre_run_hooks", True)):
        return False
    from triton.runtime.jit import JITFunction
    return isinstance(tuner.fn, JITFunction)


def _unique_trials(pool, results, adapter, aliases):
    """Group proven inactive CV requests before scoring and shortlisting."""
    static = {c: results[c] for c in pool if results[c]["cv_key"] == (False, )}
    if not static:
        return pool
    trials = []
    layout = {*adapter.SLOTS, adapter.OUTER}
    for config in pool:
        row = results[config]
        if row["static_equivalent"]:
            key = copy.copy(config)
            key.kwargs = {k: v for k, v in config.kwargs.items() if k not in layout}
            key.kwargs[adapter.DYNAMIC] = False
            owner = static.get(key)
            if (owner and owner["baseline_id"] is not None and owner["baseline_id"] == row["baseline_id"]
                    and owner["predicted_bytes"] == row["predicted_bytes"]):
                row["shared_with"] = owner["candidate_id"]
                aliases[config] = key
                continue
        trials.append(config)
    return trials


def _run_tiling(tuner, args, launch, base, failures, group_id, adapter, summary):
    from ..ub_capture import trial_scope
    from .costmodel_runtime import _materialize_costmodel_input, score_rescue_configs, select_costmodel_configs

    policy = tuner.costmodel_options or {}
    results, scores, keys = {}, {}, {}
    capacities = {f.capacity for f in failures}
    capacity = next(iter(capacities)) if len(capacities) == 1 else None
    seed = {}

    def lower(options, base=base):
        summary["adapter_calls"] += 1
        started = time.perf_counter()
        try:
            text, active = _materialize_costmodel_input(tuner.fn, _candidate(base, options), tuner.nargs, launch,
                                                        adapter_only=True, ttir_cache=seed)
        except Exception as error:
            summary["adapter_failures"] += 1
            summary["adapter_error_" + type(error).__name__] += 1
            return None
        finally:
            summary["adapter_seconds"] += time.perf_counter() - started
        if active is not options[adapter.DYNAMIC]:
            summary["adapter_route_mismatch"] += 1
        return text, active

    started = time.perf_counter()
    use_ub = policy.get("enable_ub", True)

    def projections():
        if not use_ub:
            for cv in adapter.cv_variants():
                for back in adapter.backend_variants():
                    yield {**cv, **back}, None
            return
        with ExitStack() as stack:
            seed["stack"] = stack
            yield from adapter.predict(failures, lower=lower, verify_vector=_can_share_vector(tuner, base, adapter))
        summary["ttir_cache_hits"] += seed.get("hits", 0)

    rows = projections()
    candidates = []
    layouts = set()
    for request_id, (values, prediction, costs) in enumerate(timed_predictions(rows, summary)):
        cv = adapter.cv_key(values)
        layouts.add(cv)
        peak = prediction.peak if prediction else None
        reason = prediction.reason if prediction else "ub_disabled"
        if use_ub and peak is not None and capacity is None:
            peak, reason = None, "missing_or_conflicting_capacity"
        if reason == "verified_static_revert":
            summary["verified_reverts"] += 1
        if reason in ("alternate_cv_projection", "subblock_row_projection"):
            summary["alternate_predictions"] += 1
        config = _candidate(base, values)
        summary["candidates"] += 1
        if peak is None:
            summary["unknown"] += 1
            summary["unknown_" + reason] += 1
        elif peak > capacity:
            summary["predicted_over"] += 1
        else:
            summary["predicted_within"] += 1
        if costs["vf_status"]:
            summary["vf_requests"] += 1
            summary["vf_evaluations"] += int(costs["vf_seconds"] > 0)
        # Only an explicit opt-out bypasses the budget. Keep every row
        # observable, including unknowns, but never retry rejected rows.
        eligible = not use_ub or (peak is not None and capacity is not None and peak <= capacity)
        if eligible:
            candidates.append(config)
        results[config] = {
            **costs,
            "compile_status": "not_attempted",
            "static_equivalent": getattr(prediction, "static_equivalent", False),
            "shared_with": None,
            "cv_key": cv,
            "subblock_binding": getattr(prediction, "binding", "unknown"),
            "candidate_id": (group_id, request_id),
            "baseline_id": (group_id, prediction.source) if prediction and prediction.source is not None else None,
            "reason": reason,
            "direct_bytes": peak,
            "predicted_bytes": peak,
            "capacity_bytes": capacity,
            "predicted_over": None if peak is None else peak > capacity,
            "ub_eligible": eligible,
        }
    summary["cv_requests"] += len(layouts)
    summary["ub_eligible"] += len(candidates)
    summary["ub_filtered"] += len(results) - len(candidates)
    aliases = {}
    candidates = _unique_trials(candidates, results, adapter, aliases)
    summary["shared_trials"] += len(aliases)
    summary["unique_trials"] += len(candidates)
    summary["expansion_seconds"] += time.perf_counter() - started
    started = time.perf_counter()
    if candidates and policy.get("enable_perf", True):
        scores, keys = score_rescue_configs(tuner.fn, base, tuner.nargs, launch, candidates, policy, summary,
                                            costs=results)

    summary["score_seconds"] += time.perf_counter() - started
    summary["scored"] += len(scores)
    # The optional performance shortlist and its fallback stay inside the UB budget.
    primary, fallback = candidates, []
    ratio = policy.get("top_k", 1.0)
    if scores and not (isinstance(ratio, float) and ratio == 1.0):
        primary, fallback = select_costmodel_configs([c for c in candidates if c in scores], scores, keys, ratio)
        primary.extend(config for config in candidates if config not in scores)
    summary["retained"] += len(primary)
    for config, row in results.items():
        row["predicted_us"] = scores.get(aliases.get(config, config))
        row["attempted"] = False
        row["model_total_seconds"] = row["prediction_seconds"] + row["ttir_seconds"] + row["score_seconds"]
    tuner.ub_rescue_results.update(results)
    timings = {}
    # Bound the number of concurrently live compiler futures.
    started = time.perf_counter()
    # Keep trial options out of the winner, frontend lowering and normal JIT cache.
    trial = dict(launch, ascend_ub_trial="expanded") if use_ub else launch
    tuner._in_ub_rescue = True
    try:
        for pool in (primary, fallback):
            if timings:
                break
            for start in range(0, len(pool), 64):
                batch = pool[start:start + 64]
                for config in batch:
                    results[config]["attempted"] = True
                    results[config]["compile_status"] = "pending"
                try:
                    with trial_scope("expanded" if use_ub else None):
                        measured = tuner._batch_bench(*args, configs=batch, **trial)
                except NoCompiledConfigs:
                    continue
                for config, value in measured.items():
                    first = value[0] if isinstance(value, (list, tuple)) and value else value
                    if isinstance(first, (float, int)) and math.isfinite(first) and first > 0:
                        timings[config] = value
                        results[config]["compile_status"] = "benchmarked"
    finally:
        tuner._in_ub_rescue = False
        for config, owner in aliases.items():
            if results[owner]["attempted"]:
                results[config]["compile_status"] = "shared_trial"
        summary["vendor_seconds"] += sum(row["vendor_seconds"] or 0.0 for row in results.values())
        summary["vendor_calls"] += sum(row["vendor_seconds"] is not None for row in results.values())
    summary["bench_seconds"] += time.perf_counter() - started
    summary["benchmarked"] += len(timings)
    return timings
