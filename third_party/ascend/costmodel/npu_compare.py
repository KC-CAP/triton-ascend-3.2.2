"""Predict, collect and compare Ascend cost-model calibration runs."""

import argparse
import hashlib
import importlib
import json
import math
import os
import re
from pathlib import Path
from statistics import median

SWITCHES = (
    "ASCEND_COSTMODEL_TILE_MIX_MODEL",
    "ASCEND_COSTMODEL_WORKSPACE_MULTIBUFFER_MODEL",
    "ASCEND_COSTMODEL_DYNAMIC_CV_SEGMENT_DAG_MODEL",
)
COMPILE_STATUSES = {"ok", "ub_overflow", "fallback", "failed", "unsupported"}


def parse_plan_memory_peak(log):
    """Read one successful PlanMemory peak from an isolated compiler log."""
    peaks = re.findall(r"^\[AscendNPU IR\] Allocated UB size = (\d+) bits\s*$", log, re.MULTILINE)
    if len(peaks) != 1 or int(peaks[0]) % 8 != 0:
        raise ValueError("expected one unambiguous PlanMemory allocation, in whole bytes")
    return int(peaks[0]) // 8


def plan_memory_ub_address_span(report):
    """Return the UB address span covered by the successful MemoryDisplay records.

    Vendor offsets are bytes and extents are bits. The span describes the
    reported placements and may omit reserved space or trailing padding.
    A successful planning record can precede a later compiler rejection.
    """
    if not isinstance(report, dict) or not isinstance(records := report.get("Record"), list):
        return None
    end = None
    for record in records:
        if not isinstance(record, dict):
            return None
        if record.get("scope") != "ub":
            continue
        buffers = record.get("memory_info_array")
        if record.get("status") != "success" or not isinstance(buffers, list) or not buffers:
            return None
        for buffer in buffers:
            if not isinstance(buffer, dict):
                return None
            offsets, extent = buffer.get("offset"), buffer.get("extent")
            if (not isinstance(offsets, list) or not offsets
                    or any(type(offset) is not int or offset < 0 for offset in offsets) or type(extent) is not int
                    or extent <= 0):
                return None
            buffer_end = max(offsets) + (extent + 7) // 8
            end = buffer_end if end is None else max(end, buffer_end)
    return end


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def load_manifest(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("schema_version") != 1:
        raise ValueError("manifest schema_version must be 1")
    case = manifest["case"]
    for field in ("suite", "source_revision", "case_id", "kernel", "target", "inputs", "grid"):
        if not case.get(field):
            raise ValueError(f"missing case.{field}")
    grid = case["grid"]
    if not isinstance(grid, list) or not 1 <= len(grid) <= 3 or any(type(n) is not int or n <= 0 for n in grid):
        raise ValueError("case.grid must have one to three positive dimensions")
    for field in ("ta_revision", "npu_ir_revision", "cann", "device"):
        if not manifest["build"].get(field):
            raise ValueError(f"missing build.{field}")
    configs = manifest["configs"]
    if not manifest.get("axis") or manifest["baseline"] not in configs or len(configs) < 2:
        raise ValueError("a series needs an axis, a baseline and at least one candidate")
    for config_id, config in configs.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", config_id) or not config.get("expected"):
            raise ValueError(f"invalid config id or missing expected flags: {config_id!r}")
    basis = manifest.get("timing_basis", "unmapped")
    if basis not in {"unmapped", "single_program", "same_grid_proxy"}:
        raise ValueError(f"invalid timing_basis {basis!r}")
    if basis == "single_program" and math.prod(grid) != 1:
        raise ValueError("single_program requires one logical program in the launch")
    switches = manifest.get("model_switches", {})
    if set(switches) - set(SWITCHES) or any(value not in ("0", "1") for value in switches.values()):
        raise ValueError("model_switches must use the supported environment names and string values 0 or 1")
    if manifest.get("plan_ir"):
        base = configs[manifest["baseline"]]["expected"]
        if base.get("d") != 1 or base.get("m") != 1 or base.get("vf_merge_level") != 0:
            raise ValueError("UB series requires a verified (d,m,vf_merge_level)=(1,1,0) baseline")
    return manifest, hashlib.sha256(raw).hexdigest()


def predict(manifest, root):
    configs = manifest["configs"]
    rows = {key: {"ub_delta_bytes": None, "body_us": None} for key in configs}
    result = {"rows": rows}
    if manifest.get("plan_ir"):
        from third_party.ascend.costmodel.ub import UbCostModel
        from third_party.ascend.costmodel.ub.model_types import UnsupportedModelError

        plan_path = root / manifest["plan_ir"]
        plan_text = plan_path.read_bytes().decode("utf-8")
        model = UbCostModel()
        try:
            prepared = model.prepare(plan_text, vf_merge_level=0, observed_provenance=manifest.get("ub_provenance"))
        except UnsupportedModelError as error:
            result["ub_status"] = str(error)
        else:
            result["ub_input"] = {
                "ir_sha256": prepared.source_ir_sha256,
                "normalized_ir_sha256": prepared.normalized_ir_sha256,
                "profile": prepared.profile,
                "profile_fingerprint": prepared.profile_fingerprint,
                "model_fingerprint": prepared.model_fingerprint,
                "profile_provenance_verified": prepared.profile_provenance_verified,
            }
            if prepared.source_intra_cache_num != 1:
                raise ValueError("plan_ir must be generated at the UB baseline d=1")
            rows[manifest["baseline"]]["plan_ir_sha256"] = prepared.source_ir_sha256
            estimates = {(e.intra_cache_num, e.multibuffer_num): e for e in model.evaluate_all(prepared)}
            for key, config in configs.items():
                expected = config["expected"]
                estimate = estimates.get((expected.get("d"), expected.get("m")))
                if estimate is None or expected.get("vf_merge_level") != 0 or config.get("ub_model_supported") is False:
                    rows[key]["ub_status"] = "configuration outside model scope"
                else:
                    rows[key].update(
                        ub_delta_bytes=estimate.total_from_11_bytes,
                        ub_components_bytes={
                            "dynamic": estimate.dynamic_from_d1_bytes, "local_multibuffer":
                            estimate.ordinary_from_m1_bytes, "interaction": estimate.interaction_bytes
                        },
                        ub_status=estimate.confidence if estimate.total_from_11_bytes is not None else estimate.reason,
                    )

    if not any(config.get("ttir") for config in configs.values()):
        return result
    if not manifest.get("hardware_config") or manifest.get("timing_target") != manifest["case"]["target"]:
        result["timing_status"] = "explicit target-matched timing profile required"
        return result
    from triton.backends.ascend.runtime.costmodel_runtime import parse_latency, run_costmodel

    profile = (root / manifest["hardware_config"]).resolve(strict=True)
    profile_data = json.loads(profile.read_bytes())
    if not profile_data.get("name") or not positive(profile_data.get("clock", {}).get("frequency_ghz")):
        raise ValueError("hardware_config must contain a profile name and positive clock frequency")
    for switch in SWITCHES:
        os.environ.pop(switch, None)
    os.environ.update(manifest.get("model_switches", {}))
    result["timing_profile"] = {
        "target": manifest["timing_target"],
        "name": profile_data["name"],
        "sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
    }
    for key, config in configs.items():
        if not config.get("ttir"):
            continue
        ttir = (root / config["ttir"]).resolve(strict=True)
        params = config.get("compile_params", "")
        bindings = config.get("arg_bindings", "")
        if any(any(char.isspace() for char in option) for option in (str(profile), params, bindings)):
            raise ValueError("native hardware-config path, compile_params and arg_bindings must have no whitespace")
        options = f"hardware-config={profile}"
        if params:
            options += f" compile-params={params}"
        if bindings:
            options += f" arg-bindings={bindings}"
        output = run_costmodel(str(ttir), ["-ascend-perf-model", options]) or ""
        latency = parse_latency(output)
        diagnostics = dict(line.split(" ", 1) for line in output.splitlines()[1:] if " " in line)
        expected_diagnostics = config.get("expected_diagnostics", {})
        mismatches = [
            name for name, expected in expected_diagnostics.items()
            if diagnostics.get(name, "").split(" : ", 1)[0].strip('"') != str(expected)
        ]
        rows[key].update(
            ttir_sha256=hashlib.sha256(ttir.read_bytes()).hexdigest(),
            body_us=latency if positive(latency) and not mismatches else None,
            timing_status=("unexpected model diagnostics: " + ", ".join(mismatches) if mismatches else
                           "ok" if positive(latency) else "native model did not produce a positive time"),
            diagnostics=diagnostics,
        )
    return result


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def collect(manifest, manifest_path, adapter_spec, output_dir, rounds, warmup, active, config_ids=None):
    """Run a suite adapter and profile a single selected Triton launch per point."""
    module_name, function_name = adapter_spec.split(":", 1)
    adapter = getattr(importlib.import_module(module_name), function_name)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = {}
    for key in config_ids or manifest["configs"]:
        run_dir = (output_dir / key).resolve()
        run_dir.mkdir()
        try:
            point = dict(adapter(manifest, key, manifest_path.resolve().parent, run_dir))
            launch = point.pop("launch", None)
            name = point.pop("profiler_name", None)
            if point["compile_status"] not in COMPILE_STATUSES:
                raise ValueError("adapter returned an unrecognized compile_status")
            if "plan_memory_display" in point:
                point["ub_address_span_bytes"] = plan_memory_ub_address_span(point.pop("plan_memory_display"))
        except Exception as error:
            rows[key] = {"compile_status": "failed", "adapter_error": str(error)}
            continue
        rows[key] = point
        if measurement_status(manifest["configs"][key], point) != "ok" or point.get("correct") is not True:
            continue
        if launch is None:
            continue
        if not name or point.get("launches_per_call") != 1:
            point["profiling_error"] = "one selected launch and exact profiler name are required"
            continue
        try:
            from triton.backends.ascend.testing import do_bench_npu

            round_us = []
            for index in range(rounds):
                elapsed_ms = do_bench_npu(
                    launch,
                    warmup=warmup,
                    active=active,
                    clear_l2_cache=manifest.get("clear_l2_cache", False),
                    prof_dir=str(run_dir / f"profile-{index + 1}"),
                    keep_res=True,
                    target_kernel_name=name,
                )
                if not positive(elapsed_ms):
                    raise ValueError("profiler returned an invalid device duration")
                round_us.append(elapsed_ms * 1000)
            point.update(round_us=round_us, profiler_name=name)
        except Exception as error:
            point["profiling_error"] = str(error)
    return {"rows": rows, "profiler": {"rounds": rounds, "warmup": warmup, "active": active}}


def measurement_status(config, point):
    status = point.get("compile_status", "missing")
    if status != "ok":
        return status
    observed = point.get("effective", {})
    if any(key not in observed or observed[key] != value for key, value in config["expected"].items()):
        return "effective_options_mismatch"
    return "ok"


def ub_fields(delta, base, point):
    fields = {"model_ub_delta_bytes": delta}
    for prefix, source in (("peak", "peak_bytes"), ("no_reuse", "no_reuse_bytes")):
        reference, actual = base.get(source), point.get(source)
        observed = (actual - reference if all(type(v) is int and v >= 0 for v in (reference, actual)) else None)
        fields[f"observed_{prefix}_delta_bytes"] = observed
        fields[
            f"ub_{prefix}_delta_error_bytes"] = delta - observed if delta is not None and observed is not None else None
    fields["estimated_peak_bytes"] = (base["peak_bytes"] + delta if fields["observed_peak_delta_bytes"] is not None
                                      and delta is not None else None)
    before, after = base.get("reused"), point.get("reused")
    fields["reuse_regime"] = ("unknown" if before is None or after is None else
                              "changed" if before != after else "reuse" if after else "no_reuse")
    return fields


def profiled_us(point):
    values = point.get("round_us", [])
    if point.get("correct") is True and point.get("launches_per_call") == 1 and values and all(map(positive, values)):
        return median(values)
    return None


def artifact_matches(model, point, field):
    expected = model.get(field)
    return expected is None or expected == point.get(field)


def compare_ranking(configs, policy, predictions, measurements, rows):
    """Replay the model's fixed search order against full-search device results."""
    budget_pcts = policy["budget_pcts"]
    tolerance = policy["tolerance_pct"]
    if not budget_pcts or any(not positive(pct) or pct > 100 for pct in budget_pcts):
        raise ValueError("ranking.budget_pcts must contain percentages in (0, 100]")
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("ranking.tolerance_pct must be finite and non-negative")

    scores = {
        key: value["body_us"]
        for key, value in predictions.items()
        if key in configs and positive(value.get("body_us"))
    }
    ranked = sorted(configs, key=lambda key: scores.get(key, math.inf))
    unresolved = []
    observed = {}
    for key in ranked:
        point = measurements.get(key, {})
        row = rows[key]
        status = row["measurement_status"]
        if status == "ub_overflow" or (status == "ok" and point.get("correct") is False):
            continue
        if positive(row["observed_launch_us"]) and artifact_matches(predictions.get(key, {}), point, "ttir_sha256"):
            observed[key] = row["observed_launch_us"]
        else:
            unresolved.append(key)

    result = {
        "ranked_configs": ranked, "scored_configs": len(scores), "tolerance_pct": tolerance, "unresolved_configs":
        unresolved, "benchmarked_legal_configs": len(observed), "budgets": []
    }
    if unresolved:
        return {**result, "status": "oracle_incomplete"}
    if not scores or not observed:
        return {**result, "status": "model_unavailable" if not scores else "no_legal_candidate"}

    oracle = min(observed, key=observed.get)
    oracle_us = observed[oracle]
    best_rank = next(index for index, key in enumerate(ranked, 1) if observed.get(key) == oracle_us)
    for pct in sorted(set(budget_pcts)):
        k = math.ceil(len(ranked) * pct / 100)
        prefix = (key for key in ranked[:k] if key in observed)
        choice = min(prefix, key=observed.get, default=None)
        chosen_us = observed.get(choice)
        regret = 100 * (chosen_us - oracle_us) / oracle_us if chosen_us is not None else None
        result["budgets"].append({
            "budget_pct": pct,
            "k": k,
            "selected_config": choice,
            "selected_launch_us": chosen_us,
            "candidate_reduction_pct": 100 * (len(ranked) - k) / len(ranked),
            "exact_hit": chosen_us == oracle_us,
            "within_tolerance": regret is not None and regret <= tolerance,
            "regret_pct": regret,
        })
    return {
        **result, "status": "ok", "oracle_best_config": oracle, "oracle_best_launch_us": oracle_us,
        "oracle_best_model_rank": best_rank
    }


def ub_bytes(value):
    return type(value) is int and value >= 0


def ub_prediction_state(estimate, budget, margin):
    if not ub_bytes(estimate):
        return "verify"
    if estimate + margin <= budget:
        return "within_budget"
    if estimate - margin > budget:
        return "over_budget"
    return "verify"


def search_outcome(attempted, observed, oracle_us, baseline_us, tolerance):
    choice = min((key for key in attempted if key in observed), key=observed.get, default=None)
    chosen_us = observed.get(choice)
    regret = 100 * (chosen_us - oracle_us) / oracle_us if chosen_us is not None and oracle_us is not None else None
    within_tolerance = (regret is not None and regret <= tolerance) if oracle_us is not None else None
    return {
        "attempted_configs":
        attempted, "selected_config":
        choice, "selected_launch_us":
        chosen_us, "gain_vs_feasible_baseline_pct":
        100 * (1 - chosen_us / baseline_us) if chosen_us is not None and baseline_us is not None else None, "exact_hit":
        regret == 0 if oracle_us is not None else None, "within_tolerance":
        within_tolerance, "regret_pct":
        regret
    }


def evaluate_joint_budget(budget, baseline, anchor, ranked, policy, predictions, measurements, rows):
    margin = policy.get("ub_margin_bytes", 0)
    points, observed = {}, {}
    unresolved = []
    for key in ranked:
        model, point, row = predictions.get(key, {}), measurements.get(key, {}), rows[key]
        delta = model.get("ub_delta_bytes")
        estimate = anchor + delta if type(delta) is int else None
        predicted = ub_prediction_state(estimate, budget, 0 if key == baseline else margin)

        status = row["measurement_status"]
        peak = point.get("peak_bytes") if status == "ok" else None
        actual = "unknown"
        if ub_bytes(peak):
            actual = "within_budget" if peak <= budget else "over_budget"
        elif status == "ub_overflow":
            actual = "over_budget"
        if actual != "over_budget" and not (status == "ok" and point.get("correct") is False):
            if (actual == "within_budget" and positive(row["observed_launch_us"])
                    and artifact_matches(model, point, "ttir_sha256")):
                observed[key] = row["observed_launch_us"]
            else:
                unresolved.append(key)
        points[key] = {
            "estimated_ub_bytes": estimate if ub_bytes(estimate) else None, "observed_ub_bytes":
            peak if ub_bytes(peak) else None, "model_ub_state": predicted, "observed_ub_state": actual
        }

    within = [key for key in ranked if points[key]["model_ub_state"] == "within_budget"]
    verify = [key for key in ranked if points[key]["model_ub_state"] == "verify"]
    oracle = min(observed, key=observed.get) if observed and not unresolved else None
    oracle_us = observed.get(oracle)
    trials = []
    for pct in sorted(set(policy["budget_pcts"])):
        k = math.ceil(len(ranked) * pct / 100)
        reserved = verify[:min(k, policy.get("verify_candidates", 0))]
        joint = within[:k - len(reserved)] + reserved
        performance_only = ranked[:k]
        trials.append({
            "budget_pct":
            pct,
            "k":
            k,
            "joint": {
                **search_outcome(joint, observed, oracle_us, observed.get(baseline), policy["tolerance_pct"]),
                "verified_configs":
                reserved,
                "full_compiles_including_anchor":
                len(set(joint) | {baseline}),
            },
            "performance_only":
            search_outcome(performance_only, observed, oracle_us, observed.get(baseline), policy["tolerance_pct"]),
        })
    return {
        "comparison_limit_bytes":
        budget,
        "points":
        points,
        "status":
        "oracle_incomplete" if unresolved else "ok" if oracle else "no_feasible_candidate",
        "unresolved_configs":
        unresolved,
        "observed_legal_within_budget_count":
        len(observed),
        "oracle_best_config":
        oracle,
        "oracle_best_launch_us":
        oracle_us,
        "false_accept_configs": [key for key in within if points[key]["observed_ub_state"] == "over_budget"],
        "false_reject_configs": [
            key for key in ranked
            if points[key]["model_ub_state"] == "over_budget" and points[key]["observed_ub_state"] == "within_budget"
        ],
        "search_budgets":
        trials,
    }


def compare_joint_ranking(manifest, predictions, measurements, rows):
    policy = manifest["joint_ranking"]
    budgets, pcts, tolerance = policy["ub_budgets_bytes"], policy["budget_pcts"], policy["tolerance_pct"]
    if not budgets or any(not ub_bytes(value) or value == 0 for value in budgets):
        raise ValueError("joint_ranking.ub_budgets_bytes must contain positive integers")
    if not pcts or any(not positive(value) or value > 100 for value in pcts):
        raise ValueError("joint_ranking.budget_pcts must contain percentages in (0, 100]")
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("joint_ranking.tolerance_pct must be finite and non-negative")
    if any(not ub_bytes(policy.get(field, 0)) for field in ("ub_margin_bytes", "verify_candidates")):
        raise ValueError("joint_ranking margin and verification slots must be non-negative integers")

    baseline = manifest["baseline"]
    anchor_model, anchor_point = predictions.get(baseline, {}), measurements.get(baseline, {})
    anchor = anchor_point.get("peak_bytes")
    if (rows[baseline]["measurement_status"] != "ok" or not ub_bytes(anchor) or not anchor_model.get("plan_ir_sha256")
            or anchor_model.get("ub_delta_bytes") != 0
            or not artifact_matches(anchor_model, anchor_point, "plan_ir_sha256")):
        return {"status": "anchor_unavailable", "anchor_config": baseline, "ub_budgets": []}

    scores = {key: row["model_body_us"] for key, row in rows.items() if positive(row["model_body_us"])}
    ranked = sorted(rows, key=lambda key: scores.get(key, math.inf))
    return {
        "status":
        "ok" if scores else "performance_model_unavailable",
        "anchor_config":
        baseline,
        "anchor_ub_bytes":
        anchor,
        "scored_configs":
        len(scores),
        "ub_budgets": [
            evaluate_joint_budget(value, baseline, anchor, ranked, policy, predictions, measurements, rows)
            for value in sorted(set(budgets))
        ],
    }


def compare(manifest, predictions, measurements):
    configs = manifest["configs"]
    baseline = manifest["baseline"]
    basis = manifest.get("timing_basis", "unmapped")
    if basis == "single_program" and math.prod(manifest["case"]["grid"]) != 1:
        raise ValueError("single_program comparison requires grid size 1")
    statuses = {key: measurement_status(config, measurements.get(key, {})) for key, config in configs.items()}
    baseline_point = measurements[baseline] if statuses[baseline] == "ok" else {}
    baseline_model = predictions.get(baseline, {})
    baseline_body = baseline_model.get("body_us")
    baseline_us = profiled_us(baseline_point) if artifact_matches(baseline_model, baseline_point,
                                                                  "ttir_sha256") else None
    ub_baseline_matches = artifact_matches(baseline_model, baseline_point, "plan_ir_sha256")
    rows = {}
    comparable = {}
    for key in configs:
        model = predictions.get(key, {})
        point = measurements[key] if statuses[key] == "ok" else {}
        body, measured = model.get("body_us"), profiled_us(point)
        timing_input_matches = artifact_matches(model, point, "ttir_sha256")
        absolute = basis == "single_program" and timing_input_matches and positive(body) and positive(measured)
        paired = (basis != "unmapped" and timing_input_matches
                  and all(map(positive, (baseline_body, baseline_us, body, measured))))
        model_gain = 100 * (1 - body / baseline_body) if paired else None
        observed_gain = 100 * (1 - measured / baseline_us) if paired else None
        ub_reference = baseline_point if ub_baseline_matches else {}
        ub = ub_fields(model.get("ub_delta_bytes"), ub_reference, point)
        ub_status = "unavailable"
        if statuses[baseline] == "ok" and not ub_baseline_matches:
            ub_status = "plan_ir_identity_mismatch"
        elif ub["ub_peak_delta_error_bytes"] is not None or ub["ub_no_reuse_delta_error_bytes"] is not None:
            ub_status = "paired"
        row = {
            "measurement_status":
            statuses[key],
            **ub,
            "ub_comparison_status":
            ub_status,
            "model_body_us":
            body,
            "observed_launch_us":
            measured,
            "latency_error_us":
            body - measured if absolute else None,
            "latency_error_pct":
            100 * (body / measured - 1) if absolute else None,
            "model_gain_pct":
            model_gain,
            "observed_gain_pct":
            observed_gain,
            "gain_error_pp":
            model_gain - observed_gain if paired else None,
            "timing_comparison":
            basis if absolute or paired else "unavailable",
            "timing_reason": ("ttir_identity_mismatch"
                              if statuses[key] == "ok" and not timing_input_matches else model.get("timing_status")),
        }
        if absolute:
            comparable[key] = (body, measured)
        rows[key] = row
    winner = None
    if baseline in comparable and len(comparable) >= 2:
        model_choice = min(comparable, key=lambda key: comparable[key][0])
        measured_choice = min(comparable, key=lambda key: comparable[key][1])
        regret = 100 * (comparable[model_choice][1] / comparable[measured_choice][1] - 1)
        winner = {
            "model_choice": model_choice, "measured_choice": measured_choice, "regret_pct": regret, "candidates":
            len(comparable)
        }
    result = {
        "case": manifest["case"], "axis": manifest.get("axis"), "baseline": baseline, "timing_basis": basis, "rows":
        rows, "winner": winner
    }
    if "ranking" in manifest:
        result["ranking"] = compare_ranking(configs, manifest["ranking"], predictions, measurements, rows)
    if "joint_ranking" in manifest:
        result["joint_ranking"] = compare_joint_ranking(manifest, predictions, measurements, rows)
    return result


def load_result(path, manifest_hash):
    result = json.loads(path.read_bytes())
    if result.get("manifest_sha256") != manifest_hash:
        raise ValueError(f"{path} was not produced for this exact manifest")
    return result["rows"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("predict", "collect", "compare"):
        child = subparsers.add_parser(command)
        child.add_argument("manifest", type=Path)
        if command != "collect":
            child.add_argument("--output", type=Path, required=True)
    collect_args = subparsers.choices["collect"]
    collect_args.add_argument("--adapter", required=True, help="Python module:function")
    collect_args.add_argument("--output-dir", type=Path, required=True)
    collect_args.add_argument("--config", action="append", help="Collect only this config ID (repeatable)")
    collect_args.add_argument("--rounds", type=int, default=5)
    collect_args.add_argument("--warmup", type=int, default=10)
    collect_args.add_argument("--active", type=int, default=30)
    compare_args = subparsers.choices["compare"]
    compare_args.add_argument("--predictions", type=Path, required=True)
    compare_args.add_argument("--observations", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest, manifest_hash = load_manifest(args.manifest)
        if args.command == "predict":
            result = predict(manifest, args.manifest.resolve().parent)
        elif args.command == "collect":
            if args.rounds < 1 or args.warmup < 0 or args.active < 1:
                raise ValueError("rounds and active must be positive, and warmup must be non-negative")
            if args.config and (set(args.config) - set(manifest["configs"])
                                or len(args.config) != len(set(args.config))):
                raise ValueError("--config requires distinct config IDs present in the manifest")
            result = collect(manifest, args.manifest, args.adapter, args.output_dir, args.rounds, args.warmup,
                             args.active, args.config)
            args.output = args.output_dir / "observations.json"
        else:
            predictions = load_result(args.predictions, manifest_hash)
            measurements = load_result(args.observations, manifest_hash)
            result = compare(manifest, predictions, measurements)
        write_json(args.output, {"manifest_sha256": manifest_hash, **result})
    except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
