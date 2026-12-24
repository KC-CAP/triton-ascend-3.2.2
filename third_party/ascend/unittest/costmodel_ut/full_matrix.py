"""Single-tiling A5 validation. Never run a candidate vendor compile or consume its truth."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from third_party.ascend.costmodel.ub import adapter, replay


def _lower(ttir, info, cv):
    from triton._C.libtriton import ir
    from triton._C.libtriton.ascend import ir as ascend_ir
    from triton.backends.ascend.compiler import NPUOptions, ttir_to_linalg

    context = ir.context()
    ir.load_dialects(context)
    ascend_ir.load_dialects(context)
    # Use a fresh module for every request, the pass manager mutates its input.
    module = ir.parse_mlir_module(str(ttir), context)
    module.context = context
    args = {**info.get("frontend_options", {}), **info["options"]}
    for name in (adapter.DYNAMIC, *adapter.SLOTS, adapter.OUTER):
        args.pop(name, None)
    if args.get(adapter.MODE):
        args[adapter.MODE] = dict(args[adapter.MODE])
    options = NPUOptions(arch=info["target"], **args, **cv)
    metadata = dict(vars(options), target=SimpleNamespace(arch=info["target"]))
    text = ttir_to_linalg(module, metadata, options)
    return text, metadata[adapter.DYNAMIC]


def _scores(ttir, info, rows):
    path = Path(__file__).resolve().parents[2] / "backend/runtime/costmodel_runtime.py"
    spec = importlib.util.spec_from_file_location("matrix_runtime", path)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    hw = runtime.resolve_autotune_hardware_config(info["target"])
    text = ttir.read_text(encoding="utf-8")
    cache = {}
    for row in rows:
        opts = SimpleNamespace(compile_on_910_95=True, **row["options"])
        params = runtime.costmodel_compile_params(opts)
        if params not in cache:
            _, latency = runtime.costmodel_bench({
                "config": params, "ttir": text, "hardware_config": hw, "arg_bindings": info["arg_bindings"],
                "compile_params": params
            })
            cache[params] = latency if math.isfinite(latency) and latency > 0 else None
        row["predicted_us"] = cache[params]
    return len(cache)


def run(manifest, out, score=False):
    info = replay._load(manifest)
    root = manifest.parent
    base = adapter.cv_key(info["options"])
    if adapter.DYNAMIC not in info["options"] or base not in map(adapter.cv_key, adapter.cv_variants()):
        raise ValueError("need an explicit effective baseline CV layout in the 55-request matrix")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("ttadapter", "preplan"):
        info[name] = str((root / info[name]).resolve(strict=True))
    ttir = (root / info["ttir"]).resolve(strict=True) if "ttir" in info else None
    if score and (not ttir or "arg_bindings" not in info):
        raise ValueError("TTIR scoring requires ttir and arg_bindings")
    if "alternate" in info:
        raise ValueError("use layouts instead of legacy alternate for the full matrix")
    cached = info.pop("layouts", [])
    existing = {adapter.cv_key(item["options"]): item for item in cached}
    if len(existing) != len(cached) or base in existing or not set(existing).issubset(
            map(adapter.cv_key, adapter.cv_variants())):
        raise ValueError("supply each non-baseline request at most once")
    info["layouts"] = []
    info["ttir_digest"] = replay._digest(ttir) if ttir else None
    stats = Counter(adapter_calls=0, adapter_failures=0, route_mismatch=0, adapter_seconds=0.0)
    layouts = {}
    requests = [{"id": info["id"], "options": info["options"]}]
    start = perf_counter()
    for index, cv in enumerate(adapter.cv_variants()):
        key = adapter.cv_key(cv)
        active = key[0]
        source = "baseline"
        if key != base:
            if key in existing:
                item = existing[key]
                path = (root / item["ttadapter"]).resolve(strict=True)
                active = item["effective_dynamic"]
                source = "archive"
            else:
                if not ttir:
                    raise ValueError(f"no TTIR or supplied layout for {key}")
                stats["adapter_calls"] += 1
                t = perf_counter()
                try:
                    text, active = _lower(ttir, info, cv)
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("empty TTAdapter")
                except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as error:
                    source, active = "error", None
                    stats["adapter_failures"] += 1
                    (out / f"failure-{index}.private").write_text(str(error), encoding="utf-8")
                else:
                    source = "generated"
                    path = out.resolve() / f"layout-{index}.private.mlir"
                    path.write_text(text, encoding="utf-8")
                stats["adapter_seconds"] += perf_counter() - t
            if source != "error":
                if active is not key[0]:
                    stats["route_mismatch"] += 1
                info["layouts"].append({"options": cv, "effective_dynamic": active, "ttadapter": str(path)})
        layouts[key] = {"layout": index, "source": source, "effective_dynamic": active}
        for back in adapter.backend_variants():
            requests.append({"id": f"J{len(requests):04}", "options": {**cv, **back}})
    if len(layouts) != 55 or len(requests) != 6271:
        raise ValueError("unexpected A5 matrix")
    replay._write(out / "manifest.private.json", info)
    replay._write(out / "requests.json", requests)
    before = perf_counter()
    digest = replay.freeze(out / "manifest.private.json", out / "requests.json", out / "ub")
    stop = perf_counter()
    stats.update(freeze_seconds=stop - before, total_ub_seconds=stop - start)
    rows = replay._load(out / "ub/frozen.json")["rows"]
    candidates = [
        dict(id=key, **layouts[adapter.cv_key(row["options"])], **row) for key, row in rows.items() if key != info["id"]
    ]
    stats.update(layouts=len(layouts), candidates=len(candidates),
                 predicted=sum(r["predicted_B"] is not None for r in candidates),
                 predicted_over=sum(r["predicted_over"] is True for r in candidates))
    if score:
        t = perf_counter()
        stats["score_calls"] = _scores(ttir, info, candidates)
        stats["score_seconds"] = perf_counter() - t
        stats["scored"] = sum(r["predicted_us"] is not None for r in candidates)
        stats["distinct_scores"] = len({r["predicted_us"] for r in candidates if r["predicted_us"] is not None})
    with (out / "predictions.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = None
        for row in candidates:
            opts = row.pop("options")
            fields = {
                name: opts.get(name)
                for name in (adapter.STAGES, adapter.AUTO, adapter.MODE, adapter.DYNAMIC, *adapter.SLOTS, adapter.OUTER,
                             adapter.PRELOAD, adapter.VF)
            }
            fields[adapter.MODE] = json.dumps(dict(fields[adapter.MODE] or ()), sort_keys=True)
            row.update(fields, capacity_B=info["capacity_B"])
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    stats["unknown"] = stats["candidates"] - stats["predicted"]
    result = dict(stats, reasons=Counter(r["reason"] for r in candidates), frozen_sha256=digest,
                  csv_sha256=replay._digest(out / "predictions.csv"))
    replay._write(out / "metrics.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--score", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
