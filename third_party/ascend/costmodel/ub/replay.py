"""Freeze paired-IR forecasts, then evaluate separately with fixed-compile evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .adapter import Failure, cv_key
from .dual_ir import Baselines, opposite_options


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)


def freeze(manifest, requests, output, trace=False):
    """One original attempt plus optional TTAdapters keyed by exact CV request."""
    info = _load(manifest)
    tt, pm = (manifest.parent / info[k] for k in ("ttadapter", "preplan"))
    record = Failure(0, info["capacity_B"], tt.read_text(encoding="utf-8"), info["options"],
                     pm.read_text(encoding="utf-8"), None, info["target"])
    inputs = [manifest, tt, pm, requests]
    lower = None
    if "layouts" in info and "alternate" in info:
        raise ValueError("choose layouts or a legacy alternate")
    if "layouts" in info:
        layouts = {}
        for extra in info["layouts"]:
            cv = cv_key(extra["options"])
            if cv in layouts or cv == cv_key(info["options"]):
                raise ValueError("duplicate or original layout")
            path = manifest.parent / extra["ttadapter"]
            if path.resolve() == pm.resolve():
                raise ValueError("candidate layout must be a TTAdapter")
            inputs.append(path)
            layouts[cv] = (path, extra["effective_dynamic"])

        def lower(options):
            item = layouts.get(cv_key(options))
            return (item[0].read_text(encoding="utf-8"), item[1]) if item else None

    if "alternate" in info:
        extra = info["alternate"]
        if extra["options"] != opposite_options(info["options"]):
            raise ValueError("expected only the opposite DynamicCV request, with 221 when enabled")
        path = manifest.parent / extra["ttadapter"]
        if path.resolve() in (tt.resolve(), pm.resolve()) or _digest(path) in (_digest(tt), _digest(pm)):
            raise ValueError("alternate must be a distinct TTAdapter")
        inputs.append(path)

        def lower(options):
            if cv_key(options) != cv_key(extra["options"]):
                return None
            return path.read_text(encoding="utf-8"), extra["effective_dynamic"]

    model = Baselines([record], lower=lower)
    rows = {}
    traces = {}
    for row in _load(requests):
        key = row["id"]
        if key in rows or not isinstance(key, str) or not key:
            raise ValueError("invalid or duplicate request ID")
        result = model.forecast(row["options"], explain=trace)
        rows[key] = dict(options=row["options"], predicted_B=result.peak, reason=result.reason,
                         subblock_binding=result.binding,
                         predicted_over=None if result.peak is None else result.peak > record.capacity)
        if trace:
            traces[key] = asdict(result)["trace"]
    if not rows or info["id"] not in rows or rows[info["id"]]["options"] != info["options"]:
        raise ValueError("include the original request with matching options")
    output.mkdir(exist_ok=False)
    _write(
        output / "frozen.json",
        dict(baseline=info["id"], capacity_B=record.capacity, input_sha256=[_digest(p) for p in inputs],
             model_sha256={p.name: _digest(p)
                           for p in Path(__file__).parent.glob("*.py")}, rows=rows))
    if trace:
        _write(output / "objects.private.json", traces)
    return _digest(output / "frozen.json")


def _stats(rows):
    predicted = [r for r in rows if r["predicted_B"] is not None]
    result = dict(total=len(rows), predicted=len(predicted),
                  unknown=dict(Counter(r["reason"] for r in rows if r["predicted_B"] is None)))
    for status in ("success", "overflow"):
        actual = [r for r in rows if r["eligible"] and r["status"] == status]
        paired = [r for r in actual if r["signed_B"] is not None]
        ape = sorted(r["APE_pct"] for r in paired if r["APE_pct"] is not None)
        hits = sum(r["predicted_over"] == (status == "overflow") for r in paired)
        result[status] = dict(actual=len(actual), paired=len(paired), correct=hits, unknown=len(actual) - len(paired),
                              errors=len(paired) - hits, MAE_B=mean(abs(r["signed_B"])
                                                                    for r in paired) if paired else None,
                              MAPE_pct=mean(ape) if ape else None, within20=sum(x <= 20 for x in ape),
                              P95_pct=ape[math.ceil(.95 * len(ape)) - 1] if ape else None,
                              max_under_B=max([0] + [-r["signed_B"] for r in paired]))
        if status == "overflow":
            result["recall"] = hits / len(actual) if actual else None
    return result


def evaluate(output, truth, digest):
    path = output / "frozen.json"
    if _digest(path) != digest:
        raise ValueError("frozen prediction digest mismatch")
    doc = _load(path)
    with truth.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    evidence = {r["id"]: r for r in raw}
    if len(evidence) != len(raw) or set(evidence) != set(doc["rows"]):
        raise ValueError("truth needs exactly one row per request, including the baseline")
    details = []
    for key, row in doc["rows"].items():
        t = evidence[key]
        status = t["status"]
        eligible = (status in ("success", "overflow") and t["fallback"] == "no" and t["effective_ok"] == "yes"
                    and bool(t["effective_options"] and t["evidence_id"]) and t["capacity_B"] == str(doc["capacity_B"]))
        actual = int(t["actual_or_required_B"]) if eligible else None
        if eligible and (actual < 0 or (actual > doc["capacity_B"]) != (status == "overflow")):
            raise ValueError("inconsistent truth for " + key)
        signed = row["predicted_B"] - actual if eligible and row["predicted_B"] is not None else None
        details.append(
            dict(id=key, options=json.dumps(row["options"], sort_keys=True), status=status, eligible=eligible,
                 capacity_B=doc["capacity_B"], predicted_B=row["predicted_B"], predicted_over=row["predicted_over"],
                 actual_or_required_B=actual, signed_B=signed, subblock_binding=row.get("subblock_binding", "unknown"),
                 APE_pct=100 * abs(signed) / actual if actual and signed is not None else None, reason=row["reason"],
                 fallback=t["fallback"], effective_ok=t["effective_ok"]))
    with (output / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)
    candidates = [r for r in details if r["id"] != doc["baseline"]]
    summary = {"overall": _stats(candidates)}
    for group in sorted({r["id"][0] for r in candidates}):
        summary[group] = _stats([r for r in candidates if r["id"].startswith(group)])
    _write(output / "summary.json", summary)
    return summary["overall"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("freeze")
    first.add_argument("manifest", type=Path)
    first.add_argument("requests", type=Path)
    first.add_argument("output", type=Path)
    first.add_argument("--trace", action="store_true")
    second = commands.add_parser("evaluate")
    second.add_argument("output", type=Path)
    second.add_argument("truth", type=Path)
    second.add_argument("digest")
    args = vars(parser.parse_args())
    command = args.pop("command")
    print((freeze if command == "freeze" else evaluate)(**args))


if __name__ == "__main__":
    main()
