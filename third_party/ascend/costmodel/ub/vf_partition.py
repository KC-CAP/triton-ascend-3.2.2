"""VF partition estimates for offline analysis and same-layout UB rescue.

Reuse the original compilation's IR immediately before VFFusion and PlanMemory.
Replay VFFusion with the matching bishengir-opt. With --outline, unresolved
partitions continue through vectorization and VF merging, before bufferization.
A projected contraction estimates materialization without proving an in-place update.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import preplan, vf_mixed, vf_outline
from .adapter import Failure, _SHAPE
from .dual_ir import Baselines, _functions, _key
from .model_types import LifeInterval, MemoryEntry, UnsupportedModelError
from .parameters import VF

MODES = ("max-parallel", "all-op", "ub-aware-op")
_CALL = re.compile(r"\bcall @[\w.$-]+_fused_\d+\(")


@dataclass(frozen=True)
class Preview:
    reference_bytes: int | None
    projected_bytes: int | None
    reason: str
    replaced_groups: int = 0
    separate_bytes: int | None = None
    packed_compatible: bool | None = None


def replay_pass(before, mode, optimizer):
    if mode not in MODES:
        raise ValueError("unsupported VF mode")
    tool = Path(optimizer).resolve(strict=True)
    if not tool.is_file() or tool.name not in ("bishengir-opt", "bishengir-opt.exe"):
        raise ValueError("expected a local bishengir-opt executable")
    run = subprocess.run([str(tool), "--vf-fusion=fusion-mode=" + mode], input=before, text=True, capture_output=True,
                         timeout=30, check=True)
    if not run.stdout.strip():
        raise UnsupportedModelError("empty_vf_partition")
    return run.stdout


def boundaries(ir):
    """Count static tensor results by flattened element count and element width."""
    sizes = Counter()
    for line in ir.splitlines():
        if not _CALL.search(line):
            continue
        _, arrow, result = line.rpartition(" -> ")
        if not arrow:
            raise UnsupportedModelError("missing_vf_signature")
        for tensor in re.findall(r"tensor<[^>]*>", result):
            if re.fullmatch(r"tensor<(?:bf16|f\d+|i\d+)>", tensor):
                continue
            match = _SHAPE.match(tensor)
            if not match or "?" in match[1]:
                raise UnsupportedModelError("dynamic_vf_result")
            count = math.prod(int(n) for n in match[1][:-1].split("x"))
            bits = int(re.search(r"\d+", match[2])[0])
            sizes[count, bits] += 1
    return sizes


def _internal_groups(scope, entries, lines):
    groups = defaultdict(list)
    for entry in entries:
        groups[entry.alias_group or entry.entry_id].append(entry)
    internal = defaultdict(list)
    for group in groups.values():
        keys = set()
        for e in group:
            facts = scope.access[e.entry_id]
            shape = scope.shapes.get(e.entry_id)
            if (not shape or facts.dma or facts.coupled or facts.marked or facts.protected or facts.pipeline_alias
                    or e.fixed_count != 1 or e.entry_id in scope.banks or e.entry_id in scope.to_l1
                    or len(facts.uses) < 2 or not all("func.call @" in lines[k] and "hivm.vector_function" in lines[k]
                                                      for k in facts.uses)):
                break
            count = math.prod(shape)
            if count <= 1 or e.size_bytes * 8 % count:
                break
            keys.add((count, e.size_bytes * 8 // count))
        else:
            if len(keys) == 1:
                internal[keys.pop()].append(group)
    return internal


def _project(scope, entries, lines, old, new):
    """Replace entire comparable storage families, never subtract measured bytes."""
    removed = set()
    synthetic = []
    saved = 0
    for shape, groups in _internal_groups(scope, entries, lines).items():
        members = [e for g in groups for e in g]
        # Results with no downstream partition (e.g. all-op bypass), new
        # materializations and ambiguous/missing mappings cannot be collapsed.
        if not (old[shape] == len(members) and 0 < new[shape] < len(groups)):
            continue
        removed.update(e.entry_id for e in members)
        saved += len(groups) - new[shape]
        life = [lt for e in members for lt in e.lifetimes]
        interval = LifeInterval(min(x.start for x in life), max(x.end for x in life))
        synthetic.append(
            MemoryEntry("vf_boundary_" + str(len(synthetic)), members[0].size_bytes, (interval, ), scope.alignment,
                        multiplicity_kind="fixed", fixed_count=new[shape], origin="vf_partition_preview"))
    return tuple(e for e in entries if e.entry_id not in removed) + tuple(synthetic), saved


def _tree_inputs(ir):
    """Find a separately outlined single-axis tree sum consuming its first argument."""
    trees = {}
    for fn in _functions(ir):
        header, _, body = fn.partition("\n")
        name = header.partition("(")[0]
        if not re.search(r"_fused_\d+$", name) or body.count("linalg.reduce ") != 1:
            continue
        op = re.search(
            r"linalg\.reduce ins\((%[\w.$-]+) : tensor<(\d+)x(\d+)xf(\d+)>\)"
            r" outs\([^)]*\) dimensions = \[0\][^\n]*hfusion\.regular_tree_reduction_selected", body)
        if not op or not header.startswith(name + "(" + op[1] + ":") or "arith.addf " not in body:
            continue
        if len(preplan.SSA_TOKEN_RE.findall(body.split("linalg.reduce ins(", 1)[0])) > 1:
            continue
        if body.count("linalg.yield ") != 1 or body.count("arith.addf ") != 1:
            continue
        trees[name] = (int(op[2]) * int(op[3]), int(op[4]))
    return trees


def _project_tree(scope, entries, lines, original):
    """AllOp bypasses VF fusion. Test only the loss of an isolated tree-sum boundary."""
    trees = _tree_inputs(original)
    removed = set()
    for shape, groups in _internal_groups(scope, entries, lines).items():
        for group in groups:
            if len(group) != 1 or group[0].alias_group:
                continue
            key = group[0].entry_id
            uses = sorted(scope.access[key].uses)
            if len(uses) != 2:
                continue
            producer, consumer = (lines[i] for i in uses)
            call = re.search(r"func.call @([\w.$-]+)_outlined_vf_\d+\((%[\w.$-]+)[,)]", consumer)
            if (call and trees.get(call[1]) == shape and call[2] == key
                    and key in preplan.SSA_TOKEN_RE.findall(producer) and "_outlined_" in producer.partition("(")[0]
                    and "_outlined_" in consumer.partition("(")[0]):
                removed.add(key)
    return tuple(e for e in entries if e.entry_id not in removed), len(removed)


class PartitionPreview:
    """One fixed tiling/CV baseline. Reuse pass output across MB requests."""

    def __init__(self, failure, before, optimizer, catalog=None, repeat=1, outline=False):
        if repeat < 1:
            raise ValueError("expected a positive VF replay count")
        self.repeat = repeat
        self.digests = {}
        model = Baselines([failure])
        if not model.models:
            raise UnsupportedModelError(model.reason)
        self.base = model.models[0]
        if self.base.key[3] != MODES[0]:
            raise UnsupportedModelError("expected_max_parallel_baseline")
        if preplan.read_ub_hardware(before) != preplan.read_ub_hardware(failure.preplan):
            raise UnsupportedModelError("vf_target_mismatch")
        self.mixed = self.base.front.mixed or len(self.base.scopes) != 1
        self.catalog = catalog
        self.pair_bytes = None
        if self.mixed:
            self.cube, self.scope = vf_mixed.mixed_scopes(self.base, before, failure.preplan if outline else None)
            self.pair_bytes = vf_mixed.pair_pressure(before, self.scope.name)
        else:
            self.scope, = self.base.scopes
        if not any(fn.startswith(self.scope.name + "(") for fn in _functions(before)):
            raise UnsupportedModelError("vf_function_mismatch")
        self.lines = next(fn.splitlines() for fn in _functions(failure.preplan) if fn.startswith(self.scope.name + "("))
        self.before = before
        self.optimizer = optimizer
        self.partitions = {}
        self.modules = {}
        self.original = None
        self.outline = outline
        self.outlines = {}

    def _outline(self, mode):
        if mode not in self.outlines:
            try:
                result = vf_outline.stable(self.before, mode, self.optimizer, self.scope.name, self.repeat,
                                           self.digests)
            except UnsupportedModelError as error:
                result = str(error)
            except (OSError, subprocess.SubprocessError):
                result = "vf_outline_unavailable"
            self.outlines[mode] = result
        result = self.outlines[mode]
        if isinstance(result, str):
            raise UnsupportedModelError(result)
        return result

    def _outline_preview(self, source, mode, reference):
        old, new = self._outline(MODES[0]), self._outline(mode)
        entries, _ = self.scope.project(self.base.key, source, self.mixed)
        if self.mixed and self.base.reuse_exchange:
            entries = vf_outline.conditional_handoff(self.scope, entries, self.lines, old, new)
        groups = _internal_groups(self.scope, entries, self.lines)
        if "hfusion.reduce_with_index" in self.before:
            # Before HIVM legalization the reduction's temporary storage is
            # not visible yet. Keep those allocations even if calls merged.
            groups = {}
        updated = vf_outline.split_updates(self.scope, entries, self.lines, new.reductions - old.reductions)
        updated = vf_outline.restore_narrow_output(self.scope, updated, groups, old, new)
        graph, changed = vf_outline.project(updated, groups, old, new, self.scope.alignment,
                                            vf_outline.materialized(self.scope, updated))
        if graph == entries:
            # A missing correspondence cannot justify reclaiming storage.
            # Keep the reference model for these private contractions.
            reason = "vf_retained_storage" if old != new else "vf_same_private_edges"
            return Preview(reference, reference, reason)
        peak = vf_mixed._peak(self.base, self.scope, graph)
        if self.mixed and self.cube is not None:
            cc, _ = self.cube.project(self.base.key, source, True)
            peak = max(peak, vf_mixed._peak(self.base, self.cube, cc))
        return Preview(reference, peak, "vf_outline_preview", changed)

    def _module(self, mode):
        if mode not in self.modules:
            # A missing pass or timeout applies to the entire layout.
            # Never retry that process for every UB depth and preload.
            self.modules[mode] = None
            digests = []
            first = None
            for _ in range(self.repeat):
                text = replay_pass(self.before, mode, self.optimizer)
                if first is None:
                    first = text
                digests.append(hashlib.sha256(text.encode()).hexdigest())
            self.digests[mode] = digests
            self.modules[mode] = first if len(set(digests)) == 1 else None
        if self.modules[mode] is None:
            raise UnsupportedModelError("unstable_vf_replay")
        return self.modules[mode]

    def _partition(self, mode):
        if mode not in self.partitions:
            ir = self._module(mode)
            if mode == MODES[0]:
                self.original = ir
            self.partitions[mode] = boundaries(ir)
        return self.partitions[mode]

    def forecast(self, options):
        key = _key(options)
        if key[0] != self.base.key[0] or key[3] not in MODES:
            return Preview(None, None, "unsupported_vf_request")
        source = _key({**options, VF: MODES[0]})
        baseline = self.base.forecast(source, False)
        reference = baseline.peak
        if key[3] == MODES[0]:
            return Preview(reference, reference, "original_layout")
        if self.outline and baseline.reason == "preload_exchange_overflow":
            return Preview(reference, reference, baseline.reason)
        # A narrower store alone cannot account for a spilling layout.
        # Likewise flattened private transfers can cross earlier fusion
        # boundaries. Prefer the later outline for those two cases.
        if self.outline and ((self.mixed and reference > self.base.capacity) or
                             (not self.mixed and any("memref.collapse_shape" in l for l in self.lines))):
            try:
                return self._outline_preview(source, key[3], reference)
            except UnsupportedModelError:
                pass
        estimate = self._partition_preview(key, source, reference)
        if not self.outline or estimate.projected_bytes is not None:
            return estimate
        try:
            return self._outline_preview(source, key[3], reference)
        except UnsupportedModelError as exc:
            return Preview(reference, None, str(exc))

    def _partition_preview(self, key, source, reference):
        try:
            if self.mixed:
                if self.cube is None:
                    return Preview(reference, None, "no_cube_ub_handoff")
                if key[3] == "all-op":
                    return Preview(reference, None, "mixed_all_op_bypass")
                peak, separate, packed = vf_mixed.project(self.base, self.cube, self.scope, source,
                                                          self._module(MODES[0]), self._module(key[3]), self.catalog)
                return Preview(reference, peak, "mixed_narrow_preview", separate_bytes=separate,
                               packed_compatible=packed)
            entries, _ = self.scope.project(self.base.key, source, False)
            old = self._partition(MODES[0])
            if key[3] == "all-op":
                graph, saved = _project_tree(self.scope, entries, self.lines, self.original)
                if not saved:
                    return Preview(reference, None, "all_op_bypass")
                _, plan = self.base._place(self.scope, graph, False)
                return Preview(reference, plan.predicted_peak_bytes, "tree_boundary_preview", saved)
            new = self._partition(key[3])
        except UnsupportedModelError as exc:
            return Preview(reference, None, str(exc))
        except (OSError, subprocess.SubprocessError):
            return Preview(reference, None, "vf_replay_unavailable")
        if not old or not new:
            return Preview(reference, None, "missing_vf_boundaries")
        graph, saved = _project(self.scope, entries, self.lines, old, new)
        if not saved:
            return Preview(reference, None, "no_matched_contraction")
        _, plan = self.base._place(self.scope, graph, False)
        return Preview(reference, plan.predicted_peak_bytes, "vf_partition_preview", saved)


class RescuePartitions:
    """Reuse the original failed compile. Never replay a different CV layout."""

    def __init__(self, failures, baselines):
        self.failures = failures
        self.models = baselines.models
        self.partitions = {}
        self.cache = {}

    def resolve(self, values, prediction):
        key = _key(values)
        if prediction.reason == "baseline_conflict" or any(m.key[0] == key[0] and m.key[3] == key[3]
                                                           for m in self.models):
            return prediction
        sources = [m for m in self.models if m.key[0] == key[0] and m.key[3] == MODES[0]]
        if not sources:
            return prediction
        if key in self.cache:
            return replace(self.cache[key], vf_seconds=0.0)
        started = time.perf_counter()
        # Match the normal baseline tier. Do not choose the smallest
        # prediction if two equally specific sources disagree.
        exact = [m for m in sources if m.key[1:3] == key[1:3]]
        estimates = []
        status = "vf_snapshot_missing"
        for m in exact or sources:
            f = self.failures[m.index]
            if not f.before_vf or not f.optimizer:
                continue
            try:
                if m.index not in self.partitions:
                    self.partitions[m.index] = None
                    self.partitions[m.index] = PartitionPreview(f, f.before_vf, f.optimizer, outline=True)
                model = self.partitions[m.index]
                if model is None:
                    status = "vf_baseline_unsupported"
                    continue
                estimate = model.forecast(values)
            except (UnsupportedModelError, OSError, subprocess.SubprocessError, ValueError, TypeError, IndexError,
                    KeyError, OverflowError):
                status = "vf_replay_unavailable"
                continue
            status = estimate.reason
            if estimate.projected_bytes is not None:
                estimates.append((m, estimate))
        if len({e.projected_bytes for _, e in estimates}) > 1:
            prediction = replace(prediction, peak=None, reason="baseline_conflict", source=None)
            status = "vf_conflict"
        elif estimates:
            model, estimate = estimates[0]
            status = estimate.reason
            prediction = replace(prediction, peak=estimate.projected_bytes, source=model.index, reason=status,
                                 binding=model.binding)
        result = replace(prediction, vf_status=status, vf_seconds=time.perf_counter() - started)
        self.cache[key] = result
        return result


def freeze_preview(manifest, requests, output, optimizer, vf_catalog=None, repeat=1, outline=False):
    """Freeze a separate research artifact. Never populate replay's pruning fields."""
    from .replay import _digest, _load, _write
    info = _load(manifest)
    paths = [manifest.parent / info[k] for k in ("ttadapter", "preplan", "before_vf")]
    if len({p.resolve() for p in paths}) != 3:
        raise ValueError("expected three distinct original IR snapshots")
    tt, pm, before = (p.read_text(encoding="utf-8") for p in paths)
    record = Failure(0, info["capacity_B"], tt, info["options"], pm, None, info["target"])
    model = PartitionPreview(record, before, optimizer, _load(vf_catalog) if vf_catalog else None, repeat, outline)
    rows = {}
    for request in _load(requests):
        key = request["id"]
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError("invalid or duplicate request ID")
        options = request["options"]
        estimate = model.forecast(options)
        pair = model.pair_bytes if estimate.reason != "unsupported_vf_request" else None
        # No alert is not evidence of a fit. Keep this apart from peak bytes.
        rows[key] = dict(options=options, **asdict(estimate), pair_pressure_B=pair,
                         pair_alert=None if pair is None else pair > record.capacity)
    if info["id"] not in rows or rows[info["id"]]["options"] != info["options"]:
        raise ValueError("include the original request with matching options")
    _write(
        output,
        dict(preview_only=True, baseline=info["id"], capacity_B=record.capacity,
             input_sha256=[_digest(p) for p in (manifest, requests, *paths)], optimizer_sha256=_digest(optimizer),
             model_sha256=_digest(Path(__file__)), mixed_sha256=_digest(Path(vf_mixed.__file__)), outline=outline,
             outline_sha256=_digest(Path(vf_outline.__file__)) if outline else None,
             catalog_sha256=_digest(vf_catalog) if vf_catalog else None, replay_sha256=model.digests, rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outline", action="store_true", help="Replay A5 vectorization up to the VF merge boundary")
    parser.add_argument("--repeat", type=int, default=1, help="Reject differing VF pass outputs over N runs per mode")
    for name in ("manifest", "requests", "output", "optimizer"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--vf-catalog", type=Path,
                        help="Optional VfSimulator instruction_catalog.json for a packing check")
    freeze_preview(**vars(parser.parse_args()))
