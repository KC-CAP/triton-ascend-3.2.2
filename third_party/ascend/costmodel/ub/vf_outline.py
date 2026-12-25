"""Replay A5 VF outlines for UB rescue and offline analysis, before bufferization."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .adapter import _SHAPE
from .dual_ir import _functions
from .model_types import LifeInterval, MemoryEntry, UnsupportedModelError


@lru_cache(maxsize=8)
def _vector_passes(tool, modified_ns, flatten):
    # Read the installed pass manager's own defaults. Never run the
    # complete lowering pipeline on an operator or accept a user pass list.
    result = subprocess.run([
        tool, "--lower-hfusion-regbase-pipeline=target=Ascend950PR_9579 enable-triton-kernel-compile=true "
        f"enable-vf-fusion=true enable-flatten={str(flatten).lower()}", "--dump-pass-pipeline"
    ], input="module {}\n", text=True, timeout=30, capture_output=True, check=True)
    return _suffix(result.stderr + "\n" + result.stdout)


def _suffix(dump):
    managers = [s.strip() for s in dump.splitlines() if s.strip().startswith("builtin.module(")]
    if len(managers) != 1 or not managers[0].endswith(")"):
        raise UnsupportedModelError("vf_pipeline_unavailable")
    matches = list(re.finditer(r"\bvf-fusion\{[^{}]*\},", managers[0]))
    if len(matches) != 1:
        raise UnsupportedModelError("vf_pipeline_unavailable")
    passes = managers[0][matches[0].end():-1]
    if ("outline-vector-function" not in passes or "hfusion-auto-vectorize-v2" not in passes
            or re.search(r"plan-memory|bufferize|compile-regbase|vf-fusion\{", passes)):
        raise UnsupportedModelError("unsupported_vf_pipeline")
    return passes


def replay(before, mode, optimizer):
    tool = Path(optimizer).resolve(strict=True)
    if tool.name not in ("bishengir-opt", "bishengir-opt.exe") or mode not in ("all-op", "max-parallel", "ub-aware-op"):
        raise UnsupportedModelError("unsupported_vf_request")
    # The mixed-kernel path needs separate Cube layout legalization.
    # On a standalone vector entry flattening can itself create VF edges.
    flatten = "_mix_aic(" not in before and "_mix_aiv(" not in before
    suffix = _vector_passes(tool, tool.stat().st_mtime_ns, flatten)
    # On the 950 regbase path AllOp can leave the original VF pass
    # unchanged. Auto-vectorization can still create new outlined calls.
    passes = ["vf-fusion{fusion-mode=" + mode + "}", suffix]
    # Indexed reductions need shape legalization before HIVM conversion.
    # Compare both layouts at the earlier HFusion outline boundary.
    if "hfusion.reduce_with_index" not in before:
        passes.extend([
            "hivm-infer-func-core-type", "convert-hfusion-to-hivm", "convert-tensor-to-hivm",
            "func.func(optimize-dps-op-with-yielded-insert-slice)", "func.func(hivm-sink-op-to-consumer-in-loop)"
        ])
        if mode != "ub-aware-op":
            passes.append("hfusion-merge-vf{merge-level=1 merge-vf-num-limit=4}")
        passes.append("hfusion-simplify-vf-arg")
    pipeline = "--pass-pipeline=builtin.module(" + ",".join(passes) + ")"
    return subprocess.run([str(tool), pipeline, "--mlir-disable-threading"], input=before, text=True, timeout=30,
                          check=True, capture_output=True).stdout


_CALL = re.compile(r"\bcall @[\w.$-]*(?:_outlined_(?:merged_)?vf_|_fused_)\d+\(")
_RESULT = re.compile(r"(%[\w.$-]+)(?::(\d+))?\s*=\s*")
_SSA = re.compile(r"%[\w.$-]+(?:#\d+)?")


def _private_results(lines, consumers=None):
    """Track direct call-to-call edges. An escape invalidates the whole result.

    MLIR can repeat a printed SSA name in sibling regions. Pop declarations
    when the region closes and track each multi-result component separately.
    """
    scopes = [{}]
    live, escaped = set(), set()
    for index, line in enumerate(lines):
        if line.startswith("}"):
            if len(scopes) == 1:
                raise UnsupportedModelError("unbalanced_vf_region")
            scopes.pop()
            if len(scopes) == 1:
                break
        lhs = _RESULT.match(line)
        rhs = line[lhs.end():] if lhs else line
        call = _CALL.search(rhs)
        view = re.match(r"tensor\.(?:collapse|expand)_shape (%[\w.$#-]+)\s", rhs)
        alias = None
        for value in _SSA.findall(rhs):
            source = next((scope[value] for scope in reversed(scopes) if value in scope), None)
            if source is not None:
                if view and value == view[1]:
                    alias = source
                    continue
                (live if call else escaped).add(source)
                if consumers is not None and call:
                    consumers.setdefault(source, []).append(index)
        if lhs:
            for result in range(int(lhs[2] or 1)):
                value = lhs[1] + ("#" + str(result) if lhs[2] else "")
                scopes[-1][value] = (index, result) if call else alias
        if line.endswith("{"):
            scopes.append({})
    if len(scopes) != 1:
        raise UnsupportedModelError("unbalanced_vf_region")
    return live - escaped


def _result_types(results):
    # Commas in a strided memref layout must not shift the result indices.
    depth = start = 0
    values = results.strip("()")
    if not values:
        return
    for pos, char in enumerate(values):
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        elif char == "," and depth == 0:
            yield values[start:pos].strip()
            start = pos + 1
        if depth < 0:
            raise UnsupportedModelError("mixed_vf_results")
    if depth:
        raise UnsupportedModelError("mixed_vf_results")
    yield values[start:].strip()


def _pointwise(fn):
    # An unmasked, same-index read/modify/write can consume the previous
    # private tile in place. Reject broadcasts, shape changes and gathers.
    if ("vector.transfer_read " not in fn or fn.count("vector.transfer_write ") != 1
            or fn.rfind("vector.transfer_read ") > fn.index("vector.transfer_write ")
            or re.search(r"permutation_map|false|scf\.if|memref\.|vector\.(?!transfer_)", fn)):
        return False
    views = re.findall(r"tensor\.extract_slice %[\w.$-]+(\[[^:\n]+ : tensor<[^>]+>)", fn)
    offsets = re.findall(r"vector\.transfer_(?:read|write) [^\n[]+(\[[^]]+\])", fn)
    return (len(views) == len(offsets) == fn.count("vector.transfer_") and len(set(views)) == 1
            and len(set(offsets)) == 1)


def _loop_scratch(fn, operands, empty):
    # A tensor.empty passed to a VF can be an internal working tile,
    # even when it is not among the returned tensors. Require a local
    # loop result read by a later slice, not a returned destination.
    args = re.findall(r"(%[\w.$-]+): ", fn.partition("\n")[0])
    if not fn or len(args) != len(operands):
        return
    for match in re.finditer(r"(%[\w.$-]+) = scf\.for .*?iter_args\(%[\w.$-]+ = (%[\w.$-]+)\) -> \((tensor<[^>]+>)\)",
                             fn):
        result, initial, tensor = match.groups()
        if initial not in args or operands[args.index(initial)] not in empty:
            continue
        tail = fn[match.end():]
        uses = [line for line in tail.splitlines() if result in _SSA.findall(line)]
        if uses and all("tensor.extract_slice " + result + "[" in line for line in uses):
            shape = _SHAPE.match(tensor)
            if shape and "?" not in shape[1]:
                yield tuple(map(int, shape[1][:-1].split("x"))), int(re.search(r"\d+", shape[2])[0]), True


def _writable_input(fn, args, lines, index, result):
    """A last-use writable tensor can supply its own pointwise output."""
    formals = re.findall(r"(%[\w.$-]+): (tensor<[^>]+>)", fn.partition("\n")[0])
    if len(formals) != len(args) or fn.count("vector.transfer_write ") != 1 or "reduction" in fn:
        return False
    parts = fn.split("vector.transfer_write ")
    if "vector.transfer_read" in parts[1]:
        return False
    store = re.match(r"%[\w.$-]+, (%[\w.$-]+)(\[[^]]+\]) \{in_bounds", parts[1])
    if not store:
        return False
    views = {
        dst: (src, span)
        for dst, src, span in re.findall(r"(%[\w.$-]+) = tensor\.extract_slice (%[\w.$-]+)(\[[^:\n]+ : tensor<[^>]+>)",
                                         parts[0])
    }
    if store[1] not in views:
        return False
    for arg, (formal, typ) in zip(args, formals):
        if typ != result or args.count(arg) != 1 or any(arg in _SSA.findall(l) for l in lines[index + 1:]):
            continue
        if not any(
                l.startswith(arg + " = bufferization.to_tensor ") and " restrict writable " in l
                for l in lines[:index]):
            continue
        uses = [dst for dst, (src, span) in views.items() if src == formal and span == views[store[1]][1]]
        if len(uses) != 1 or _SSA.findall(fn).count(formal) != 2:
            continue
        reads = [l for l in parts[0].splitlines() if "vector.transfer_read " + uses[0] + store[2] in l]
        if len(reads) == 1 and "permutation_map" not in reads[0] and "false" not in reads[0]:
            return True
    return False


def signature(ir, name, reusable=None):
    """Ordered shapes and private edges, excluding writes to external storage."""
    entries = [fn for fn in _functions(ir) if fn.startswith(name + "(")]
    if len(entries) != 1:
        raise UnsupportedModelError("vf_function_mismatch")
    calls = []
    lines = [line.strip() for line in entries[0].splitlines()]
    consumers = {}
    private = _private_results(lines, consumers)
    functions = {fn.partition("(")[0]: fn for fn in _functions(ir)}
    empty = set()
    for index, line in enumerate(lines):
        lhs = _RESULT.match(line)
        if lhs:
            if line[lhs.end():].startswith("tensor.empty("):
                empty.add(lhs[1])
            else:
                empty.discard(lhs[1])
        if not _CALL.search(line):
            continue
        _, arrow, results = line.rpartition(" -> ")
        if not arrow:
            raise UnsupportedModelError("missing_vf_signature")
        shapes = []
        types = list(_result_types(results))
        if types and (not lhs or len(types) != int(lhs[2] or 1)):
            raise UnsupportedModelError("mixed_vf_results")
        for result, tensor in enumerate(types):
            # A memref result already names storage and is not another
            # private tensor. Leave the baseline allocation in place.
            if tensor.startswith("memref<") or re.fullmatch(r"index|bf16|[if]\d+|tensor<(?:bf16|f\d+|i\d+)>", tensor):
                continue
            if "?" in tensor and lhs and not lhs[2] and (index, result) not in private:
                users = [l for l in lines[index + 1:] if lhs[1] in _SSA.findall(l)]
                if len(users) == 1 and users[0].startswith("bufferization.materialize_in_destination " + lhs[1] + " "):
                    continue
            match = _SHAPE.match(tensor)
            if not match or "?" in match[1]:
                raise UnsupportedModelError("dynamic_vf_result")
            dims = tuple(map(int, match[1][:-1].split("x")))
            bits = int(re.search(r"\d+", match[2])[0])
            shapes.append((dims, bits, (index, result) in private))
            if reusable is not None and (index, result) in private and len(types) == 1:
                target, _, actuals = line.partition("call @")[2].partition("(")
                if _writable_input(functions.get(target, ""), _SSA.findall(actuals.partition(")")[0]), lines, index,
                                   tensor):
                    reusable.add((index, math.prod(dims), bits))
            uses = consumers.get((index, result), ())
            if reusable is not None and (index, result) in private and len(uses) == 1:
                user = lines[uses[0]]
                callee = user.partition("call @")[2].partition("(")[0]
                if (user.rpartition(" -> ")[2] == tensor and _pointwise(functions.get(callee, ""))
                        and (uses[0], 0) in private):
                    reusable.add((uses[0], math.prod(dims), bits))
        if "tensor.collapse_shape" in entries[0]:
            callee, _, args = line.partition("call @")[2].partition("(")
            shapes.extend(_loop_scratch(functions.get(callee, ""), _SSA.findall(args.partition(")")[0]), empty))
        calls.append(tuple(shapes))
    if not calls and any("call @" in line or "hfusion.fusion" in line for line in lines):
        raise UnsupportedModelError("missing_vf_calls")
    return tuple(calls)


def _reduction_updates(ir, name):
    """Static result footprints yielded from a VF that now performs a reduction."""
    functions = {fn.partition("(")[0]: fn for fn in _functions(ir)}
    sizes = set()
    lines = [
        s for s in functions[name].splitlines()
        if " = tensor.extract_slice " not in s and not s.strip().startswith("bufferization.materialize_in_destination ")
    ]
    for line, consumer in zip(lines, lines[1:]):
        if not consumer.strip().startswith("scf.yield ") or not _CALL.search(line):
            continue
        lhs = _RESULT.match(line.strip())
        target = line.partition("call @")[2].partition("(")[0]
        if not lhs or not re.search(r"\bvector\.(?:multi_)?reduction\b", functions.get(target, "")):
            continue
        yielded = _SSA.findall(consumer.partition(" : ")[0])
        for i, result in enumerate(_result_types(line.rpartition(" -> ")[2])):
            identifier = lhs[1] + ("#" + str(i) if lhs[2] else "")
            match = _SHAPE.match(result)
            if identifier in yielded and match and "?" not in match[1]:
                bits = int(re.search(r"\d+", match[2])[0])
                sizes.add((math.prod(map(int, match[1][:-1].split("x"))) * bits + 7) // 8)
    return sorted(sizes)


class Edges(Counter):
    """Private tensor edge counts and the number of calls that can exchange them."""

    def __init__(self, calls, reductions=(), reusable=()):
        super().__init__((math.prod(dims), bits) for call in calls for dims, bits, local in call if local)
        self.call_count = len(calls)
        self.reductions = set(reductions)
        self.reusable = Counter((count, bits) for _, count, bits in reusable)


def stable(before, mode, optimizer, name, repeat, digests):
    # Printed SSA names may change. Check every input to the footprint
    # calculation instead of comparing the spelling of the entire dump.
    seen = []
    digests["outline:" + mode] = seen
    for _ in range(repeat):
        ir = replay(before, mode, optimizer)
        reusable = set()
        calls = signature(ir, name, reusable)
        reductions = _reduction_updates(ir, name)
        seen.append(hashlib.sha256(json.dumps([calls, reductions, sorted(reusable)]).encode()).hexdigest())
        if seen[-1] != seen[0]:
            raise UnsupportedModelError("unstable_vf_outline")
    return Edges(calls, reductions, reusable)


def split_updates(scope, entries, lines, sizes):
    # The original same-index proof is no longer valid when the new VF
    # reads across lanes before yielding an update. Preserve the input
    # bank depth and give just the carried result its own allocation.
    inputs = {e.entry_id for e in entries if e.alias_group == e.entry_id and scope.access[e.entry_id].dma == {"load"}}
    result = []
    for entry in entries:
        if entry.alias_group in inputs and entry.entry_id != entry.alias_group and entry.size_bytes in sizes:
            facts = scope.access[entry.entry_id]
            if facts.loop and not facts.dma and not facts.protected and any(lines[i].strip().startswith("scf.yield ")
                                                                            for i in facts.uses):
                entry = replace(entry, alias_group=None, origin="vf_reduction_output")
        result.append(entry)
    return tuple(result)


def restore_narrow_output(scope, entries, internal, original, candidate):
    # A previously in-place conversion reserves the full input width.
    # If the private producer disappears, preserve the original narrow
    # destination instead of carrying the enlarged reservation forward.
    initial = {e.entry_id: e for e in scope.entries}
    by_id = {e.entry_id: e for e in entries}
    for src, dst in scope.narrowing:
        output = by_id[dst]
        if output.origin != "vf_narrow_store" or output.alias_group != src:
            continue
        dims = scope.shapes.get(src)
        if not dims:
            continue
        shape = (math.prod(dims), 32)
        private = sum(len(group) for group in internal.get(shape, ()))
        if not private or original[shape] != private + 1 or candidate[shape] >= private:
            continue
        if sum(e.alias_group == src for e in entries) != 2:
            continue
        del by_id[src]
        by_id[dst] = replace(output, size_bytes=initial[dst].size_bytes, alias_group=None, origin="vf_output")
    return tuple(by_id.values())


def conditional_handoff(scope, entries, lines, original, candidate):
    """Separate the result of an scf.if from a disappearing VF handoff.

    A local constant and a coupled input yielded by opposite branches
    represent one input slot. The baseline can instead group the constant
    with the first VF's output. Move that alias to the join before applying
    private-edge elimination, preserving both arms and their lifetimes.
    """
    if not scope.constant_fills or original.call_count != candidate.call_count + 1:
        return entries
    by_id = {e.entry_id: e for e in entries}
    for name, local in by_id.items():
        facts = scope.access[name]
        if local.alias_group != name or facts.coupled or not facts.loop or len(facts.uses) != 3:
            continue
        init, left, use = sorted(facts.uses)
        if facts.vf != [(use, "read")] or len(facts.vf_targets) != 1:
            continue
        call = re.search(r"func.call @([^(]+)\(([^)]*)\).*hivm.vector_function", lines[init])
        if not call or call[1] not in scope.constant_fills or call[2] != name:
            continue
        # Only a flat, single-result if/else. No nested yields, extra
        # operations or other consumers of the selected memref.
        indices = [i for i in range(use) if not lines[i].strip().startswith("hivm.hir.anchor ")]
        if left not in indices:
            continue
        pos = indices.index(left)
        if pos < 3 or pos + 3 >= len(indices):
            continue
        start, alloc, fill, _, split, right, end = indices[pos - 3:pos + 4]
        header = re.fullmatch(r"(%[\w.$-]+) = scf.if %[\w.$-]+ -> \(memref<[^)]*>\) \{", lines[start].strip())
        if (not header or alloc != facts.definition or fill != init or lines[split].strip() != "} else {"
                or lines[end].strip() != "}" or lines[left].strip().partition(" :")[0] != "scf.yield " + name):
            continue
        selected = header[1]
        references = [i for i in range(end + 1, len(lines)) for token in _SSA.findall(lines[i]) if token == selected]
        if references != [use]:
            continue
        yielded = re.fullmatch(r"scf.yield (%[\w.$-]+)", lines[right].strip().partition(" :")[0])
        point, result = next(iter(facts.vf_targets))
        if point != use or not yielded or yielded[1] not in by_id or result not in by_id:
            continue
        arm = yielded[1]
        other, output = scope.access[arm], scope.access[result]
        if (not other.coupled or other.definition >= start or other.uses != {right, use} or by_id[arm].alias_group
                or output.coupled or by_id[result].alias_group != name or len(output.uses) != 2
                or min(output.uses) != use or (use, "write") not in output.vf
                or any("hivm.vector_function" not in lines[i] for i in output.uses) or sum(e.alias_group == name
                                                                                           for e in entries) != 2):
            continue
        dims = scope.shapes.get(name)
        if not dims or any(
                scope.shapes.get(k) != dims or by_id[k].size_bytes != local.size_bytes or by_id[k].fixed_count != 1
                or k in scope.banks or k in scope.to_l1 for k in (name, arm, result)):
            continue
        if any(f.loop != facts.loop or f.dma or f.protected or f.marked or f.pipeline_alias
               for f in (facts, other, output)):
            continue
        count = math.prod(dims)
        if not count or local.size_bytes * 8 % count:
            continue
        shape = (count, local.size_bytes * 8 // count)
        if original[shape] != 1 or candidate[shape]:
            continue
        by_id[arm] = replace(by_id[arm], alias_group=name)
        by_id[result] = replace(by_id[result], alias_group=None)
        return tuple(by_id.values())
    return entries


def materialized(scope, entries):
    # The outline can hide a handoff behind an iter_arg or a layout cast.
    # Count existing local VF chains once, including those that end at a
    # yield. They are not eligible for deletion through this lower bound.
    groups = {}
    for entry in entries:
        groups.setdefault(entry.alias_group or entry.entry_id, []).append(entry)
    storage = Counter()
    for group in groups.values():
        shapes = set()
        for e in group:
            facts = scope.access[e.entry_id]
            dims = scope.shapes.get(e.entry_id)
            if (not dims or facts.coupled or facts.protected or facts.dma or facts.marked or e.fixed_count != 1
                    or not facts.vf or e.entry_id in scope.banks):
                break
            count = math.prod(dims)
            if not count or (e.size_bytes * 8) % count:
                break
            shapes.add((count, e.size_bytes * 8 // count))
        else:
            roles = {role for e in group for _, role in scope.access[e.entry_id].vf}
            if len(shapes) == 1 and roles == {"read", "write"}:
                storage[shapes.pop()] += 1
    return storage


def project(entries, internal, original, candidate, alignment, existing=None):
    """Project private VF families only. Preserve DMA, coupled and protected storage."""
    removed = set()
    synthetic = []
    for shape, groups in internal.items():
        # With a single outlined call there is no private inter-call
        # handoff left. Only groups with a proven VF-only use chain enter
        # this map. Do not remove DMA outputs or loop-carried state.
        if getattr(candidate, "call_count", None) == 1 and not candidate:
            removed.update(e.entry_id for group in groups for e in group)
            continue
        delta = original[shape] - candidate[shape]
        if delta <= 0 or (original[shape] < len(groups) and not candidate[shape]):
            continue
        members = [entry for group in groups for entry in group]
        # Shape matching can only replace the entire family. Keep the
        # union of the observed intervals when an edge survives.
        if original[shape] != len(members) and delta >= len(groups) and candidate[shape]:
            continue
        removed.update(e.entry_id for e in members)
        copies = max(int(candidate[shape] > 0), len(groups) - delta)
        if copies == len(groups):
            removed.difference_update(e.entry_id for e in members)
            continue
        if copies:
            spans = [life for e in members for life in e.lifetimes]
            life = LifeInterval(min(i.start for i in spans), max(i.end for i in spans))
            synthetic.append(
                MemoryEntry(f"vf_live_{len(synthetic)}", members[0].size_bytes, (life, ), alignment,
                            multiplicity_kind="fixed", fixed_count=copies, origin="vf_outline"))
    # New materialized tensor results have no known PlanMemory intervals.
    # Keep the full interval rather than claiming address reuse.
    end = max(i.end for e in entries for i in e.lifetimes)
    reusable = getattr(candidate, "reusable", Counter()) - getattr(original, "reusable", Counter())
    observed = Counter({key: len(value) for key, value in internal.items()}) | (existing or Counter())
    for (count, bits), copies in (candidate - ((original + reusable) | observed)).items():
        if not copies:
            continue
        synthetic.append(
            MemoryEntry(f"vf_new_{len(synthetic)}", (count * bits + 7) // 8, (LifeInterval(0, end), ), alignment,
                        multiplicity_kind="fixed", fixed_count=copies, origin="vf_outline"))
    return tuple(e for e in entries if e.entry_id not in removed) + tuple(synthetic), len(removed)
