"""Offline A5 mixed-core VF handoff estimates, never a pruning decision."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace

from .dual_ir import _functions, plan_lite
from .model_types import UnsupportedModelError
from .stages.build_ir_graph import SSA_TOKEN_RE

_SSA = r"%[\w.$-]+"
_CALL = re.compile(r"\bcall @([\w.$-]+_fused_\d+)\(([^()]*)\)")
_WIDE = re.compile(r"tensor<(\d+)x(\d+)xf32>")


@dataclass(frozen=True)
class Handoff:
    rows: int
    cols: int
    element: str

    @property
    def output_bytes(self):
        return self.rows * self.cols * 2

    @property
    def input_bytes(self):
        return self.rows * self.cols * 4

    def packed_compatible(self, catalog):
        """Test a full-row packing hypothesis. Does not establish actual codegen."""
        try:
            mode = catalog["instructions"]["VSTS"]["memory_modes"]["PK_B32"]
            unit = mode["memory_address_unit_bytes"]
            span = mode["span"]
            forms = mode["forms"]
            transfer = mode["ub_transfer_bytes"]
        except (KeyError, TypeError):
            return False
        form = "fp16" if self.element == "f16" else self.element
        if not isinstance(forms, list) or form not in forms or type(unit) is not int or type(span) is not int:
            return False
        if type(transfer) is not int or transfer % 2 or unit <= 0 or span <= 0 or self.cols <= 0 or self.rows <= 0:
            return False
        # The simulator's span is in address units, not in vector lanes.
        payload = unit * span
        return payload == transfer and self.cols * 2 % payload == 0

    def audit_transfer(self, callee, catalog):
        """Post-hoc check of the packed-write hypothesis on a lowered VF.

        This never runs during prediction. Require two contiguous subviews
        with matching indices and a read before the sole write. The caller
        separately checks whether PlanMemory actually co-located them.
        """
        if not self.packed_compatible(catalog):
            return False
        width = catalog["instructions"]["VSTS"]["memory_modes"]["PK_B32"]["ub_transfer_bytes"] // 2
        if not width or callee.count("vector.transfer_write") != 1:
            return False
        views = {}
        read = None
        for line in callee.splitlines():
            view = re.search(rf"({_SSA}) = memref\.subview ({_SSA})\[({_SSA}, {_SSA})\] \[1, {width}\] \[1, 1\]", line)
            if view:
                views[view[1]] = (view[2], view[3])
            if "vector.transfer_" not in line:
                continue
            if "permutation_map" in line or "in_bounds = [true, true]" not in line:
                continue
            src = re.search(rf"vector\.transfer_read ({_SSA})\[", line)
            dst = re.search(rf"vector\.transfer_write {_SSA}, ({_SSA})\[", line)

            def contiguous(element):
                return (f"vector<1x{width}x{element}>" in line
                        and f"memref<1x{width}x{element}, strided<[{self.cols}, 1]" in line)

            if src and contiguous("f32"):
                if read is not None or src[1] not in views:
                    return False
                read = views[src[1]]
            if dst and contiguous(self.element):
                write = views.get(dst[1])
                return bool(read and write and read[0] != write[0] and read[1] == write[1])
        return False


def _function(ir, name):
    functions = [fn for fn in _functions(ir) if fn.startswith(name + "(")]
    if len(functions) != 1:
        raise UnsupportedModelError("vf_function_mismatch")
    return functions[0]


def _cast_store(fn, arg, rows, cols):
    # Follow a direct cast or a single shape-preserving select. Do not
    # equate unrelated tensors with the same element count.
    header, _, body = fn.partition("\n")
    params = re.findall(r"(%[\w.$-]+)\s*:\s*([^, )]+)", header.partition("(")[2])
    wide = f"tensor<{rows}x{cols}xf32>"
    if rows <= 0 or cols <= 0 or arg >= len(params) or params[arg][1] != wide or body.count("hivm.hir.store ") != 1:
        return None
    if re.search(r"\b(?:scf\.|cf\.|async\.|func\.call|memref\.copy)", body):
        return None
    val = params[arg][0]
    counts = Counter(SSA_TOKEN_RE.findall(body))
    stage = "wide"
    for line in body.splitlines():
        tokens = SSA_TOKEN_RE.findall(line)
        if val not in tokens:
            continue
        if tokens.count(val) != 1:
            return None
        if (stage == "wide" and " = linalg.select ins(" in line and line.rstrip().endswith("-> " + wide)
                and val in SSA_TOKEN_RE.findall(line.partition(" ins(")[2].partition(" : ")[0])):
            stage = "selected"
        elif stage in ("wide", "selected") and " = hfusion.cast " in line and f"ins({val} : {wide})" in line:
            match = re.search(rf"-> tensor<{rows}x{cols}x(bf16|f16)>", line)
            if not match:
                return None
            element = match[1]
            stage = "narrow"
        elif stage == "narrow" and f" = tensor.extract_slice {val}[" in line:
            if not re.search(rf"\[0, 0\] \[[^\]]+, {cols}\] \[1, 1\]", line):
                return None
            stage = "slice"
        elif stage in ("narrow", "slice") and f"hivm.hir.store ins({val} :" in line:
            stage = "stored"
            continue
        else:
            return None
        if counts[val] != (1 if val == params[arg][0] else 2):
            return None
        val = tokens[0]
    return Handoff(rows, cols, element) if stage == "stored" else None


def handoffs(ir, name):
    """Match one SSA use between two outlined VF calls in the same AIV function."""
    fn = _function(ir, name)
    lines = fn.splitlines()
    counts = Counter(SSA_TOKEN_RE.findall(fn))
    result = []
    available = {}
    for line in lines:
        if line.strip().startswith("}") or line.rstrip().endswith("{"):
            available.clear()
        call = _CALL.search(line)
        if not call:
            continue
        if not call[1].startswith(name + "_fused_"):
            continue
        for arg, value in enumerate(SSA_TOKEN_RE.findall(call[2])):
            if value not in available:
                continue
            shape = available[value]
            if counts[value] != (1 if "#" in value else 2):
                continue
            edge = _cast_store(_function(ir, call[1]), arg, *shape)
            if edge:
                result.append(edge)
        out = re.match(rf"\s*({_SSA})(?::(\d+))? = ", line)
        if not out:
            continue
        results = line.rpartition(" -> ")[-1].strip().partition(" loc(")[0].strip("()").split(", ")
        if len(results) != int(out[2] or 1):
            continue
        for idx, ty in enumerate(results):
            match = _WIDE.fullmatch(ty)
            if match:
                key = out[1] + (f"#{idx}" if out[2] else "")
                available[key] = tuple(map(int, match.groups()))
    return result


def mixed_scopes(base, before, preplan=None):
    """Require one AIC/AIV pair from the same kernel, excluding backup functions."""
    # Baselines drops scopes with no UB entries. Accept a missing AIC
    # graph only if its matching function exists at both boundaries and
    # every heap allocation explicitly belongs to Cube-local memory.
    if len(base.scopes) == 1 and preplan and base.scopes[0].name.endswith("_mix_aiv"):
        vector, = base.scopes
        name = vector.name[:-3] + "aic"
        for symbol in (name, vector.name):
            _function(before, symbol)
            _function(preplan, symbol)
        cube = _function(preplan, name)
        allocs = [line for line in cube.splitlines() if re.search(r"\bmemref\.alloc\b", line)]
        if ("address_space<ub>" not in cube and "hivm.vector_function" not in cube and allocs
                and all(re.search(r"#hivm\.address_space<(?:cc|cbuf)>>\s*$", line) for line in allocs)):
            return None, vector
    if len(base.scopes) != 2:
        raise UnsupportedModelError("mixed_vf_mapping_unresolved")
    cube, vector = sorted(base.scopes, key=lambda s: s.name)
    if not cube.name.endswith("_mix_aic") or vector.name != cube.name[:-3] + "aiv":
        raise UnsupportedModelError("mixed_vf_mapping_unresolved")
    for scope in (cube, vector):
        _function(before, scope.name)
    return cube, vector


def _store_entry(scope, entries, edge):
    matches = []
    for e in entries:
        f = scope.access[e.entry_id]
        if (f.dma == {"store"} and scope.shapes.get(e.entry_id) == (edge.rows, edge.cols)
                and e.size_bytes == edge.output_bytes):
            matches.append(e)
    if len(matches) != 1:
        return None
    entry, = matches
    key = entry.entry_id
    facts = scope.access[key]
    if (entry.alias_group or facts.marked or facts.protected or facts.coupled or facts.pipeline_alias
            or key in scope.banks or key in scope.to_l1 or len(facts.uses) != 2
            or (entry.fixed_count != 1 and not (entry.fixed_count == 2 and entry.origin == "dma"))):
        return None
    return entry


def _outside_pipeline(scope, entry, baseline, source):
    # A terminal store in the enclosing loop does not inherit slots of a
    # nested DynamicCV load pipeline. Only undo a model-added DMA copy.
    if not (baseline[0][0] and scope.cross and baseline[1] == 1 and source[1] == 2 and entry.origin == "dma"
            and entry.fixed_count == 2):
        return False
    store = scope.access[entry.entry_id]
    if not store.loop or not store.uses or store.marked or store.dma != {"store"}:
        return False
    start, end = store.loop
    return any(f.marked and f.dma == {"load"} and f.loop and start < f.loop[0] < f.loop[1] < end
               and f.loop[1] < min(store.uses) for f in scope.access.values())


def _peak(base, scope, graph):
    _, plan = base._place(scope, graph, False)
    value = plan.predicted_peak_bytes
    if value is None:
        raise UnsupportedModelError("placement_failed")
    if not value <= base.capacity < plan.no_reuse_required_bytes:
        return value
    # Between full DMA protection and per-loop reuse, try protecting
    # incoming transfers across sibling UB-to-L1 loops only. Never use
    # capacity as a clamp or turn a predicted overflow into a fit here.
    layout = next(base._transfer_layouts(scope, graph), None)
    if layout is None:
        return value

    def incoming(e, extended):
        access = scope.access.get(e.entry_id)
        item = extended if access and "load" in access.dma else e
        return replace(item, alignment_bytes=base.alignment)

    items = tuple(incoming(e, ext) for e, ext in zip(graph, layout))
    staged = plan_lite(items, multibuffer_num=1, ub_capacity_bytes=base.capacity, entry_graph_complete=False)
    peak = staged.predicted_peak_bytes
    return peak if peak is not None and value < peak <= base.capacity else value


def project(base, cube, vector, source, original, alternate, catalog=None):
    """Compare disjoint and compact output storage, retaining the AIC peak."""
    if _CALL.search(_function(original, cube.name)) or _CALL.search(_function(alternate, cube.name)):
        raise UnsupportedModelError("cube_vf_changed")
    old = handoffs(original, vector.name)
    new = handoffs(alternate, vector.name)
    if old or len(new) != 1:
        raise UnsupportedModelError("no_unique_narrow_handoff")
    edge, = new
    vec, _ = vector.project(base.key, source, True)
    entry = _store_entry(vector, vec, edge)
    if entry is None:
        raise UnsupportedModelError("unresolved_store_layout")
    cc, _ = cube.project(base.key, source, True)
    cube_peak = _peak(base, cube, cc)
    if _outside_pipeline(vector, entry, base.key, source):
        entry = replace(entry, fixed_count=1)
        vec = tuple(entry if e.entry_id == entry.entry_id else e for e in vec)
    # A narrow write can share only the larger allocation, never an
    # arithmetic sum of register widths. Keep both scenarios for validation.
    wide = replace(entry, size_bytes=edge.input_bytes, origin="vf_wide_handoff")
    compact = tuple(wide if e.entry_id == entry.entry_id else e for e in vec)
    # Without aliasing the intermediate is not itself a DMA destination.
    separate = vec + (replace(wide, entry_id="vf_separate_input", fixed_count=1), )
    supported = edge.packed_compatible(catalog) if catalog is not None else None
    return (max(cube_peak, _peak(base, vector, compact)), max(cube_peak, _peak(base, vector, separate)), supported)


def pair_pressure(ir, name):
    """Diagnostic only: coupled UB tile + independent scaled loop state.

    Recognize a single recurrence in a vector function. Do not infer a
    physical lower bound: later passes may retile or split the update.
    """
    lines = _function(ir, name).splitlines()
    marked = set()
    alloc = {}
    casts = {}
    incoming = {}
    carried = {}
    scaled = {}
    updates = {}
    pressures = set()
    branches = []
    operand = _SSA + r"(?:#\d+)?"
    for line in lines:
        line = line.strip()
        if branches and line.startswith("}"):
            if line.startswith("} else {"):
                branches[-1][2].append([])
            else:
                result, arity, arms = branches.pop()
                if result and len(arms) == 2 and all(len(arm) == 1 and len(arm[0]) == arity for arm in arms):
                    for slot, (left, right) in enumerate(zip(arms[0][0], arms[1][0])):
                        if left is not None and left == right:
                            incoming[result + (f"#{slot}" if arity > 1 else "")] = left
            continue
        if line.endswith("{"):
            branch = re.match(rf"({_SSA})(?::(\d+))? = scf\.if ", line)
            branches.append((branch[1] if branch else None, int(branch[2] or 1) if branch else 0, [[]]))
        if line.startswith("scf.yield "):
            values = SSA_TOKEN_RE.findall(line.partition(" : ")[0])
            if branches:
                branches[-1][2][-1].append([incoming.get(v) for v in values])
            for v in values:
                if v in updates:
                    pressures.add(updates[v])
        if "iter_args(" in line and "scf.for " in line:
            args = re.findall(rf"({_SSA}) = ", line.partition("iter_args(")[2].partition(")")[0])
            types = line.partition(" -> (")[2].partition(")")[0].split(", ")
            if len(types) == len(args):
                carried.update(zip(args, types))
        if line.startswith("^bb"):
            carried.update(re.findall(rf"({_SSA}): (tensor<\d+x\d+xf32>)", line))
        mark = re.match(rf"annotation\.mark ({_SSA}) ", line)
        if mark and "hivm.tightly_coupled_buffer" in line and mark[1] in alloc:
            marked.add(mark[1])
        match = re.match(rf"({_SSA}) = memref\.alloc\(\) : memref<(\d+x\d+xf32), #hivm.address_space<ub>>", line)
        if match:
            alloc[match[1]] = match[2]
        cast = re.match(rf"({_SSA}) = memref\.memory_space_cast ({_SSA}) ", line)
        if cast and cast[2] in marked:
            casts[cast[1]] = alloc[cast[2]]
        tensor = re.match(rf"({_SSA}) = bufferization\.to_tensor ({_SSA}) ", line)
        if tensor and tensor[2] in casts:
            incoming[tensor[1]] = casts[tensor[2]]
        op = re.match(rf"({_SSA}) = linalg\.(mul|add) ins\(({operand}), ({operand}) : ", line)
        shape = re.search(r" -> tensor<(\d+x\d+xf32)>$", line)
        if not op or not shape:
            continue
        ty = shape[1]
        for lhs, rhs in ((op[3], op[4]), (op[4], op[3])):
            if op[2] == "mul" and carried.get(lhs) == f"tensor<{ty}>":
                scaled[op[1]] = ty
            if op[2] == "add" and incoming.get(lhs) == scaled.get(rhs) == ty:
                rows, cols, _ = ty.split("x")
                updates[op[1]] = 2 * int(rows) * int(cols) * 4
    return max(pressures, default=None)
