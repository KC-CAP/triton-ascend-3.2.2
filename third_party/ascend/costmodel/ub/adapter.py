"""Static A5 TTAdapter UB estimates for a failed tuning request.

No compiler calls or hardware imports. The estimate models changes in peak live
storage, not the final placement performed by the vendor memory planner.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product

from .parameters import AUTO, DYNAMIC, FIELDS, LAYERS, MODE, OUTER, PRELOAD, SLOTS, STAGES, VF

VF_MODES = ("max-parallel", "ub-aware-op", "all-op")
ALIGNMENT = 32


def cv_variants():
    yield {DYNAMIC: False}
    for slots, outer in product(product((1, 2, 3), repeat=3), (False, True)):
        yield {DYNAMIC: True, **dict(zip(SLOTS, slots)), OUTER: outer}


def backend_variants():
    modes = [{STAGES: stages, AUTO: stages != 1} for stages in (1, 2, 3)]
    modes.extend({MODE: tuple(zip(LAYERS, counts)), AUTO: True} for counts in product((1, 2), repeat=len(LAYERS)))
    for mode, preload, vf in product(modes, (False, True), VF_MODES):
        yield {**mode, PRELOAD: preload, VF: vf}


def tiling_options(options):
    return {k: v for k, v in options.items() if k not in FIELDS}


def cv_key(options):
    if not options.get(DYNAMIC):
        return (False, )
    return (True, *(options.get(k) or default for k, default in zip(SLOTS, (3, 2, 1))), bool(options.get(OUTER)))


@dataclass(frozen=True)
class Failure:
    required: int
    capacity: int
    ir: str
    options: dict


@dataclass
class Buffer:
    size: int
    start: int
    end: int
    pointwise: bool = False
    load: bool = False
    store: bool = False
    staged: bool = False
    users: int = 0
    vector_only: bool = True
    dma_start: int | None = None
    dma_end: int | None = None
    unscoped_dma: bool = False
    vector_inputs: tuple = field(default=(), repr=False)
    linear_chain: bool = True
    op: str = ""
    unplaced: bool = False
    cube_read: bool = False
    other_read: bool = False
    consumers: set = field(default_factory=set, repr=False)


@dataclass
class _Loop:
    depth: int
    result: str | None
    start: int
    initial: list
    yielded: list = field(default_factory=list)
    forwarded: list = field(default_factory=list)
    transfers: list = field(default_factory=list)


def _union(left, right):
    return tuple({id(obj): obj for obj in left + right}.values())


_SSA = re.compile(r"%[\w.$-]+(?:#\d+)?")
_DEF = re.compile(r"^\s*(%[\w.$-]+)\s*=\s*([\w.]+)")
_SHAPE = re.compile(r"(?:memref|tensor)<((?:(?:\d+|\?)x)+)(bf16|[sui]*i\d+|f\d+)(?=[,>])")
_VIEW = ("memref.cast", "memref.subview", "memref.reinterpret_cast", "memref.memory_space_cast",
         "memref.collapse_shape", "memref.expand_shape", "bufferization.to_tensor", "bufferization.to_memref",
         "tensor.cast", "tensor.expand_shape", "tensor.collapse_shape", "tensor.extract_slice")
_VECTOR = ("arith.", "math.", "linalg.elemwise", "linalg.add", "linalg.mul", "linalg.sub", "linalg.div",
           "hfusion.elemwise", "hfusion.cast", "hfusion.select", "hivm.hir.v")
_OTHER_SPACE = re.compile(r"address_space<(?!ub>)[^>]*>")
_CORE = re.compile(r"hivm\.tcore_type\s*=\s*#hivm\.tcore_type<(CUBE|VECTOR)>")


def _size(match):
    dims, element = match.groups()
    if "?" in dims:
        return None
    bits = int(re.search(r"\d+", element)[0])
    count = math.prod(int(n) for n in dims[:-1].split("x"))
    return ((count * bits + ALIGNMENT * 8 - 1) // (ALIGNMENT * 8)) * ALIGNMENT


_INSERT_DEST = re.compile(r"\binto\s+(%[\w.$-]+(?:#\d+)?)\s*\[")
_LOOP = re.compile(r"^(?:(%[\w.$-]+)(?::\d+)?\s*=\s*)?scf\.(for|while)\s")
_BIND = re.compile(r"(%[\w.$-]+)\s*=\s*(%[\w.$-]+(?:#\d+)?)")


def _insertion(body):
    # The first tensor type can describe a dynamically masked source. In
    # tensor.insert the trailing type is the destination with no second 'into'.
    dest = _INSERT_DEST.search(body)
    result = re.split(r"\binto\s+(?=tensor<)|:\s*(?=tensor<)", body)[-1]
    storage = _SHAPE.match(result)
    if not dest or not storage:
        return None
    return dest[1], _size(storage)


def _buffers(ir):
    # An SSA name can select one of several materialized CV slots. Keep
    # their lifetimes without allocating storage for the selector itself.
    scopes = [{}]
    objects = []
    # Distinguish non-UB views from unmaterialized tensor.empty destinations.
    outside_ub = None
    loops = []
    lines = ir.splitlines()
    core_by_line = {}
    stack = []
    for i, line in enumerate(lines):
        if line.strip().startswith("scope.scope "):
            stack.append(i)
        if stack and (core := _CORE.search(line)):
            core_by_line.update(dict.fromkeys(range(stack.pop(), i + 1), core[1]))
    split = (set(core_by_line.values()) == {"VECTOR", "CUBE"} and "hivm.disable_auto_tile_and_bind_subblock" not in ir)

    def owner(ref):
        return next((scope for scope in reversed(scopes) if ref in scope), scopes[-1])

    def lookup(ref):
        return owner(ref).get(ref) or ()

    def allocate(size, line_no, op, pointwise=False):
        if split and core_by_line.get(line_no) == "VECTOR":
            size = ((size + 2 * ALIGNMENT - 1) // (2 * ALIGNMENT)) * ALIGNMENT
        obj = Buffer(size, line_no, line_no, op=op, pointwise=pointwise)
        objects.append(obj)
        return (obj, )

    def use(group, op, line_no):
        for obj in group:
            obj.users += 1
            if obj.unplaced:
                obj.consumers.add(op.split("(")[0] if re.fullmatch(r"[\w.]+", op.split("(")[0]) else "other")
            obj.end = line_no
            obj.vector_only &= op.startswith(_VECTOR)

    for line_no, raw in enumerate(lines):
        if core_by_line.get(line_no) == "CUBE":
            continue
        line = raw.partition("//")[0].strip()
        if line.startswith("}") and len(scopes) > 1:
            scopes.pop()
            if loops and loops[-1].depth == len(scopes):
                loop = loops[-1]
                if line.startswith("} do {"):
                    scopes.append({})
                    continue
                loops.pop()
                for group in loop.initial + loop.yielded:
                    for obj in group:
                        obj.end = line_no
                for obj in loop.transfers:
                    obj.dma_end = line_no
                if loop.result:
                    for i, initial in enumerate(loop.initial):
                        key = loop.result if len(loop.initial) == 1 else f"{loop.result}#{i}"
                        yielded = loop.yielded[i] if i < len(loop.yielded) else ()
                        scopes[-1][key] = _union(initial, yielded)
        if line.endswith("{") and (header := _LOOP.match(line)):
            # Bind only the actual loop arguments, never the bounds or IV.
            tail = line.partition("iter_args")[2] if header[2] == "for" else line[header.end():]
            bindings = {arg: lookup(ref) for arg, ref in _BIND.findall(tail)}
            for group in bindings.values():
                use(group, "loop", line_no)
            loops.append(_Loop(len(scopes), header[1], line_no, list(bindings.values())))
            scopes.append(bindings)
            continue
        if line.endswith("{"):
            scopes.append({})
        if line.startswith("^") and loops and loops[-1].depth == len(scopes) - 1:
            # The after-region of scf.while receives scf.condition operands.
            names = re.findall(r"(%[\w.$-]+)\s*:", line)
            scopes[-1].update(zip(names, loops[-1].forwarded))
            continue
        definition = _DEF.match(line)
        if definition:
            name, op = definition.groups()
            body = line[definition.end():]
        else:
            name = None
            op = line.split(" ", 1)[0]
            body = line
        refs = _SSA.findall(body)
        operands = [lookup(ref) for ref in refs]
        matrix_inputs = ()
        if op in ("linalg.matmul", "linalg.batch_matmul", "hivm.hir.mmad"):
            matrix_inputs = _SSA.findall(body.partition("ins(")[2].partition(" :")[0])[:2]
        for index, group in enumerate(operands):
            use(group, op, line_no)
            for obj in group:
                if obj.unplaced:
                    if refs[index] in matrix_inputs:
                        obj.cube_read = True
                    elif op not in _VIEW and op not in ("memref.dealloc",
                                                        "annotation.mark") and not (op == "memref.copy" and index == 1):
                        obj.other_read = True
                if "tightly_coupled_buffer" in line:
                    obj.staged = True
                if op == "memref.copy":
                    obj.store |= index == 0
                    obj.load |= index == 1
                elif op in ("hivm.hir.load", "hivm.hir.store"):
                    obj.load |= op.endswith(".load")
                    obj.store |= op.endswith(".store")
        if loops and loops[-1].depth == len(scopes) - 1:
            if op == "scf.yield":
                loops[-1].yielded = operands
            elif line.startswith("scf.condition("):
                loops[-1].forwarded = operands[1:]
        if op == "bufferization.materialize_in_destination" and len(operands) >= 2:
            for obj in operands[0]:
                obj.store |= not operands[1] and "strided<" in body
        if op in ("memref.copy", "hivm.hir.load", "hivm.hir.store", "bufferization.materialize_in_destination"):
            for group in operands:
                for obj in group:
                    if loops:
                        if obj.dma_start is None:
                            obj.dma_start = loops[-1].start
                        loops[-1].transfers.append(obj)
                    else:
                        obj.unscoped_dma = True
        if not name:
            continue
        if op in ("tensor.insert_slice", "tensor.insert"):
            dest = _insertion(body)
            if dest is None or dest[1] is None:
                return None
            ref, size = dest
            if owner(ref).get(ref, ()) is outside_ub:
                scopes[-1][name] = outside_ub
                continue
            group = lookup(ref)
            if not group:
                # tensor.empty is normally just a shape. Materialize it once
                # on the first insertion, then keep the same owner for aliases.
                group = allocate(size, line_no, op)
                owner(ref)[ref] = group
                use(group, op, line_no)
            scopes[-1][name] = group
            continue
        scopes[-1][name] = ()
        if op in _VIEW:
            if operands:
                ref = _SSA.search(body)[0]
                scopes[-1][name] = owner(ref).get(ref, operands[0])
            continue
        if op == "arith.select" and "memref<" in body and len(operands) == 3:
            slots = _union(operands[1], operands[2])
            scopes[-1][name] = slots
            if len(slots) > 1:
                for obj in slots:
                    obj.staged = True
            continue
        if op in ("memref.alloc", "memref.alloca"):
            if _OTHER_SPACE.search(body):
                scopes[-1][name] = outside_ub
                continue
            storage = _SHAPE.search(body)
            if storage is None:
                return None
        elif op.startswith(("arith.", "math.", "linalg.", "hfusion.", "tensor.", "hivm.hir.")):
            if op in ("tensor.empty", "arith.constant") or "tensor<" not in body:
                continue
            result = body.rsplit("->", 1)[-1].rsplit(" : ", 1)[-1]
            storage = _SHAPE.search(result.rsplit(" to ", 1)[-1])
            if storage is None or "tensor<" not in result:
                continue
        else:
            continue
        size = _size(storage)
        if size is None:
            return None
        group = allocate(size, line_no, op, op.startswith(_VECTOR))
        group[0].unplaced = (op in ("memref.alloc", "memref.alloca") and "address_space<" not in body
                             and core_by_line.get(line_no) is None
                             and "," not in body.partition("memref<")[2].split(">")[0])
        scopes[-1][name] = group
        if group[0].pointwise:
            group[0].vector_inputs = tuple(src for parents in operands for src in parents if src.pointwise)
    # A fork in the producer graph leaves the all-op scheduling order
    # ambiguous. Only assume elision along unbranched vector chains.
    for obj in objects:
        obj.linear_chain = obj.users == 1 and all(src.linear_chain for src in obj.vector_inputs)
        obj.vector_inputs = ()
    return objects or None


class AdapterModel:
    """Reuse one TA layout for all backend variants of the same tiling and CV route."""

    def __init__(self, ir):
        self.buffers = _buffers(ir)
        # Limit the CV fusion hypothesis to kernels with evidence of Cube
        # work. A plain vector kernel keeps its existing all-op estimate.
        self._mixed = (set(_CORE.findall(ir)) == {"CUBE", "VECTOR"}
                       or re.search(r"\b(?:linalg\.(?:batch_)?matmul|hivm\.hir\.mmad)\b", ir) is not None)
        self._peak = lru_cache(maxsize=32)(self._estimate)

    def _parameters(self, options):
        enabled = options.get(AUTO) is not False and options.get(STAGES) != 1
        copies = dict(options.get(MODE) or ()).get("ub", 2) if enabled else 1
        preload = not options.get(DYNAMIC, False) and options.get(PRELOAD) is not False
        return copies, preload, options.get(VF) or VF_MODES[0]

    def peak(self, options):
        return None if self.buffers is None else self._peak(*self._parameters(options))

    def explain(self, options):
        """Return only operation kinds, line ranges and byte counts, never IR or addresses."""
        if self.buffers is None:
            return None
        rows = []
        peak = self._estimate(*self._parameters(options), trace=rows)
        return {"peak_B": peak, "objects": rows}

    def _estimate(self, copies, preload, vf, trace=None):
        events = defaultdict(int)
        reserved = 0
        for index, obj in enumerate(self.buffers):
            internal = obj.pointwise and obj.vector_only and obj.users > 0 and not obj.store
            fused = internal and (vf == "ub-aware-op" or (vf == "all-op" and self._mixed and obj.linear_chain) or
                                  (vf == "max-parallel" and obj.users == 1))
            # An unplaced GM load used exclusively by matrix inputs can lower
            # to GM -> L1. Never apply that inference to explicit UB storage.
            cube = obj.cube_read and not obj.other_read and obj.unplaced and obj.load and not obj.store and not obj.staged
            count = 0 if fused or cube else 1
            if count and not obj.staged and (obj.load or obj.store):
                count = copies
                if obj.load and preload:
                    count = max(2, count)
            scoped = obj.dma_end is not None and not obj.unscoped_dma
            extra = max(0, count - 1) * obj.size
            if extra and scoped:
                events[obj.dma_start] += extra
                events[obj.dma_end + 1] -= extra
            else:
                reserved += extra
            if count:
                events[obj.start] += obj.size
                events[obj.end + 1] -= obj.size
            if trace is not None:
                trace.append({
                    "index": index, "op": obj.op, "size_B": obj.size, "first": obj.start + 1, "last": obj.end + 1,
                    "copies": count, "load": obj.load, "store": obj.store, "staged": obj.staged, "users": obj.users,
                    "unplaced": obj.unplaced, "cube_read": obj.cube_read, "other_read": obj.other_read, "consumers":
                    sorted(obj.consumers), "excluded": "cube_input" if cube else "vf_internal" if fused else None,
                    "extra_B": extra, "dma_first": obj.dma_start + 1 if scoped else None, "dma_last":
                    obj.dma_end + 1 if scoped else None
                })
        live = peak = 0
        peak_line = None
        for index in sorted(events):
            live += events[index]
            if live > peak:
                peak = live
                peak_line = index + 1
        if trace is not None:
            for row in trace:
                base_live = peak_line is not None and row["first"] <= peak_line <= row["last"]
                extra_live = row["dma_first"] is None or (peak_line is not None
                                                          and row["dma_first"] <= peak_line <= row["dma_last"])
                row["peak_line"] = peak_line
                row["at_peak_B"] = ((row["size_B"] if base_live and row["copies"] else 0) +
                                    (row["extra_B"] if extra_live else 0))
        return peak + reserved or None


@dataclass(frozen=True)
class LoweredLayout:
    ir: str
    dynamic: bool


class RouteCalibration:
    """A residual is transferable only within the same lowering route."""

    def __init__(self):
        self.offsets = {}
        self.seen = set()

    def add(self, options, measured, direct):
        route = bool(options.get(DYNAMIC))
        self.seen.add(route)
        if direct is not None and direct > 0 and measured > 0:
            residual = measured - direct
            self.offsets[route] = max(residual, self.offsets.get(route, residual))

    def estimate(self, options, direct):
        route = bool(options.get(DYNAMIC))
        if direct is None or direct <= 0:
            return None, "missing_direct"
        if route in self.offsets:
            peak = direct + self.offsets[route]
            return (peak, "same_route_delta") if peak > 0 else (None, "nonpositive_delta")
        if route not in self.seen and self.offsets:
            # The CV pass changes the buffer decomposition. Do not carry
            # either a positive or a negative offset across that boundary.
            return direct, "cross_route_direct"
        return None, "missing_baseline"


def predict(failures, lower):
    """Yield every request with its direct and calibrated peaks, in bytes.

    lower(cv) stops at TTAdapter. No candidate truth or benchmark participates.
    Use the largest residual among anchors on the same CV route only.
    """
    models = {}
    calibration = RouteCalibration()
    for record in failures:
        model = AdapterModel(record.ir)
        models[cv_key(record.options)] = model
        base = model.peak(record.options)
        calibration.add(record.options, record.required, base)
    for cv in cv_variants():
        effective = cv
        model = models.get(cv_key(cv))
        if model is None and calibration.offsets:
            ir = lower(cv)
            if isinstance(ir, LoweredLayout):
                effective = {**cv, DYNAMIC: ir.dynamic}
                ir = ir.ir
            if ir:
                model = AdapterModel(ir)
        for backend in backend_variants():
            values = {**cv, **backend}
            options = {**effective, **backend}
            direct = model.peak(options) if model else None
            estimate, _ = calibration.estimate(options, direct)
            yield values, direct, estimate
