"""Static A5 TTAdapter UB estimates for a failed tuning request.

No compiler calls or hardware imports. The estimate models changes in peak live
storage, not the final placement performed by the vendor memory planner.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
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


def _buffers(ir):
    # Track SSA definitions by lexical scope. Views extend the owner's lifetime.
    # Block arguments and loop-carried tensors may escape the textual interval.
    scopes = [{}]
    objects = []
    loops = []
    lines = ir.splitlines()
    # The core type is printed at the end of a scope. Cube-private tensors
    # and GM-to-L1 transfers must not become ordinary vector UB copies.
    core_by_line = {}
    stack = []
    for i, line in enumerate(lines):
        if line.strip().startswith("scope.scope "):
            stack.append(i)
        if stack and (core := _CORE.search(line)):
            core_by_line.update(dict.fromkeys(range(stack.pop(), i + 1), core[1]))
    split = (set(core_by_line.values()) == {"VECTOR", "CUBE"} and "hivm.disable_auto_tile_and_bind_subblock" not in ir)
    for line_no, raw in enumerate(lines):
        if core_by_line.get(line_no) == "CUBE":
            continue
        line = raw.partition("//")[0].strip()
        if line.startswith("}") and len(scopes) > 1:
            scopes.pop()
            if loops and loops[-1][0] == len(scopes):
                _, carried = loops.pop()
                for obj in carried:
                    obj.end = line_no
        if line.endswith("{"):
            scopes.append({})
            if "scf.for " in line or "scf.while " in line:
                loops.append((len(scopes) - 1, []))
        definition = _DEF.match(line)
        if definition:
            name, op = definition.groups()
            body = line[definition.end():]
        else:
            name = None
            op = line.split(" ", 1)[0]
            body = line
        operands = []
        for ref in _SSA.findall(body):
            obj = next((s[ref] for s in reversed(scopes) if ref in s), None)
            operands.append(obj)
            if obj is None:
                continue
            obj.users += 1
            obj.end = line_no
            obj.vector_only &= op.startswith(_VECTOR)
            if "tightly_coupled_buffer" in line:
                obj.staged = True
            if loops and (op == "scf.yield" or "iter_args" in line):
                loops[-1][1].append(obj)
            if op == "memref.copy":
                if len(operands) == 1:
                    obj.store = True
                else:
                    obj.load = True
            elif op in ("hivm.hir.load", "hivm.hir.store"):
                obj.load |= op.endswith(".load")
                obj.store |= op.endswith(".store")
        if op == "bufferization.materialize_in_destination" and len(operands) >= 2 and operands[0]:
            # A strided external destination is a DMA boundary. A write
            # into a selected local CV slot is already counted in the IR.
            operands[0].store |= operands[1] is None and "strided<" in body
        if not name:
            continue
        scopes[-1][name] = None
        if op in _VIEW:
            if operands:
                scopes[-1][name] = operands[0]
            continue
        if op in ("memref.alloc", "memref.alloca"):
            if _OTHER_SPACE.search(body):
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
        if split and core_by_line.get(line_no) == "VECTOR":
            size = ((size + 2 * ALIGNMENT - 1) // (2 * ALIGNMENT)) * ALIGNMENT
        obj = Buffer(size, line_no, line_no, pointwise=op.startswith(_VECTOR))
        objects.append(obj)
        scopes[-1][name] = obj
    return objects or None


class AdapterModel:
    """Reuse one TA layout for all backend variants of the same tiling and CV route."""

    def __init__(self, ir):
        self.buffers = _buffers(ir)
        self._peak = lru_cache(maxsize=32)(self._estimate)

    def peak(self, options):
        if self.buffers is None:
            return None
        enabled = options.get(AUTO) is not False and options.get(STAGES) != 1
        copies = dict(options.get(MODE) or ()).get("ub", 2) if enabled else 1
        return self._peak(copies, options.get(PRELOAD) is not False, options.get(VF) or VF_MODES[0])

    def _estimate(self, copies, preload, vf):
        events = defaultdict(int)
        reserved = 0
        for obj in self.buffers:
            # Hypotheses to validate against A5. Only internal vector temporaries
            # can disappear. Escaping values and explicit allocations stay live.
            internal = obj.pointwise and obj.vector_only and obj.users > 0 and not obj.store
            if internal and (vf == "ub-aware-op" or (vf == "max-parallel" and obj.users == 1)):
                continue
            count = 1
            if not obj.staged and (obj.load or obj.store):
                count = copies
                if obj.load and preload:
                    count = max(2, count)
            # Extra DMA slots span adjacent iterations. Their overlap need
            # not follow the lexical lifetime of the first transfer.
            reserved += (count - 1) * obj.size
            events[obj.start] += obj.size
            events[obj.end + 1] -= obj.size
        live = peak = 0
        for index in sorted(events):
            live += events[index]
            peak = max(peak, live)
        return peak + reserved or None


def predict(failures, lower):
    """Yield every request with its direct and calibrated peaks, in bytes.

    lower(cv) stops at TTAdapter. No candidate truth or benchmark participates.
    For duplicate tilings use the maximum residual across all original failures.
    """
    models = {}
    residuals = []
    for record in failures:
        model = AdapterModel(record.ir)
        models[cv_key(record.options)] = model
        base = model.peak(record.options)
        if base is not None:
            residuals.append(record.required - base)
    offset = max(residuals, default=None)
    for cv in cv_variants():
        model = models.get(cv_key(cv))
        if model is None and offset is not None:
            ir = lower(cv)
            if ir:
                model = AdapterModel(ir)
        for backend in backend_variants():
            direct = model.peak(backend) if model else None
            estimate = None if offset is None or direct is None else direct + offset
            yield {**cv, **backend}, direct, estimate if estimate is not None and estimate > 0 else None
