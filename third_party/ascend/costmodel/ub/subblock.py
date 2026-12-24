"""Estimate A5 sub-block routing before projecting UB storage.

The pre-plan module carries the outcome of the original bind pass. A new
TTAdapter does not. Never look at the candidate's backend IR or diagnostics.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from . import preplan

# A5 mixed kernels use one Cube and two Vector sub-blocks. This is a
# schedule property, not a factor to apply to the entire memory footprint.
_PARTS = 2
_VALUE = r"%[\w.$-]+"
_MATRIX = re.compile(r"tensor<(\d+)x(\d+)x(bf16|f16|f32)>")
_REVERT = re.compile(r"\bhivm\.tile_and_bind_subblock_reverted(?=\s*[,}])")


def baseline_route(preplan_ir):
    for line in preplan_ir.splitlines():
        if line.strip().startswith(("module attributes", "builtin.module attributes")):
            if _REVERT.search(line):
                return "reverted"
    if "hivm.disable_auto_tile_and_bind_subblock" in preplan_ir:
        return "disabled"
    if "<ROW_SPLIT>" in preplan_ir or "<COL_SPLIT>" in preplan_ir:
        return "split"
    return "unknown"


def shapes(lines, access):
    result = {}
    for name, facts in access.items():
        match = preplan._STATIC_UB.search(lines[facts.definition].split(" loc(", 1)[0].strip())
        if match:
            result[name] = tuple(int(d) for d in match[1].split("x") if d)
    return result


@dataclass(frozen=True)
class Projection:
    removed: frozenset
    sizes: dict


def _matrix_flow(ir):
    """Follow a single row-preserving reduction loop, including chained accumulators."""
    if ("hivm.disable_auto_tile_and_bind_subblock" in ir or "linalg.batch_matmul" in ir or "scf.while " in ir
            or "atomic" in ir or ir.count("iter_args") != 1):
        return None
    products, rhs, accumulators, reductions = {}, set(), set(), []
    for line in ir.splitlines():
        if "linalg.reduce " in line:
            matrix = _MATRIX.search(line)
            if not matrix or not re.search(r"dimensions\s*=\s*\[1\]", line):
                return None
            reductions.append(int(matrix[1]))
        if "linalg.matmul " not in line:
            continue
        result = re.match(rf"\s*({_VALUE})\s*=", line)
        inputs = re.search(rf"\bins\(\s*{_VALUE},\s*({_VALUE})\s*:", line)
        dest = re.search(rf"\bouts\(\s*({_VALUE})\s*:", line)
        types = _MATRIX.findall(line.partition("->")[0])
        if not result or not inputs or not dest or len(types) != 3 or result[1] in products:
            return None
        left, right, out = types
        if left[0] != out[0] or right[1] != out[1] or left[1] != right[0]:
            return None
        products[result[1]] = (int(out[0]), int(out[1]))
        rhs.add(inputs[1])
        if dest[1] in products:
            if products[dest[1]] != products[result[1]]:
                return None
            accumulators.add(dest[1])
    axes = {m for m, _ in products.values()}
    if len(axes) != 1 or not reductions or set(reductions) != axes:
        return None
    rows, = axes
    if not rows or rows % _PARTS:
        return None
    outputs = Counter(shape for key, shape in products.items() if key not in accumulators)
    return rows, outputs, rhs


def _direct_gathers(ir, rhs):
    """Require the explicit L1 hint and only Cube consumers after folding transposes."""
    lines = ir.splitlines()
    loads, direct = Counter(), Counter()
    for i, line in enumerate(lines):
        match = re.match(rf"\s*({_VALUE}) = bufferization.to_tensor ({_VALUE}) .*memref<(\d+)x(\d+)x(?:bf16|f16)>",
                         line)
        if not match:
            continue
        tensor, buf, height, width = match.groups()
        start = next((j for j in range(i - 1, -1, -1) if lines[j].strip().startswith(buf + " = memref.alloc(")), None)
        if start is None:
            continue
        producer = "\n".join(lines[start:i])
        if "DiscreteMemAccess" not in producer or "tensor.extract " not in producer:
            continue
        view = re.search(rf"({_VALUE}) = memref\.subview {re.escape(buf)}\[", producer)
        if (not view or not re.search(rf"memref\.copy {_VALUE}, {re.escape(view[1])} : memref<1x{width}x", producer)
                or len(_users(lines[i + 1:], buf))):
            return None
        shape = int(height), int(width)
        loads[shape] += 1
        users = _users(lines[i + 1:], tensor)
        if len(users) != 1:
            return None
        mask = re.match(rf"\s*({_VALUE}) = arith.select {_VALUE}, {re.escape(tensor)}, ", users[0])
        if not mask:
            return None
        selected = mask[1]
        marked = consumed = False
        for use in _users(lines[i + 1:], selected):
            if use.strip().startswith("annotation.mark "):
                marked |= bool(re.search(r"\bhivm\.enable_l1_gather\s*=\s*true\b", use))
                continue
            if re.search(rf"\blinalg\.matmul .*ins\({_VALUE}, {re.escape(selected)}\s*:", use):
                consumed = True
                continue
            transpose = re.match(rf"\s*({_VALUE}) = linalg.transpose ins\({re.escape(selected)} :", use)
            if not transpose or transpose[1] not in rhs:
                return None
            if any(not re.search(rf"\blinalg\.matmul .*ins\({_VALUE}, {re.escape(transpose[1])}\s*:", u)
                   for u in _users(lines[i + 1:], transpose[1])):
                return None
            consumed = True
        if marked and consumed:
            direct[shape] += 1
    return (loads, direct) if direct and not (direct - loads) else None


def _users(lines, value):
    users = []
    for line in lines:
        definition = preplan.DEFINITION_RE.match(line.strip())
        if value in preplan.SSA_TOKEN_RE.findall(definition[3] if definition else line):
            users.append(line)
    return users


def static_projection(ir, vector, before):
    """Predict a switch from reverted DynamicCV to static row tiling.

    Require agreement between matmul results, the TCB families and all
    indexed load / packed UB-to-L1 transfers. No arbitrary byte scaling.
    """
    if not before or "hivm.enable_l1_gather" not in ir:
        return None
    flow = _matrix_flow(ir)
    if not flow:
        return None
    rows, outputs, rhs = flow
    groups = vector.cross_groups
    dims = vector.shapes
    if not groups or Counter(k for g in groups for k in g) != Counter(vector.cross):
        return None
    if any(len({dims.get(k) for k in g}) != 1 for g in groups):
        return None
    if Counter(dims.get(min(g)) for g in groups) != outputs:
        return None
    gathers = _direct_gathers(ir, rhs)
    if not gathers:
        return None
    loads, direct = gathers
    entries = {e.entry_id: e for e in vector.entries}
    # Identify the unique loop containing the complete indexed input set.
    loops = {}
    for name, facts in vector.access.items():
        if facts.loop and facts.dma == {"load"} and len(dims.get(name, ())) == 2:
            loops.setdefault(facts.loop, []).append(name)
    matches = [(loop, names) for loop, names in loops.items() if Counter(dims[n] for n in names) == loads]
    if len(matches) != 1:
        return None
    loop, names = matches[0]
    packed = [k for k in vector.to_l1 if vector.access[k].loop == loop and len(dims.get(k, ())) == 4]
    removed, sizes = set(), {}
    for name in names:
        height, width = dims[name]
        # The leading NZ axis counts column groups. Its second axis may
        # carry padding. Match only observed layouts, never infer by bytes.
        targets = [
            k for k in packed
            if dims[k][0] * dims[k][2] == width and dims[k][1] in (height, height + 1) and dims[k][3] == 1
        ]
        # Same-shaped loads must be interchangeable in the projected
        # schedule. Never select a smaller or less buffered one by name.
        peers = [n for n in names if dims[n] == dims[name]]
        if not targets or any(
                len({(entries[k].size_bytes, entries[k].fixed_count, entries[k].alignment_bytes)
                     for k in group}) != 1
                for group in (targets, peers)):
            return None
        target = min(targets, key=lambda k: vector.access[k].definition)
        packed.remove(target)
        if direct[(height, width)]:
            direct[(height, width)] -= 1
            removed.update((name, target))
        elif dims[target][0] % _PARTS or width % _PARTS:
            return None
        else:
            sizes[name] = entries[name].size_bytes // _PARTS
            sizes[target] = entries[target].size_bytes // _PARTS
    for name, entry in entries.items():
        shape = dims.get(name, ())
        if name in removed or name in sizes:
            continue
        if name in vector.cross:
            bank = before.cross[vector.access[name].coupled]
            if entry.size_bytes != bank.logical or bank.size * _PARTS != bank.logical:
                return None
            sizes[name] = bank.size
        elif (len(shape) == 2 and shape[0] == rows and name not in vector.banks
              and (shape in outputs or name in vector.to_l1 or vector.access[name].dma)
              and entry.size_bytes % _PARTS == 0):
            sizes[name] = entry.size_bytes // _PARTS
    if any(entries[n].alias_group or vector.access[n].protected for n in removed | sizes.keys()):
        return None
    return Projection(frozenset(removed), sizes)
