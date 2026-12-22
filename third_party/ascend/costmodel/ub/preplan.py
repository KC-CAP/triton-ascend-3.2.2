"""Estimate UB placement from bufferized MLIR before HIVM PlanMemory."""

import math
import re
from collections import defaultdict
from dataclasses import dataclass

from .memory_planner import plan_lite
from .model_types import LifeInterval, MemoryEntry, UnsupportedModelError
from .stages.build_ir_graph import DEFINITION_RE, SSA_TOKEN_RE, _strip_strings

_TARGET = re.compile(r'hacc\.target\s*=\s*#hacc\.target<"([^"\n]+)">')
_SPEC = re.compile(r'#dlti\.dl_entry<"(UB_SIZE|UB_ALIGN_SIZE)",\s*(\d+)\s*:\s*i\d+>')
_FUNCTION = re.compile(r"^\s*func\.func\s+(?:private\s+)?@", re.MULTILINE)
_UB = "#hivm.address_space<ub>"
_STATIC_UB = re.compile(r"memref<((?:\d+x)*)(bf16|f\d+|i\d+),\s*#hivm\.address_space<ub>>\s*$")
_ALIGNMENT = re.compile(r"\balignment\s*=\s*(\d+)\s*:\s*i\d+")
_MULTIBUFFER = re.compile(r"\bhivm\.multi_buffer\s*=\s*(\d+)\s*:\s*i\d+")
_LOOP = re.compile(r"scf\.(?:for|forall|parallel|while)\b")
_DUMP_BOUNDARY = re.compile(r"^// -----// IR Dump ", re.MULTILINE)
_ALLOCATIONS = ("memref.alloc(", "memref.alloca(")
_VIEWS = ("memref.cast ", "memref.subview ", "memref.reinterpret_cast ", "memref.view ", "memref.expand_shape ",
          "memref.collapse_shape ")


@dataclass(frozen=True)
class UbHardware:
    target: str
    capacity_bytes: int
    alignment_bytes: int


@dataclass(frozen=True)
class PreplanUbEstimate:
    hardware: UbHardware
    estimated_peak_bytes: int
    no_reuse_bytes: int
    verdict: str
    prune_allowed: bool = False
    # Keep allocations separated by device function. SSA names are local.
    functions: tuple = ()
    single_copy_peak_bytes: int = 0

    @property
    def multibuffer_delta_bytes(self):
        return self.estimated_peak_bytes - self.single_copy_peak_bytes


def _target_family(name):
    # Device names include SKU and stepping, while HACC may only name the family.
    if re.fullmatch(r"Ascend950(?:PR|DT)?(?:_[A-Za-z0-9]+)*", name):
        return "Ascend950"
    return name


def read_ub_hardware(ir, *, expected_target=None):
    """Read effective UB limits from the compiler's device specification, in bits."""
    targets = set(_TARGET.findall(ir))
    if len(targets) != 1:
        raise UnsupportedModelError("expected one compiler target in pre-PlanMemory IR")
    target, = targets
    if expected_target is not None and _target_family(target) != _target_family(expected_target):
        raise UnsupportedModelError(f"compiler target {target} does not match {expected_target}")
    specs = defaultdict(set)
    for name, bits in _SPEC.findall(ir):
        specs[name].add(int(bits))
    sizes = []
    for name in ("UB_SIZE", "UB_ALIGN_SIZE"):
        if len(specs[name]) != 1:
            raise UnsupportedModelError(f"expected one compiler device specification for {name}")
        bits, = specs[name]
        if not bits or bits % 8:
            raise UnsupportedModelError(f"{name} must be a positive whole-byte quantity")
        sizes.append(bits // 8)
    return UbHardware(target, *sizes)


def preplan_snapshots(diagnostics):
    """Select the modules emitted before the legacy or regbase PlanMemory pass."""
    for block in _DUMP_BOUNDARY.split(diagnostics):
        header, separator, ir = block.partition("\n")
        if separator and header.startswith("Before ") and re.search(r"\(hivm-plan-memory(?:-regbase)?\)", header):
            yield ir


def select_ub_snapshot(diagnostics):
    """Select the bufferized module, never a mix of separate attempts."""
    snapshots = [
        ir for ir in preplan_snapshots(diagnostics) if re.search(r"memref\.alloca?\([^\n]+#hivm.address_space<ub>", ir)
    ]
    if not snapshots:
        return None
    # Regbase has earlier planning passes even when there is no retry.
    # They precede VF bufferization and can already have UB allocations.
    if ("(hivm-plan-memory-regbase)" in diagnostics
            or any(_target_family(t) == "Ascend950" for t in _TARGET.findall(snapshots[-1]))):
        if re.search(r"retrying compilation|compilation then succeeded", diagnostics, re.I):
            return None
        return snapshots[-1]
    return snapshots[0]


def _vf_reuse_pairs(function):
    """Find unambiguous, same-index read-before-write pairs in a VF callee."""
    header, _, body = function.partition("\n")
    if "vector.transfer_write" not in body or "scf.if" in body:
        return ()
    args = re.findall(r"(%[\w.$-]+)\s*:", header)
    views = {arg: (i, ()) for i, arg in enumerate(args)}
    accesses = defaultdict(list)
    invalid = set()
    block = []
    for line_no, line in enumerate(body.splitlines()):
        line = line.partition("//")[0].strip()
        if line.startswith("}") and block:
            block.pop()
        if line.endswith("{"):
            block.append(line_no)
        view = re.match(r"(%[\w.$-]+) = memref.subview (%[\w.$-]+)(\[.*?\]\s*\[.*?\]\s*\[.*?\])", line)
        if view and view[2] in views:
            arg, path = views[view[2]]
            views[view[1]] = arg, (*path, view[3])
            continue
        transfer = re.search(r"vector.transfer_(read|write) (?:%[\w.$-]+, )?(%[\w.$-]+)\[([^]]*)\]", line)
        if transfer and transfer[2] in views and "permutation_map" not in line:
            arg, path = views[transfer[2]]
            vector = re.search(r"vector<[^>]+>", line)
            if vector:
                accesses[arg].append((transfer[1], line_no, (tuple(block), path, transfer[3], vector[0])))
                continue
        invalid.update(views[v][0] for v in SSA_TOKEN_RE.findall(line) if v in views)
    once = {i: ops[0] for i, ops in accesses.items() if len(ops) == 1 and i not in invalid}
    return tuple((src, dst) for src, (kind, start, read) in once.items() if kind == "read"
                 for dst, (other, end, write) in once.items() if other == "write" and start < end and read == write)


def _function_entries(function, scope_alignment, vf_pairs):
    allocations = {}
    aliases = {}
    scopes = []
    uses = defaultdict(list)
    copies = {}
    candidates = []
    joins = []
    regions = []
    unique_storage = set()
    loops = []
    open_loops = []
    depth = 0

    lines = function.splitlines()
    for index, line in enumerate(lines):
        line = _strip_strings(line).split("//", 1)[0].strip()
        definition = DEFINITION_RE.match(line)
        value, op = (definition[1], definition[3]) if definition else (None, line)
        operands = SSA_TOKEN_RE.findall(op)
        # MLIR permits reuse of the same printed SSA name in sibling regions.
        region = None
        if line.startswith("}") and scopes:
            aliases = scopes.pop()
            region = regions.pop()
            if region is not None and not line.endswith("{"):
                for result, root in region.items():
                    if root is not None:
                        aliases[result] = root
        if line.endswith("{"):
            scopes.append(aliases.copy())
            if definition and op.startswith(("scf.if ", "scf.while ", "scf.for ")):
                count = int(definition[2] or 1)
                region = {value if count == 1 else f"{value}#{i}": None for i in range(count)}
                if op.startswith(("scf.while ", "scf.for ")):
                    init = re.findall(r"(%[\w.$-]+)\s*=\s*(%[\w.$-]+(?:#\d+)?)", op.partition("(")[2])
                    if len(init) == count:
                        for result, (arg, initial) in zip(region, init):
                            if initial in aliases:
                                region[result] = aliases[arg] = aliases[initial]
            regions.append(region)
        if regions and regions[-1]:
            current = regions[-1]
            if line.startswith("^bb"):
                args = re.findall(r"(%[\w.$-]+)\s*:", line)
                for arg, root in zip(args, current.values()):
                    if root is not None:
                        aliases[arg] = root
            elif op.startswith("scf.yield ") and len(operands) == len(current):
                for result, operand in zip(current, operands):
                    if (root := aliases.get(operand)) is None:
                        continue
                    if current[result] is not None and current[result] != root:
                        joins.append((current[result], root))
                    else:
                        current[result] = root
        next_depth = depth + line.count("{") - line.count("}")
        if next_depth > depth and _LOOP.match(op):
            open_loops.append((index, next_depth))
        while open_loops and next_depth < open_loops[-1][1]:
            start, _ = open_loops.pop()
            loops.append((start, index))
        depth = next_depth
        if op.startswith(_ALLOCATIONS) and _UB in op:
            type_match = _STATIC_UB.search(op.split(" loc(", 1)[0])
            if not type_match:
                raise UnsupportedModelError(f"unsupported UB allocation type for {value}")
            shape, dtype = type_match.groups()
            element_bits = 16 if dtype == "bf16" else int(dtype[1:])
            size_bits = math.prod(int(dim) for dim in shape.split("x") if dim) * element_bits
            alignment = _ALIGNMENT.search(op)
            unique = value if value not in allocations else f"{value}@{index}"
            allocations[unique] = (index, (size_bits + 7) // 8,
                                   math.lcm(scope_alignment, int(alignment[1])) if alignment else scope_alignment)
            aliases[value] = unique
        elif definition and op.startswith(_VIEWS) and operands and operands[0] in aliases:
            aliases[value] = aliases[operands[0]]
        elif op.startswith(("memref.dealloc ", "memref.dim ")):
            # Metadata queries and frees do not consume the contents of a buffer.
            continue
        elif op.startswith("annotation.mark "):
            if operands and operands[0] in aliases and ("memory_unique" in op or "ignore_inplace" in op):
                unique_storage.add(aliases[operands[0]])
            if operands and operands[0] in aliases and (mark := _MULTIBUFFER.search(op)):
                original = aliases[operands[0]]
                count = int(mark[1])
                if count not in range(1, 129) or (original in copies and count != copies[original]):
                    raise UnsupportedModelError(f"invalid or conflicting multibuffer count for {original}")
                copies[original] = count
        else:
            call = re.match(r"func.call @([^(]+)\(([^)]*)\)", op)
            if call and "hivm.vector_function" in op:
                args = SSA_TOKEN_RE.findall(call[2])
                roots = [aliases.get(v) for v in args]
                known = [v for v in roots if v is not None]
                if len(known) == len(set(known)):
                    for src, dst in vf_pairs.get(call[1], ()):
                        if max(src, dst) < len(roots) and roots[src] and roots[dst]:
                            candidates.append((index, roots[src], roots[dst]))
            for operand in operands:
                if operand in aliases:
                    uses[aliases[operand]].append(index)

    # PlanMemory merges eligible gen/kill storage before expanding the maximum
    # marked multiplicity of each group. Avoid aliasing competing pipeline copies.
    groups = {}
    # Match PlanMemory's SCF result/init aliases before evaluating optional
    # VF reuse. A merged storage entry uses the maximum copy count, not a sum.
    for left, right in joins:
        if left in unique_storage or right in unique_storage or allocations[left][1:] != allocations[right][1:]:
            continue
        first, second = groups.get(left, left), groups.get(right, right)
        if first != second:
            for member in tuple(groups):
                if groups[member] == second:
                    groups[member] = first
            groups[left] = groups[right] = first
    for point, src, dst in candidates:
        if (src in unique_storage or dst in unique_storage or src in groups or dst in groups
                or allocations[src][1:] != allocations[dst][1:] or max(uses[src]) != point or min(uses[dst]) != point
                or min(uses[src]) == point or copies.get(src, 1) > 1 and copies.get(dst, 1) > 1):
            continue
        if any(allocations[src][0] < start <= point <= end for start, end in loops):
            continue
        groups[dst] = groups.setdefault(src, src)
        unique_storage.add(src)
    entries = []
    for value, (index, size, alignment) in allocations.items():
        # An unobserved consumer is not evidence of a free buffer.
        lifetime = uses.get(value, [index, len(lines)])
        first, last = min(lifetime), max(lifetime)
        for start, end in loops:
            if index < start and any(start <= use <= end for use in lifetime):
                first, last = min(first, start), max(last, end)
        if alignment < 1:
            raise UnsupportedModelError(f"invalid UB buffer geometry for {value}")
        entries.append(
            MemoryEntry(value, size, (LifeInterval(first, last), ), alignment, multiplicity_kind="fixed",
                        fixed_count=copies.get(value, 1), alias_group=groups.get(value)))
    return entries


def _copy_plan(entries, capacity, count=None):
    from dataclasses import replace

    if count is not None:
        entries = [replace(e, fixed_count=count) if e.fixed_count > 1 else e for e in entries]
    # Multiplicity is absolute per marked allocation. Never multiply the whole
    # function or add the marked bytes on top of an already expanded plan.
    return plan_lite(entries, multibuffer_num=1, ub_capacity_bytes=capacity, entry_graph_complete=False)


def estimate_preplan_ub(ir, *, expected_target=None, disable_ordinary_multibuffer=False):
    """Estimate peak using explicit allocations, views, and local def-use.

    This projection cannot prove the compiler's inter-region liveness,
    scratch allocation, alias, or in-place reuse decisions. It is advisory.
    Input must be a single module snapshot taken before memory placement.
    """
    hardware = read_ub_hardware(ir, expected_target=expected_target)
    functions = []
    modules = _FUNCTION.split(ir)[1:]
    vf_pairs = {fn.partition("(")[0]: _vf_reuse_pairs(fn) for fn in modules if "vector.transfer_write" in fn}
    for function in modules:
        header = function.partition("\n")[0]
        if "hivm.backup_function" in header or "#hacc.function_kind<HOST>" in header:
            continue
        if disable_ordinary_multibuffer:
            function = _MULTIBUFFER.sub("hivm.multi_buffer = 1 : i32", function)
        if entries := _function_entries(function, hardware.alignment_bytes, vf_pairs):
            functions.append(entries)
    if not functions:
        raise UnsupportedModelError("pre-PlanMemory IR contains no explicitly scoped UB allocations")
    plans = [_copy_plan(entries, hardware.capacity_bytes) for entries in functions]
    singles = [
        _copy_plan(entries, hardware.capacity_bytes, 1) if any(e.fixed_count > 1
                                                               for e in entries) else plan
        for entries, plan in zip(functions, plans)
    ]
    peak = max(plan.predicted_peak_bytes for plan in plans)
    verdict = "estimated_over_budget" if peak > hardware.capacity_bytes else "estimated_within_budget"
    return PreplanUbEstimate(hardware, peak, max(plan.no_reuse_required_bytes for plan in plans), verdict,
                             functions=tuple(map(tuple, functions)),
                             single_copy_peak_bytes=max(plan.predicted_peak_bytes for plan in singles))
