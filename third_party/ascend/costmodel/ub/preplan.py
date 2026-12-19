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


def read_ub_hardware(ir, *, expected_target=None):
    """Read effective UB limits from the compiler's device specification, in bits."""
    targets = set(_TARGET.findall(ir))
    if len(targets) != 1:
        raise UnsupportedModelError("expected one compiler target in pre-PlanMemory IR")
    target, = targets
    if expected_target is not None and target != expected_target:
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
    if "(hivm-plan-memory-regbase)" in diagnostics:
        if re.search(r"retrying compilation|compilation then succeeded", diagnostics, re.I):
            return None
        return snapshots[-1]
    return snapshots[0]


def _function_entries(function, scope_alignment):
    allocations = {}
    aliases = {}
    scopes = []
    uses = defaultdict(list)
    copies = {}
    loops = []
    open_loops = []
    depth = 0

    for index, line in enumerate(function.splitlines()):
        line = _strip_strings(line).split("//", 1)[0].strip()
        definition = DEFINITION_RE.match(line)
        value, op = (definition[1], definition[3]) if definition else (None, line)
        operands = SSA_TOKEN_RE.findall(op)
        # MLIR permits reuse of the same printed SSA name in sibling regions.
        if line.startswith("}") and scopes:
            aliases = scopes.pop()
        if line.endswith("{"):
            scopes.append(aliases.copy())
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
        elif op.startswith("annotation.mark "):
            if operands and operands[0] in aliases and (mark := _MULTIBUFFER.search(op)):
                original = aliases[operands[0]]
                count = int(mark[1])
                if count not in range(1, 129) or (original in copies and count != copies[original]):
                    raise UnsupportedModelError(f"invalid or conflicting multibuffer count for {original}")
                copies[original] = count
        else:
            for operand in operands:
                if operand in aliases:
                    uses[aliases[operand]].append(index)

    entries = []
    for value, (index, size, alignment) in allocations.items():
        lifetime = uses.get(value, [index])
        first, last = min(lifetime), max(lifetime)
        for start, end in loops:
            if index < start and any(start <= use <= end for use in lifetime):
                first, last = min(first, start), max(last, end)
        if alignment < 1:
            raise UnsupportedModelError(f"invalid UB buffer geometry for {value}")
        entries.append(
            MemoryEntry(value, size, (LifeInterval(first, last), ), alignment, multiplicity_kind="fixed",
                        fixed_count=copies.get(value, 1)))
    return entries


def estimate_preplan_ub(ir, *, expected_target=None, disable_ordinary_multibuffer=False):
    """Estimate peak using explicit allocations, views, and local def-use.

    This projection cannot prove the compiler's inter-region liveness,
    scratch allocation, alias, or in-place reuse decisions. It is advisory.
    Input must be a single module snapshot taken before memory placement.
    """
    hardware = read_ub_hardware(ir, expected_target=expected_target)
    functions = []
    for function in _FUNCTION.split(ir)[1:]:
        header = function.partition("\n")[0]
        if "hivm.backup_function" in header or "#hacc.function_kind<HOST>" in header:
            continue
        if disable_ordinary_multibuffer:
            function = _MULTIBUFFER.sub("hivm.multi_buffer = 1 : i32", function)
        if entries := _function_entries(function, hardware.alignment_bytes):
            functions.append(entries)
    if not functions:
        raise UnsupportedModelError("pre-PlanMemory IR contains no explicitly scoped UB allocations")
    plans = [
        plan_lite(entries, multibuffer_num=1, ub_capacity_bytes=hardware.capacity_bytes, entry_graph_complete=False)
        for entries in functions
    ]
    peak = max(plan.predicted_peak_bytes for plan in plans)
    verdict = "estimated_over_budget" if peak > hardware.capacity_bytes else "estimated_within_budget"
    return PreplanUbEstimate(hardware, peak, max(plan.no_reuse_required_bytes for plan in plans), verdict,
                             functions=tuple(map(tuple, functions)))
