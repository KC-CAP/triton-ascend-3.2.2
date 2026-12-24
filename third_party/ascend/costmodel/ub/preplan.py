"""Estimate UB placement from bufferized MLIR before HIVM PlanMemory."""

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .model_types import LifeInterval, MemoryEntry, UnsupportedModelError
from .stages.build_ir_graph import DEFINITION_RE, SSA_TOKEN_RE, _strip_strings

_TARGET = re.compile(r'hacc\.target\s*=\s*#hacc\.target<"([^"\n]+)">')
_SPEC = re.compile(r'#dlti\.dl_entry<"(UB_SIZE|UB_ALIGN_SIZE)",\s*(\d+)\s*:\s*i\d+>')
_FUNCTION = re.compile(r"^\s*func\.func\s+(?:(?:public|private|nested)\s+)?@", re.MULTILINE)
_UB = "#hivm.address_space<ub>"
_STATIC_UB = re.compile(r"memref<((?:\d+x)*)(bf16|f\d+|i\d+),\s*#hivm\.address_space<ub>>\s*$")
_ALIGNMENT = re.compile(r"\balignment\s*=\s*(\d+)\s*:\s*i\d+")
_MULTIBUFFER = re.compile(r"\bhivm\.multi_buffer\s*=\s*(\d+)\s*:\s*i\d+")
_LOOP = re.compile(r"scf\.(?:for|forall|parallel|while)\b")
_ALLOCATIONS = ("memref.alloc(", "memref.alloca(")
_VIEWS = ("memref.memory_space_cast ", "memref.cast ", "memref.subview ", "memref.reinterpret_cast ", "memref.view ",
          "memref.expand_shape ", "memref.collapse_shape ")


@dataclass(frozen=True)
class UbHardware:
    target: str
    capacity_bytes: int
    alignment_bytes: int


def _target_family(name):
    # Device names include SKU and stepping, while HACC may only name the family.
    if name.startswith("Ascend910_95") or re.fullmatch(r"Ascend950(?:PR|DT)?(?:_[A-Za-z0-9]+)*", name):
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


def _is_initial_load_destination(op, definition, hits, src):
    """Recognize a bufferized GM-to-local load into one pre-loop view only."""
    if definition or re.search(r"async|token|event", op, re.I):
        return False
    load = re.fullmatch(
        r"hivm\.hir\.load\s+ins\(\s*(%[\w.$-]+(?:#\d+)?)\s*:\s*memref<[^%]*?>\s*\)\s*"
        r"outs\(\s*(%[\w.$-]+(?:#\d+)?)\s*:\s*memref<[^%]*?>\s*\)(.*)", op)
    if not load:
        return False
    source, dest, tail = load.groups()
    if "->" in tail:
        return False
    if dest not in hits:
        return False
    if (source == src or source in hits or src in SSA_TOKEN_RE.findall(tail) or len(hits) != 1
            or SSA_TOKEN_RE.findall(op).count(dest) != 1):
        return False
    return True


def _initial_views_expire(lines, start_src, start, src):
    """Follow derived handles until the loop. Refuse escapes and uses across the header."""
    views = set()
    for pos in range(start_src + 1, len(lines)):
        line = lines[pos]
        definition = DEFINITION_RE.match(line)
        op = definition[3] if definition else line
        tokens = SSA_TOKEN_RE.findall(op)
        if definition and definition[1] in views:
            return False
        if not tokens:
            continue
        hits = views.intersection(tokens)
        if pos < start and op.startswith(_VIEWS) and (src in tokens or hits):
            if (not definition or definition[2] or definition[1] == src or tokens[0] not in views | {src}
                    or set(tokens[1:]).intersection(views | {src})):
                return False
            views.add(definition[1])
            continue
        if not hits:
            continue
        if pos >= start:
            return False
        kind = op.split()[0]
        if kind == "hivm.hir.load" and _is_initial_load_destination(op, definition, hits, src):
            continue
        if kind in ("memref.copy", "memref.dim", "memref.load", "vector.load", "vector.transfer_read"):
            continue
        if kind in ("memref.store", "vector.store", "vector.transfer_write") and tokens[0] not in hits:
            continue
        if (kind == "func.call" and not definition and "hivm.vector_function" in op and re.search(r"->\s*\(\s*\)", op)):
            continue
        return False
    return True


def _is_direct_loop_alias(lines, loops, allocations, uses, point, src, dst):
    """Check a direct SCF recurrence, independently of the VF in-place heuristic."""
    start_src, start_dst = allocations[src][0], allocations[dst][0]
    enclosing = [(a, b) for a, b in loops if start_src < a <= point < b]
    if len(enclosing) != 1 or "@" in src or "@" in dst:
        return False
    start, end = enclosing[0]
    if not start < start_dst < point:
        return False
    header = DEFINITION_RE.match(lines[start])
    if not header or not header[3].startswith(("scf.for ", "scf.while ")):
        return False
    init = re.findall(r"(%[\w.$-]+)\s*=\s*(%[\w.$-]+(?:#\d+)?)", header[3].partition("(")[2])
    slots = [i for i, (_, initial) in enumerate(init) if initial == src]
    if len(init) != int(header[2] or 1) or len(slots) != 1:
        return False
    slot = slots[0]
    carried = init[slot][0]
    body_start = start + 1
    body = lines[body_start:end]
    if header[3].startswith("scf.while "):
        # Only accept a one-to-one condition forwarding to the after block.
        conditions = [line for line in body if line.startswith("scf.condition")]
        blocks = [line for line in body if line.startswith("^bb")]
        if len(conditions) != 1 or len(blocks) != 1 or "} do {" not in body:
            return False
        forwarded = SSA_TOKEN_RE.findall(conditions[0].partition(")")[2].partition(":")[0])
        args = re.findall(r"(%[\w.$-]+)\s*:", blocks[0])
        if forwarded != [arg for arg, _ in init] or len(args) != len(init):
            return False
        if any(carried in SSA_TOKEN_RE.findall(line) and any(view in line
                                                             for view in _VIEWS)
               for line in body[:body.index(blocks[0])]):
            return False
        carried = args[slot]
        body_start += body.index(blocks[0]) + 1
        body = lines[body_start:end]
    if not body_start <= point < end or any(line.endswith("{") or line.startswith(("}", "^bb")) for line in body):
        return False
    yields = [line for line in body if line.startswith("scf.yield ")]
    if len(yields) != 1:
        return False
    yielded = SSA_TOKEN_RE.findall(yields[0].partition(":")[0])
    if len(yielded) != len(init) or yielded[slot] != dst or yielded.count(dst) != 1:
        return False
    if any(src in SSA_TOKEN_RE.findall(line) for line in lines[start + 1:]):
        return False
    if not _initial_views_expire(lines, start_src, start, src):
        return False
    call = re.search(r"func.call @[^(]+\(([^)]*)\)", lines[point])
    args = SSA_TOKEN_RE.findall(call[1]) if call else []
    if args.count(carried) != 1 or args.count(dst) != 1:
        return False
    if any(carried in SSA_TOKEN_RE.findall(line) for line in lines[point + 1:end]):
        return False
    if any(any(view in line for view in _VIEWS) and carried in SSA_TOKEN_RE.findall(line) for line in body):
        return False
    if any(any(view in line for view in _VIEWS) and dst in SSA_TOKEN_RE.findall(line) for line in body):
        return False
    if any(point < use < end for use in uses[src]) or uses[dst] != [point, body_start + body.index(yields[0])]:
        return False
    return True


@dataclass
class Access:
    definition: int
    loop: tuple = ()
    coupled: str = ""
    marked: bool = False
    dma: set = field(default_factory=set)
    vf: list = field(default_factory=list)
    uses: set = field(default_factory=set)


def _function_entries(function, scope_alignment, vf_pairs):
    access = {}
    selected = {}
    slot_sets = []
    unsafe = set()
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

    lines = [_strip_strings(line).split("//", 1)[0].strip() for line in function.splitlines()]
    for index, line in enumerate(lines):
        definition = DEFINITION_RE.match(line)
        value, op = (definition[1], definition[3]) if definition else (None, line)
        operands = SSA_TOKEN_RE.findall(op)
        # MLIR permits reuse of the same printed SSA name in sibling regions.
        region = None
        if line.startswith("}") and scopes:
            aliases, selected = scopes.pop()
            region = regions.pop()
            if region is not None and not line.endswith("{"):
                for result, root in region.items():
                    if root is not None:
                        aliases[result] = root
        if line.endswith("{"):
            scopes.append((aliases.copy(), selected.copy()))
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
            if size_bits <= 0 or alignment and int(alignment[1]) <= 0:
                raise UnsupportedModelError("invalid_allocation_geometry")
            unique = value if value not in allocations else f"{value}@{index}"
            allocations[unique] = (index, (size_bits + 7) // 8,
                                   math.lcm(scope_alignment, int(alignment[1])) if alignment else scope_alignment)
            aliases[value] = unique
            access[unique] = Access(index)
        elif definition and op.startswith("arith.select ") and "memref<" in op:
            roots = set()
            for v in operands[1:]:
                roots.update(selected.get(v, ()))
                if v in aliases:
                    roots.add(aliases[v])
            if roots:
                selected[value] = roots
                slot_sets.append(roots)
                for root in roots:
                    uses[root].append(index)
                    unique_storage.add(root)
        elif definition and op.startswith(_VIEWS) and operands:
            if operands[0] in aliases:
                aliases[value] = aliases[operands[0]]
            elif operands[0] in selected:
                selected[value] = selected[operands[0]]
        elif op.startswith(("memref.dealloc ", "memref.dim ")):
            # Metadata queries and frees do not consume the contents of a buffer.
            continue
        elif op.startswith("annotation.mark "):
            if operands and operands[0] in aliases and (coupled := re.search(r"#hivm.tightly_coupled_buffer<(\d+)>",
                                                                             op)):
                access[aliases[operands[0]]].coupled = coupled[1]
            if operands and operands[0] in aliases and ("memory_unique" in op or "ignore_inplace" in op):
                unique_storage.add(aliases[operands[0]])
            if operands and operands[0] in aliases and (mark := _MULTIBUFFER.search(op)):
                original = aliases[operands[0]]
                count = int(mark[1])
                if count not in range(1, 129) or (original in copies and count != copies[original]):
                    raise UnsupportedModelError(f"invalid or conflicting multibuffer count for {original}")
                copies[original] = count
                access[original].marked = True
        else:
            call = re.match(r"func.call @([^(]+)\(([^)]*)\)", op)
            if call and "hivm.vector_function" in op:
                args = SSA_TOKEN_RE.findall(call[2])
                roots = [aliases.get(v) for v in args]
                for src, dst in vf_pairs.get(call[1], ()):
                    if max(src, dst) < len(roots):
                        for position, role in ((src, "read"), (dst, "write")):
                            if roots[position]:
                                access[roots[position]].vf.append((index, role))
                known = [v for v in roots if v is not None]
                if len(known) == len(set(known)):
                    for src, dst in vf_pairs.get(call[1], ()):
                        if max(src, dst) < len(roots) and roots[src] and roots[dst]:
                            candidates.append((index, roots[src], roots[dst]))
            for pos, operand in enumerate(operands):
                for root in ([aliases[operand]] if operand in aliases else selected.get(operand, ())):
                    uses[root].append(index)
                    facts = access[root]
                    facts.uses.add(index)
                    if op.startswith("memref.copy ") and len(operands) == 2:
                        facts.dma.add("store" if pos == 0 else "load")
                    if op.startswith(("hivm.hir.load ", "hivm.hir.store ")):
                        if op.startswith("hivm.hir.load ") and operand in SSA_TOKEN_RE.findall(
                                op.partition("outs(")[2]):
                            facts.dma.add("load")
                        if op.startswith("hivm.hir.store ") and operand in SSA_TOKEN_RE.findall(
                                op.partition("outs(")[0]):
                            facts.dma.add("store")
                    if re.search(r"async|token|event", op, re.I):
                        unsafe.add(root)
                        unique_storage.add(root)

    # PlanMemory merges eligible gen/kill storage before expanding the maximum
    # marked multiplicity of each group. Avoid aliasing competing pipeline copies.
    groups = {}
    # Match PlanMemory's SCF result/init aliases before evaluating optional
    # VF reuse. A merged storage entry uses the maximum copy count, not a sum.
    for left, right in joins:
        if (left in unique_storage or right in unique_storage or allocations[left][1:] != allocations[right][1:]
                or max(uses[left], default=-1) > min(uses[right], default=-1)):
            # A join alone does not prove that the initial value is dead.
            continue
        first, second = groups.get(left, left), groups.get(right, right)
        if first != second:
            for member in tuple(groups):
                if groups[member] == second:
                    groups[member] = first
            groups[left] = groups[right] = first
    # A direct loop init / yield join represents the same carried storage.
    # Keep ordinary VF candidates subject to their existing loop guard.
    for point, src, dst in candidates:
        if (src in groups or dst in groups or src in unique_storage or dst in unique_storage or (src, dst) not in joins
                or allocations[src][1] != allocations[dst][1] or allocations[src][2] == allocations[dst][2]
                or copies.get(dst, 1) != 1):
            continue
        if sum(src in join or dst in join for join in joins) != 1:
            continue
        if not _is_direct_loop_alias(lines, loops, allocations, uses, point, src, dst):
            continue
        alignment = math.lcm(allocations[src][2], allocations[dst][2])
        for name in (src, dst):
            allocations[name] = (*allocations[name][:2], alignment)
            groups[name] = src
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
        if value in unsafe:
            last = len(lines)
        if not size or alignment < 1:
            raise UnsupportedModelError("invalid_allocation_geometry")
        for start, end in loops:
            if start < index < end and re.search(r"\bscf\.(?:for|while)\b", lines[start]):
                access[value].loop = (start, end)
                break
        for start, end in loops:
            if index < start and any(start <= use <= end for use in lifetime):
                first, last = min(first, start), max(last, end)
        entries.append(
            MemoryEntry(value, size, (LifeInterval(first, last), ), alignment, multiplicity_kind="fixed",
                        fixed_count=copies.get(value, 1), alias_group=groups.get(value)))
    slots = {frozenset(group) for group in slot_sets if len(group) > 1}
    return tuple(entries), access, [group for group in slots if not any(group < other for other in slots)]
