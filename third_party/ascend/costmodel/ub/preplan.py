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
_STATIC_UB = re.compile(r"memref<((?:\d+x)*)(bf16|f8E4M3FN|f8E5M2|f\d+|i\d+),\s*#hivm\.address_space<ub>>\s*$")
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
                # A full-lane UB overwrite depends on element width, not
                # signedness or integer vs floating-point interpretation.
                storage = re.sub(r"x(?:i|f)(16|32|64)>$", r"x\1>", vector[0])
                accesses[arg].append((transfer[1], line_no, (tuple(block), path, transfer[3], storage)))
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


def _conditional_update(body, point, definition, slot, carried, dst, arity):
    """Recognize a tail if returning either a fresh VF output or the unchanged iteration argument."""
    if len(body) < 8 or body[-4] != "} else {" or body[-2] != "}":
        return False
    if not all(body[i].startswith("scf.yield ") for i in (-5, -3, -1)):
        return False
    # Completed sibling selectors may reuse the destination's printed
    # name. Find the enclosing arm, not the most recent opening brace.
    stack = []
    for i, line in enumerate(body[:definition]):
        if line.startswith("}"):
            if not stack:
                return False
            stack.pop()
        if line.endswith("{"):
            stack.append(i)
    if len(stack) != 1 or not definition < point < len(body) - 5:
        return False
    start, = stack
    header = DEFINITION_RE.match(body[start])
    if not header or not header[3].startswith("scf.if ") or not header[2]:
        return False
    # A pipeline may conditionally signal the other core after a VF.
    # Do not allow an arbitrary nested region in the update itself.
    i = definition
    while i < len(body) - 5:
        line = body[i]
        if line.startswith(("}", "^bb")) or line.endswith("{"):
            if not (i > point and re.fullmatch(r"scf\.if %[\w.$-]+ \{", line) and i + 4 < len(body) - 5
                    and body[i + 2] == "} else {" and all(body[j].startswith("hivm.hir.sync_block_set[")
                                                          for j in (i + 1, i + 3))
                    and re.fullmatch(r"\}(?: \{ssbuffer\.cross_buffer = \d+ : i\d+\})?", body[i + 4])):
                return False
            i += 5
        else:
            i += 1
    new, old, returned = [SSA_TOKEN_RE.findall(body[i].partition(":")[0]) for i in (-5, -3, -1)]
    if (len(new) != len(old) or len(new) != int(header[2]) or len(returned) != arity or new.count(dst) != 1
            or old.count(carried) != 1 or carried in new):
        return False
    index = new.index(dst)
    result = f"{header[1]}#{index}"
    if old[index] != carried or returned[slot] != result or returned.count(result) != 1:
        return False
    for i, line in enumerate(body):
        tokens = SSA_TOKEN_RE.findall(line)
        if i >= start and dst in tokens and i not in (definition, point, len(body) - 5):
            return False
        if carried in tokens and i != len(body) - 3:
            if i > point or not line.startswith("func.call ") or "hivm.vector_function" not in line:
                return False
    return True


def _independent_guards(body, carried, dst):
    """Ignore only void, unrelated, single-call VF guards before a direct yield."""
    i = 0
    while i < len(body):
        line = body[i]
        if line.startswith(("}", "^bb")) or line.endswith("{"):
            if not (i + 2 < len(body) and re.fullmatch(r"scf\.if %[\w.$-]+ \{", line)
                    and body[i + 1].startswith("func.call @") and "hivm.vector_function" in body[i + 1]
                    and body[i + 1].endswith("-> ()") and body[i + 2] in ("}", "} {hivm.unlikely_condition}")
                    and not {carried, dst}.intersection(SSA_TOKEN_RE.findall(" ".join(body[i:i + 3])))):
                return False
            i += 3
        else:
            i += 1
    return True


def _is_direct_loop_alias(lines, loops, allocations, uses, point, src, dst, *, initial=None):
    """Check a direct SCF recurrence, independently of the VF in-place heuristic."""
    start_src, start_dst = allocations[src][0], allocations[dst][0]
    enclosing = [(a, b) for a, b in loops if start_src < a <= point < b]
    if len(enclosing) != 1 or "@" in src:
        return False
    start, end = enclosing[0]
    if not start < start_dst < point:
        return False
    header = DEFINITION_RE.match(lines[start])
    if not header or not header[3].startswith(("scf.for ", "scf.while ")):
        return False
    init = re.findall(r"(%[\w.$-]+)\s*=\s*(%[\w.$-]+(?:#\d+)?)", header[3].partition("(")[2])
    slots = [i for i, (_, value) in enumerate(init) if value == (initial or src)]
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
    if not body_start <= point < end:
        return False
    if any(src in SSA_TOKEN_RE.findall(line) for line in lines[start + 1:]):
        return False
    if not _initial_views_expire(lines, start_src, start, src):
        return False
    call = re.search(r"func.call @[^(]+\(([^)]*)\)", lines[point])
    args = SSA_TOKEN_RE.findall(call[1]) if call else []
    printed_dst = dst.partition("@")[0]
    if args.count(carried) != 1 or args.count(printed_dst) != 1:
        return False
    if not _independent_guards(body, carried, printed_dst):
        return _conditional_update(body, point - body_start, start_dst - body_start, slot, carried, printed_dst,
                                   len(init))
    if "@" in dst and any(printed_dst in SSA_TOKEN_RE.findall(line) for line in lines[body_start:start_dst]):
        return False
    yields = [line for line in body if line.startswith("scf.yield ")]
    if len(yields) != 1:
        return False
    yielded = SSA_TOKEN_RE.findall(yields[0].partition(":")[0])
    if len(yielded) != len(init) or yielded[slot] != printed_dst or yielded.count(printed_dst) != 1:
        return False
    if any(carried in SSA_TOKEN_RE.findall(line) for line in lines[point + 1:end]):
        return False
    if any(any(view in line for view in _VIEWS) and carried in SSA_TOKEN_RE.findall(line) for line in body):
        return False
    if any(any(view in line for view in _VIEWS) and printed_dst in SSA_TOKEN_RE.findall(line) for line in body):
        return False
    if any(point < use < end for use in uses[src]) or uses[dst] != [point, body_start + body.index(yields[0])]:
        return False
    return True


def _forwarded_updates(lines, loops, allocations, uses, src, updates):
    """Require a linear chain of while results, with a proven recurrence at every hop."""
    previous, last = src, allocations[src][0]
    for point, dst in sorted(updates):
        enclosing = [(a, b) for a, b in loops if last < a < point < b]
        if len(enclosing) != 1:
            return False
        start, end = enclosing[0]
        header = DEFINITION_RE.match(lines[start])
        if not header or not header[2] or not header[3].startswith("scf.while "):
            return False
        values = re.findall(r"%[\w.$-]+\s*=\s*(%[\w.$-]+(?:#\d+)?)", header[3].partition("(")[2])
        if previous != src and [i for i in range(last + 1, len(lines)) if previous in SSA_TOKEN_RE.findall(lines[i])
                                ] != [start]:
            return False
        if not _is_direct_loop_alias(lines, loops, allocations, uses, point, src, dst, initial=previous):
            return False
        previous = f"{header[1]}#{values.index(previous)}"
        last = end
    return True


def _nested_forward(lines, loops, allocations, uses, point, src, dst):
    """Prove outer init -> inner init -> VF -> inner yield -> outer yield."""
    definition = allocations[src][0]
    bounds = sorted((a, b) for a, b in loops if definition < a < point < b)
    if len(bounds) != 2:
        return False
    (outer, end), (inner, stop) = bounds
    if not inner < allocations[dst][0] < point < stop < end:
        return False
    token = src.partition("@")[0]
    if not _initial_views_expire(lines, definition, outer, token):
        return False
    for start, last, next_use, yielded in ((outer, end, inner, end - 1), (inner, stop, point, stop - 1)):
        header = DEFINITION_RE.match(lines[start])
        if not header or not header[3].startswith("scf.for ") or not lines[yielded].startswith("scf.yield "):
            return False
        init = re.findall(r"(%[\w.$-]+)\s*=\s*(%[\w.$-]+(?:#\d+)?)", header[3].partition("(")[2])
        values = SSA_TOKEN_RE.findall(lines[yielded].partition(":")[0])
        slots = [i for i, (_, v) in enumerate(init) if v == token]
        if len(slots) != 1 or len(values) != len(init) or len(init) != int(header[2] or 1):
            return False
        slot, = slots
        carried = init[slot][0]
        if any(token in SSA_TOKEN_RE.findall(line) for line in lines[start + 1:last]):
            return False
        if [i for i in range(start + 1, last) if carried in SSA_TOKEN_RE.findall(lines[i])] != [next_use]:
            return False
        if start == outer:
            forwarded = values[slot]
            if values.count(forwarded) != 1 or any(token in SSA_TOKEN_RE.findall(line) for line in lines[end + 1:]):
                return False
        else:
            result = header[1] + (f"#{slot}" if header[2] else "")
            if forwarded != result or values[slot] != dst.partition("@")[0]:
                return False
            if any(result in SSA_TOKEN_RE.findall(line) for line in lines[stop + 1:end - 1]):
                return False
        token = carried
    return uses[dst] == [point, stop - 1] and not any(point < i < end - 1 for i in uses[src])


def _branch_accumulator(lines, loops, allocations, src, updates):
    """Prove that each path through a scalar-result loop returns its updated slot or the input."""
    first = min(point for point, _ in updates)
    last = max(point for point, _ in updates)
    bounds = [(a, b) for a, b in loops if allocations[src][0] < a < first <= last < b]
    if len(bounds) != 1 or "@" in src:
        return False
    start, stop = bounds[0]
    if not _initial_views_expire(lines, allocations[src][0], start, src):
        return False
    if any(src in SSA_TOKEN_RE.findall(line) for line in lines[start + 1:]):
        return False
    pending = dict(updates)
    if len(pending) != len(updates):
        return False
    # Parse the structured tail only. Each block must end in a direct
    # yield, with no other uses of the carried argument or a branch result.
    ends, branches, stack = {}, {}, []
    for i in range(start, stop + 1):
        if lines[i].startswith("}"):
            if not stack:
                return False
            parent = stack.pop()
            if lines[i] == "} else {":
                branches[parent] = i
                stack.append(parent)
                continue
            ends[parent] = i
        if lines[i].endswith("{"):
            stack.append(i)

    def prove(begin, end, carried):
        if begin >= end or not lines[end - 1].startswith("scf.yield "):
            return False
        tokens = SSA_TOKEN_RE.findall(lines[end - 1].partition(":")[0])
        if len(tokens) != 1:
            return False
        result, = tokens
        if result == carried:
            return not any(carried in SSA_TOKEN_RE.findall(l) for l in lines[begin:end - 1])
        point = end - 2
        if point in pending:
            name = pending.pop(point)
            if (allocations[name][0] != point - 1 or name.partition("@")[0] != result or not begin <= point - 1
                    or SSA_TOKEN_RE.findall(lines[point]).count(carried) != 1):
                return False
            return not any(carried in SSA_TOKEN_RE.findall(l) for l in lines[begin:point])
        opening = next((i for i, j in ends.items() if j == point and i >= begin), None)
        if opening is None or any(carried in SSA_TOKEN_RE.findall(l) for l in lines[begin:opening]):
            return False
        header = DEFINITION_RE.match(lines[opening])
        if not header or header[1] != result or header[2]:
            return False
        if header[3].startswith("scf.if ") and opening in branches:
            mid = branches[opening]
            return (carried not in SSA_TOKEN_RE.findall(header[3]) and prove(opening + 1, mid, carried)
                    and prove(mid + 1, point, carried))
        nested = loop_arg(opening, carried)
        return bool(nested and prove(opening + 1, point, nested))

    def loop_arg(i, initial):
        match = re.search(r"scf\.for .*iter_args\((%[\w.$-]+) = (%[\w.$-]+)\)", lines[i])
        return match[1] if match and match[2] == initial else None

    arg = loop_arg(start, src)
    return bool(arg and not stack and prove(start + 1, stop, arg) and not pending)


@dataclass
class Access:
    definition: int
    loop: tuple = ()
    coupled: str = ""
    marked: bool = False
    protected: bool = False
    dma: set = field(default_factory=set)
    vf: list = field(default_factory=list)
    uses: set = field(default_factory=set)
    pipeline_alias: str | None = None
    preload_local: bool = False
    after_exchange: bool = False
    vf_targets: set = field(default_factory=set)


@dataclass
class _SlotChoice:
    """A single-result CV selector. Both arms must resolve to known storage."""
    result: str
    start: int
    arms: list = field(default_factory=list)
    split: int | None = None


class _LoopResults(dict):
    """Result roots initialized by a loop's iteration arguments."""

    def __init__(self, results):
        super().__init__(results)
        self.arguments = {}
        self.feedback = {}


def _function_entries(function, scope_alignment, vf_pairs, *, cv_slots=False, split_pipeline=False):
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
    exclusive = []
    local_arms = {}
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
            if isinstance(region, _SlotChoice) and line.startswith("} else {"):
                region.split = index
            elif isinstance(region, _SlotChoice) and not line.endswith("{"):
                if len(region.arms) == 2 and all(region.arms):
                    roots = region.arms[0] | region.arms[1]
                    # Allocations created inside mutually exclusive branches
                    # are not pre-existing, simultaneously resident slots.
                    if len(roots) == 1:
                        aliases[region.result] = next(iter(roots))
                    else:
                        selected[region.result] = roots
                        if cv_slots and all(access[k].definition < region.start for k in roots):
                            slot_sets.append(roots)
                            unique_storage.update(roots)
                    if region.split and all(len(arm) == 1 for arm in region.arms):
                        left, right = (next(iter(arm)) for arm in region.arms)
                        if region.start < access[left].definition < region.split < access[right].definition < index:
                            # A value yielded by mutually exclusive local allocations
                            # remains live through every consumer of the result.
                            exclusive.append((left, right))
                        elif (cv_slots and access[right].coupled and access[right].definition < region.start
                              and region.start < access[left].definition < region.split and not access[left].coupled):
                            local_arms[region.result] = (left, right, index)
            elif region is not None and not line.endswith("{"):
                for result, root in region.items():
                    if root is not None:
                        aliases[result] = root
        if line.endswith("{"):
            scopes.append((aliases.copy(), selected.copy()))
            if (definition and not definition[2] and (cv_slots or "-> (memref<" in op)
                    and re.match(r"scf\.if [^ ]+ -> \((?:tensor|memref)<.*>\) \{$", op)):
                region = _SlotChoice(value, index)
            elif definition and op.startswith(("scf.if ", "scf.while ", "scf.for ")):
                count = int(definition[2] or 1)
                region = {value if count == 1 else f"{value}#{i}": None for i in range(count)}
                if op.startswith(("scf.while ", "scf.for ")):
                    region = _LoopResults(region)
                    init = re.findall(r"(%[\w.$-]+)\s*=\s*(%[\w.$-]+(?:#\d+)?)", op.partition("(")[2])
                    if len(init) == count:
                        for result, (arg, initial) in zip(region, init):
                            if initial in aliases:
                                region[result] = aliases[arg] = aliases[initial]
                                region.arguments[result] = arg
            regions.append(region)
        if regions and regions[-1]:
            current = regions[-1]
            if isinstance(current, _SlotChoice):
                if op.startswith("scf.yield ") and len(operands) == 1:
                    src = operands[0]
                    current.arms.append({aliases[src]} if src in aliases else selected.get(src))
            elif line.startswith("^bb"):
                args = re.findall(r"(%[\w.$-]+)\s*:", line)
                for arg, root in zip(args, current.values()):
                    if root is not None:
                        aliases[arg] = root
            elif op.startswith("scf.yield ") and len(operands) == len(current):
                for result, operand in zip(current, operands):
                    # Selecting a TCB update or the previous loop state is
                    # feedback, not a pair of interchangeable rotating slots.
                    choice = selected.get(operand)
                    initial = current[result]
                    if (cv_slots and isinstance(current, _LoopResults) and choice and len(choice) == 2
                            and initial in choice
                            and current.arguments.get(result) in current.feedback.get(operand, ())
                            and not access[initial].coupled and any(access[k].coupled for k in choice)
                            and any(start < index and access[initial].definition < start for start, _ in open_loops)):
                        slot_sets = [group for group in slot_sets if group is not choice]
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
            element_bits = int(re.search(r"\d+", dtype)[0])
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
                if regions and isinstance(regions[-1], _LoopResults):
                    regions[-1].feedback[value] = operands[1:]
                slot_sets.append(roots)
                for root in roots:
                    uses[root].append(index)
                    unique_storage.add(root)
        elif cv_slots and definition and op.startswith("bufferization.to_tensor ") and operands:
            # TTAdapter yields tensors while the corresponding HIVM branch
            # yields memrefs. Carry only the storage lineage, never a new alloc.
            src = operands[0]
            if src in aliases or src in selected:
                selected[value] = {aliases[src]} if src in aliases else selected[src]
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
                access[aliases[operands[0]]].protected = True
            if operands and operands[0] in aliases and (mark := _MULTIBUFFER.search(op)):
                original = aliases[operands[0]]
                count = int(mark[1])
                if count not in range(1, 129) or (original in copies and count != copies[original]):
                    raise UnsupportedModelError(f"invalid or conflicting multibuffer count for {original}")
                copies[original] = count
                access[original].marked = True
                if re.search(r"\bhivm\.preload_local_buffer\s*=\s*1\s*:\s*i\d+", op):
                    access[original].preload_local = True
        else:
            call = re.match(r"(?:func\.)?call @([^(]+)\(([^)]*)\)", op)
            if call and "hivm.vector_function" in op:
                args = SSA_TOKEN_RE.findall(call[2])
                roots = [aliases.get(v) for v in args]
                for pos, arg in enumerate(args):
                    if arg not in local_arms or arg in aliases or args.count(arg) != 1:
                        continue
                    local, tcb, end = local_arms[arg]
                    # A single consumer of an if-result can reuse the
                    # local arm for its output. The TCB remains allocated
                    # independently, even when the other branch is taken.
                    if (selected.get(arg) == {local, tcb} and index > end
                            and not any(arg in SSA_TOKEN_RE.findall(l) for l in lines[end + 1:index])
                            and not access[local].dma and not access[local].marked):
                        roots[pos] = local
                        for root in roots:
                            if root and access[root].definition > end and access[root].dma == {"load"}:
                                access[root].after_exchange = True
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
                            access[roots[src]].vf_targets.add((index, roots[dst]))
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
                        facts.protected = True
                        unsafe.add(root)
                        unique_storage.add(root)

    # PlanMemory merges eligible gen/kill storage before expanding the maximum
    # marked multiplicity of each group. Avoid aliasing competing pipeline copies.
    groups = {}
    for left, right in exclusive:
        if (left not in unique_storage and right not in unique_storage and not access[left].coupled
                and not access[right].coupled and allocations[left][1:] == allocations[right][1:]
                and copies.get(left, 1) == copies.get(right, 1) == 1):
            groups[left] = groups[right] = left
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
    if not cv_slots:
        by_src = defaultdict(list)
        for point, src, dst in candidates:
            if (uses[dst] and point == min(uses[dst]) and point + 1 < len(lines)
                    and lines[point + 1].startswith("scf.yield ")):
                by_src[src].append((point, dst))
        for src, updates in by_src.items():
            family = {src, *(dst for _, dst in updates)}
            if len(updates) < 2 or len(family) != len(updates) + 1:
                continue
            if (any(k in groups or k in unique_storage or access[k].coupled or access[k].dma or copies.get(k, 1) != 1
                    or allocations[k][1:] != allocations[src][1:]
                    for k in family) or any((a in family or b in family) and not {a, b} <= family for a, b in joins)):
                continue
            if _branch_accumulator(lines, loops, allocations, src, updates):
                groups.update(dict.fromkeys(family, src))
    # Successive pipelined loops can forward a single accumulator. Do not
    # match each join independently or carry the alias into a static layout.
    if cv_slots and split_pipeline:
        by_src = defaultdict(list)
        writers = defaultdict(set)
        for point, src, dst in candidates:
            if (src, dst) in joins and (dst, src) in joins:
                by_src[src].append((point, dst))
                writers[point].add(dst)
        for src, updates in by_src.items():
            # Coupled recurrences in the same VF need a joint proof of
            # update order. Never alias their outputs independently.
            if any(len(writers[point]) != 1 for point, _ in updates):
                continue
            family = {src, *(dst for _, dst in updates)}
            if len(updates) < 2 or len(family) != len(updates) + 1:
                continue
            if (any(k in groups or k in unique_storage or access[k].coupled or access[k].dma or copies.get(k, 1) != 1
                    or allocations[k][1:] != allocations[src][1:]
                    for k in family) or any((a in family or b in family) and (src not in (a, b) or not {a, b} <= family)
                                            for a, b in joins)):
                continue
            if _forwarded_updates(lines, loops, allocations, uses, src, updates):
                for name in family:
                    access[name].pipeline_alias = src
                unique_storage.update(family)
    # A direct loop init / yield join represents the same carried storage.
    # Keep ordinary VF candidates subject to their existing loop guard.
    for point, src, dst in candidates:
        if (src in groups or dst in groups or src in unique_storage or dst in unique_storage
                or allocations[src][1] != allocations[dst][1] or copies.get(dst, 1) != 1):
            continue
        if (src, dst) not in joins or any((src in join or dst in join) and set(join) != {src, dst} for join in joins):
            continue
        if (cv_slots and copies.get(src, 1) == 1 and not access[src].coupled and not access[dst].coupled
                and not access[src].protected and not access[dst].protected
                and _nested_forward(lines, loops, allocations, uses, point, src, dst)):
            alignment = math.lcm(allocations[src][2], allocations[dst][2])
            for name in (src, dst):
                allocations[name] = (*allocations[name][:2], alignment)
                groups[name] = src
            continue
        # Conditional pipeline updates can share their carried slot only
        # while the pipelined schedule survives. Keep the original entries
        # separate for a projection to a different loop structure.
        same_alignment = allocations[src][2] == allocations[dst][2]
        if "@" in dst and not same_alignment and (dst, src) in joins:
            continue
        final_store = (not cv_slots and access[src].dma == {"store"} and not access[dst].dma and access[src].marked
                       and not access[src].protected and not access[dst].protected and not access[src].coupled
                       and not access[dst].coupled)
        if same_alignment and not final_store and (not cv_slots or (dst, src) not in joins or copies.get(src, 1) != 1):
            continue
        if not _is_direct_loop_alias(lines, loops, allocations, uses, point, src, dst):
            continue
        if same_alignment and not final_store:
            access[src].pipeline_alias = access[dst].pipeline_alias = src
            unique_storage.update((src, dst))
            continue
        alignment = math.lcm(allocations[src][2], allocations[dst][2])
        for name in (src, dst):
            allocations[name] = (*allocations[name][:2], alignment)
            groups[name] = src
    # Only an output of the immediately preceding proven gen/kill link
    # can extend a VF chain. SCF aliases and rotating banks never qualify.
    tails = {}
    for point, src, dst in candidates:
        # A VF gen/kill edge does not serialize the GM load and store
        # queues. Leave these banks distinct for the pressure planner.
        if access[src].dma == {"load"} and access[dst].dma == {"store"}:
            continue
        if (src in unique_storage or dst in unique_storage or (src in groups and src not in tails) or dst in groups
                or allocations[src][1] != allocations[dst][1] or max(uses[src]) != point or min(uses[dst]) != point
                or min(uses[src]) == point or copies.get(src, 1) > 1 and copies.get(dst, 1) > 1):
            continue
        if any(allocations[src][0] < start <= point <= end for start, end in loops):
            continue
        chain = tails.get(src, (src, )) + (dst, )
        if len(chain) > 2:
            if (any(
                    copies.get(k, 1) != 1 or access[k].dma or access[k].coupled or access[k].marked
                    or allocations[k][2] != allocations[src][2] for k in chain)
                    or any(not lines[i].startswith("func.call ") or "hivm.vector_function" not in lines[i]
                           for i in uses[src])):
                continue
        # Gen/kill can share one block with a common alignment, provided
        # the last read and first write are the proven in-place VF pair.
        alignment = math.lcm(allocations[src][2], allocations[dst][2])
        for name in (src, dst):
            allocations[name] = (*allocations[name][:2], alignment)
            groups[name] = chain[0]
        tails[dst] = chain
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
