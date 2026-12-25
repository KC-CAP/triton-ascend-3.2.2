"""Absolute A5 UB projections. Each distinct mixed CV schedule shares one TTAdapter across backend settings."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from . import preplan, subblock
from .adapter import AdapterModel, _SHAPE, cv_key
from .memory_planner import plan_lite
from .model_types import LifeInterval, MemoryEntry, UnsupportedModelError
from .parameters import AUTO, DYNAMIC, MODE, OUTER, PRELOAD, SLOTS, STAGES, VF


@dataclass(frozen=True)
class Forecast:
    peak: int | None
    reason: str
    source: int | None = None
    trace: tuple = ()
    binding: str = "unknown"


def _key(options):
    mode = dict(options.get(MODE) or ())
    enabled = options.get(AUTO) is not False and options.get(STAGES) != 1
    ub = mode.get("ub", 2 if enabled else 1)
    return cv_key(options), ub, options.get(PRELOAD) is not False, options.get(VF) or "max-parallel"


def _location(line, locations):
    token = re.search(r'\bloc\((#[\w.$-]+|"[^"]+":\d+:\d+)\)', line)
    if not token:
        return None
    return locations.get(token[1]) if token[1].startswith("#") else token[1]


def _locations(ir):
    return dict(re.findall(r'^(#[\w.$-]+)\s*=\s*loc\(("[^"]+":\d+:\d+)\)', ir, re.M))


def _functions(ir):
    return [
        body for body in preplan._FUNCTION.split(ir)[1:]
        if not re.search(r"hivm.backup_function|#hacc.function_kind<HOST>",
                         body.partition("\n")[0])
    ]


def _layout_names(ir):
    # External declarations (e.g. indirect stores) recur in every
    # lowering, but have no body and cannot own the storage graph.
    return {fn.partition("(")[0] for fn in _functions(ir) if fn.partition("\n")[0].rstrip().endswith("{")}


def _family_key(entries, group):
    geometry = {(entry.size_bytes, entry.alignment_bytes) for entry in entries if entry.entry_id in group}
    if len(geometry) == 1:
        return len(group), next(iter(geometry))[0]
    return None


def _vector_groups(groups, access):
    # A cross-core bank may also be selected by arith.select / scf.if.
    # It is already accounted for by its TCB id on both AIC and AIV.
    result = []
    for group in groups:
        tagged = [access[name].coupled for name in group if access[name].coupled]
        if not tagged:
            result.append(group)
        elif len(tagged) != len(group) or len(set(tagged)) != len(group):
            raise UnsupportedModelError("alternate_cross_mapping")
    return result


class _Front:
    """Use TTAdapter for lineage only. Its tensors never enter the UB sum."""

    def __init__(self, ir, alignment):
        model = AdapterModel(ir)
        self.buffers = model.buffers
        self.mixed = (model._mixed or "hivm.tightly_coupled_buffer" in ir
                      or bool(re.search(r'\bmix_mode\s*=\s*"mix"|\blinalg\.(?:batch_)?matmul_transpose_[ab]\b', ir)))
        self.coupled = set(re.findall(r"#hivm\.tightly_coupled_buffer<(\d+)>", ir))
        self.locations = defaultdict(list)
        self.load_shapes = {}
        lines, locs = ir.splitlines(), _locations(ir)
        for obj in model.buffers or ():
            if obj.load and obj.op == "memref.alloc":
                shape = _SHAPE.search(lines[obj.start])
                if shape and "?" not in shape[1]:
                    self.load_shapes[obj.start] = tuple(map(int, shape[1][:-1].split("x")))
            loc = _location(lines[obj.start], locs)
            if loc:
                self.locations[loc].append(obj)
        self.selects = Counter()
        self.physical = Counter()
        if "arith.select" in ir or "scf.if" in ir:
            for fn in _functions(ir):
                try:
                    entries, access, groups = preplan._function_entries(fn, alignment, {}, cv_slots=True)
                    groups = _vector_groups(groups, access)
                except UnsupportedModelError:
                    continue
                self.selects.update(_family_key(entries, g) for g in groups)
                offset = ir.count("\n", 0, ir.index(fn))
                sizes = {obj.start: obj.size for obj in self.buffers or ()}
                for group in groups:
                    physical = {sizes.get(offset + access[k].definition) for k in group}
                    if len(physical) == 1 and None not in physical:
                        self.physical[(len(group), physical.pop())] += 1


def opposite_options(source):
    """Validate a legacy single-layout replay manifest only."""
    options = {k: source[k] for k in (STAGES, AUTO, MODE, PRELOAD, VF) if source.get(k) is not None}
    if source.get(DYNAMIC):
        return {**options, DYNAMIC: False}
    return {**options, DYNAMIC: True, **dict(zip(SLOTS, (2, 2, 1))), OUTER: False}


@dataclass(frozen=True)
class _Bank:
    axis: int
    size: int
    alignment: int
    coupled: str
    location: str | None
    copies: int
    logical: int


def _new_banks(ir, function, alignment, front):
    """Extract explicit vector-side storage only. Never sum both halves of a mixed kernel."""
    if not front.buffers:
        raise UnsupportedModelError("alternate_dynamic_geometry")
    definitions = {obj.start: obj for obj in front.buffers if obj.staged or obj.op in ("memref.alloc", "memref.alloca")}
    lines, locations = ir.splitlines(), _locations(ir)
    matches = list(preplan._FUNCTION.finditer(ir))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(ir)
        body = ir[match.end():end]
        if body.partition("(")[0] != function:
            continue
        offset = ir.count("\n", 0, match.end())
        entries, access, groups = preplan._function_entries(body, alignment, {}, cv_slots=True)
        groups = _vector_groups(groups, access)
        geometry = {entry.entry_id: entry for entry in entries}
        consumed = set()
        families = [(1, sorted(g)) for g in sorted(groups, key=lambda g: min(g))]
        families.extend((2, [name]) for name, facts in access.items() if facts.coupled)
        # A single slot has no arith.select. Keep those plain UB allocations
        # separate from both the select families and the coupled buffers.
        grouped = {name for _, names in families for name in names}
        families.extend((0, [name]) for name in access if name not in grouped)
        for axis, names in families:
            starts = [offset + access[name].definition for name in names]
            if not any(i in definitions for i in starts):
                continue
            if (not all(i in definitions for i in starts) or consumed.intersection(names)
                    or axis == 1 and len(names) not in (2, 3)):
                raise UnsupportedModelError("alternate_slot_mapping")
            consumed.update(names)
            sizes = {definitions[i].size for i in starts}
            aligns = {geometry[name].alignment_bytes for name in names}
            origins = {_location(lines[i], locations) for i in starts} - {None}
            if len(sizes) != 1 or len(aligns) != 1 or len(origins) > 1:
                raise UnsupportedModelError("alternate_slot_geometry")
            logical = {geometry[name].size_bytes for name in names}
            if len(logical) != 1:
                raise UnsupportedModelError("alternate_slot_geometry")
            yield _Bank(axis, sizes.pop(), aligns.pop(), access[names[0]].coupled, next(iter(origins), None),
                        len(names), logical.pop())
        if any(offset + facts.definition in definitions and k not in consumed for k, facts in access.items()):
            raise UnsupportedModelError("alternate_unmapped_bank")


class _Layout:
    """A candidate's actual TTAdapter. One record per observed storage family."""

    def __init__(self, ir, active, names, alignment, front=None):
        common = _layout_names(ir) & names
        if len(common) != 1:
            raise UnsupportedModelError("alternate_function_mismatch")
        self.name = common.pop()
        self.front = front or _Front(ir, alignment)
        if not self.front.mixed:
            raise UnsupportedModelError("alternate_not_mixed")
        if not active and ("hivm.tightly_coupled_buffer" in ir or "ssbuffer.if" in ir):
            raise UnsupportedModelError("alternate_static_mapping")
        banks = list(_new_banks(ir, self.name, alignment, self.front)) if active else []
        self.vector = [b for b in banks if b.axis == 1]
        self.plain = [b for b in banks if not b.axis]
        self.cross = {b.coupled: b for b in banks if b.axis == 2}
        if len(self.cross) != sum(b.axis == 2 for b in banks):
            raise UnsupportedModelError("alternate_cross_mapping")


def _live_bytes(objects, *, exclude_largest=False):
    """Peak co-live TTAdapter scratch. Intervals include the consuming operation."""
    live = Counter()
    events = defaultdict(list)
    for obj in objects:
        events[obj.start].append((obj.size, 1))
        events[obj.end + 1].append((obj.size, -1))
    total = peak = 0
    for line in sorted(events):
        for size, sign in events[line]:
            live[size] += sign
            total += sign * size
            if not live[size]:
                del live[size]
        peak = max(peak, total - (max(live, default=0) if exclude_largest else 0))
    return peak


def _uniform_vector_slots(scope, before, after=None):
    """Check a complete, uniform slot change even if only some AIV tiles split."""
    if not before or not before.vector or before.plain or scope.ambiguous_groups:
        return None
    if (len(scope.groups) != len(before.vector) or sum(map(len, scope.groups)) != len(scope.banks)
            or scope.banks & scope.cross
            or any(e.alias_group or e.fixed_count != 1 for e in scope.entries if e.entry_id in scope.banks)):
        return None
    # Each logical shape must have one possible split size. Consume the
    # largest logical shapes first: no smaller bank can supply a larger tile.
    sizes = {}
    observed = Counter(_family_key(scope.entries, g) for g in scope.groups)
    for bank in sorted(before.vector, key=lambda b: -b.logical):
        # The front rounds sub-alignment tensors up; the allocation graph
        # keeps their raw size until placement. Such a bank cannot shrink.
        if bank.size > bank.logical and bank.size != scope.alignment:
            return None
        if sizes.setdefault(bank.logical, bank.size) != bank.size:
            return None
        key = (bank.copies, bank.logical)
        if not observed[key] and bank.size < bank.logical:
            key = (bank.copies, bank.size)
        if not observed[key]:
            return None
        observed[key] -= 1
    if after is None:
        return 1
    # No per-bank identity is inferred. Permutations of equal shapes must
    # produce exactly the same physical footprint and copy count.
    target = after.vector + after.plain
    counts = {b.copies for b in target}
    if (len(counts) != 1 or Counter((b.logical, b.size) for b in before.vector) != Counter(
        (b.logical, b.size) for b in target)):
        return None
    return counts.pop()


class _Schedule:
    """Project observed banks into one baseline HIVM function, not requested counts."""

    def __init__(self, scope, before, after, active, paired=False):
        self.replaced = set()
        self.extra = []
        self.single = set()
        self.static_loads = set()
        self.resized = {}
        self.scratch = {}
        self.vf_reserve = None
        self.static_prefetch = 0
        self.static_stores = set()
        self.binding = "unknown"
        self.tile_sizes = {}
        vector = not scope.name.endswith("_mix_aic")
        if paired and before and before.cross:
            self._validate_cross(scope, before.cross)
            if vector and after.front.buffers:
                buffers = after.front.buffers
                if not active:
                    self._static_transfers(scope, before, after.front)
                if (scope.outlined_vf and not scope.unresolved_vf and not scope.hidden
                        and not any(e.alias_group for e in scope.entries)
                        and any(o.pointwise and o.vector_only and o.users for o in buffers)):
                    # Advisory estimate for a changed partition. Never subtract
                    # any baseline VF outputs. Budget live vector fan-out that
                    # may need to be materialized across new VF boundaries.
                    self.vf_reserve = _live_bytes(
                        o for o in buffers
                        if o.pointwise and o.vector_only and o.users > 1 and not o.store and not o.staged)
            elif not vector and all(e.entry_id in scope.cross for e in scope.entries):
                # Cube-side vector broadcasts into L1 do not own extra UB.
                self.vf_reserve = 0
        if not active:
            if scope.banks != set(scope.selects) and not (paired and vector and _uniform_vector_slots(scope, before)):
                raise UnsupportedModelError("alternate_static_mapping")
            for group in scope.groups:
                self.replaced.update(group - {min(group)})
                self.single.add(min(group))
            self.single.update(scope.cross)
            for name in self.single:
                matches = after.front.locations.get(scope.locations[name], ())
                if len(matches) > 1:
                    raise UnsupportedModelError("alternate_lineage_conflict")
                if matches and matches[0].load:
                    self.static_loads.add(name)
            if any(e.alias_group for e in scope.entries if e.entry_id in self.single):
                raise UnsupportedModelError("alternate_alias")
            return

        if before is None:
            # Only count each explicit TCB allocation once. A select family
            # already represents all of its materialized slots.
            if scope.banks or not (after.cross or after.vector):
                raise UnsupportedModelError("alternate_slot_mapping")
            banks = list(after.cross.values())
            if vector:
                banks += after.vector + after.plain
            for bank in banks:
                matched = [
                    e for e in scope.entries if (bank.coupled and scope.access[e.entry_id].coupled == bank.coupled) or (
                        bank.location and scope.locations[e.entry_id] == bank.location)
                ]
                if matched:
                    if (len(matched) != 1 or matched[0].size_bytes != bank.size or matched[0].alias_group
                            or matched[0].entry_id in self.replaced):
                        raise UnsupportedModelError("alternate_lineage_conflict")
                    self.replaced.add(matched[0].entry_id)
                self.extra.append(bank)
            if any(f.coupled and k not in self.replaced for k, f in scope.access.items()):
                raise UnsupportedModelError("alternate_cross_mapping")
            return

        if before.name != after.name:
            raise UnsupportedModelError("alternate_function_mismatch")
        if vector:
            self._vector(scope, before, after, paired)
        self._cross(scope, before, after)

    def _static_transfers(self, scope, before, front):
        buffers = front.buffers
        # A static matmul has no TCB ids. Only collapse a rotating exchange
        # family if the observed groups cover all ids and each logical result
        # has a distinct, non-overlapping producer with matching geometry.
        products = [o for o in buffers if o.op in ("linalg.matmul", "linalg.batch_matmul")]
        if not products:
            return
        overlap = _live_bytes(products, exclude_largest=True)
        self.scratch["concurrent_products"] = overlap
        groups = scope.cross_groups
        if (not overlap and len(set(o.size for o in products)) == len(products)
                and Counter(k for g in groups for k in g) == Counter(scope.cross)):
            sizes = [{before.cross[scope.access[k].coupled].logical for k in g} for g in groups]
            if (all(len(sz) == 1 and _family_key(scope.entries, g) for sz, g in zip(sizes, groups))
                    and Counter(next(iter(sz)) for sz in sizes) == Counter(o.size for o in products)):
                for group in groups:
                    self.replaced.update(group - {min(group)})

        # Unsplit TTAdapter tensors use the logical shape. The baseline
        # maps logical to physical AIV tiles. Do not assume a fixed split.
        scales = {
            divmod(before.cross[scope.access[e.entry_id].coupled].logical, e.size_bytes)
            for e in scope.entries
            if e.entry_id in scope.cross
        }
        loads = {e.size_bytes for e in scope.entries if "load" in scope.access[e.entry_id].dma}
        pending = [
            o for o in buffers if o.unplaced and o.load and not o.cube_read and o.dma_start is not None
            and not o.unscoped_dma and o.size not in loads
        ]
        if len(scales) == 1 and next(iter(scales))[1] == 0:
            scale, _ = scales.pop()
            stores = {o.size for o in buffers if o.store}
            for e in scope.entries:
                facts = scope.access[e.entry_id]
                if facts.loop and "store" in facts.dma and e.size_bytes * scale in stores:
                    self.static_stores.add(e.entry_id)
            if scale > 1:
                pending = self._unmatched_loads(scope, pending, front.load_shapes, scale)
        # Reserve the largest loop-local GM load crossing a vector operation.
        # Direct Cube inputs can bypass UB. Existing DMA tiles are budgeted
        # independently, so never reserve an identical load twice.
        self.static_prefetch = max((o.size for o in pending), default=0)

    @staticmethod
    def _unmatched_loads(scope, pending, shapes, scale):
        # A logical transfer split across AIVs already has a physical UB
        # reservation. Require a unique split axis and matching multiplicity.
        peers = defaultdict(list)
        signatures = {}
        for entry in scope.entries:
            key = entry.entry_id
            facts = scope.access[key]
            shape = scope.shapes.get(key, ())
            if not facts.loop or facts.dma != {"load"} or len(shape) != 2 or entry.alias_group:
                continue
            rows, cols = shape
            signatures[key] = (shape, facts.marked, entry.fixed_count)
            for logical in ((rows * scale, cols), (rows, cols * scale)):
                peers[entry.size_bytes * scale, logical].append(key)

        def geometry(obj):
            return obj.size, shapes.get(obj.start)

        counts = Counter(map(geometry, pending))
        matches = Counter(k for g in counts for k in peers[g])
        covered = {
            g
            for g, n in counts.items()
            if len(peers[g]) == n and len({signatures[k]
                                           for k in peers[g]}) == 1 and all(matches[k] == 1 for k in peers[g])
        }
        return [o for o in pending if geometry(o) not in covered]

    def _vector(self, scope, before, after, paired):
        # Use geometry multisets, not temporary SSA names. AIV splitting
        # sometimes reverts. Compare both projected and original geometry.
        families = [_family_key(scope.entries, group) for group in scope.groups]
        if None in families:
            raise UnsupportedModelError("vector_slot_mapping")
        observed = Counter((size, count) for count, size in families)
        for attr in ("size", "logical"):
            if observed == Counter((getattr(b, attr), b.copies) for b in before.vector):
                break
        else:
            target = _uniform_vector_slots(scope, before, after) if paired else None
            if target is not None:
                for group in scope.groups:
                    if len(group) != target:
                        self.replaced.update(group - {min(group)})
                        self.resized[min(group)] = (target, group)
                return
            raise UnsupportedModelError("vector_slot_mapping")

        def geometry(layout):
            return Counter((getattr(b, attr), b.copies) for b in layout.vector + layout.plain)

        old, new = geometry(before), geometry(after)
        if old == new:
            return
        if set(scope.selects) != scope.banks:
            raise UnsupportedModelError("vector_slot_mapping")
        # A chain may collapse to a singleton. If the baseline itself had
        # no chain we cannot identify its backing store by size alone.
        removed, added = old - new, new - old
        if sum(removed.values()) != sum(added.values()):
            raise UnsupportedModelError("vector_slot_mapping")
        for (size, copies), n in removed.items():
            targets = [count for (sz, count), num in added.items() if sz == size and num == n]
            groups = [g for g in scope.groups if _family_key(scope.entries, g) == (copies, size)]
            if len(targets) != 1 or len(groups) != n:
                raise UnsupportedModelError("vector_slot_mapping")
            del added[(size, targets[0])]
            for g in groups:
                self.replaced.update(g - {min(g)})
                self.resized[min(g)] = (targets[0], g)

    @staticmethod
    def _validate_cross(scope, prior):
        ids = {scope.access[e.entry_id].coupled: e for e in scope.entries if e.entry_id in scope.cross}
        if (set(ids) != set(prior) or len(ids) != len(scope.cross)
                or any(f.coupled and name not in scope.cross for name, f in scope.access.items())):
            raise UnsupportedModelError("alternate_cross_mapping")
        for key, bank in prior.items():
            entry = ids[key]
            if (entry.size_bytes not in (bank.size, bank.logical) or entry.fixed_count != 1 or entry.alias_group):
                raise UnsupportedModelError("cross_slot_multiplicity")
        return ids

    def _cross(self, scope, before, after):
        # Cross-core IDs are allocated on both halves of the mixed kernel.
        # Use the original ID to infer the physical geometry for new IDs.
        prior, current = before.cross, after.cross
        ids = self._validate_cross(scope, prior)
        shapes = {}
        for key, bank in prior.items():
            entry = ids[key]
            if key in current and current[key].logical != bank.logical:
                raise UnsupportedModelError("alternate_lineage_conflict")
            shapes.setdefault(bank.logical, set()).add((entry.size_bytes, entry.alignment_bytes))
            if key not in current:
                self.replaced.add(entry.entry_id)
                # A reduction with a fan-out value can outlive its last
                # exchange slot. Reserve a local staging tile on the AIV.
                if (scope.name.endswith("_mix_aiv") and after.front.buffers
                        and any(o.op == "linalg.reduce" for o in after.front.buffers)
                        and any(o.pointwise and o.users > 1 and not o.vector_only and not o.store
                                and o.size == entry.size_bytes for o in after.front.buffers)):
                    self.scratch["reduction_staging"] = max(self.scratch.get("reduction_staging", 0), entry.size_bytes)
        if prior and not current:
            raise UnsupportedModelError("alternate_cross_mapping")
        for key, bank in current.items():
            if key in prior:
                continue
            matches = shapes.get(bank.logical, set())
            if len(matches) != 1:
                raise UnsupportedModelError("alternate_cross_mapping")
            size, alignment = next(iter(matches))
            self.extra.append(replace(bank, size=size, alignment=alignment))

    def apply(self, scope, entries, requested, reserve_vf):
        _, ub, preload, _ = requested
        lifetime = (LifeInterval(0, max(e.lifetimes[0].end for e in scope.entries)), )
        result = []
        for entry in entries:
            if entry.entry_id in self.single:
                copies = max(ub, 2 if preload else 1) if entry.entry_id in self.static_loads else 1
                entry = replace(entry, fixed_count=copies, lifetimes=lifetime, origin="collapsed_cv_bank")
            if entry.entry_id in self.resized:
                copies, group = self.resized[entry.entry_id]
                intervals = [e.lifetimes[0] for e in scope.entries if e.entry_id in group]
                union = LifeInterval(min(i.start for i in intervals), max(i.end for i in intervals))
                entry = replace(entry, fixed_count=copies, lifetimes=(union, ), origin="vector_select")
            if entry.entry_id in self.tile_sizes:
                entry = replace(entry, size_bytes=self.tile_sizes[entry.entry_id], origin="subblock_" + entry.origin)
            result.append(entry)
        for index, bank in enumerate(self.extra):
            origin = "alternate_cross" if bank.axis == 2 else "alternate_vector"
            result.append(
                MemoryEntry(f"cv_bank_{index}", bank.size, lifetime, bank.alignment, multiplicity_kind="fixed",
                            fixed_count=bank.copies, origin=origin))
        scratch = dict(self.scratch)
        if preload:
            scratch["static_prefetch"] = self.static_prefetch
        if reserve_vf:
            scratch["vf_fanout"] = self.vf_reserve
        for name, size in scratch.items():
            if size:
                result.append(
                    MemoryEntry(name, size, lifetime, scope.alignment, multiplicity_kind="fixed", fixed_count=1,
                                origin=name))
        return tuple(result)


class _Scope:

    def __init__(self, fn, front, locs, alignment, vf_pairs):
        self.name = fn.partition("(")[0]
        self.alignment = alignment
        # The preload pass marks CV scopes and coupled exchanges. A
        # standalone vector entry has neither, even with GM loads in loops.
        self.standalone_vector = (not front.mixed and 'mix_mode = "aiv"' in fn.partition("\n")[0]
                                  and "hivm.preload" not in fn and "hivm.tightly_coupled_buffer" not in fn)
        self.outlined_vf = "hivm.vector_function" in fn and "func.call @" in fn
        self.entries, self.access, groups = preplan._function_entries(fn, alignment, vf_pairs, cv_slots=front.mixed)
        try:
            self.groups = _vector_groups(groups, self.access)
        except UnsupportedModelError:
            # Keep a valid original allocation graph. A mixed-role
            # selector prevents schedule transfer, not baseline placement.
            self.groups = groups
            self.ambiguous_groups = True
        else:
            self.ambiguous_groups = False
        self.cross_groups = [g for g in groups if g not in self.groups]
        lines = fn.splitlines()
        self.shapes = subblock.shapes(lines, self.access)
        # A scope can return an explicitly buffered value without a direct
        # DMA user. Preserve its observed count instead of assigning the
        # requested automatic DMA multiplicity to a pipeline intermediate.
        self.scope_returns = {
            name
            for name, facts in self.access.items()
            if any(lines[i].strip().startswith("scope.return ") for i in facts.uses)
        }
        self.locations = {k: _location(lines[f.definition], locs) for k, f in self.access.items()}
        # Reserve the UB source of an asynchronous UB -> L1 transfer,
        # never the L1 allocation. Access indices already resolve subviews.
        to_l1 = {
            i
            for i, line in enumerate(lines)
            if "hivm.hir.copy " in line and preplan._UB in line.partition("outs(")[0]
            and "#hivm.address_space<cbuf>" in line.partition("outs(")[2]
        }
        self.to_l1 = {name for name, facts in self.access.items() if to_l1.intersection(facts.uses)}
        self.has_vf = "hivm.vector_function" in fn or "vector.transfer_" in fn or "hivm.hir.v" in fn
        self.hidden = set()
        self.unresolved_vf = False
        self.cross = set()
        self.selects = {}
        for entry in self.entries:
            name = entry.entry_id
            facts = self.access[name]
            if facts.coupled and facts.coupled in front.coupled:
                self.cross.add(name)
            if len(facts.uses) != 2 or [role for _, role in facts.vf] != ["write", "read"]:
                continue
            # Only a single, internal pointwise producer with an unambiguous
            # location and two verified VF endpoints can disappear on fusion.
            loc = _location(lines[facts.definition], locs)
            matches = front.locations.get(loc, ())
            if len(matches) == 1:
                obj = matches[0]
                if (obj.pointwise and obj.users == 1 and obj.vector_only and not obj.store and obj.linear_chain
                        and not facts.dma and not facts.coupled and not entry.alias_group and not facts.marked
                        and obj.size == entry.size_bytes and {i
                                                              for i, _ in facts.vf} == facts.uses):
                    self.hidden.add(name)
                    continue
            self.unresolved_vf = True
        families = Counter(_family_key(self.entries, g) for g in self.groups)
        for group in self.groups:
            key = _family_key(self.entries, group)
            if (key and (front.selects[key] == families[key] or front.physical[key] == families[key])
                    and not group.intersection(self.cross)
                    and all(not group.intersection(other) for other in self.groups if other != group)
                    and all(not e.alias_group and e.fixed_count == 1 for e in self.entries if e.entry_id in group)):
                self.selects.update(dict.fromkeys(group, group))
        self.banks = set().union(*self.groups)

    def project(self, source, requested, mixed, schedule=None):
        old_cv, old_ub, old_pre, old_vf = source
        cv, ub, pre, vf = requested
        # A vector-only kernel has no CV schedule to rebuild.
        active = mixed and cv[0]
        if mixed and cv[0] != old_cv[0] and schedule is None:
            raise UnsupportedModelError("cv_route_dependency")
        if active and not schedule and cv[-1] != old_cv[-1]:
            raise UnsupportedModelError("outer_loop_schedule")
        if active and not schedule and cv[3] != old_cv[3]:
            raise UnsupportedModelError("gm_staging_dependency")
        change_vec = active and not schedule and cv[1] != old_cv[1]
        change_cross = active and not schedule and cv[2] != old_cv[2]
        if change_vec and (not self.selects or set(self.selects) != self.banks
                           or any(len(g) != old_cv[1] for g in self.groups)):
            raise UnsupportedModelError("vector_slot_mapping")
        if change_cross and (not self.cross or any(a.coupled and k not in self.cross for k, a in self.access.items())):
            raise UnsupportedModelError("cross_slot_mapping")
        fuse = vf != old_vf and self.has_vf
        # In this regbase pipeline AllOp bypasses the fusion pass. It does
        # not mean two existing VFs may be merged indiscriminately.
        reserve_vf = False
        if fuse and (vf != "ub-aware-op" or old_vf != "max-parallel" or not self.hidden or self.unresolved_vf):
            if (not schedule or schedule.vf_reserve is None or old_vf != "max-parallel"
                    or vf not in ("ub-aware-op", "all-op")):
                raise UnsupportedModelError("vf_partition_unknown")
            reserve_vf = True
            fuse = False

        removed = set()
        projected = []
        for entry in self.entries:
            name = entry.entry_id
            facts = self.access[name]
            count = entry.fixed_count
            interval, = entry.lifetimes
            origin = "observed"
            if schedule and name in schedule.replaced:
                removed.add(name)
                continue
            if change_vec and name in self.selects:
                group = self.selects[name]
                if name != min(group):
                    removed.add(name)
                    continue
                members = [e.lifetimes[0] for e in self.entries if e.entry_id in group]
                interval = LifeInterval(min(i.start for i in members), max(i.end for i in members))
                count, origin = cv[1], "vector_select"
            elif change_cross and name in self.cross:
                if count != old_cv[2] or entry.alias_group:
                    raise UnsupportedModelError("cross_slot_multiplicity")
                count, origin = cv[2], "cross_slot"
            if fuse and name in self.hidden:
                removed.add(name)
                continue
            # The same destination may serve the pipeline, DMA and prefetch.
            # A selected bank is already materialized. Do not replicate it.
            if not facts.coupled and name not in self.banks:
                preloadable = not self.standalone_vector and "load" in facts.dma
                preload = not active and pre and preloadable
                old_preload = not (mixed and old_cv[0]) and old_pre and preloadable
                static_store = schedule and name in schedule.static_stores
                # A rebuilt static row tile does not inherit the dynamic
                # pipeline's extra DMA bank, even if num_stages is unchanged.
                reset_dma = (schedule and name in schedule.tile_sizes and old_cv[0] and not active
                             and facts.dma == {"load"} and facts.marked and not facts.protected
                             and not entry.alias_group and count == 2 and old_ub == 1)
                if ub != old_ub or preload != old_preload or static_store or reset_dma:
                    if facts.marked and not facts.dma and ub != old_ub:
                        if name not in self.scope_returns:
                            raise UnsupportedModelError("unclassified_multibuffer")
                        origin = "scope_return"
                    if facts.dma:
                        # Pipeline DMA may already have the target count
                        # even when automatic buffering was disabled.
                        realized = mixed and old_cv[0] and self.cross and count == ub
                        if facts.marked and not (realized or reset_dma) and count not in (1, old_ub,
                                                                                          2 if old_preload else 1):
                            raise UnsupportedModelError("unclassified_multiplicity")
                        eligible = facts.marked or (facts.loop and old_ub == 1) or static_store
                        count = max(ub if eligible else 1, 2 if preload else 1)
                        if active and self.cross and facts.marked:
                            # An explicit pipeline copy can survive disabling
                            # the automatic multi-buffer pass.
                            count = max(count, entry.fixed_count)
                        origin = "dma" if not preload else "preload"
                # Keep the same non-stalling DMA reservation for a realized
                # pipeline buffer even when the automatic setting is unchanged.
                if (self.cross or self.to_l1) and facts.marked and facts.dma and origin == "observed":
                    origin = "dma"
                if name in self.to_l1:
                    origin = "ub_to_l1"
            transfer = origin == "ub_to_l1" or ((self.cross or self.to_l1) and facts.marked
                                                and origin in ("dma", "preload"))
            if facts.loop and (transfer or (count > 1 and origin != "observed")):
                start, end = facts.loop
                interval = LifeInterval(min(start, interval.start), max(end, interval.end))
            if active and old_cv[0] and self.cross and facts.pipeline_alias:
                entry = replace(entry, alias_group=facts.pipeline_alias)
            projected.append(replace(entry, lifetimes=(interval, ), fixed_count=count, origin=origin))
        if schedule:
            projected = schedule.apply(self, projected, requested, reserve_vf)
        return tuple(projected), tuple(sorted(removed))


class _Baseline:

    def __init__(self, failure, index):
        self.index = index
        if not failure.preplan:
            raise UnsupportedModelError(failure.capture_reason or "missing_local_snapshot")
        if not failure.ir:
            raise UnsupportedModelError("missing_ttadapter")
        hardware = preplan.read_ub_hardware(failure.preplan, expected_target=failure.target or "Ascend950")
        if failure.capacity <= 0 or failure.capacity > hardware.capacity_bytes:
            raise UnsupportedModelError("invalid_capacity")
        self.alignment = hardware.alignment_bytes
        self.ir = failure.ir
        self.layout = None
        self.capacity = failure.capacity
        self.key = _key(failure.options)
        self.binding = subblock.baseline_route(failure.preplan)
        self.front = _Front(failure.ir, hardware.alignment_bytes)
        if preplan._target_family(hardware.target) != "Ascend950":
            raise UnsupportedModelError("unsupported_target")
        functions = _functions(failure.preplan)
        self.names = _layout_names(failure.ir)
        local = [fn.partition("(")[0] for fn in functions if preplan._UB in fn and "memref.alloc" in fn]
        if not self.names or not local or any(not any(n == k or n.startswith((k + "_", k + "."))
                                                      for k in self.names)
                                              for n in local):
            raise UnsupportedModelError("function_mismatch")
        vf_pairs = {
            fn.partition("(")[0]: preplan._vf_reuse_pairs(fn)
            for fn in functions
            if "vector.transfer_write" in fn
        }
        locs = _locations(failure.preplan)
        self.scopes = []
        for fn in functions:
            scope = _Scope(fn, self.front, locs, hardware.alignment_bytes, vf_pairs)
            if scope.entries:
                self.scopes.append(scope)
                self.front.mixed |= any(f.coupled for f in scope.access.values())
        if not self.scopes:
            raise UnsupportedModelError("missing_ub_objects")
        if not self.front.mixed and self.key[0][0] and any(scope.groups for scope in self.scopes):
            self.front.mixed = True
        self.plans = {}
        self.pressure = {}

    def compare(self, ir, active):
        after = _Layout(ir, active, self.names, self.alignment)
        if not active and not any(s.banks or s.cross for s in self.scopes):
            raise UnsupportedModelError("alternate_static_mapping")
        if any(s.ambiguous_groups for s in self.scopes):
            raise UnsupportedModelError("alternate_cross_mapping")
        if self.key[0][0] and (active or len(self.scopes) == 2) and self.layout is None:
            self.layout = _Layout(self.ir, True, self.names, self.alignment, self.front)
        if len(self.scopes) > 1 and {s.name for s in self.scopes} != {after.name + "_mix_aic", after.name + "_mix_aiv"}:
            raise UnsupportedModelError("alternate_scope_ambiguous")
        schedules = {
            scope.name: _Schedule(scope, self.layout, after, active, paired=len(self.scopes) == 2)
            for scope in self.scopes
        }
        binding = self.binding
        if self.binding == "reverted" and self.layout and not active and len(self.scopes) == 2:
            vector = next(s for s in self.scopes if s.name.endswith("_mix_aiv"))
            cube = next(s for s in self.scopes if s.name.endswith("_mix_aic"))
            projection = subblock.static_projection(ir, vector, self.layout)
            if projection and len(cube.entries) == len(cube.cross):
                binding = "split"
                vs = schedules[vector.name]
                cs = schedules[cube.name]
                vs.replaced.update(projection.removed)
                vs.tile_sizes.update(projection.sizes)
                # A static producer chain has one exchange per final
                # accumulator, not one per rotating DynamicCV slot.
                ids = {cube.access[k].coupled: k for k in cube.cross}
                for group in vector.cross_groups:
                    for k in group:
                        ck = ids[vector.access[k].coupled]
                        cs.tile_sizes[ck] = projection.sizes[k]
                        if k != min(group):
                            cs.replaced.add(ck)
                            vs.replaced.add(k)
                # These transfers have already been resolved to L1 or a
                # row tile. Do not reserve the old full-width gather again.
                vs.static_prefetch = 0
                vs.scratch.pop("concurrent_products", None)
        for schedule in schedules.values():
            schedule.binding = binding
        return schedules

    @staticmethod
    def _transfer_layouts(scope, entries):
        # Mirror the DMA-conflict and same-loop stages of PlanMemory for
        # separate load -> UB -> L1 pipelines. Nested loops are not siblings.
        loads, copies = set(), set()
        for e in entries:
            facts = scope.access.get(e.entry_id)
            if not facts or not facts.loop:
                continue
            if "load" in facts.dma:
                loads.add(facts.loop)
            if e.entry_id in scope.to_l1:
                copies.add(facts.loop)
        loops = sorted(loads & copies)
        if len(loops) < 2 or any(a[1] >= b[0] for a, b in zip(loops, loops[1:])):
            return

        def extend(e, pipeline):
            facts = scope.access.get(e.entry_id)
            if not facts or not facts.loop or len(e.lifetimes) != 1 or e.alias_group:
                return e
            if pipeline:
                if facts.loop not in loops or not (facts.dma or e.entry_id in scope.to_l1):
                    return e
                start, end = loops[0][0], loops[-1][1]
            else:
                start, end = facts.loop
            life, = e.lifetimes
            return replace(e, lifetimes=(LifeInterval(min(start, life.start), max(end, life.end)), ))

        for pipeline in (True, False):
            yield tuple(extend(e, pipeline) for e in entries)

    def _place(self, scope, entries, project):
        # PlanBuffersWithoutReuse and MultiSpecPlan round each entry to
        # the device's UB alignment. Keep alloc alignments for alias checks.
        entries = tuple(replace(e, alignment_bytes=self.alignment) for e in entries)

        def place(items):
            return plan_lite(items, multibuffer_num=1, ub_capacity_bytes=self.capacity, entry_graph_complete=False,
                             project_lifetimes=project)

        plan = place(entries)
        if plan.predicted_peak_bytes is not None and (project or plan.no_reuse_required_bytes > self.capacity):
            for layout in self._transfer_layouts(scope, entries):
                staged = place(layout)
                if staged.predicted_peak_bytes is not None and plan.predicted_peak_bytes <= staged.predicted_peak_bytes <= self.capacity:
                    return layout, staged
        if plan.predicted_peak_bytes is None or plan.predicted_peak_bytes <= self.capacity:
            return entries, plan
        # Approximate the multi-level fallback after non-stalling placement
        # fails. Relax only model-added loop padding, first for local copies,
        # then for stores, finally for incoming DMA. Keep original liveness.
        original = {e.entry_id: e for e in scope.entries}
        # An init/yield alias entirely inside the original DMA interval
        # stays live even if the additional outer-loop padding is removed.
        contained = set()
        for e in entries:
            if e.entry_id != e.alias_group or e.entry_id not in original or e.fixed_count < 2:
                continue
            life, = original[e.entry_id].lifetimes
            peers = [p for p in entries if p.alias_group == e.entry_id and p.entry_id != e.entry_id]
            if peers and all(peer.entry_id in scope.access and not scope.access[peer.entry_id].protected and all(
                    life.start <= interval.start and interval.end <= life.end
                    for interval in peer.lifetimes)
                             for peer in peers):
                contained.add(e.entry_id)
        local, stores, loads = {}, {}, {}
        for e in entries:
            name = e.entry_id
            if name not in original or (e.alias_group and name not in contained) or scope.access[name].protected:
                continue
            if e.origin == "ub_to_l1":
                group = local
            elif e.origin in ("dma", "preload"):
                group = stores if scope.access[name].dma == {"store"} else loads
            else:
                continue
            if e.lifetimes != original[name].lifetimes:
                group[name] = replace(e, lifetimes=original[name].lifetimes)
        for group in (local, stores, loads):
            if group:
                entries = tuple(group.get(e.entry_id, e) for e in entries)
                plan = place(entries)
                if plan.predicted_peak_bytes is None or plan.predicted_peak_bytes <= self.capacity:
                    break
        return entries, plan

    def forecast(self, key, explain, schedules=None):
        peak = 0
        trace = []
        for scope in self.scopes:
            schedule = schedules[scope.name] if schedules else None
            entries, removed = scope.project(self.key, key, self.front.mixed, schedule)
            # Transfer placement only for a contraction of the observed
            # graph. New scratch/TCB objects lack comparable live intervals.
            project = False
            if schedule and not schedule.tile_sizes and removed and len(self.scopes) == 2 and all(
                    e.entry_id in scope.access for e in entries):
                if scope.name not in self.pressure:
                    original = plan_lite(scope.entries, multibuffer_num=1, ub_capacity_bytes=self.capacity,
                                         entry_graph_complete=False)
                    self.pressure[scope.name] = original.no_reuse_required_bytes > self.capacity
                project = self.pressure[scope.name]
            cache_key = scope.name, entries, project
            if cache_key not in self.plans:
                self.plans[cache_key] = self._place(scope, entries, project)
            entries, plan = self.plans[cache_key]
            if plan.predicted_peak_bytes is None:
                raise UnsupportedModelError("placement_failed")
            peak = max(peak, plan.predicted_peak_bytes)
            if explain:
                trace.append(
                    dict(
                        function=scope.name, objects=entries, removed=removed, placements=plan.placements,
                        branch=plan.status, access={
                            k:
                            dict(loop=v.loop, line=v.definition + 1, marked=v.marked, dma=sorted(v.dma),
                                 coupled=v.coupled, vf=v.vf, uses=sorted(v.uses))
                            for k, v in scope.access.items()
                        }))
        if schedules:
            binding = next(iter(schedules.values())).binding
            if key[3] != self.key[3] and any(s.vf_reserve is not None for s in schedules.values()):
                return Forecast(peak, "alternate_cv_vf_estimate", self.index, tuple(trace), binding)
            reason = "subblock_row_projection" if binding == "split" and self.binding == "reverted" else "alternate_cv_projection"
            return Forecast(peak, reason, self.index, tuple(trace), binding)
        return Forecast(peak, "absolute_projection" if key != self.key else "absolute_baseline", self.index,
                        tuple(trace), self.binding)


class Baselines:
    """One tiling. Never splice objects from different original attempts."""

    def __init__(self, failures, *, lower=None):
        self.lower = None
        self.models = []
        self.cache = {}
        failures = tuple(failures)
        self.reason = "missing_baseline"
        if len({f.capacity for f in failures}) > 1:
            self.reason = "capacity_conflict"
            return
        for index, failure in enumerate(failures):
            try:
                self.models.append(_Baseline(failure, index))
            except UnsupportedModelError as error:
                self.reason = str(error).partition(" for %")[0].replace(" ", "_")
            except (ValueError, TypeError, IndexError, KeyError, OverflowError):
                self.reason = "unsupported_ir"

        self.lower = lower if self.models and all(m.front.mixed for m in self.models) else None
        self.originals = {m.key[0]: m.ir for m in self.models}
        self.source = failures[self.models[0].index].options if self.models else {}
        self.reverted = set()
        self.layouts = {}
        self.schedules = {}

    def _prepare(self, cv):
        if cv in self.layouts:
            return self.layouts[cv]
        if cv in self.originals:
            result = (self.originals[cv], None)
        else:
            opts = {k: self.source[k] for k in (STAGES, AUTO, MODE, PRELOAD, VF) if self.source.get(k) is not None}
            opts[DYNAMIC] = cv[0]
            if cv[0]:
                opts.update(zip((*SLOTS, OUTER), cv[1:]))
            data = self.lower(opts)
            if not data or not data[0]:
                result = (None, "alternate_lower_failed")
            elif data[1] is not cv[0]:
                result = (None, "alternate_route_mismatch")
                # TA can revert DynamicCV, leaving only request attributes.
                # Never borrow a static prediction on the flag alone.
                if cv[0] and data[1] is False and "ssbuffer.insertionOptimization" in data[0]:
                    static, _ = self._prepare((False, ))
                    pattern = (r", ssbuffer\.(?:insertionOptimization|"
                               r"(?:inter_core|intra|load_store)_buf_count = \d+ : i32)(?=[,}])")
                    stripped = re.sub(pattern, "", data[0])
                    if static and static.strip() == stripped.strip():
                        self.reverted.add(cv)
                        result = (static, None)
            else:
                result = (data[0], None)
        self.layouts[cv] = result
        return result

    def _compare(self, model, requested):
        cv = requested[0]
        same = model.key[0] == cv
        # The same CV structure can still have a different VF partition.
        # Reuse this exact baseline's layout, even with multiple originals.
        if same:
            if (not cv[0] or model.key[3] == requested[3] or len(model.scopes) != 2
                    or not all(s.cross for s in model.scopes)):
                return None
        elif not self.lower:
            return None
        key = (model.index, cv)
        if key not in self.schedules:
            text, reason = (model.ir, None) if same else self._prepare(cv)
            schedule = None
            if not reason:
                try:
                    schedule = model.compare(text, cv[0])
                except UnsupportedModelError as error:
                    reason = str(error).partition(" for ")[0].replace(" ", "_")
                except (ValueError, TypeError, IndexError, KeyError, OverflowError):
                    reason = "unsupported_alternate_ir"
            self.schedules[key] = (schedule, reason)
        schedule, reason = self.schedules[key]
        if reason:
            raise UnsupportedModelError(reason)
        return schedule

    def forecast(self, options, *, explain=False):
        key = _key(options)
        if not explain and key in self.cache:
            return self.cache[key]
        if self.lower and key[0] not in self.originals:
            self._prepare(key[0])
            if key[0] in self.reverted:
                static = self.forecast({**options, DYNAMIC: False}, explain=explain)
                result = replace(static, reason="verified_static_revert") if static.peak is not None else static
                if not explain:
                    self.cache[key] = result
                return result
        # A matching original structure takes precedence. Disagreement within
        # one tier must not be resolved by choosing the smallest peak.
        tiers = defaultdict(list)
        for model in self.models:
            tiers[(model.key[0] != key[0], model.key[3] != key[3], model.key[1:3] != key[1:3])].append(model)
        result = Forecast(None, self.reason)
        for tier in sorted(tiers):
            available = []
            for model in tiers[tier]:
                try:
                    available.append(model.forecast(key, explain, self._compare(model, key)))
                except UnsupportedModelError as error:
                    result = Forecast(None, str(error), model.index)
            if available:
                result = available[0] if len({p.peak for p in available}) == 1 else Forecast(None, "baseline_conflict")
                break
        if not explain:
            self.cache[key] = result
        return result
