"""Absolute A5 UB projections. Each distinct mixed CV schedule shares one TTAdapter across backend settings."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from . import preplan
from .adapter import AdapterModel, cv_key
from .memory_planner import plan_lite
from .model_types import LifeInterval, MemoryEntry, UnsupportedModelError
from .parameters import AUTO, DYNAMIC, MODE, OUTER, PRELOAD, SLOTS, STAGES, VF


@dataclass(frozen=True)
class Forecast:
    peak: int | None
    reason: str
    source: int | None = None
    trace: tuple = ()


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


def _family_key(entries, group):
    geometry = {(entry.size_bytes, entry.alignment_bytes) for entry in entries if entry.entry_id in group}
    if len(geometry) == 1:
        return len(group), next(iter(geometry))[0]
    return None


class _Front:
    """Use TTAdapter for lineage only. Its tensors never enter the UB sum."""

    def __init__(self, ir, alignment):
        model = AdapterModel(ir)
        self.buffers = model.buffers
        self.mixed = (model._mixed or "hivm.tightly_coupled_buffer" in ir
                      or bool(re.search(r'\bmix_mode\s*=\s*"mix"|\blinalg\.(?:batch_)?matmul_transpose_[ab]\b', ir)))
        self.coupled = set(re.findall(r"#hivm\.tightly_coupled_buffer<(\d+)>", ir))
        self.locations = defaultdict(list)
        lines, locs = ir.splitlines(), _locations(ir)
        for obj in model.buffers or ():
            loc = _location(lines[obj.start], locs)
            if loc:
                self.locations[loc].append(obj)
        self.selects = Counter()
        self.physical = Counter()
        if "arith.select" in ir:
            for fn in _functions(ir):
                try:
                    entries, access, groups = preplan._function_entries(fn, alignment, {})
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
        entries, access, groups = preplan._function_entries(body, alignment, {})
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
        common = {fn.partition("(")[0] for fn in _functions(ir)} & names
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


class _Schedule:
    """Project observed banks into one baseline HIVM function, not requested counts."""

    def __init__(self, scope, before, after, active):
        self.replaced = set()
        self.extra = []
        self.single = set()
        self.static_loads = set()
        self.resized = {}
        if not active:
            if scope.banks != set(scope.selects):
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

        vector = not scope.name.endswith("_mix_aic")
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
            self._vector(scope, before, after)
        self._cross(scope, before, after)

    def _vector(self, scope, before, after):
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

    def _cross(self, scope, before, after):
        # Cross-core IDs are allocated on both halves of the mixed kernel.
        # Use the original ID to infer the physical geometry for new IDs.
        prior, current = before.cross, after.cross
        ids = {scope.access[e.entry_id].coupled: e for e in scope.entries if e.entry_id in scope.cross}
        if (set(ids) != set(prior) or len(ids) != len(scope.cross)
                or any(f.coupled and name not in scope.cross for name, f in scope.access.items())):
            raise UnsupportedModelError("alternate_cross_mapping")
        shapes = {}
        for key, bank in prior.items():
            entry = ids[key]
            if (entry.size_bytes not in (bank.size, bank.logical) or entry.fixed_count != 1 or entry.alias_group):
                raise UnsupportedModelError("cross_slot_multiplicity")
            if key in current and current[key].logical != bank.logical:
                raise UnsupportedModelError("alternate_lineage_conflict")
            shapes.setdefault(bank.logical, set()).add((entry.size_bytes, entry.alignment_bytes))
            if key not in current:
                self.replaced.add(entry.entry_id)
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

    def apply(self, scope, entries, requested):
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
            result.append(entry)
        for index, bank in enumerate(self.extra):
            origin = "alternate_cross" if bank.axis == 2 else "alternate_vector"
            result.append(
                MemoryEntry(f"cv_bank_{index}", bank.size, lifetime, bank.alignment, multiplicity_kind="fixed",
                            fixed_count=bank.copies, origin=origin))
        return tuple(result)


class _Scope:

    def __init__(self, fn, front, locs, alignment, vf_pairs):
        self.name = fn.partition("(")[0]
        self.entries, self.access, self.groups = preplan._function_entries(fn, alignment, vf_pairs)
        lines = fn.splitlines()
        self.locations = {k: _location(lines[f.definition], locs) for k, f in self.access.items()}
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
        if fuse and (vf != "ub-aware-op" or old_vf != "max-parallel" or not self.hidden or self.unresolved_vf):
            raise UnsupportedModelError("vf_partition_unknown")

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
                preload = not active and pre and "load" in facts.dma
                old_preload = not (mixed and old_cv[0]) and old_pre and "load" in facts.dma
                if ub != old_ub or preload != old_preload:
                    if facts.marked and not facts.dma and ub != old_ub:
                        raise UnsupportedModelError("unclassified_multibuffer")
                    if facts.dma:
                        if facts.marked and count not in (1, old_ub, 2 if old_preload else 1):
                            raise UnsupportedModelError("unclassified_multiplicity")
                        eligible = facts.marked or (facts.loop and old_ub == 1)
                        count = max(ub if eligible else 1, 2 if preload else 1)
                        origin = "dma" if not preload else "preload"
            if count > 1 and facts.loop and origin != "observed":
                start, end = facts.loop
                interval = LifeInterval(min(start, interval.start), max(end, interval.end))
            projected.append(replace(entry, lifetimes=(interval, ), fixed_count=count, origin=origin))
        if schedule:
            projected = schedule.apply(self, projected, requested)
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
        self.front = _Front(failure.ir, hardware.alignment_bytes)
        if preplan._target_family(hardware.target) != "Ascend950":
            raise UnsupportedModelError("unsupported_target")
        functions = _functions(failure.preplan)
        names = [fn.partition("(")[0] for fn in _functions(failure.ir)]
        self.names = set(names)
        local = [fn.partition("(")[0] for fn in functions if preplan._UB in fn and "memref.alloc" in fn]
        if not names or not local or any(not any(n == k or n.startswith((k + "_", k + "."))
                                                 for k in names)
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

    def compare(self, ir, active):
        after = _Layout(ir, active, self.names, self.alignment)
        if not active and not any(s.banks or s.cross for s in self.scopes):
            raise UnsupportedModelError("alternate_static_mapping")
        if self.key[0][0] and active and self.layout is None:
            self.layout = _Layout(self.ir, True, self.names, self.alignment, self.front)
        if len(self.scopes) > 1 and {s.name for s in self.scopes} != {after.name + "_mix_aic", after.name + "_mix_aiv"}:
            raise UnsupportedModelError("alternate_scope_ambiguous")
        return {scope.name: _Schedule(scope, self.layout if active else None, after, active) for scope in self.scopes}

    def forecast(self, key, explain, schedules=None):
        peak = 0
        trace = []
        for scope in self.scopes:
            schedule = schedules[scope.name] if schedules else None
            entries, removed = scope.project(self.key, key, self.front.mixed, schedule)
            if entries not in self.plans:
                self.plans[entries] = plan_lite(entries, multibuffer_num=1, ub_capacity_bytes=self.capacity,
                                                entry_graph_complete=False)
            plan = self.plans[entries]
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
            return Forecast(peak, "alternate_cv_projection", self.index, tuple(trace))
        return Forecast(peak, "absolute_projection" if key != self.key else "absolute_baseline", self.index,
                        tuple(trace))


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

    def _compare(self, model, cv):
        if not self.lower or model.key[0] == cv:
            return None
        key = (model.index, cv)
        if key not in self.schedules:
            text, reason = self._prepare(cv)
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
                    available.append(model.forecast(key, explain, self._compare(model, key[0])))
                except UnsupportedModelError as error:
                    result = Forecast(None, str(error), model.index)
            if available:
                result = available[0] if len({p.peak for p in available}) == 1 else Forecast(None, "baseline_conflict")
                break
        if not explain:
            self.cache[key] = result
        return result
