"""Ascend 950 UB search policy. No driver imports or chip capacity constants.

Requests are hypotheses. Only a post-transform, pre-PlanMemory snapshot
establishes actual buffer geometry. Never multiply a whole kernel by a slot count.
"""

from itertools import product

DYNAMIC = "enable_dynamic_cv_pipeline"
SLOTS = ("buf_slot_num_of_veccore", "buf_slot_num_of_crosscore", "buf_slot_num_of_gm")
OUTER = "enable_outer_main_loop"
PRELOAD = "enable_preload"
BALANCE = "enable_hivm_auto_cv_balance"
WORKSPACE = "set_workspace_multibuffer"
MIXED = "enable_mixed_cv"
SYNC = "disable_auto_inject_block_sync"
VF = "vf_fusion_mode"
MERGE = "vf_merge_level"
MODE = "multibuffer_mode"
STAGES = "num_stages"
AUTO = "multibuffer"
LOCAL = "limit_auto_multi_buffer_only_for_local_buffer"
CUBE = "limit_auto_multi_buffer_of_local_buffer"
SIDE = "limit_auto_multi_buffer_buffer"
LEGACY = (LOCAL, CUBE, SIDE)
LAYERS = ("gm", "l1", "l0c", "ub")
INACTIVE = ("tile_mix_vector_loop", "tile_mix_cube_loop")
FIELDS = (DYNAMIC, *SLOTS, OUTER, PRELOAD, BALANCE, WORKSPACE, MIXED, SYNC, VF, MERGE, MODE, STAGES, AUTO, *LEGACY,
          *INACTIVE)
FLAGS = {
    AUTO: "--enable-auto-multi-buffer",
    MODE: "--multibuffer-mode",
    WORKSPACE: "--set-workspace-multibuffer",
    PRELOAD: "--enable-preload",
    BALANCE: "--enable-hivm-auto-cv-balance",
    MIXED: "--enable-mixed-cv",
    VF: "--vf-fusion-mode",
    LOCAL: "--limit-auto-multi-buffer-only-for-local-buffer",
    CUBE: "--limit-auto-multi-buffer-of-local-buffer",
    SIDE: "--limit-auto-multi-buffer-buffer",
}


def normalized_mode(value):
    pairs = list(value.items()) if isinstance(value, dict) else list(value)
    mode = dict(pairs)
    if len(pairs) != 4 or set(mode) != set(LAYERS) or any(
            type(n) is not int or not 1 <= n < 2**31 for n in mode.values()):
        raise ValueError("expected gm/l1/l0c/ub exactly once, each a positive int32")
    return tuple(sorted(mode.items()))


def resolve_a5_options(options, *, dynamic_applied=None, internal_merge=None):
    """Explain defaults and overrides. Unknown pass results remain conditional."""
    opt = {k: v for k, v in options.items() if k in FIELDS and v is not None}
    if STAGES in opt and MODE in opt:
        raise ValueError("num_stages and multibuffer_mode are mutually exclusive")
    dynamic = opt.get(DYNAMIC, True)
    if dynamic_applied and not dynamic:
        raise ValueError("DynamicCV was disabled")
    if MODE in opt:
        opt[MODE] = normalized_mode(opt[MODE])
    if dynamic_applied is None and dynamic:
        return {
            "requested": opt, "conditional": {
                branch: resolve_a5_options(opt, dynamic_applied=applied, internal_merge=internal_merge)
                for branch, applied in (("applied", True), ("fallback", False))
            }
        }
    active = bool(dynamic_applied)
    slots = tuple(opt.get(k, default) for k, default in zip(SLOTS, (3, 2, 1))) if active else ()
    if any(type(s) is not int or s < 1 for s in slots):
        raise ValueError("invalid DynamicCV slot count")
    ignored = set(INACTIVE + (MERGE, )).intersection(opt)
    if not active:
        ignored.update(set((*SLOTS, OUTER)).intersection(opt))
    if active:
        ignored.update(set((WORKSPACE, SYNC, MIXED)).intersection(opt))
    workspace = 0 if active else opt.get(WORKSPACE, 2)
    auto = opt.get(AUTO, True) and opt.get(STAGES, 2) != 1
    if MODE in opt:
        mode = dict(normalized_mode(opt[MODE]))
        ignored.update(set(LEGACY).intersection(opt))
        if mode["gm"] > 1:
            workspace = mode["gm"]
            if WORKSPACE in opt:
                ignored.add(WORKSPACE)
    else:
        # TA's register-based command builder supplies no-limit for L0C.
        mode = dict(gm=1 if opt.get(LOCAL) else max(1, workspace), l1=2, l0c=1 if opt.get(CUBE) == "no-l0c" else 2,
                    ub=2)
    # Legacy side gating only affects MIX. Preserve both hypotheses for unknown core type.
    mixed = mode.copy()
    if MODE not in opt and opt.get(SIDE) == "only-cube":
        mixed["ub"] = 1
    if MODE not in opt and opt.get(SIDE) == "only-vector":
        mixed.update(l1=1, l0c=1)
    mode["gm"] = 1
    if not auto:
        mixed = mode = dict.fromkeys(LAYERS, 1)
    vf = opt.get(VF, "max-parallel")
    return {
        "requested": opt,
        "dynamic": active,
        "slots": slots,
        "outer": active and opt.get(OUTER, False),
        "workspace": workspace,
        "mixed": True if active else opt.get(MIXED),
        "disable_auto_sync": active or opt.get(SYNC, False),
        "preload": opt.get(PRELOAD, True),
        "balance_requested": opt.get(BALANCE),
        "automatic": auto,
        "mix_mode": mixed,
        "local_mode": mode,
        "vf": "skip" if vf == "all-op" else vf,
        "merge": 0 if vf == "ub-aware-op" else (1 if internal_merge is None else internal_merge),
        "ignored": sorted(ignored),
        "workspace_conflict": active and workspace != 0,
    }


def a5_variants(base, locked, flags, kind, *, exhaustive=False):
    """Yield bounded automatic probes or enumerate the legal cross product for offline review.

    Each result is an overlay. None for num_stages means remove the implicit Config default.
    No user supplied constraint is dropped, including alias and legacy switches.
    """
    if kind not in ("vector", "cube", "mix"):
        return
    flags, locked = set(flags), set(locked)
    locked.update(k for k in FIELDS if base.get(k) is not None)
    if base.get("compile_mode") == "simt_only" or base.get("ir_override"):
        return
    supported = {k for k, flag in FLAGS.items() if flag in flags}
    legacy_locked = bool(locked.intersection(LEGACY))
    if locked.intersection((*SLOTS, OUTER, WORKSPACE, MIXED, SYNC, *LEGACY)):
        locked.add(DYNAMIC)
    if locked.intersection((STAGES, AUTO, WORKSPACE, *LEGACY)) or base.get(AUTO) is False or AUTO not in supported:
        locked.add(MODE)
    locked.update(set(FLAGS) - supported)
    if base.get(WORKSPACE) not in (None, 0) or base.get(SYNC) is False or base.get(MIXED) is False:
        locked.update((*SLOTS, OUTER))
    if base.get(MODE) is not None and dict(base[MODE]).get("gm", 1) > 1:
        locked.update((*SLOTS, OUTER))
    variations = []
    if kind == "mix":
        if DYNAMIC not in locked:
            variations.append({DYNAMIC: False})
        if base.get(DYNAMIC) is not False:
            for slot, default in zip(SLOTS, (3, 2, 1)):
                if slot not in locked:
                    variations.extend({slot: n} for n in (1, 2, 3) if n != default)
            if OUTER not in locked:
                variations.append({OUTER: True})
        if DYNAMIC not in locked or base.get(DYNAMIC) is False:
            off = {} if base.get(DYNAMIC) is False else {DYNAMIC: False}
            if WORKSPACE not in locked and base.get(MODE) is None and not legacy_locked:
                variations.extend({**off, WORKSPACE: w} for w in (2, 4))
            if MIXED not in locked:
                variations.append({**off, MIXED: True})
            if BALANCE not in locked:
                variations.extend({**off, BALANCE: b} for b in (False, True))
            if PRELOAD not in locked:
                variations.append({**off, PRELOAD: False})
    if PRELOAD not in locked:
        variations.append({PRELOAD: False})
    if VF not in locked and kind != "cube":
        variations.append({VF: "ub-aware-op"})
    # Legacy controls are separate compatibility arms. Never combine with
    # mode, which would override the flags and create spurious search axes.
    if ((exhaustive or MODE not in supported) and base.get(MODE) is None and base.get(AUTO) is not False
            and base.get(STAGES) != 1 and AUTO in supported and kind != "vector"):
        if CUBE not in locked:
            variations.append({CUBE: "no-l0c"})
        if kind == "mix" and (DYNAMIC not in locked or base.get(DYNAMIC) is False):
            off = {} if base.get(DYNAMIC) is False else {DYNAMIC: False}
            if LOCAL not in locked:
                variations.append({**off, LOCAL: True})
            if SIDE not in locked:
                variations.extend({**off, SIDE: side} for side in ("only-cube", "only-vector"))
    if MODE not in locked:
        layers = {"vector": ("ub", ), "cube": ("l1", "l0c"), "mix": LAYERS}[kind]
        for values in product((1, 2), repeat=len(layers)):
            counts = dict.fromkeys(LAYERS, 1)
            counts.update(zip(layers, values))
            if not exhaustive and sum(v == 2 for v in values) > 1:
                continue
            changes = {}
            if counts["gm"] > 1:
                if base.get(DYNAMIC) is not False:
                    if DYNAMIC in locked:
                        continue
                    changes[DYNAMIC] = False
            variations.append({**changes, MODE: normalized_mode(counts), STAGES: None})
        # Include a matched pair with preload off. Only this controlled pair
        # is eligible for UB-only projection from a single marked anchor.
        if (kind != "cube" and (DYNAMIC not in locked or base.get(DYNAMIC) is False)
                and (PRELOAD not in locked or base.get(PRELOAD) is False)):
            fixed = {k: False for k in (DYNAMIC, PRELOAD) if k not in locked}
            for ub in (1, 2):
                counts = dict(gm=1, l1=1, l0c=1, ub=ub)
                variations.append({**fixed, MODE: normalized_mode(counts), STAGES: None})
    seen = set()
    for item in variations:
        key = tuple(sorted(item.items()))
        if key not in seen and any(base.get(k) != v for k, v in item.items()):
            seen.add(key)
            yield item
    if not exhaustive:
        return
    # Stream combined variants only in explicit offline enumeration. Automatic
    # tuning uses single-factor representatives above to bound cold compiles.
    axes = {}
    for item in variations:
        for k, v in item.items():
            if k not in (MODE, STAGES, DYNAMIC, *LEGACY):
                axes.setdefault(k, [None])
                if v not in axes[k]:
                    axes[k].append(v)
    modes = [{}] + [item for item in variations if MODE in item and PRELOAD not in item]
    if (AUTO in supported and not locked.intersection((STAGES, AUTO, WORKSPACE)) and not legacy_locked
            and base.get(MODE) is None):
        modes.append({STAGES: 1})
    routes = [{}, {DYNAMIC: False}] if kind == "mix" and DYNAMIC not in locked else [{}]
    for route, mode in product(routes, modes):
        if mode.get(DYNAMIC) is False and not route:
            continue
        dynamic = route.get(DYNAMIC, base.get(DYNAMIC, True))
        keys = [
            k for k in axes if not (dynamic and k in (WORKSPACE, BALANCE, MIXED))
            and not (not dynamic and k in (*SLOTS, OUTER)) and not (k == WORKSPACE and MODE in mode)
        ]
        for values in product(*(axes[k] for k in keys)):
            item = {**route, **mode, **{k: v for k, v in zip(keys, values) if v is not None}}
            key = tuple(sorted(item.items()))
            if item and key not in seen:
                seen.add(key)
                yield item


def estimate_candidate(ir, options, *, expected_target, dynamic_applied=None):
    """Evaluate a candidate after lowering, before placement. No compiler truth as input.

    TA slot expansion, splitting and VF fusion affect allocation shape and lifetimes.
    NPUIR may mark only a subset of buffers, even when a mode specifies a count.
    Keep requested policy separate from measured geometry for precisely this reason.
    """
    from .preplan import estimate_preplan_ub

    result = estimate_preplan_ub(ir, expected_target=expected_target)
    policy = None
    if result.hardware.target.startswith(("Ascend950", "Ascend910_95")):
        policy = resolve_a5_options(options, dynamic_applied=dynamic_applied)
    return result, policy


def project_ub_copies(baseline, count):
    """What-if placement of the *same* marked UB objects with a different copy count.

    Only useful for controlled experiments with a marked anchor. Callers must
    hold all other options and tiling fixed. Never extrapolate from single copies.
    """
    from dataclasses import replace
    from .memory_planner import plan_lite

    if type(count) is not int or count not in range(1, 129):
        raise ValueError("unsupported copy count")
    marks = {e.fixed_count for fn in baseline.functions for e in fn if e.fixed_count > 1}
    if len(marks) != 1:
        raise ValueError("need one unambiguous marked UB copy count")
    peaks = []
    for fn in baseline.functions:
        entries = [replace(e, fixed_count=count) if e.fixed_count > 1 else e for e in fn]
        plan = plan_lite(entries, multibuffer_num=1, ub_capacity_bytes=baseline.hardware.capacity_bytes,
                         entry_graph_complete=False)
        peaks.append(plan.predicted_peak_bytes)
    return max(peaks)
