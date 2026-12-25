"""A5 compiler fields and effective-option diagnostics."""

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
INACTIVE = ("tile_mix_vector_loop", "tile_mix_cube_loop", MERGE)
FIELDS = (DYNAMIC, *SLOTS, OUTER, PRELOAD, BALANCE, WORKSPACE, MIXED, SYNC, VF, MODE, STAGES, AUTO, *LEGACY, *INACTIVE)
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
    ignored = set(INACTIVE).intersection(opt)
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
