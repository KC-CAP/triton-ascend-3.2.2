# Ascend cost models

The TTIR model estimates a candidate kernel's body time. The UB package provides a
target-driven pre-PlanMemory estimate and a specialized incremental model for
Ascend 950 DynamicCV. See the [UB models](ub/README.md) for supported inputs and
validation.

## TTIR performance

Use a Triton-Ascend build with `TRITON_ASCEND_ENABLE_COSTMODEL_INPROC=ON`. You can pass the options used by the compiler alongside existing argument bindings and a hardware configuration:

```python
from triton.backends.ascend.runtime.costmodel_runtime import costmodel_bench

config, latency_us = costmodel_bench({
    "config": "workspace_2",
    "ttir": ttir,
    "arg_bindings": "pid_x=0",
    "hardware_config": "third_party/ascend/costmodel/configs/ascend_910b.json",
    "compile_params": "set_workspace_multibuffer=2,multibuffer=true",
})
```

The pipeline uses vTriton's [TileMix](https://github.com/tilesim/vTriton/pull/44), [workspace multibuffer](https://github.com/tilesim/vTriton/pull/46) and [DynamicCV](https://github.com/tilesim/vTriton/pull/54) adjustments when eligible. To enable DynamicCV segment scheduling, set `ASCEND_COSTMODEL_DYNAMIC_CV_SEGMENT_DAG_MODEL=1` and pass `enable_dynamic_cv_pipeline=true,compile_on_910_95=true,intra_cache_num=3,inter_cache_num=1,load_cache_num=1`. For model selection and skip diagnostics use `run_costmodel` with a `compile-params=...` option.

## Autotune with UB and TTIR models

Both `autotune` and `max_autotune` accept a `costmodel` policy. This example
targets 25% of the candidates remaining after UB filtering.

```python
from triton.backends.ascend.testing import do_bench_npu

@triton.autotune(
    configs=configs,
    key=["n_elements"],
    prune_configs_by={"costmodel": {"enable_ub": True, "enable_perf": True, "top_k": 0.25}},
    do_bench=lambda fn, quantiles: do_bench_npu(fn),
)
@triton.jit
def kernel(...):
    ...
```

| Policy | UB filter | TTIR ranking | Automatic compiler option expansion |
| --- | --- | --- | --- |
| Omitted, supported default path without a custom scorer | On | Off | On |
| `False` | Off | Off | On |
| `True` or `{"top_k": 0.25}` | On | On | On |
| `{"enable_perf": False}` | On | Off | On |
| `{"enable_ub": False}` | Off | On | On |
| `{"enable_ub": False, "enable_perf": False}` | Off | Off | On |

All modes expand the same supported compiler options, including the baseline
with both models disabled. Expansion respects compiler capabilities, explicit
parameter values and the existing launch constraints.
The original `early_config_prune` runs before this expansion. A custom
`perf_model` can rank the expanded pool. To combine it with UB filtering,
set `enable_perf=False` and use the outer `top_k` for the custom scorer.

On an autotune cache miss TA uses the launch binder to build optimized TTIR and
binds runtime scalars and grid dimensions. The scoring request includes the
candidate's TileMix, workspace and DynamicCV settings. Candidates with equivalent
model inputs stay together, so this can retain more than the nominal budget.
An integer `top_k` sets a candidate count. A fraction applies to the remaining
pool, rounded up. With `enable_perf=False` or enough slots for the whole pool,
TA skips timing model calls. UB-only mode still uses frontend IR and may
compile anchors or collect per-candidate planning IR.

The runtime selects a shipped profile for recognized 910B and A5/David targets,
or uses `hardware_config` in the policy. A5 starts with the David V100 profile
as in [TA #1357](https://github.com/triton-lang/triton-ascend/pull/1357). Use a
profile calibrated for the target when validating ranking accuracy. Scoring
failures leave candidates available for benchmarking. If the primary shortlist
produces no usable measurement, the tuner retries the remaining candidates.
The final config is selected by the active benchmarker.

For a full-search comparison disable both models and keep expansion identical.
Use an isolated cache for each run, verify the candidate identities and include
TTIR generation, anchor compilation, scoring and fallback in the tuning wall time.

## Automatic UB capacity in a cost-model shortlist

On Ascend 910B, the Ascend `autotune` and `max_autotune` entry points can use
the UB model with the existing tiling configs alone. TA keeps the base choices
and expands the supported compiler options that the caller leaves adjustable.
For ordinary buffering, this can add a single-stage candidate and toggle UB
saving. On A5, TA can expand supported CV, multibuffer and VF options.

On an Ascend cost-model shortlist without a software `ub_budget_bytes`
override, TA can read the effective UB limit and alignment from the compiler
IR of one compiled anchor per compatible candidate group. No device profile or
numeric budget is needed for this UB estimate. Groups have the same target,
TTIR, runtime bindings and other compilation options.

- On Ascend 910B with explicit buffers, group stage 1 and stage 2
  when they switch auto-multibuffer off and on. Compile the enabled anchor to
  obtain the pre-PlanMemory allocation graph and project the disabled candidate
  by removing the extra ordinary buffer copies.
- On A5, ordinary stage choices use their own pre-PlanMemory allocations.
  A controlled UB-only change can share a two-copy anchor when DynamicCV
  and preload are off, multibuffering is enabled, and GM, L1 and L0C each
  request one copy. If the marks do not support projection, TA probes
  the other candidate separately.
- For a compatible DynamicCV pipeline, reuse the existing `(1,1)` anchor and
  the incremental model. The compiler UB peak and hardware specification come
  from the anchor compile. AIV sub-block binding must be visible in the
  planning IR before its incremental estimates are used.

Predicted overflows are excluded before scoring and never enter fallback.
In the A5 hardware-capacity path, missing estimates and inconsistent limits
are classified as `unknown_overflow_risk` and excluded from scoring and
benchmarking. Count them separately from predicted overflows. An empty
eligible set raises an error. The explicit software budget retains its own
validation policy.

After a successful A5 probe, TA stores the capacity and modeled peaks alongside
the compiled kernel. If a later warmup returns that kernel without running the
probe, TA looks up the prediction by kernel hash, target, strategy and buffer
coordinates. A binary built without UB modeling can lack this record. To
compare cold and warm behavior, start with an isolated compilation cache,
enable UB modeling on the first run and keep the compilation cache for the
second run. Disable autotune result caching for both runs.

The pre-plan estimator follows SCF result and loop-carried storage aliases
and a subset of same-index VF transfers. Equal-sized, equally aligned aliases
share one storage entry with the maximum marked copy count. The single-copy
peak and the incremental peak are reported independently.

## Autotune within a UB budget on A5

For a DynamicCV kernel, include `(1,1)` with each tile's candidate buffer
counts. This example assumes `BLOCK_M` and `BLOCK_N` are kernel `constexpr`
parameters. `num_stages=None` allows the explicit `multibuffer_mode`.

```python
configs = [
    triton.Config({
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "enable_dynamic_cv_pipeline": True,
        "enable_preload": False,
        "buf_slot_num_of_veccore": d,
        "buf_slot_num_of_crosscore": 1,
        "buf_slot_num_of_gm": 1,
        "multibuffer_mode": {"ub": m, "gm": 1, "l1": 1, "l0c": 1},
    }, num_stages=None)
    for block_m, block_n in [(64, 128), (128, 64)]
    for d, m in [(1, 1), (2, 2), (3, 4)]
]

prune_configs_by = {"costmodel": {
    "top_k": 0.5,
    "ub_budget_bytes": 224 * 1024,
    "ub_margin_bytes": 4 * 1024,
    "vf_merge_level": 0,
}}
```

Pass these to `@triton.autotune`. The A5 UB model uses the compiler peak and
PlanComputeBlock IR from one existing `(1,1)` candidate for each family with
the same TTIR, launch bindings and other compiler options. The model adds the
predicted UB delta for `d=1..3` and `m=1..4` to that measured compiler peak.
The model profile requires `enable_preload=False` and `vf_merge_level=0`. For
matching candidates the compiler also disables VF operand substitution to match
that profile. Other A5 vector or mixed candidates use their normal compilation
settings and their BiSheng UB reports still enforce the budget.

For this explicit software budget the UB gate excludes estimates above
`ub_budget_bytes + ub_margin_bytes` (default margin zero). TA still checks the
peak reported by BiSheng during normal compilation against the original budget.
A candidate with a missing compiler UB report or a reported peak above budget is ineligible.
The eligible candidate with the best measured time wins. `top_k=1.0` skips
performance ranking and preserves the UB filter.
Candidates that differ only in ordinary UB multibuffer count can receive the same
TTIR score. Their UB predictions can still affect which candidates are measured.

For a ranking-only comparison, compare shortlist mode with `top_k=1.0` at the same budget and
compiler settings. Report selection regret against the fastest eligible candidate,
compiled and measured candidate counts, and end-to-end autotune time including
baseline compilation. See the handoff runner below.

## Host-only fused-attention smoke test

From the repository root, use Python from the matching Triton-Ascend build:

```sh
python -m third_party.ascend.unittest.costmodel_ut.smoke_fused_attention \
  --output-dir /tmp/ascend-costmodel-attention
```

The command compiles the tutorial to TTIR and TTAdapter, captures the PlanComputeBlock snapshot and writes `model-results.json` with the 12-point UB delta matrix and TTIR timing estimates. An NPU device is optional for these stages. The default timing profile is the main repository's built-in 910B profile. Pass `--hardware-config` to select another profile and treat the timings as estimates under that profile.

To exercise the actual autotune entry point with a host-generated PlanComputeBlock
snapshot and simulated compiler reports and NPU timings, run
`python -m third_party.ascend.unittest.costmodel_ut.smoke_ub_budget_autotune`.

See the [UB package](ub/README.md) for direct use with existing PlanComputeBlock IR.

The [NPU validation handoff](NPU_VALIDATION_HANDOFF.md) describes the high-priority case suites, the comparison rules, and the `npu_compare` runner and adapter contract.
