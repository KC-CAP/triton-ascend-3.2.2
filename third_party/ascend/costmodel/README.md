# Ascend cost models

The TTIR model estimates candidate kernel time. A5 automatic overflow rescue uses
[paired TTAdapter and pre-PlanMemory HIVM estimates](A5_TTADAPTER_UB_RESCUE.md). The original
[PlanComputeBlock model](ub/README.md) remains available for separate analysis.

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

## A5 autotune and max_autotune

The A5 tuner uses the original pool first, including existing user pruning callbacks.
Only confirmed UB overflow on **every** original candidate triggers
[three-feature expansion](A5_TTADAPTER_UB_RESCUE.md). Other targets bypass this path.
The tuner tries tilings in order of smallest observed excess over capacity.
It stops at the first tiling with valid measurements. Required bytes order the
tilings. The model estimates each candidate's absolute peak from the IR pair.

| `prune_configs_by["costmodel"]` | UB filtering | TTIR scores | Default candidate ratio |
|---|---|---|---|
| omitted, `True` or `{}` | yes | yes | 100% |
| `{"enable_perf": False}` | yes | no | 100% |
| `{"enable_ub": False}` | no | yes | 100% |
| `False` | no | no | 100% |

With UB filtering enabled, only known peaks at or below capacity advance
to TTIR scoring and trial compilation. Unknown and over-budget candidates
remain visible in `ub_rescue_results`. The default `top_k=1.0` keeps all
UB-eligible representatives in enumeration order. Verified static vector aliases
record `shared_with` instead of running another trial. Check `ub_rescue_stats` for
counts and `ub_rescue_results` for predictions keyed by Config.

For ranking experiments use `prune_configs_by={"costmodel": {"top_k": 0.5}}`.
A fraction selects a share of scored candidates. An integer selects a count.
Unscored candidates and ties within an equivalent input group remain eligible.
Only if the entire first selection produces no usable measurements does
the tuner try the remaining UB-eligible groups. Each tiling shares one performance TTIR.
Only the options supported by the native timing model distinguish scores.
The A5 profile defaults to `ascend_davidv100.json` and accepts a `hardware_config` override.

The [A5 VF model](A5_VF_UB_MODEL.md) can replay fusion and vectorization
on matching baseline layouts to estimate UB before trial compilation.
Only the optional offline instruction check uses a VfSimulator catalog.

## Host-only fused-attention smoke test

From the repository root, use Python from the matching Triton-Ascend build:

```sh
python -m third_party.ascend.unittest.costmodel_ut.smoke_fused_attention \
  --output-dir /tmp/ascend-costmodel-attention
```

The command compiles the tutorial to TTIR and TTAdapter, captures the PlanComputeBlock snapshot and writes `model-results.json` with the 12-point UB delta matrix and TTIR timing estimates. An NPU device is optional for these stages. The default timing profile is the main repository's built-in 910B profile. Pass `--hardware-config` to select another profile and treat the timings as estimates under that profile.

Run `python -m third_party.ascend.unittest.costmodel_ut.smoke_costmodel_autotune`
to check the original tuning path and the separate native TTIR scoring helper.
The host-only rescue matrix tests live in `test_adapter_rescue.py`.

See the [UB package](ub/README.md) for direct use with existing PlanComputeBlock IR.

The [NPU validation handoff](NPU_VALIDATION_HANDOFF.md) describes the high-priority case suites, the comparison rules, and the `npu_compare` runner and adapter contract.
