# Ascend cost models

The TTIR model estimates a candidate kernel's body time. The UB model estimates how buffer counts affect UB usage for an Ascend 950 DynamicCV kernel.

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

## Autotune with the TTIR model

Add the opt-in policy to an existing autotuned kernel. The example retains at
least 25% of the candidates that pass early pruning.

```python
from triton.backends.ascend.testing import do_bench_npu

@triton.autotune(
    configs=configs,
    key=["n_elements"],
    prune_configs_by={"costmodel": {"top_k": 0.25}},
    do_bench=lambda fn, quantiles: do_bench_npu(fn),
)
@triton.jit
def kernel(...):
    ...
```

On an autotune cache miss TA uses the launch binder to build optimized TTIR and
binds runtime scalars and grid dimensions. The scoring request includes the
candidate's TileMix, workspace and DynamicCV settings. Candidates with equivalent
model inputs stay together, so this can retain more than the nominal budget.
An integer `top_k` sets a candidate count. The existing `early_config_prune`
can be used with this policy. The existing `perf_model` is an alternative scorer.

The runtime selects a shipped profile for recognised 910B and A5/David targets,
or uses `hardware_config` in the policy. A5 starts with the David V100 profile
as in [TA #1357](https://github.com/triton-lang/triton-ascend/pull/1357). Use a
profile calibrated for the target when validating ranking accuracy. Scoring
failures leave candidates available for benchmarking. If the primary shortlist
produces no usable measurement, the tuner retries the remaining candidates.
The final config is selected by the active benchmarker.

For a full-search comparison run the same workload without the costmodel
policy in a separate process with an isolated compilation cache. Include TTIR
generation, model scoring and fallback in the tuning wall time. For UB-budgeted
validation use the handoff runner below.

## Host-only fused-attention smoke test

From the repository root, use Python from the matching Triton-Ascend build:

```sh
python -m third_party.ascend.unittest.costmodel_ut.smoke_fused_attention \
  --output-dir /tmp/ascend-costmodel-attention
```

The command compiles the tutorial to TTIR and TTAdapter, captures the PlanComputeBlock snapshot and writes `model-results.json` with the 12-point UB delta matrix and TTIR timing estimates. An NPU device is optional for these stages. The default timing profile is the main repository's built-in 910B profile. Pass `--hardware-config` to select another profile and treat the timings as estimates under that profile.

See the [UB package](ub/README.md) for direct use with existing PlanComputeBlock IR.

The [NPU validation handoff](NPU_VALIDATION_HANDOFF.md) describes the high-priority case suites, the comparison rules, and the `npu_compare` runner and adapter contract.
