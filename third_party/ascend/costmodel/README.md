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

## Host-only fused-attention smoke test

From the repository root, use Python from the matching Triton-Ascend build:

```sh
python -m third_party.ascend.unittest.costmodel_ut.smoke_fused_attention \
  --output-dir /tmp/ascend-costmodel-attention
```

The command compiles the tutorial to TTIR and TTAdapter, captures the PlanComputeBlock snapshot and writes `model-results.json` with the 12-point UB delta matrix and TTIR timing estimates. An NPU device is optional for these stages. The default timing profile is the main repository's built-in 910B profile. Pass `--hardware-config` to select another profile and treat the timings as estimates under that profile.

See the [UB package](ub/README.md) for direct use with existing PlanComputeBlock IR.

The [NPU validation handoff](NPU_VALIDATION_HANDOFF.md) describes the high-priority case suites, the comparison rules, and the `npu_compare` runner and adapter contract.
