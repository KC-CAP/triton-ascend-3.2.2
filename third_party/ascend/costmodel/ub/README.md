# UB cost models

## Target-driven pre-PlanMemory estimate

The pre-PlanMemory model accepts one MLIR module with explicit buffers before
address placement. It reads `hacc.target`, `UB_SIZE` and `UB_ALIGN_SIZE` from the
compiler's device specification. It projects explicitly scoped UB allocations,
view aliases, local uses, loop liveness and multibuffer marks into PlanLite.
The same code accepts A2 and A5 IR. The estimate requires a consistent device
specification and statically sized UB allocations.

The estimate is advisory. It can differ from PlanMemory when inter-region
liveness, out-of-line calls, scratch allocation, or in-place reuse affect the
layout. `prune_allowed` is false. Runtime shortlist selection can reuse a probe
from one full anchor compile per compatible ordinary-multibuffer group. The anchor can run through full vendor
compilation.

## PlanComputeBlock DynamicCV model

This package ports the Python model from the [original UB modeling commit](https://github.com/Youngscc/triton-ascend/commit/81eb857dfc06619abbf38677d967a2f162ec781f).

The input is Ascend 950/A5 IR immediately after `plan-compute-block` with `vf_merge_level=0`. The model tracks SSA and buffer families, applies the AIV sub-block geometry and UB alignment, then evaluates the UB delta relative to `(intra_cache_num=1, multibuffer_num=1)`. It supports `intra_cache_num=1..3` and `multibuffer_num=1..4`. Pass `plan_compute_block_dump` to the backend's `ttir_to_linalg` helper to save this IR during a successful DynamicCV compilation.

From the repository root, supply the dump to the offline CLI:

```sh
python -m third_party.ascend.costmodel.ub \
  --ir after-plan-compute-block.mlir --intra-cache-num 3 \
  --multibuffer-num 4 --benchmark-runs 0 --format json
```

`UbCostModel.prepare` builds the reusable input and `evaluate_all` evaluates all twelve candidates. The initial result is a delta in bytes. Use `--baseline-certificate` with a compatible `PlanMemory` result to estimate absolute usage. The compiler manifest and baseline must match the IR, model and profile for a capacity verdict. Unsupported structures yield an inconclusive result. The package leaves compilation and candidate selection to the caller.

See the [cost model guide](../README.md) for a host-only run with the Ascend fused-attention tutorial.
