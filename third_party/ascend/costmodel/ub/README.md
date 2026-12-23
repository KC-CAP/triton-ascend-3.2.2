# UB cost model

## A5 automatic rescue

Use the original operator unchanged. [TTAdapter rescue](../A5_TTADAPTER_UB_RESCUE.md)
expands a full three-feature matrix only after every original config fails with
confirmed UB overflow. See [adapter.py](adapter.py) for the standalone numerical
model and [ub_rescue.py](../../backend/runtime/ub_rescue.py) for integration.

## PlanComputeBlock DynamicCV model (separate analysis)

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
