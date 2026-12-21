"""Exercise the autotune cost model with the native library and a simulated benchmark."""

import math
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.backends.ascend import _apply_ascend_patch
from triton.backends.ascend.runtime import costmodel_runtime
from triton.backends.compiler import GPUTarget
from triton.runtime.driver import driver


class HostDriver:

    def get_current_target(self):
        return GPUTarget("npu", "Ascend910B4", 0)

    def get_current_device(self):
        return 0


def main():
    _apply_ascend_patch()
    driver.set_active(HostDriver())

    @triton.autotune(
        configs=[triton.Config({"BLOCK": block}, num_warps=8, num_stages=2) for block in (2048, 512, 1024)],
        key=["n_elements"],
        prune_configs_by={"costmodel": {"enable_ub": False, "top_k": 0.25}},
    )
    @triton.jit(do_not_specialize=["n_elements"])
    def add(x, y, out, n_elements, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        tl.store(out + offsets, tl.load(x + offsets, mask) + tl.load(y + offsets, mask), mask)

    model_results = {}
    score = costmodel_runtime.costmodel_bench

    def record(item):
        config, duration = score(item)
        assert "arg3=512" in item["arg_bindings"], item["arg_bindings"]
        assert "num_stages=2" in item["compile_params"], item["compile_params"]
        model_results[config.kwargs["BLOCK"]] = duration
        return config, duration

    tensors = [torch.zeros(512) for _ in range(3)]
    for primary_failure in (None, "timing", "compilation"):
        add.cache.clear()
        measured = []

        def benchmark(*args, configs, **kwargs):
            blocks = [config.kwargs["BLOCK"] for config in configs]
            measured.extend(blocks)
            if primary_failure == "compilation" and blocks == [512]:
                raise RuntimeError("simulated failure compiling all primary configurations")
            return {
                config: math.inf if primary_failure and config.kwargs["BLOCK"] == 512 else float(config.kwargs["BLOCK"])
                for config in configs
            }

        with (
                patch.object(add, "_automatic_ub_search_key", return_value=None),
                patch.object(costmodel_runtime, "costmodel_bench", record),
                patch.object(add, "_batch_bench", benchmark),
                patch.object(add.fn, "run", side_effect=lambda *args, **kwargs: kwargs["BLOCK"]),
        ):
            add[lambda meta: (triton.cdiv(meta["n_elements"], meta["BLOCK"]), )](*tensors, 512)
        winner = add.best_config.kwargs["BLOCK"]
        expected = [512, 1024, 2048] if primary_failure else [512]
        assert measured == expected, measured
        assert winner == (1024 if primary_failure else 512), winner
        print(f"Simulated benchmark calls={measured}, selected block={winner}")

    assert set(model_results) == {512, 1024, 2048} and all(math.isfinite(value) for value in model_results.values())
    print("Native TTIR model scores:", model_results)


if __name__ == "__main__":
    main()
