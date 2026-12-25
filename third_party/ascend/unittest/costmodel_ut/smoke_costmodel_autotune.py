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
        return GPUTarget("npu", "Ascend950PR_9579", 0)

    def get_current_device(self):
        return 0


def main():
    _apply_ascend_patch()
    driver.set_active(HostDriver())

    @triton.autotune(
        configs=[triton.Config({"BLOCK": block}, num_warps=8, num_stages=2) for block in (2048, 512, 1024)],
        key=["n_elements"],
    )
    @triton.jit(do_not_specialize=["n_elements"])
    def add(x, y, out, n_elements, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        tl.store(out + offsets, tl.load(x + offsets, mask) + tl.load(y + offsets, mask), mask)

    tensors = [torch.zeros(512) for _ in range(3)]
    measured = []

    def benchmark(*args, configs, **kwargs):
        measured.extend(configs)
        return {config: float(config.kwargs["BLOCK"]) for config in configs}

    with (
            patch.object(costmodel_runtime, "costmodel_bench", side_effect=AssertionError("premature scoring")),
            patch.object(add, "_batch_bench", benchmark),
            patch.object(add.fn, "run", side_effect=lambda *args, **kwargs: kwargs["BLOCK"]),
    ):
        add[lambda meta: (triton.cdiv(meta["n_elements"], meta["BLOCK"]), )](*tensors, 512)
    assert add.best_config.kwargs["BLOCK"] == 512
    assert len(measured) == 3
    from collections import Counter

    stats = Counter()
    named_args = dict(zip(add.arg_names, [*tensors, 512]))
    scores = {}
    for config in measured:
        values, _ = costmodel_runtime.score_rescue_configs(add.fn, config, named_args, {"grid": (1, )}, [config],
                                                           add.costmodel_options, stats)
        scores.update(values)
    assert stats["score_calls"] == len(scores) == 3
    assert all(math.isfinite(value) for value in scores.values())
    print("Native TTIR model scores", scores)


if __name__ == "__main__":
    main()
