"""Exercise UB-aware autotune with real host lowering and simulated NPU measurements."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.backends.ascend import _apply_ascend_patch
from triton.backends.ascend.runtime import costmodel_runtime as cm
from triton.backends.compiler import GPUTarget
from triton.runtime.driver import driver

from third_party.ascend.unittest.costmodel_ut.smoke_costmodel_autotune import HostDriver
from third_party.ascend.unittest.costmodel_ut.smoke_fused_attention import compile_attention


class A5HostDriver(HostDriver):

    def get_current_target(self):
        return GPUTarget("npu", "Ascend950PR_9579", 0)


def exercise_budget(plan_ir):
    _apply_ascend_patch()
    driver.set_active(A5HostDriver())
    measured = []

    def do_bench(fn, quantiles):
        kernel = fn()
        measured.append(kernel.d)
        return float(4 - kernel.d)

    @triton.autotune(
        configs=[
            triton.Config(
                {
                    "BLOCK": 512,
                    "buf_slot_num_of_veccore": d,
                    "buf_slot_num_of_crosscore": 1,
                    "buf_slot_num_of_gm": 1,
                    "enable_preload": False,
                    "multibuffer_mode": {"ub": m, "gm": 1, "l1": 1, "l0c": 1},
                }, num_stages=None) for d, m in ((3, 4), (2, 2), (1, 1))
        ],
        key=["n_elements"],
        prune_configs_by={"costmodel": {"top_k": 1, "ub_budget_bytes": 72000, "vf_merge_level": 0}},
        do_bench=do_bench,
    )
    @triton.jit(do_not_specialize=["n_elements"])
    def add(x, out, n_elements, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(out + offsets, tl.load(x + offsets, offsets < n_elements), offsets < n_elements)

    add.compile_parallel = False
    tensors = [torch.zeros(512) for _ in range(2)]

    def score(item):
        config = item["config"]
        assert item["ub_coordinates"][0] == config.kwargs["buf_slot_num_of_veccore"]
        return config, 4.0 - config.kwargs["buf_slot_num_of_veccore"]

    for top_k, actual_peaks, expected_measurements, expected_winner, expected_anchors in (
        (1, {1: 65536, 2: 70016, 3: 78720}, [2], 2, [1]),
            # The model rejects d=3 even when its actual peak is low. A failed d=2 can only fall back to d=1.
        (1, {1: 65536, 2: 75000, 3: 70000}, [1], 1, [1]),
        (1.0, {1: 65536, 2: 75000, 3: 70000}, [1], 1, [1]),
    ):
        measured.clear()
        if expected_anchors:
            add.cache.clear()
        add.costmodel_options["top_k"] = top_k
        add.cache_results = expected_measurements == [2]
        anchors = []

        def compile_and_run(*args, **kwargs):
            d = kwargs["buf_slot_num_of_veccore"]
            if kwargs.get("warmup"):
                anchors.append(d)
            assert kwargs["autotune_ub_vf_merge_level"] == 0
            assert kwargs["autotune_ub_budget_bytes"] == 72000
            stdout = f"[AscendNPU IR] Allocated UB size = {8 * actual_peaks[d]} bits"
            peak_bits = cm.enforce_autotune_ub_budget(stdout, kwargs["autotune_ub_budget_bytes"])
            metadata = SimpleNamespace(autotune_ub_peak_bits=peak_bits, autotune_ub_plan_ir=plan_ir)
            return SimpleNamespace(d=d, metadata=metadata)

        # Keep this fixed three-point fixture independent of host compiler capabilities.
        with patch.object(add, "_automatic_ub_search_key", return_value=None), \
                patch.object(cm, "costmodel_bench", score), patch.object(add.fn, "run", compile_and_run):
            assert add[(1, )](*tensors, 512).d == expected_winner
            assert measured == expected_measurements, measured
            assert anchors == expected_anchors, anchors
            # An autotune cache hit reuses the verified config without more do_bench calls.
            assert add[(1, )](*tensors, 512).d == expected_winner
            assert measured == expected_measurements, measured
            assert anchors == expected_anchors, anchors
            if add.cache_results:
                add.cache.clear()
                assert add[(1, )](*tensors, 512).d == expected_winner
                assert measured == expected_measurements, measured
        print(f"Simulated UB budget autotune measured d={measured}; selected d={expected_winner}")

    override = triton.runtime.Heuristics(add.fn, add.arg_names, {"autotune_ub_budget_bytes": lambda _: None})
    with patch.object(add, "fn", override):
        try:
            add[(1, )](*tensors, 512)
        except ValueError as error:
            assert "heuristics cannot set the internal costmodel UB options" in str(error)
        else:
            raise AssertionError("a heuristic overwrote the UB budget")


if __name__ == "__main__":
    with TemporaryDirectory() as tmpdir:
        _, plan = compile_attention(Path(tmpdir))
        exercise_budget(plan)
