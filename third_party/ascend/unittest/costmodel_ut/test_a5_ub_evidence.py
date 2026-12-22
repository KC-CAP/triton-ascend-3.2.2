"""Device-free tests for A5 probing and copy accounting."""
import importlib.util
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from third_party.ascend.costmodel.ub.model_types import UnsupportedModelError
from third_party.ascend.costmodel.ub.parameters import project_ub_copies
from third_party.ascend.costmodel.ub.preplan import estimate_preplan_ub, read_ub_hardware, select_ub_snapshot

_PATH = Path(__file__).resolve().parents[2] / "backend/ub_probe.py"
_SPEC = importlib.util.spec_from_file_location("ub_probe_under_test", _PATH)
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)

IR = """module attributes {hacc.target = #hacc.target<"Ascend950">,
    #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>} {
  func.func @kernel() {
    %a = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
    %view = memref.cast %a : memref<64xi8, #hivm.address_space<ub>> to memref<?xi8, #hivm.address_space<ub>>
    annotation.mark %a {hivm.multi_buffer = 2 : i32}
    annotation.mark %view {hivm.multi_buffer = 2 : i32}
    %b = memref.alloc() : memref<32xi8, #hivm.address_space<ub>>
    test.consume %view, %b
    return
  }
}"""


@pytest.mark.parametrize("device", ["Ascend950PR_9579", "Ascend950DT_1234", "Ascend950PR", "Ascend950"])
def test_hacc_alias_keeps_original_target(device):
    hw = read_ub_hardware(IR, expected_target=device)
    assert (hw.target, hw.capacity_bytes) == ("Ascend950", 253952)
    assert read_ub_hardware(IR.replace("Ascend950", device), expected_target="Ascend950").target == device
    for other in ("Ascend9500", "Ascend950Fake", "Ascend910B2"):
        with pytest.raises(UnsupportedModelError, match="target"):
            read_ub_hardware(IR, expected_target=other)


def test_a5_last_plain_plan_and_absolute_copy_counts():
    header = "// -----// IR Dump Before PlanMemory (hivm-plan-memory)\n"
    diagnostics = header + IR.replace("64xi8", "512xi8") + "\n" + header + IR
    selected = select_ub_snapshot(diagnostics)
    assert "512xi8" not in selected
    estimate = estimate_preplan_ub(selected)
    assert estimate.single_copy_peak_bytes == 96
    assert estimate.multibuffer_delta_bytes == 64
    assert estimate.estimated_peak_bytes == 160
    assert project_ub_copies(estimate, 1) == 96
    assert project_ub_copies(estimate, 2) == 160
    assert project_ub_copies(estimate, 3) == 224
    assert select_ub_snapshot(diagnostics + "\nretrying compilation") is None


def test_deallocation_does_not_extend_last_data_use():
    ir = IR.replace("test.consume %view, %b", "test.consume %view\n    test.consume %b\n    memref.dealloc %a")
    result = estimate_preplan_ub(ir)
    a, b = result.functions[0]
    assert a.lifetimes[0].end < b.lifetimes[0].start


def test_inplace_vf_merges_storage_before_copy_expansion():
    vf = """func.func @vf(%arg0: memref<64xi8>, %arg1: memref<64xi8>) {
    %r = vector.transfer_read %arg0[%c0], %pad : memref<64xi8>, vector<64xi8>
    vector.transfer_write %r, %arg1[%c0] : vector<64xi8>, memref<64xi8>
    return
  }
  """
    ir = IR.replace("func.func @kernel", vf + "func.func @kernel").replace("32xi8", "64xi8")
    ir = ir.replace(
        "test.consume %view, %b", """test.produce %a
    func.call @vf(%a, %b) {hivm.vector_function} : (memref<64xi8>, memref<64xi8>) -> ()
    test.consume %b""")
    est = estimate_preplan_ub(ir)
    assert (est.single_copy_peak_bytes, est.multibuffer_delta_bytes, est.estimated_peak_bytes) == (64, 64, 128)
    for blocked in (ir.replace("test.consume %b", "test.consume %a, %b"), ir.replace("%arg1[%c0]", "%arg1[%c1]")):
        assert estimate_preplan_ub(blocked).estimated_peak_bytes == 192


@pytest.mark.parametrize("copies", [1, 2])
def test_branch_results_share_one_storage_before_expanding_copies(copies):
    ir = IR.partition("    %a =")[0] + """
    %a = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
    %out = scf.if %cond -> (memref<64xi8, #hivm.address_space<ub>>) {
      %tmp = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
      annotation.mark %tmp {hivm.multi_buffer = COPIES : i32}
      scf.yield %tmp : memref<64xi8, #hivm.address_space<ub>>
    } else {
      %tmp = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
      annotation.mark %tmp {hivm.multi_buffer = COPIES : i32}
      scf.yield %tmp : memref<64xi8, #hivm.address_space<ub>>
    }
    test.consume %out, %a
    return
  }
}""".replace("COPIES", str(copies))
    est = estimate_preplan_ub(ir)
    assert est.single_copy_peak_bytes == 128
    assert est.estimated_peak_bytes == 64 + 64 * copies
    assert est.multibuffer_delta_bytes == 64 * (copies - 1)


def test_loop_init_and_yield_share_storage_by_result_position():
    ir = IR.partition("    %a =")[0] + """
    %a = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
    %b = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
    %res:2 = scf.while (%i = %a, %j = %b) : (T, T) -> (T, T) {
      scf.condition(%cond) %i, %j : T, T
    } do {
    ^bb0(%arg0: T, %arg1: T):
      %c = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
      annotation.mark %c {hivm.multi_buffer = 2 : i32}
      scf.yield %arg0, %c : T, T
    }
    test.consume %res#0, %res#1
    return
  }
}"""
    est = estimate_preplan_ub(ir)
    a, b, c = est.functions[0]
    assert a.alias_group is None and b.alias_group == c.alias_group == "%b"
    assert est.estimated_peak_bytes == 192


def test_probe_uses_advertised_pass_and_only_retries_unknown_pass():
    command = ["compiler", "input"]
    run = Mock(return_value="ok")
    plain = "--mlir-print-ir-before=hivm-plan-memory"
    probe.run_ub_probe(run, command, "  --hivm-plan-memory  Plan buffers", register_based=True)
    assert plain in run.call_args.args[0]
    error = subprocess.CalledProcessError(1, command, stderr=b"error: unknown pass 'hivm-plan-memory-regbase'")
    run = Mock(side_effect=[error, "ok"])
    with probe.capture_ub_probe() as capture:
        assert probe.run_ub_probe(run, command, "--mlir-print-ir-before=<pass>", register_based=True) == "ok"
    assert capture["vendor_calls"] == 2
    assert plain + ",hivm-plan-memory-regbase" in run.call_args_list[0].args[0]
    assert plain in run.call_args_list[1].args[0]
    assert command == ["compiler", "input"]
    real = subprocess.CalledProcessError(1, command,
                                         stderr=b"error: UB overflow, requires 1024 bits while 768 bits available")
    run = Mock(side_effect=real)
    with pytest.raises(subprocess.CalledProcessError):
        probe.run_ub_probe(run, command, "", register_based=True)
    run.assert_called_once()
