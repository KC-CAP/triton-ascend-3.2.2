import unittest
from dataclasses import replace

from third_party.ascend.costmodel.ub import UbCostModel, UnsupportedModelError, make_baseline_certificate

PLAN_IR = """
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.inter_core_buf_count = 1 : i32, ssbuffer.intra_buf_count = 1 : i32, ssbuffer.load_store_buf_count = 1 : i32} {
  func.func @kernel(%output: memref<?xf16> {tt.tensor_kind = 1 : i32}) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %c1 step %c1 {
      %dst = memref.reinterpret_cast %output to offset: [0], sizes: [64, 64], strides: [64, 1] {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf16> to memref<64x64xf16>
      %value = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : tensor<64x64xf16>
      bufferization.materialize_in_destination %value in writable %dst {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<64x64xf16>, memref<64x64xf16>) -> ()
    }
    return
  }
}
"""


class UbModelTest(unittest.TestCase):

    def test_vector_store_accounts_for_aiv_split_and_extra_buffer_slots(self):
        model = UbCostModel()
        prepared = model.prepare(PLAN_IR, vf_merge_level=0)
        result = model.evaluate(prepared, intra_cache_num=1, multibuffer_num=4)
        # 64 * 64 f16 elements split across two AIV sub-blocks, with three extra slots.
        self.assertEqual(result.total_from_11_bytes, 12288)
        self.assertEqual(result.verdict, "unknown")
        self.assertFalse(result.prune_allowed)

    def test_cached_graph_still_checks_baseline_against_current_input(self):
        model = UbCostModel()
        count_two = PLAN_IR.replace("ssbuffer.intra_buf_count = 1", "ssbuffer.intra_buf_count = 2")
        model.prepare(count_two)
        prepared = model.prepare(PLAN_IR)
        certificate = make_baseline_certificate(prepared, ub_peak_bytes=4096, no_reuse_required_bytes=4096,
                                                used_reuse=False)
        mismatched = replace(certificate, ir_sha256="0" * 64)
        with self.assertRaisesRegex(UnsupportedModelError, "raw IR identity"):
            model.evaluate(prepared, intra_cache_num=1, multibuffer_num=1, baseline=mismatched)

    def test_packed_loads_with_the_same_local_ssa_names_use_their_scope_owner(self):
        packed_load = """
      %NAME = scope.scope : () -> tensor<SIZEx64xf16> {
        %view = memref.reinterpret_cast %input to offset: [0], sizes: [SIZE, 64], strides: [64, 1] : memref<?xf16> to memref<SIZEx64xf16>
        %alloc = memref.alloc() : memref<SIZEx64xf16>
        memref.copy %view, %alloc : memref<SIZEx64xf16> to memref<SIZEx64xf16>
        %tensor = bufferization.to_tensor %alloc restrict writable : memref<SIZEx64xf16>
        scope.return %tensor : tensor<SIZEx64xf16>
      } {ssbuffer.block_id = BLOCK : i32, ssbuffer.core_type = "CORE", ssbuffer.load}
"""
        packed_cube = packed_load.replace("NAME", "cube").replace("SIZE", "32").replace("BLOCK",
                                                                                        "2").replace("CORE", "CUBE")
        packed_vector = packed_load.replace("NAME", "vector").replace("SIZE",
                                                                      "64").replace("BLOCK",
                                                                                    "3").replace("CORE", "VECTOR")
        ir = PLAN_IR.replace("func.func @kernel(",
                             "func.func @kernel(%input: memref<?xf16> {tt.tensor_kind = 0 : i32}, ")
        ir = ir.replace("      %dst =", packed_cube + packed_vector + "      %dst =")
        prepared = UbCostModel().prepare(ir)
        self.assertFalse(prepared.blockers)
        self.assertEqual(
            [(buffer.classification, buffer.logical_shape) for buffer in prepared.excluded_buffers],
            [("non_ub_cube_gm_load", (32, 64)), ("fixed_gm_load", (64, 64))],
        )
        self.assertEqual(prepared.ordinary_step_table_bytes[0], 4096)
