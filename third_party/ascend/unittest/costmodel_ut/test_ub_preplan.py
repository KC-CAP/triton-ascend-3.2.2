import unittest

from third_party.ascend.costmodel.ub import LifeInterval, MemoryEntry, UnsupportedModelError, plan_lite
from third_party.ascend.costmodel.ub.preplan import estimate_preplan_ub


def preplan_ir(target, capacity_bits, alignment_bits):
    return f'''module attributes {{hacc.target = #hacc.target<"{target}">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", {capacity_bits} : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", {alignment_bits} : i32>>>}} {{
  func.func @kernel() {{
    %a = memref.alloc() : memref<33xi8, #hivm.address_space<ub>>
    annotation.mark %a {{hivm.multi_buffer = 2 : i32}} : memref<33xi8, #hivm.address_space<ub>>
    %b = memref.alloc() {{alignment = 64 : i64}} : memref<15xi8, #hivm.address_space<ub>>
    hivm.hir.test_read %a, %b : memref<33xi8, #hivm.address_space<ub>>, memref<15xi8, #hivm.address_space<ub>>
    return
  }}
}}'''


class PreplanUbTest(unittest.TestCase):

    def test_regbase_snapshot_selection_and_sibling_allocations(self):
        from third_party.ascend.costmodel.ub.preplan import select_ub_snapshot
        ir = preplan_ir("Ascend950PR", 1024, 256)
        header = "// -----// IR Dump Before PlanMemoryRegBase (hivm-plan-memory-regbase)\n"
        log = header + ir + "\n" + header + ir.replace("33xi8", "65xi8")
        self.assertIn("65xi8", select_ub_snapshot(log))
        self.assertIsNone(select_ub_snapshot(log + "\nretrying compilation"))
        ir = ir.replace(
            "    return", """    scf.if %cond {
      %t = memref.alloc() : memref<1024xi8, #hivm.address_space<ub>>
    } else {
      %t = memref.alloc() : memref<1xi8, #hivm.address_space<ub>>
    }
    return""")
        model = estimate_preplan_ub(ir)
        self.assertEqual([e.size_bytes for e in model.functions[0]], [33, 15, 1024, 1])

    def test_a5_resolution_and_conditional_dynamic(self):
        from third_party.ascend.costmodel.ub import parameters as p
        self.assertEqual(len(set(p.FIELDS)), 20)
        opts = {p.SIDE: "only-cube", p.WORKSPACE: 4, p.VF: "ub-aware-op", p.MERGE: 1, p.INACTIVE[0]: 4}
        branches = p.resolve_a5_options(opts)["conditional"]
        self.assertEqual(branches["applied"]["workspace"], 0)
        self.assertEqual(branches["applied"]["slots"], (3, 2, 1))
        self.assertEqual(branches["fallback"]["mix_mode"]["gm"], 4)
        self.assertEqual(branches["fallback"]["mix_mode"]["ub"], 1)
        self.assertEqual(branches["fallback"]["merge"], 0)
        self.assertIn(p.INACTIVE[0], branches["fallback"]["ignored"])
        for stage, auto in ((1, False), (2, True), (3, True)):
            self.assertEqual(p.resolve_a5_options({p.DYNAMIC: False, p.STAGES: stage})["automatic"], auto)
        mode = dict(gm=2, l1=2, l0c=1, ub=2)
        mixed = p.resolve_a5_options({**opts, p.MODE: mode}, dynamic_applied=False)
        self.assertEqual(mixed["workspace"], 2)
        self.assertEqual(mixed["mix_mode"], mode)
        self.assertIn(p.SIDE, mixed["ignored"])
        with self.assertRaises(ValueError):
            p.resolve_a5_options({p.STAGES: 2, p.MODE: mode})

    def test_a5_space_and_projection(self):
        from third_party.ascend.costmodel.ub import parameters as p
        flags = tuple(p.FLAGS.values())
        cases = list(p.a5_variants({}, (), flags, "mix", exhaustive=True))
        self.assertEqual(len({c[p.MODE] for c in cases if p.MODE in c}), 16)
        self.assertEqual(len(cases), len({tuple(sorted(c.items())) for c in cases}))
        for c in cases:
            self.assertFalse(set((*p.INACTIVE, p.MERGE, p.SYNC)).intersection(c))
            if p.MODE in c:
                self.assertIsNone(c[p.STAGES])
                self.assertNotIn(p.WORKSPACE, c)
                if dict(c[p.MODE])["gm"] > 1:
                    self.assertFalse(c[p.DYNAMIC])
            if c.get(p.DYNAMIC) is False:
                self.assertFalse(set(p.SLOTS).intersection(c))
        ir = preplan_ir("Ascend950PR", 1024, 256)
        est, policy = p.estimate_candidate(ir, {p.DYNAMIC: False, p.STAGES: 1}, expected_target="Ascend950PR")
        self.assertFalse(policy["automatic"])
        self.assertEqual(est.estimated_peak_bytes, 192)
        self.assertEqual(p.project_ub_copies(est, 1), 128)
        self.assertEqual(p.project_ub_copies(est, 2), 192)
        self.assertEqual(est.functions[0][0].fixed_count, 2)

    def test_capacity_alignment_and_multibuffer_come_from_ir_for_any_target(self):
        a2 = estimate_preplan_ub(preplan_ir("Ascend910B2", 1024, 256))
        other = estimate_preplan_ub(preplan_ir("AnotherNPU", 2048, 128))
        self.assertEqual((a2.hardware.capacity_bytes, a2.hardware.alignment_bytes), (128, 32))
        self.assertEqual((other.hardware.capacity_bytes, other.hardware.alignment_bytes), (256, 16))
        self.assertEqual(a2.estimated_peak_bytes, 192)
        self.assertEqual(other.estimated_peak_bytes, 192)
        self.assertEqual(a2.verdict, "estimated_over_budget")
        self.assertEqual(other.verdict, "estimated_within_budget")
        self.assertFalse(a2.prune_allowed)

    def test_rejects_missing_specs_dynamic_alloc_and_wrong_target(self):
        ir = preplan_ir("Ascend910B2", 1024, 256)
        for modified in (ir.replace('"UB_SIZE"',
                                    '"MISSING"'), ir.replace("33xi8", "?xi8"), ir.replace("1024 : i32", "1025 : i32")):
            with self.assertRaises(UnsupportedModelError):
                estimate_preplan_ub(modified)
        with self.assertRaisesRegex(UnsupportedModelError, "target"):
            estimate_preplan_ub(ir, expected_target="Ascend950")

    def test_inactive_backup_does_not_change_device_peak(self):
        ir = preplan_ir("AnotherNPU", 2048, 256)
        backup = '''
  func.func @backup() attributes {hivm.backup_function} {
    %saved = memref.alloc() : memref<4096xi8, #hivm.address_space<ub>>
    return
  }
'''
        estimate = estimate_preplan_ub(ir.rsplit("}", 1)[0] + backup + "}")
        self.assertEqual(estimate.estimated_peak_bytes, 192)

    def test_mixed_alignment_accounts_for_offsets_in_no_reuse_plan(self):
        entries = (MemoryEntry("a", 32, (LifeInterval(0, 2), ),
                               alignment_bytes=32), MemoryEntry("b", 64, (LifeInterval(0, 2), ), alignment_bytes=64))
        estimate = plan_lite(entries, multibuffer_num=1, ub_capacity_bytes=128, entry_graph_complete=False)
        self.assertEqual(estimate.predicted_peak_bytes, 128)
        self.assertEqual(estimate.placements[1].offset_bytes, 64)

    def test_uses_via_subview_inside_loop_keep_outer_allocation_live(self):
        ir = preplan_ir("AnotherNPU", 768, 256).split("  func.func", 1)[0] + '''  func.func @loopy() {
    %outer = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
    %view = memref.subview %outer[0][32][1] : memref<64xi8, #hivm.address_space<ub>> to memref<32xi8, #hivm.address_space<ub>>
    scf.for %i = %low to %high step %step {
      use.opaque %view
      %inner = memref.alloc() : memref<64xi8, #hivm.address_space<ub>>
      use.opaque %inner
    }
    return
  }
}'''
        result = estimate_preplan_ub(ir)
        self.assertEqual(result.estimated_peak_bytes, 128)
        self.assertEqual(result.verdict, "estimated_over_budget")
