"""Pure host checks for VF partition estimates and fail-closed boundaries."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from third_party.ascend.costmodel.ub import vf_partition as vf
from third_party.ascend.costmodel.ub import vf_mixed as mixed

pytestmark = pytest.mark.backend("none")

TREE = """func.func private @foo_fused_2(%arg0: tensor<4x8xf32>, %arg1: tensor<8xf32>) -> tensor<8xf32> {
  %r = linalg.reduce ins(%arg0 : tensor<4x8xf32>) outs(%arg1 : tensor<8xf32>) dimensions = [0] {hfusion.regular_tree_reduction_selected}
  %v = arith.addf %a, %b : f32
  linalg.yield %v : f32
  return %r : tensor<8xf32>
}"""


def graph():
    lines = [
        "func.call @foo_outlined_vf_0(%a, %b) {hivm.vector_function} : () -> ()",
        "func.call @foo_fused_2_outlined_vf_0(%a, %b) {hivm.vector_function} : () -> ()"
    ]
    keys = ("%a", "%b")
    entries = tuple(vf.MemoryEntry(k, 128, (vf.LifeInterval(0, 1), ), 32) for k in keys)
    scope = SimpleNamespace(access={k: vf.preplan.Access(0, uses={0, 1})
                                    for k in keys}, shapes={k: (4, 8)
                                                            for k in keys}, alignment=32, banks=set(), to_l1=set())
    return scope, entries, lines


def test_fusion_result_geometry_and_unknown():
    text = "%x:2 = call @foo_fused_2(%a) : (tensor<4x8xf16>) -> (tensor<4x8xf32>, tensor<32xi32>)"
    assert vf.boundaries(text) == {(32, 32): 2}
    assert not vf.boundaries(text.replace("_fused_2", "_other"))
    with pytest.raises(vf.UnsupportedModelError):
        vf.boundaries(text.replace("4x8xf32", "?x8xf32"))


def test_contraction_checks_group_count_and_surviving_outputs():
    scope, entries, lines = graph()
    old = Counter({(32, 32): 2})
    new = Counter({(32, 32): 1})
    reduced, saved = vf._project(scope, entries, lines, old, new)
    assert saved == 1 and len(reduced) == 1 and reduced[0].size_bytes == 128
    assert reduced[0].lifetimes == entries[0].lifetimes
    for original, target in ((old, Counter()), (old, old), (new, new)):
        assert vf._project(scope, entries, lines, original, target) == (entries, 0)
    aliases = tuple(replace(e, alias_group="shared") for e in entries)
    assert vf._project(scope, aliases, lines, old, new) == (aliases, 0)


@pytest.mark.parametrize("change", [
    dict(marked=True),
    dict(protected=True),
    dict(dma={"load"}),
    dict(coupled="1"),
    dict(uses={0}),
    dict(pipeline_alias="x")
])
def test_reject_unsafe_reuse(change):
    scope, entries, lines = graph()
    scope.access["%a"] = replace(scope.access["%a"], **change)
    assert vf._project_tree(scope, entries, lines, TREE) == (entries, 0)
    assert vf._project(scope, entries, lines, Counter({(32, 32): 2}), Counter({(32, 32): 1})) == (entries, 0)


def test_tree_sum_is_not_a_blanket_all_op_discount():
    scope, entries, lines = graph()
    assert vf._project_tree(scope, entries, lines, TREE) == ((entries[1], ), 1)
    for other in (TREE.replace("[0]", "[1]"), TREE.replace("arith.addf", "arith.mulf"),
                  TREE.replace("4x8xf32", "4x16xf32"), TREE.replace("regular_tree_reduction_selected", "unrelated")):
        assert vf._project_tree(scope, entries, lines, other) == (entries, 0)
    assert vf._project_tree(scope, entries, lines + ["other"], "") == (entries, 0)


def test_partition_replay_is_cached_per_mode(monkeypatch):
    seen = []

    def run(before, mode, optimizer):
        seen.append(mode)
        return "%x = call @foo_fused_0(%a) : (tensor<4xf32>) -> tensor<4xf32>"

    monkeypatch.setattr(vf, "replay_pass", run)
    probe = object.__new__(vf.PartitionPreview)
    probe.before, probe.optimizer, probe.partitions, probe.modules = "ir", None, {}, {}
    probe.repeat, probe.digests = 1, {}
    assert probe._partition("max-parallel") == probe._partition("max-parallel")
    probe._partition("ub-aware-op")
    assert seen == ["max-parallel", "ub-aware-op"]
    probe.repeat = 2
    replay = iter(["first", "second"])
    monkeypatch.setattr(vf, "replay_pass", lambda *_: next(replay))
    for _ in range(2):
        with pytest.raises(vf.UnsupportedModelError, match="unstable_vf_replay"):
            probe._module("all-op")
    assert len(set(probe.digests["all-op"])) == 2


VECTOR = "toy_mix_aiv"
CUBE = "toy_mix_aic"
CAST = """func.func private @toy_mix_aiv_fused_1(%v: tensor<4x64xf32>) {
  %r = hfusion.cast ins(%v : tensor<4x64xf32>) outs(%out : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  %s = tensor.extract_slice %r[0, 0] [%n, 64] [1, 1] : tensor<4x64xbf16> to tensor<?x64xbf16>
  hivm.hir.store ins(%s : tensor<?x64xbf16>) outs(%gm : memref<?x64xbf16>)
  return
}"""
MODULE = """func.func @toy_mix_aic() {
  return
}
func.func @toy_mix_aiv() {
  %x:2 = call @toy_mix_aiv_fused_0(%a) : (tensor<4xf16>) -> (tensor<4xf32>, tensor<4x64xf32>)
  call @toy_mix_aiv_fused_1(%x#1) : (tensor<4x64xf32>) -> ()
  return
}
""" + CAST


def test_mixed_handoff():
    edge, = mixed.handoffs(MODULE, VECTOR)
    assert (edge.input_bytes, edge.output_bytes) == (1024, 512)
    a, b = SimpleNamespace(name=CUBE), SimpleNamespace(name=VECTOR)
    assert mixed.mixed_scopes(SimpleNamespace(scopes=[b, a]), MODULE) == (a, b)
    with pytest.raises(vf.UnsupportedModelError):
        mixed.mixed_scopes(SimpleNamespace(scopes=[a, SimpleNamespace(name="other_mix_aiv")]), MODULE)
    for bad in (MODULE.replace("%x#1", "%x#0"), MODULE.replace("  call @", "  use %x#1\n  call @"),
                MODULE.replace("[0, 0]", "[0, 1]"), MODULE.replace("  %s =", "  use %r\n  %s ="),
                MODULE.replace("xbf16>", "xf32>"), MODULE.replace("4x64xf32", "?x64xf32")):
        assert not mixed.handoffs(bad, VECTOR)


def test_catalog_and_lowered_transfer():
    edge = mixed.Handoff(4, 64, "bf16")
    mode = dict(forms=["bf16", "fp16"], span=128, memory_address_unit_bytes=1, ub_transfer_bytes=128)
    catalog = {"instructions": {"VSTS": {"memory_modes": {"PK_B32": mode}}}}
    assert edge.packed_compatible(catalog)
    assert not replace(edge, cols=63).packed_compatible(catalog)
    assert not edge.packed_compatible({})
    fn = """%x = memref.subview %a[%i, %j] [1, 64] [1, 1]
    %y = memref.subview %b[%i, %j] [1, 64] [1, 1]
    %r = vector.transfer_read %x[%z, %z] {in_bounds = [true, true]} : memref<1x64xf32, strided<[64, 1]>>, vector<1x64xf32>
    vector.transfer_write %s, %y[%z, %z] {in_bounds = [true, true]} : vector<1x64xbf16>, memref<1x64xbf16, strided<[64, 1]>>"""
    assert edge.audit_transfer(fn, catalog)
    assert not edge.audit_transfer(fn.replace("%b[%i", "%b[%k"), catalog)
    assert not edge.audit_transfer(fn.replace("[64, 1]", "[64, 2]"), catalog)
    assert not edge.audit_transfer(fn.replace("vector.transfer_read", "other"), catalog)
    mode["span"] = 64
    assert not edge.packed_compatible(catalog)


def test_terminal_store_outside_pipeline():
    scope, entries, _ = graph()
    scope.cross = True
    entry = replace(entries[0], fixed_count=2, origin="dma")
    scope.access["%a"] = vf.preplan.Access(0, uses={20, 21}, loop=(1, 30), dma={"store"})
    scope.access["%b"] = vf.preplan.Access(0, uses={7, 8}, loop=(5, 10), dma={"load"}, marked=True)
    edge = mixed.Handoff(4, 8, "bf16")
    assert mixed._store_entry(scope, (replace(entry, size_bytes=64), ), edge)
    assert not mixed._store_entry(scope, (entry, ), edge)

    def outside():
        return mixed._outside_pipeline(scope, entry, ((True, ), 1), ((True, ), 2))

    assert outside()
    scope.access["%b"] = replace(scope.access["%b"], loop=(1, 30))
    assert not outside()
    scope.access["%a"] = replace(scope.access["%a"], marked=True)
    assert not mixed._store_entry(scope, (replace(entry, size_bytes=64), ), edge)


def test_dma_staging_never_clamps_overflow(monkeypatch):
    scope, entries, _ = graph()
    scope.access["%a"] = replace(scope.access["%a"], dma={"load"})
    plan = SimpleNamespace(predicted_peak_bytes=160, no_reuse_required_bytes=256)
    base = SimpleNamespace(capacity=192, alignment=32, _place=lambda *_: (entries, plan),
                           _transfer_layouts=lambda *_: iter([tuple(replace(e, size_bytes=160) for e in entries)]))

    def stage(items, **kw):
        assert [e.size_bytes for e in items] == [160, 128]
        return SimpleNamespace(predicted_peak_bytes=192)

    monkeypatch.setattr(mixed, "plan_lite", stage)
    assert mixed._peak(base, scope, entries) == 192
    base.capacity = 180
    assert mixed._peak(base, scope, entries) == 160
    plan.predicted_peak_bytes = 224
    assert mixed._peak(base, scope, entries) == 224


def test_pair_pressure_requires_distinct_coupled_and_loop_inputs():
    fn = """func.func @toy_mix_aiv() {
    %state = scf.for %i = %c0 to %n step %c1 iter_args(%prev = %init) -> (tensor<4x64xf32>) {
      %buf = memref.alloc() : memref<4x64xf32, #hivm.address_space<ub>>
      annotation.mark %buf {hivm.tightly_coupled_buffer = 1}
      %view = memref.memory_space_cast %buf : memref<4x64xf32>
      %x = bufferization.to_tensor %view restrict writable : memref<4x64xf32>
      %a = linalg.mul ins(%prev, %scale : tensor<4x64xf32>, tensor<4x64xf32>) outs(%out : tensor<4x64xf32>) -> tensor<4x64xf32>
      %b = linalg.add ins(%x, %a : tensor<4x64xf32>, tensor<4x64xf32>) outs(%out : tensor<4x64xf32>) -> tensor<4x64xf32>
      scf.yield %b : tensor<4x64xf32>
    }
    return
    }"""
    assert mixed.pair_pressure(fn, VECTOR) == 2048
    for old, new in [("tightly_coupled_buffer", "unrelated"), ("ins(%prev", "ins(%constant"),
                     ("scf.yield %b", "scf.yield %a"), ("ins(%x", "ins(%other")]:
        assert mixed.pair_pressure(fn.replace(old, new), VECTOR) is None
    branch = """%branch = scf.if %cond -> (tensor<4x64xf32>) {
        scf.yield %x : tensor<4x64xf32>
      } else {
        scf.yield %x : tensor<4x64xf32>
      }
      %a = linalg.mul"""
    selected = fn.replace("%a = linalg.mul", branch).replace("ins(%x", "ins(%branch")
    assert mixed.pair_pressure(selected, VECTOR) == 2048
    assert mixed.pair_pressure(selected.replace("yield %x", "yield %other", 1), VECTOR) is None
