"""Single-feature regressions for TTAdapter UB. No compiler or device required."""
import pytest

from third_party.ascend.costmodel.ub import adapter as a

pytestmark = pytest.mark.backend("none")

MASK = """%owner = memref.alloc() : memref<8x16xf16, #hivm.address_space<ub>>
%dst = bufferization.to_tensor %owner restrict writable : memref<8x16xf16>
%src = tensor.extract_slice %input[0, 0] [%m, %n] [1, 1] : tensor<8x16xf16> to tensor<?x?xf16>
%result = tensor.insert_slice %src into %dst[0, 0] [%m, %n] [1, 1] : tensor<?x?xf16> into tensor<8x16xf16>
%again = tensor.insert %val into %result[%i, %j] : tensor<8x16xf16>
return %again : tensor<8x16xf16>"""
DMA = """%buf = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
memref.copy %external, %buf : memref<16xf32> to memref<16xf32>"""


def test_masked_insert_and_scalar_insert_reuse_destination():
    dest, = a._buffers(MASK)
    assert (dest.size, dest.start, dest.end, dest.users) == (256, 0, 5, 4)
    assert a.AdapterModel(MASK.replace("8x16", "32x64")).peak({}) == 4096


def test_destination_not_source_or_index():
    ir = """%src = arith.addf %x, %y : tensor<4xf32>
%dst = tensor.empty() : tensor<32xf32>
%a = tensor.insert_slice %src into %dst[%i] [4] [1] : tensor<4xf32> into tensor<32xf32>
%b = tensor.insert %scalar into %a[%i] : tensor<32xf32>
return %b : tensor<32xf32>"""
    src, dst = a._buffers(ir)
    assert (src.size, src.end, dst.size, dst.end) == (32, 2, 128, 4)


@pytest.mark.parametrize("op", [
    "tensor.insert %v into %dst[%i] : tensor<?xf16>",
    "tensor.insert_slice %s into %dst[0] [%n] [1] : tensor<8xf16> into tensor<?xf16>"
])
def test_dynamic_destination_preserves_unknown(op):
    assert a.AdapterModel(DMA + "\n%x = " + op).peak({}) is None


def test_insert_loop_owner_and_short_lived_nested_yield():
    ir = """%base = memref.alloc() : memref<16xf32>
%t = bufferization.to_tensor %base restrict writable : memref<16xf32>
%out = scf.for %i = %c0 to %n step %c1 iter_args(%iter = %t) -> (tensor<16xf32>) {
  %next = tensor.insert %v into %iter[%i] : tensor<16xf32>
  %x = scf.if %cond -> tensor<8xf32> {
    %tmp = arith.addf %a, %b : tensor<8xf32>
    scf.yield %tmp : tensor<8xf32>
  } else {
    scf.yield %arg : tensor<8xf32>
  }
  scf.yield %next : tensor<16xf32>
}
return %out : tensor<16xf32>"""
    base, tmp = a._buffers(ir)
    assert (base.end, tmp.end) == (12, 6)


def test_while_after_block_is_a_loop_carried_alias():
    ir = """%init = memref.alloc() : memref<8xf32>
%v = bufferization.to_tensor %init restrict writable : memref<8xf32>
%r = scf.while (%a = %v) : (tensor<8xf32>) -> tensor<8xf32> {
  scf.condition(%cond) %a : tensor<8xf32>
} do {
^bb0(%b: tensor<8xf32>):
  %updated = tensor.insert %x into %b[%k] : tensor<8xf32>
  scf.yield %updated : tensor<8xf32>
}
return %r : tensor<8xf32>"""
    dest, = a._buffers(ir)
    assert dest.end == 9 and dest.size == 32


def test_independent_loops_do_not_reserve_dma_slots_together():
    loop = "scf.for %i = %lb to %ub step %s {\n" + DMA + "\n}"
    assert a.AdapterModel(loop + "\n" + loop).peak({a.STAGES: 2}) == 128


def test_selected_cv_slots_are_live_without_extra_automatic_copies():
    ir = """%a = memref.alloc() : memref<16xf32>
%b = memref.alloc() : memref<16xf32>
%sel = arith.select %cond, %a, %b : memref<16xf32>
memref.copy %input, %sel : memref<16xf32> to memref<16xf32>
%result = bufferization.to_tensor %sel restrict writable : memref<16xf32>
return %result : tensor<16xf32>"""
    prepared = a.AdapterModel(ir)
    assert prepared.peak({a.DYNAMIC: True, a.STAGES: 2}) == 128
    assert all(obj.staged and obj.end == 5 for obj in prepared.buffers)


def test_prediction_receives_dynamic_flag_even_for_reused_baseline(monkeypatch):
    variants = [{a.DYNAMIC: state} for state in (False, True)]
    monkeypatch.setattr(a, "cv_variants", lambda: variants)
    monkeypatch.setattr(a, "backend_variants", lambda: [{a.STAGES: 1, a.PRELOAD: p} for p in (False, True)])
    base = a.Failure(200, 160, DMA, {a.DYNAMIC: False, a.STAGES: 1, a.PRELOAD: False})
    rows = list(a.predict([base], lambda cv: DMA))
    assert [p for _, _, p in rows] == [200, 264, 64, 64]


def test_no_fabricated_slot_bytes_when_lowering_unchanged():
    model = a.AdapterModel(MASK)
    assert {model.peak(cv) for cv in a.cv_variants()} == {256}


def test_other_memory_spaces_and_explicit_dynamic_ub():
    extra = "\n".join(f"%tmp{i} = memref.alloc() : memref<128xf32, #hivm.address_space<{space}>>"
                      for i, space in enumerate(("gm", "cbuf", "cc")))
    assert a.AdapterModel(MASK + "\n" + extra).peak({}) == 256
    assert a.AdapterModel(MASK + "\n%x = memref.alloc(%n) : memref<?xf32>").peak({}) is None


def test_linear_all_op_chain_keeps_escaping_result():
    ir = """%a = arith.addf %x, %y : tensor<16xf32>
%b = math.exp %a : tensor<16xf32>
return %b : tensor<16xf32>"""
    assert a.AdapterModel(ir).peak({a.VF: "all-op"}) == 128
    ir = """scope.scope {
} {hivm.tcore_type = #hivm.tcore_type<CUBE>}
""" + ir + """
scope.scope {
} {hivm.tcore_type = #hivm.tcore_type<VECTOR>}"""
    assert a.AdapterModel(ir).peak({a.VF: "all-op"}) == 64
    assert a.AdapterModel(ir.replace("return %b", "return %a, %b")).peak({a.VF: "all-op"}) == 128


def test_insert_does_not_move_an_explicit_l1_destination_to_ub():
    ir = """%l1 = memref.alloc() : memref<32xf32, #hivm.address_space<cbuf>>
%t = bufferization.to_tensor %l1 restrict writable : memref<32xf32>
%r = tensor.insert %x into %t[%k] : tensor<32xf32>
return %r : tensor<32xf32>"""
    assert a.AdapterModel(DMA + "\n" + ir).peak({a.STAGES: 1, a.PRELOAD: False}) == 64


def test_nested_view_and_source_index_do_not_mask_dynamic_destination():
    assert a.AdapterModel(MASK.replace("into tensor<8x16xf16>", "into tensor<?x16xf16>")).peak({}) is None


def test_cross_route_uses_direct_peak_and_never_clips_same_route():
    offsets = a.RouteCalibration()
    off, on = {a.DYNAMIC: False}, {a.DYNAMIC: True}
    offsets.add(off, 256, 1024)
    assert offsets.estimate(on, 384) == (384, "cross_route_direct")
    assert offsets.estimate(on, None) == (None, "missing_direct")
    assert offsets.estimate(off, 400) == (None, "nonpositive_delta")
    assert offsets.estimate(off, 1088) == (320, "same_route_delta")
    offsets.add(on, 900, 700)
    offsets.add(on, 850, 700)
    assert offsets.estimate(on, 384) == (584, "same_route_delta")
    assert offsets.estimate(off, 1088) == (320, "same_route_delta")


def test_cross_route_does_not_transfer_positive_bias_either():
    offsets = a.RouteCalibration()
    offsets.add({a.DYNAMIC: True}, 700, 256)
    assert offsets.estimate({a.DYNAMIC: False}, 144) == (144, "cross_route_direct")
    offsets.add({a.DYNAMIC: False}, 512, None)
    assert offsets.estimate({a.DYNAMIC: False}, 144) == (None, "missing_baseline")


def test_reverted_dynamic_uses_static_anchor_and_preload(monkeypatch):
    monkeypatch.setattr(a, "cv_variants", lambda: [{a.DYNAMIC: True}])
    monkeypatch.setattr(a, "backend_variants", lambda: [{a.STAGES: 1, a.PRELOAD: True}])
    base = a.Failure(200, 160, DMA, {a.DYNAMIC: False, a.STAGES: 1, a.PRELOAD: False})
    [(request, direct, result)] = a.predict([base], lambda cv: a.LoweredLayout(DMA, False))
    assert request[a.DYNAMIC] is True
    assert (direct, result) == (128, 264)


def test_cube_input_requires_exclusive_use_and_unplaced_storage():
    ir = """%k = memref.alloc() : memref<16x8xf16>
memref.copy %gm, %k : memref<16x8xf16> to memref<16x8xf16>
%v = bufferization.to_tensor %k restrict writable : memref<16x8xf16>
%out = linalg.matmul ins(%x, %v : tensor<8x16xf16>, tensor<16x8xf16>) outs(%z : tensor<8x8xf32>) -> tensor<8x8xf32>
return %out : tensor<8x8xf32>"""
    opts = {a.STAGES: 2, a.PRELOAD: False}
    trace = a.AdapterModel(ir).explain(opts)
    assert trace["objects"][0]["excluded"] == "cube_input"
    assert trace["objects"][0]["extra_B"] == 0
    for variant in (ir.replace("16x8xf16>", "16x8xf16, #hivm.address_space<ub>>",
                               1), ir.replace("return %out", "return %out, %v")):
        row = a.AdapterModel(variant).explain(opts)["objects"][0]
        assert row["excluded"] is None and row["copies"] == 2


def test_trace_reconstructs_real_peak_and_dma_interval():
    body = "scf.for %i = %lb to %ub step %s {\n" + DMA + "\n}"
    for ir in (DMA, MASK, body + "\n" + body):
        model = a.AdapterModel(ir)
        for opts in [{a.STAGES: 1, a.PRELOAD: False}, {a.STAGES: 2}, {a.VF: "all-op"}]:
            trace = model.explain(opts)
            assert sum(r["at_peak_B"] for r in trace["objects"]) == trace["peak_B"] == model.peak(opts)
