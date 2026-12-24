"""Pure host tests. All bytes below follow from static shapes."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from third_party.ascend.costmodel.ub import adapter as a
from third_party.ascend.costmodel.ub import dual_ir as du, preplan, replay, subblock
from third_party.ascend.costmodel.ub.dual_ir import Baselines

pytestmark = pytest.mark.backend("none")
MODULE = """module attributes {hacc.target = #hacc.target<"Ascend950">,
dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"UB_SIZE", 8192 : i32>,
#dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>>} {
func.func @kernel() {
"""
UB = "memref<16xf32, #hivm.address_space<ub>>"
COPY = f"""
scf.for %i = %lo to %hi step %one {{
  %a = memref.alloc() : {UB}
  %v = memref.subview %a[0] [16] [1] : {UB} to {UB}
  hivm.hir.load ins(%gm : memref<16xf32>) outs(%v : {UB})
  vector.transfer_read %v[%i], %zero : {UB}, vector<16xf32>
}}
"""
OFF = {a.DYNAMIC: False, a.STAGES: 1, a.PRELOAD: False, a.VF: "max-parallel"}
ON = {**OFF, a.DYNAMIC: True, **dict(zip(a.SLOTS, (2, 1, 1)))}


def failure(body=COPY, options=OFF, front=None):
    module = MODULE + body + "\n}\n}"
    return a.Failure(1000, 192, front or module, options, module, None, "Ascend950PR_9579")


def test_absolute_capacity_boundary_and_copy_interaction():
    record = failure()
    for required in (1024, 100000):
        model = Baselines([replace(record, required=required)])
        assert model.forecast(OFF).peak == 64
        for n in (2, 3):
            assert model.forecast({**OFF, a.STAGES: n}).peak == 128
            assert model.forecast({**OFF, a.STAGES: n, a.PRELOAD: True}).peak == 128
        assert model.forecast({**OFF, a.PRELOAD: True}).peak == 128
        assert model.forecast({**OFF, a.MODE: dict(gm=2, l0c=2, l1=2, ub=1)}).peak == 64
        assert model.forecast({**OFF, a.MODE: dict(gm=1, l1=1, l0c=1, ub=2)}).peak == 128


def test_realized_slots_and_marked_copies_are_not_multiplied():
    body = f"""
%left = memref.alloc() : {UB}
%right = memref.alloc() : {UB}
%slot = arith.select %cond, %left, %right : {UB}
memref.copy %src, %slot : {UB} to {UB}
%cross = memref.alloc() : {UB}
annotation.mark %cross {{hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>}} : {UB}
func.call @sink(%cross, %slot) : ({UB}, {UB}) -> ()
"""
    front = (MODULE + body + "\n}\n}").replace("%left", "%unrelated_name")
    model = Baselines([failure(body, ON, front)])
    assert model.forecast(ON).peak == 192
    request = {**ON, a.SLOTS[0]: 1, a.SLOTS[1]: 2, a.STAGES: 3, a.PRELOAD: True}
    trial = model.forecast(request, explain=True)
    assert trial.peak == 192
    assert [e.fixed_count for e in trial.trace[0]["objects"]] == [1, 2]
    assert model.forecast({**request, a.SLOTS[1]: 1}).peak == 128
    assert model.forecast({**request, a.OUTER: True}).reason == "outer_loop_schedule"
    assert model.forecast({**request, a.SLOTS[2]: 3}).reason == "gm_staging_dependency"
    assert model.forecast(OFF).reason == "cv_route_dependency"
    assert Baselines([failure(body, ON, front.replace("arith.select",
                                                      "unknown.op"))]).forecast(request).reason == "vector_slot_mapping"


def test_separate_functions_alias_liveness_and_address_reuse():
    body = COPY + "\n" + COPY.replace("%a ", "%b ").replace("%a[", "%b[") + "\n}\nfunc.func @other() {\n" + COPY
    model = Baselines([replace(failure(body), capacity=64)])
    trial = model.forecast(OFF, explain=True)
    assert trial.peak == 64
    assert len(trial.trace) == 2
    assert [p.offset_bytes for p in trial.trace[0]["placements"]] == [0, 0]


def test_missing_ambiguous_and_invalid_never_become_safe():
    base = failure()
    for changed in (replace(base, preplan=None), replace(base, ir=""), replace(base, target="Ascend910B2"),
                    replace(base, preplan=base.preplan.replace("16xf32", "?xf32"))):
        assert Baselines([changed]).forecast(OFF).peak is None
    assert Baselines([base, replace(base, capacity=100)]).forecast(OFF).reason == "capacity_conflict"
    other = replace(base, preplan=base.preplan.replace("16xf32", "32xf32"))
    assert Baselines([base, other]).forecast(OFF).reason == "baseline_conflict"
    assert Baselines([base, replace(other, options=ON)]).forecast(OFF).peak == 64


def test_vector_chain_requires_producer_consumer_and_unique_location():
    front = """func.func @kernel() {
%tmp = arith.addf %a, %b : tensor<16xf32> loc("k":1:2)
%out = math.exp %tmp : tensor<16xf32>
return %out : tensor<16xf32>
}"""
    body = f"""
%keep = memref.alloc() : {UB}
%tmp = memref.alloc() : {UB} loc(#loc0)
func.call @vf(%extern, %tmp) {{hivm.vector_function}} : ({UB}, {UB}) -> ()
func.call @vf(%tmp, %extern) {{hivm.vector_function}} : ({UB}, {UB}) -> ()
func.call @sink(%keep) : ({UB}) -> ()
}}
func.func private @vf(%in: {UB}, %out: {UB}) {{
%v = vector.transfer_read %in[%i], %zero : {UB}, vector<16xf32>
vector.transfer_write %v, %out[%i] : vector<16xf32>, {UB}
"""
    record = failure(body, OFF, front)
    record = replace(record, preplan=record.preplan + '\n#loc0 = loc("k":1:2)')
    mode = {**OFF, a.VF: "ub-aware-op"}
    assert Baselines([record]).forecast({**OFF, a.VF: "all-op"}).reason == "vf_partition_unknown"
    assert Baselines([record]).forecast(OFF).peak == 128
    assert Baselines([record]).forecast(mode).peak == 64
    # One combo changes vector slots, removes the internal VF intermediate
    # and adds the loop DMA bank. The surviving entries are placed together.
    slots = f"""
%left = memref.alloc() : {UB}
%right = memref.alloc() : {UB}
%slot = arith.select %cond, %left, %right : {UB}
func.call @sink(%slot) : ({UB}) -> ()
"""
    combo = replace(record, options=ON, capacity=1024, ir=front.replace("%tmp =", slots + COPY + "%tmp ="),
                    preplan=record.preplan.replace("%keep =", slots + COPY + "%keep ="))
    paired = Baselines([combo])
    assert paired.forecast(ON).peak == 320
    projection = paired.forecast({**ON, a.SLOTS[0]: 1, a.STAGES: 3, a.VF: "ub-aware-op"}, explain=True)
    assert projection.peak == 256
    assert set(projection.trace[0]["removed"]) == {"%right", "%tmp"}
    for stale in (front.replace('"k"', '"other"'), front.replace("return %out", "return %tmp, %out")):
        assert Baselines([replace(record, ir=stale)]).forecast(mode).reason == "vf_partition_unknown"


def test_frozen_forecasts_and_coverage(tmp_path):
    original = failure()
    manifest = tmp_path / "manifest.json"
    requests = tmp_path / "requests.json"
    evidence = tmp_path / "truth.csv"
    out = tmp_path / "out"
    (tmp_path / "front").write_text(original.ir)
    (tmp_path / "pm").write_text(original.preplan)
    manifest.write_text(
        json.dumps(dict(id="B000", ttadapter="front", preplan="pm", options=OFF, target=original.target,
                        capacity_B=64)))
    requests.write_text(
        json.dumps(
            [dict(id="B000", options=OFF),
             dict(id="J001", options={**OFF, a.STAGES: 2}),
             dict(id="J002", options=OFF)]))
    digest = replay.freeze(manifest, requests, out, trace=True)
    assert (out / "objects.private.json").is_file()
    evidence.write_text(
        "id,status,fallback,effective_ok,effective_options,evidence_id,capacity_B,actual_or_required_B\n"
        "B000,success,no,yes,base,base,64,64\n"
        "J001,overflow,no,yes,st2,first,64,128\n"
        "J002,success,yes,yes,st1,second,64,32\n")
    with pytest.raises(ValueError, match="digest"):
        replay.evaluate(out, evidence, "wrong")
    report = replay.evaluate(out, evidence, digest)
    assert report["total"] == 2 and report["predicted"] == 2
    assert report["recall"] == 1 and report["overflow"]["within20"] == 1
    assert report["success"]["actual"] == 0 and report["success"]["MAPE_pct"] is None


def test_unmatched_function_and_dynamic_unsupported():
    baseline = failure()
    mismatch = replace(baseline, ir=baseline.ir.replace("@kernel", "@somewhere_else"))
    assert Baselines([mismatch]).forecast(OFF).reason == "function_mismatch"
    no_snapshot = replace(baseline, preplan=None, capture_reason="ambiguous_attempt")
    assert Baselines([no_snapshot]).forecast(OFF).reason == "ambiguous_attempt"


def test_carried_alias_requires_expired_view_and_no_stale_read():
    body = f"""
%a = memref.alloc() : {UB}
%sub = memref.subview %a[0][16][1] : {UB} to {UB}
hivm.hir.load ins(%gm : memref<16xf32>) outs(%sub : {UB})
%r = scf.for %i = %lo to %hi step %s iter_args(%carry = %a) -> ({UB}) {{
  test.consume %carry
  %b = memref.alloc() {{alignment = 64 : i64}} : {UB}
  func.call @vf(%carry, %b) {{hivm.vector_function}} : ({UB}, {UB}) -> ()
  scf.yield %b : {UB}
}}
test.consume %r
}}
func.func @vf(%x: {UB}, %y: {UB}) {{
%v = vector.transfer_read %x[%i], %pad : {UB}, vector<16xf32>
vector.transfer_write %v, %y[%i] : vector<16xf32>, {UB}
"""
    assert Baselines([failure(body)]).forecast(OFF).peak == 64
    for stale in ("%sub", "%a"):
        changed = body.replace("test.consume %r", "test.consume %r, " + stale)
        assert Baselines([failure(changed)]).forecast(OFF).peak == 128

    guard = """scf.if %cond {
  func.call @unrelated(%other) {hivm.vector_function} : (i32) -> ()
} {hivm.unlikely_condition}"""
    guarded = body.replace("test.consume %carry", guard)
    assert Baselines([failure(guarded)]).forecast(OFF).peak == 64
    assert Baselines([failure(guarded.replace("%other", "%carry"))]).forecast(OFF).peak == 128


STATIC = MODULE + COPY + "\nlinalg.matmul ins(%x, %y) outs(%z)\n}\n}"
DYNAMIC_BODY = f"""
%left = memref.alloc() : {UB}
%right = memref.alloc() : {UB}
%slot = arith.select %cond, %left, %right : {UB}
%cross = memref.alloc() : {UB}
annotation.mark %cross {{hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>}} : {UB}
func.call @sink(%slot, %cross) : ({UB}, {UB}) -> ()
"""
PIPELINED = MODULE + DYNAMIC_BODY + "\n}\n}"
CV221 = {**ON, a.SLOTS[1]: 2, a.OUTER: False}


def test_one_lower_per_missing_cv_layout_and_no_delta():
    base = failure(front=STATIC)
    calls = []

    def lower(options):
        calls.append(options)
        return PIPELINED, True

    rows = list(a.predict([base, replace(base, required=123456)], lower=lower))
    assert len(rows) == 6270
    assert len(calls) == len({a.cv_key(c) for c in calls}) == 54
    assert all(c[a.DYNAMIC] and c[a.STAGES] == 1 for c in calls)
    assert sum(p.reason == "alternate_cv_projection" for _, p in rows) == 54 * 19 * 2
    # The fixture contains exactly two selected buffers and one coupled
    # allocation, even when the request asks for three of each.
    assert {p.peak for opts, p in rows if opts[a.DYNAMIC] and opts[a.VF] == OFF[a.VF]} == {256, 320}
    model = Baselines([base], lower=lower)
    assert model.forecast(OFF).peak == 64
    assert model.forecast(CV221).peak == 256
    assert model.forecast({**CV221, a.SLOTS[2]: 3}).peak == 256
    assert model.forecast({**CV221, a.OUTER: True}).peak == 256


def test_exact_layout_not_requested_slots_and_isolated_errors():
    original = failure(DYNAMIC_BODY, CV221, PIPELINED)
    third = PIPELINED.replace(
        "%cross =", f"""%third = memref.alloc() : {UB}
%three = arith.select %cond, %slot, %third : {UB}
%cross =""")
    calls = []

    def lower(options):
        calls.append(a.cv_key(options))
        if options.get(a.OUTER):
            return None
        return (third if options[a.SLOTS[0]] == 3 else PIPELINED), True

    model = Baselines([original], lower=lower)
    assert model.forecast(CV221).peak == 192 and not calls
    assert model.forecast({**CV221, a.SLOTS[0]: 3}).peak == 256
    assert model.forecast({**CV221, a.SLOTS[1]: 3}).peak == 192
    for mode in a.VF_MODES:
        assert model.forecast({**CV221, a.OUTER: True, a.VF: mode}).reason == "alternate_lower_failed"
    assert len(calls) == 3


def test_revert_must_match_static_ir():
    reverted = STATIC.replace('256 : i32>>}', '256 : i32>>, ssbuffer.insertionOptimization}')
    model = Baselines([failure(front=STATIC)], lower=lambda opts: (reverted, False))
    assert model.forecast(CV221).reason == "verified_static_revert"
    assert model.forecast(CV221).peak == model.forecast(OFF).peak
    model = Baselines([failure(front=STATIC)], lower=lambda opts: (reverted + "other", False))
    assert model.forecast(CV221).reason == "alternate_route_mismatch"


def _exchange():
    return f"""
%x = memref.alloc() : {UB}
%y = memref.alloc() : {UB}
annotation.mark %x {{hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}} : {UB}
annotation.mark %y {{hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>}} : {UB}
"""


def _choice(tensor):
    typ = "tensor<16xf32>" if tensor else UB
    body = "".join(f"%v{i} = memref.alloc() : {UB}\n" for i in range(3))
    if tensor:
        body += "".join(f"%t{i} = bufferization.to_tensor %v{i} restrict writable : {UB}\n" for i in range(3))
    src = "%t" if tensor else "%v"
    return body + f"""
%choice = scf.if %c -> ({typ}) {{
  scf.yield {src}0 : {typ}
}} else {{
  %tail = arith.select %d, {src}1, {src}2 : {typ}
  scf.yield %tail : {typ}
}}
func.call @use(%choice) : ({typ}) -> ()
"""


def test_nested_tensor_yields_match_memref_select_and_separate_coupled_groups():
    exchange = _exchange() + f"%cross = arith.select %cond, %x, %y : {UB}\n"
    tensor = _choice(True).replace(
        "%tail = arith.select %d, %t1, %t2 : tensor<16xf32>",
        "%tail = scf.if %d -> (tensor<16xf32>) {\nscf.yield %t1 : tensor<16xf32>\n"
        "} else {\nscf.yield %t2 : tensor<16xf32>\n}")
    front = MODULE + exchange + tensor + "\n}\n}"
    one = MODULE + _exchange() + f"%single = memref.alloc() : {UB}\n}}\n}}"
    record = replace(failure(exchange + _choice(False), {**CV221, a.SLOTS[0]: 3}, front), capacity=1024)
    m = Baselines([record], lower=lambda opts: (one, True))
    assert m.forecast(record.options).peak == 5 * 64
    record_one = m.forecast({**CV221, a.SLOTS[0]: 1}, explain=True)
    assert record_one.peak == 3 * 64
    assert set(record_one.trace[0]["removed"]) == {"%v1", "%v2"}
    broken = replace(record, ir=front.replace("scf.yield %t0", "scf.yield %unknown"))
    assert Baselines([broken], lower=lambda opts: (one, True)).forecast(CV221).peak is None


def test_mixed_role_select_cannot_be_resized():
    body = _exchange() + f"%z = memref.alloc() : {UB}\n%s = arith.select %cond, %x, %z : {UB}"
    record = failure(body, CV221)
    model = Baselines([record], lower=lambda opts: (STATIC, False))
    assert model.forecast(CV221).peak == 192
    assert model.forecast(OFF).reason == "alternate_cross_mapping"


def test_static_exchange_projection_checks_result_geometry_and_preload():
    exchange = _exchange()
    front = MODULE + exchange + "\n}\n}"
    local = MODULE.replace("@kernel()", "@kernel_mix_aic()") + exchange
    local += "\n}\nfunc.func @kernel_mix_aiv() {\n" + exchange
    local += f"%slot = arith.select %cond, %x, %y : {UB}\n}}\n}}"
    base = replace(failure(exchange, CV221, front), preplan=local, capacity=1024)
    product = "%out = linalg.matmul ins(%a, %b) outs(%c : tensor<16xf32>) -> tensor<16xf32>"
    static = STATIC.replace("linalg.matmul ins(%x, %y) outs(%z)", product).replace(UB, "memref<16xf32>")
    model = Baselines([base], lower=lambda opts: (static, False))
    result = model.forecast(OFF, explain=True)
    # Only the AIV can collapse its observed rotating group. Do not
    # guess the same relationship from equally sized AIC allocations.
    assert result.trace[0]["removed"] == ()
    assert result.trace[1]["removed"] == ("%y", )
    with_preload = model.forecast({**OFF, a.PRELOAD: True}, explain=True)
    assert with_preload.trace[1]["objects"][-1].origin == "static_prefetch"
    other = static.replace(product, product.replace("16xf32", "32xf32"))
    mismatch = Baselines([base], lower=lambda opts: (other, False))
    assert mismatch.forecast(OFF, explain=True).trace[1]["removed"] == ()


def test_vf_reserve_requires_a_paired_layout_and_preserves_existing_storage():
    exchange = _exchange()
    front = MODULE + exchange + """
%p = arith.addf %a, %b : tensor<16xf32>
%q = math.exp %p : tensor<16xf32>
%r = math.exp2 %p : tensor<16xf32>
}
}"""
    local = MODULE.replace("@kernel()", "@kernel_mix_aic()") + exchange
    local += "\n}\nfunc.func @kernel_mix_aiv() {\n" + exchange
    local += f"func.call @vf(%x) {{hivm.vector_function}} : ({UB}) -> ()\n}}\n}}"
    base = replace(failure(exchange, CV221, front), preplan=local)
    model = Baselines([base])
    assert model.forecast(CV221).peak == 128
    for mode in ("ub-aware-op", "all-op"):
        result = model.forecast({**CV221, a.VF: mode}, explain=True)
        assert result.reason == "alternate_cv_vf_estimate"
        assert result.peak == 192
        assert result.trace[1]["objects"][-1].origin == "vf_fanout"
        assert not result.trace[1]["removed"]
    assert model.forecast({**CV221, a.VF: "unsupported"}).peak is None


def test_reverse_and_existing_routes():
    dynamic = failure(DYNAMIC_BODY, CV221, PIPELINED)
    static = failure(front=STATIC)
    calls = []

    def lower(options):
        calls.append(options)
        return STATIC, False

    model = Baselines([dynamic], lower=lower)
    assert not calls
    assert model.forecast(OFF).peak == 128
    assert calls == [OFF]
    assert model.forecast(CV221).peak == 192
    assert Baselines([static, dynamic], lower=lower).forecast(OFF).peak == 64
    Baselines([failure()], lower=lower)
    Baselines([replace(static, preplan=None)], lower=lower)
    assert len(calls) == 1


@pytest.mark.parametrize("extra,reason", [
    (None, "alternate_lower_failed"),
    ((STATIC, False), "alternate_route_mismatch"),
    ((PIPELINED, None), "alternate_route_mismatch"),
    ((PIPELINED.replace("@kernel", "@wrong"), True), "alternate_function_mismatch"),
    ((STATIC, True), "alternate_slot_mapping"),
])
def test_invalid_alternate_preserves_original(extra, reason):
    model = Baselines([failure(front=STATIC)], lower=lambda options: extra)
    assert model.forecast(OFF).peak == 64
    assert model.forecast(CV221).peak is None
    assert model.forecast(CV221).reason == reason


def test_alternate_replay_checks_options_and_freezes_input(tmp_path):
    info = dict(id="B000", ttadapter="front", preplan="pm", options=OFF, target="Ascend950", capacity_B=192,
                alternate=dict(ttadapter="other", options=CV221, effective_dynamic=True))
    manifest = tmp_path / "manifest.json"
    requests = tmp_path / "requests.json"
    (tmp_path / "front").write_text(STATIC)
    (tmp_path / "pm").write_text(failure().preplan)
    (tmp_path / "other").write_text(PIPELINED)
    requests.write_text(json.dumps([dict(id="B000", options=OFF), dict(id="J001", options=CV221)]))
    manifest.write_text(json.dumps(info))
    replay.freeze(manifest, requests, tmp_path / "out", trace=True)
    data = json.loads((tmp_path / "out/frozen.json").read_text())
    assert len(data["input_sha256"]) == 5 and data["rows"]["J001"]["predicted_B"] == 256
    info["alternate"]["options"] = ON
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="opposite"):
        replay.freeze(manifest, requests, tmp_path / "bad")


def test_full_matrix_archived_routes_fail_closed(tmp_path):
    from third_party.ascend.unittest.costmodel_ut import full_matrix
    (tmp_path / "base").write_text(STATIC)
    (tmp_path / "dynamic").write_text(PIPELINED)
    (tmp_path / "local").write_text(failure().preplan)
    layouts = [dict(options=cv, ttadapter="dynamic", effective_dynamic=True) for cv in a.cv_variants() if cv[a.DYNAMIC]]
    info = dict(id="B000", ttadapter="base", preplan="local", options=OFF, target="Ascend950", capacity_B=192,
                layouts=layouts)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(info))
    out = tmp_path / "matrix"
    result = full_matrix.run(manifest, out)
    assert result["layouts"] == 55 and result["candidates"] == 6270
    assert result["predicted"] == 2090
    assert result["frozen_sha256"] == replay._digest(out / "ub/frozen.json")
    assert len((out / "predictions.csv").read_text(encoding="utf-8-sig").splitlines()) == 6271
    info["layouts"].pop()
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="no TTIR"):
        full_matrix.run(manifest, tmp_path / "partial")


def test_multiple_scopes_project_physical_vector_size():
    # The front has two 64-byte logical allocations. HIVM has two
    # 32-byte physical allocations, and the Cube function has no vector slots.
    header = MODULE.replace("@kernel()", "@kernel_mix_aiv()")
    local = header + DYNAMIC_BODY.replace("16xf32", "8xf32") + "\n}\nfunc.func @kernel_mix_aic() {\n"
    local += DYNAMIC_BODY[DYNAMIC_BODY.index("%cross ="):].replace("16xf32", "8xf32") + "\n}\n}"
    front = PIPELINED.replace("%left =", "scope.scope : () -> () {\n%left =").replace(
        "\n}\n}", "\n} {hivm.tcore_type = #hivm.tcore_type<VECTOR>}\nscope.scope : () -> () {\n"
        "} {hivm.tcore_type = #hivm.tcore_type<CUBE>}\n}\n}")
    third = front.replace("%cross =", f"%new = memref.alloc() : {UB}\n"
                          f"%more = arith.select %cond, %slot, %new : {UB}\n%cross =")
    record = replace(failure(DYNAMIC_BODY, CV221, front), preplan=local)
    model = Baselines([record], lower=lambda opts: (third, True))
    assert model.forecast(CV221).peak == 96
    assert model.forecast({**CV221, a.SLOTS[0]: 3}).peak == 128


def test_vector_only_preload_does_not_create_an_extra_pipeline_copy():
    marked = COPY.replace("  %v =", f"  annotation.mark %a {{hivm.multi_buffer = 2 : i32}} : {UB}\n  %v =")
    source = {**OFF, a.STAGES: 2, a.PRELOAD: True}
    base = failure(marked, source)
    local = base.preplan.replace('@kernel() {', '@kernel() attributes {mix_mode = "aiv"} {')
    model = Baselines([replace(base, preplan=local)])
    assert model.forecast(source).peak == 128
    assert model.forecast({**OFF, a.PRELOAD: True}).peak == model.forecast(OFF).peak == 64
    marked_scope = local.replace('mix_mode = "aiv"', 'mix_mode = "aiv", hivm.preload_num = 1')
    assert Baselines([replace(base, preplan=marked_scope)]).forecast({**OFF, a.PRELOAD: True}).peak == 128


def test_external_declarations_are_not_layout_entries():
    front = PIPELINED.replace("func.func @kernel", "func.func private @store(i32)\nfunc.func @kernel")
    record = failure(DYNAMIC_BODY, CV221, front)
    request = {**CV221, a.SLOTS[2]: 2}
    assert Baselines([record], lower=lambda _: (front, True)).forecast(request).peak == 192
    missing = front.replace("func.func @kernel() {", "func.func @other() {")
    assert Baselines([record], lower=lambda _:
                     (missing, True)).forecast(request).reason == "alternate_function_mismatch"


def test_mixed_split_is_bijective_and_preserves_observed_sizes():
    pair, cross = DYNAMIC_BODY.split("%cross =")
    pair2 = pair.replace("%left", "%x").replace("%right", "%y").replace("%slot", "%s")
    header = MODULE.replace("@kernel()", "@kernel_mix_aiv()")
    local = header + pair.replace("16xf32", "8xf32") + pair2 + "%cross =" + cross
    local += "\n}\nfunc.func @kernel_mix_aic() {\n%cross =" + cross + "\n}\n}"
    front = MODULE + "scope.scope : () -> () {\n" + pair + pair2 + "%cross =" + cross
    front += ("\n} {hivm.tcore_type = #hivm.tcore_type<VECTOR>}\nscope.scope : () -> () {\n"
              "} {hivm.tcore_type = #hivm.tcore_type<CUBE>}\n}\n}")
    one = front.replace(pair, f"%slot = memref.alloc() : {UB}\n").replace(pair2, f"%s = memref.alloc() : {UB}\n")
    record = replace(failure(DYNAMIC_BODY, CV221, front), preplan=local, capacity=1024)
    request = {**CV221, a.SLOTS[0]: 1}
    for enabled, ir, options in [(True, one, request), (False, STATIC, OFF)]:
        model = Baselines([record], lower=lambda _: (ir, enabled))
        assert model.forecast(CV221).peak == 256
        assert model.forecast(options).peak == 160
    mismatch = replace(record, preplan=local.replace("8xf32", "24xf32"))
    assert Baselines([mismatch], lower=lambda _: (one, True)).forecast(request).reason == "vector_slot_mapping"
    changed = one.replace("%s = memref.alloc() : memref<16xf32", "%s = memref.alloc() : memref<32xf32")
    assert Baselines([record], lower=lambda _: (changed, True)).forecast(request).peak is None


def test_pipeline_dma_and_ub_to_l1_have_stable_loop_reservations():
    copy = COPY.replace("  %v =", f"  annotation.mark %a {{hivm.multi_buffer = 2 : i32}} : {UB}\n  %v =")
    body = DYNAMIC_BODY + copy.replace(
        "  vector.transfer_read", f"""  %b = memref.alloc() : {UB}
  hivm.hir.copy ins(%b : {UB}) outs(%c : memref<16xf32, #hivm.address_space<cbuf>>)
  vector.transfer_read""")
    source = {**CV221, a.STAGES: 2}
    model = Baselines([failure(body, source, PIPELINED)])
    results = [model.forecast(opts, explain=True) for opts in (CV221, source)]
    assert results[0].peak == results[1].peak and results[0].peak is not None
    for result in results:
        trace = result.trace[0]
        for name, origin, count in [("%a", "dma", 2), ("%b", "ub_to_l1", 1)]:
            entry = next(e for e in trace["objects"] if e.entry_id == name)
            assert (entry.origin, entry.fixed_count) == (origin, count)
            interval, = entry.lifetimes
            assert (interval.start, interval.end) == trace["access"][name]["loop"]


def test_lifetime_projection_does_not_change_complete_graph_proofs():
    from third_party.ascend.costmodel.ub.memory_planner import plan_lite
    from third_party.ascend.costmodel.ub.model_types import LifeInterval, MemoryEntry

    entries = [MemoryEntry(str(i), 64, (LifeInterval(i, i), ), 32) for i in (1, 2)]
    kwargs = dict(ub_capacity_bytes=256, multibuffer_num=1)
    assert plan_lite(entries, entry_graph_complete=False, **kwargs).predicted_peak_bytes == 128
    trial = plan_lite(entries, entry_graph_complete=False, project_lifetimes=True, **kwargs)
    assert trial.predicted_peak_bytes == 64 and not trial.reliable and not trial.prune_allowed
    assert plan_lite(entries, entry_graph_complete=True, project_lifetimes=True, **kwargs).predicted_peak_bytes == 128


@pytest.mark.parametrize("dtype", ["f8E4M3FN", "f8E5M2"])
def test_fp8_sizes_and_scope_alignment(dtype):
    body = COPY.replace("16xf32", f"17x{dtype}").replace("alloc()", "alloc() {alignment = 64 : i64}")
    assert a._size(a._SHAPE.search(f"tensor<17x{dtype}>")) == 32
    assert Baselines([failure(body)]).forecast(OFF).peak == 32
    assert Baselines([failure(body.replace(dtype, dtype + "invalid"))]).forecast(OFF).peak is None


def test_local_branch_allocations_are_exclusive_but_existing_slots_are_not():
    arm = f"  %buf = memref.alloc() : {UB}\n  scf.yield %buf : {UB}"
    body = f"%out = scf.if %cond -> ({UB}) {{\n{arm}\n}} else {{\n{arm}\n}}\ntest.consume %out"
    result = Baselines([failure(body)]).forecast(OFF, explain=True)
    assert result.peak == 64
    left, right = result.trace[0]["objects"]
    assert left.lifetimes[0].end == right.lifetimes[0].end
    external = f"%buf = memref.alloc() : {UB}\n" + body.replace(arm, arm.splitlines()[-1], 1)
    assert Baselines([failure(external)]).forecast(OFF).peak == 128
    protected = body.replace("  scf.yield", f"  annotation.mark %buf {{memory_unique}} : {UB}\n  scf.yield")
    assert Baselines([failure(protected)]).forecast(OFF).peak == 128


def test_conditional_loop_update_requires_exact_iteration_slot():
    body = f"""
%a = memref.alloc() : {UB}
%loop:2 = scf.for %i = %lo to %hi step %step iter_args(%carry = %a, %idx = %zero) -> ({UB}, i32) {{
  %r:2 = scf.if %cond -> ({UB}, i32) {{
    %b = memref.alloc() {{alignment = 64 : i64}} : {UB}
    func.call @vf(%carry, %b) {{hivm.vector_function}} : ({UB}, {UB}) -> ()
    scf.yield %b, %idx : {UB}, i32
  }} else {{
    scf.yield %carry, %idx : {UB}, i32
  }}
  scf.yield %r#0, %r#1 : {UB}, i32
}}
test.consume %loop#0
}}
func.func @vf(%x: {UB}, %y: {UB}) {{
%v = vector.transfer_read %x[%i], %pad : {UB}, vector<16xf32>
vector.transfer_write %v, %y[%i] : vector<16xf32>, {UB}
"""
    assert Baselines([failure(body)]).forecast(OFF).peak == 64
    sync = """scf.if %s {
      hivm.hir.sync_block_set[0]
    } else {
      hivm.hir.sync_block_set[1]
    } {ssbuffer.cross_buffer = 1 : i32}"""
    synced = body.replace("scf.yield %b", sync + "\n    scf.yield %b")
    assert Baselines([failure(synced)]).forecast(OFF).peak == 64
    for invalid in ("test.consume %other", "test.consume %carry", "test.consume %b"):
        assert Baselines([failure(synced.replace("hivm.hir.sync_block_set[1]", invalid))]).forecast(OFF).peak == 128
    for blocked in (body.replace("scf.yield %b", "test.consume %carry\n    scf.yield %b"),
                    body.replace("scf.yield %carry",
                                 "scf.yield %other"), body.replace("test.consume %loop#0", "test.consume %a")):
        assert Baselines([failure(blocked)]).forecast(OFF).peak == 128


def test_chained_vf_reuse_requires_last_read_and_single_storage():
    body = f"""
%a = memref.alloc() : {UB}
test.init %a
%b = memref.alloc() : {UB}
func.call @vf(%a, %b) {{hivm.vector_function}} : ({UB}, {UB}) -> ()
%c = memref.alloc() : {UB}
func.call @vf(%b, %c) {{hivm.vector_function}} : ({UB}, {UB}) -> ()
test.consume %c
}}
func.func @vf(%x: {UB}, %y: {UB}) {{
%v = vector.transfer_read %x[%i], %pad : {UB}, vector<16xf32>
vector.transfer_write %v, %y[%i] : vector<16xf32>, {UB}
"""
    assert Baselines([failure(body)]).forecast(OFF).peak == 64
    stale = body.replace("test.consume %c", "test.consume %b, %c")
    escape = body.replace("%c = memref", "test.escape %b\n%c = memref")
    for changed in (stale, escape):
        assert Baselines([failure(changed)]).forecast(OFF).peak == 128


def test_split_prefetch_demands_unique_axis_shape_and_multiplicity():
    obj = SimpleNamespace(start=1, size=256)
    entry = du.MemoryEntry("a", 128, (du.LifeInterval(2, 3), ))
    facts = preplan.Access(1, loop=(0, 5), dma={"load"})
    scope = SimpleNamespace(entries=[entry], access={"a": facts, "b": facts}, shapes={"a": (4, 8), "b": (8, 4)})

    def unmatched(items, shape=(8, 8)):
        return du._Schedule._unmatched_loads(scope, items, {1: shape}, 2)

    assert not unmatched([obj])
    assert unmatched([obj], (2, 32)) == [obj]
    assert unmatched([obj, obj]) == [obj, obj]
    scope.entries.append(replace(entry, entry_id="b"))
    assert unmatched([obj, obj]) == [obj, obj]
    scope.shapes["b"] = (4, 8)
    assert not unmatched([obj, obj])
    scope.access["b"] = replace(facts, marked=True)
    assert unmatched([obj, obj]) == [obj, obj]


def test_sibling_transfer_conflicts_relax_when_over_budget():
    entries = tuple(du.MemoryEntry(k, 64, (du.LifeInterval(i, i), )) for k, i in zip("abcd", (2, 3, 12, 13)))
    facts = {
        e.entry_id: preplan.Access(i, loop=(1, 4) if i < 2 else (11, 14), dma={"load"} if i % 2 == 0 else set())
        for i, e in enumerate(entries)
    }
    scope = SimpleNamespace(entries=entries, access=facts, to_l1={"b", "d"})
    baseline = object.__new__(du._Baseline)
    baseline.alignment = 32
    baseline.capacity = 192
    # A full non-stalling assignment would cost 256. The same-loop
    # stage fits at 128 and may not co-place the two transfers in a loop.
    assert baseline._place(scope, entries, False)[1].predicted_peak_bytes == 128
    baseline.capacity = 96
    assert baseline._place(scope, entries, False)[1].predicted_peak_bytes == 64
    facts["a"].loop = facts["b"].loop = (1, 16)
    assert not list(baseline._transfer_layouts(scope, entries))


def test_scope_return_preserves_explicit_multibuffer_but_unknown_users_stay_unknown():
    body = f"""
%buf = memref.alloc() : {UB}
annotation.mark %buf {{hivm.multi_buffer = 3 : i32}} : {UB}
scope.return %buf : {UB}
"""
    source = {**OFF, a.STAGES: 2}
    assert Baselines([failure(body, source)]).forecast(OFF).peak == 192
    other = failure(body.replace("scope.return", "test.consume"), source)
    assert Baselines([other]).forecast(OFF).reason == "unclassified_multibuffer"


def test_pressure_reuses_only_disjoint_dma_lifetimes():
    body = f"""
scf.for %i = %lo to %hi step %one {{
  %a = memref.alloc() : {UB}
  hivm.hir.load ins(%gm : memref<16xf32>) outs(%a : {UB})
  test.consume %a
  %b = memref.alloc() : {UB}
  hivm.hir.load ins(%gm : memref<16xf32>) outs(%b : {UB})
  test.consume %b
}}
"""
    request = {**OFF, a.STAGES: 2}
    assert Baselines([failure(body)]).forecast(request).peak == 128
    overlap = body.replace("test.consume %b", "test.consume %a, %b")
    assert Baselines([failure(overlap)]).forecast(request).peak == 256
    asynchronous = body.replace("test.consume %a", "test.async %a")
    assert Baselines([failure(asynchronous)]).forecast(request).peak == 256


def test_tcb_feedback_is_not_an_additional_rotating_bank():
    from third_party.ascend.costmodel.ub.preplan import _function_entries

    body = f"""
%a = memref.alloc() : {UB}
%t = memref.alloc() : {UB}
annotation.mark %t {{hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>}} : {UB}
%out = scf.for %i = %lo to %hi step %step iter_args(%carry = %a) -> ({UB}) {{
  %choice = arith.select %cond, %t, %carry : {UB}
  scf.yield %choice : {UB}
}}
"""
    entries, _, groups = _function_entries(body, 32, {}, cv_slots=True)
    assert len(entries) == 2 and not groups
    stale = body.replace("%t, %carry", "%t, %a")
    assert _function_entries(stale, 32, {}, cv_slots=True)[2] == [frozenset(("%a", "%t"))]


def test_singleton_vf_gen_kill_uses_common_alignment_only_at_last_read():
    from third_party.ascend.costmodel.ub.preplan import _function_entries

    body = f"""
%a = memref.alloc() : {UB}
test.init %a
%b = memref.alloc() {{alignment = 64 : i64}} : {UB}
func.call @vf(%a, %b) {{hivm.vector_function}} : ({UB}, {UB}) -> ()
test.consume %b
"""
    pairs = {"vf": [(0, 1)]}
    entries, _, _ = _function_entries(body, 32, pairs)
    assert all(e.alias_group == "%a" and e.alignment_bytes == 64 for e in entries)
    stale, _, _ = _function_entries(body + "test.consume %a", 32, pairs)
    assert not any(e.alias_group for e in stale)


BIND_STATIC = MODULE + """
%r = scf.for %i = %lo to %hi step %step iter_args(%acc = %init) -> (tensor<4x16xf32>) {
  %buf = memref.alloc() : memref<8x16xbf16>
  scf.for %j = %lo to %hi step %step {
    %idx = tensor.extract %indices[%j] {DiscreteMemAccess} : tensor<8xi32>
    %sub = memref.subview %buf[%j, 0] [1, 16] [1, 1] : memref<8x16xbf16> to memref<1x16xbf16>
    memref.copy %row, %sub : memref<1x16xbf16> to memref<1x16xbf16>
  }
  %tile = bufferization.to_tensor %buf restrict writable : memref<8x16xbf16>
  %rhs = arith.select %mask, %tile, %pad : tensor<8x16xi1>, tensor<8x16xbf16>
  annotation.mark %rhs {hivm.enable_l1_gather = true} : tensor<8x16xbf16>
  %prod = linalg.matmul ins(%lhs, %rhs : tensor<4x8xbf16>, tensor<8x16xbf16>) outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
  %summary = linalg.reduce ins(%prod : tensor<4x16xf32>) outs(%zero : tensor<4xf32>) dimensions = [1]
  scf.yield %prod : tensor<4x16xf32>
}
}
}"""


def _subblock_record():
    exchange = _exchange().replace("16xf32", "4x16xf32")
    front = MODULE + "scope.scope : () -> () {\n" + exchange + """
} {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
scope.scope : () -> () {
} {hivm.tcore_type = #hivm.tcore_type<CUBE>}
}
}"""
    local = MODULE.replace("module attributes {", "module attributes {hivm.tile_and_bind_subblock_reverted, ")
    local = local.replace("@kernel()", "@kernel_mix_aic()") + exchange
    local += "\n}\nfunc.func @kernel_mix_aiv() {\n" + exchange + """
%slot = arith.select %cond, %x, %y : memref<4x16xf32, #hivm.address_space<ub>>
scf.for %i = %lo to %hi step %step {
  %b = memref.alloc() : memref<8x16xbf16, #hivm.address_space<ub>>
  %nz = memref.alloc() : memref<1x9x16x1xbf16, #hivm.address_space<ub>>
  hivm.hir.load ins(%gm : memref<8x16xbf16>) outs(%b : memref<8x16xbf16, #hivm.address_space<ub>>)
  hivm.hir.copy ins(%nz : memref<1x9x16x1xbf16, #hivm.address_space<ub>>) outs(%c : memref<1x9x16x1xbf16, #hivm.address_space<cbuf>>)
}
}
}"""
    return replace(failure(exchange, CV221, front), preplan=local, capacity=1024)


def test_binding_projection_never_needs_another_backend_subblock_record():
    calls = []
    model = Baselines([_subblock_record()], lower=lambda opts: (calls.append(opts) or BIND_STATIC, False))
    assert model.forecast(CV221).binding == "reverted"
    for stages in (1, 2, 3):
        result = model.forecast({**OFF, a.STAGES: stages})
        assert result.binding == "split"
        assert result.reason == "subblock_row_projection"
        assert result.peak == 2 * 16 * 4
    assert len(calls) == 1


@pytest.mark.parametrize("before,after", [
    ("enable_l1_gather = true", "enable_l1_gather = false"),
    ("dimensions = [1]", "dimensions = [0]"),
    ("annotation.mark %rhs", "test.consume %rhs\n  annotation.mark %rhs"),
    ("annotation.mark %rhs", "test.consume %buf\n  annotation.mark %rhs"),
    ("scf.yield %prod", "scf.for %u = %a to %b step %c iter_args(%q = %v) {\n}\nscf.yield %prod"),
    ("module attributes {", "module attributes {hivm.disable_auto_tile_and_bind_subblock, "),
    ("DiscreteMemAccess", "unknown"),
])
def test_ambiguous_bind_keeps_original_storage(before, after):
    alt = BIND_STATIC.replace(before, after)
    result = Baselines([_subblock_record()], lower=lambda opts: (alt, False)).forecast(OFF)
    assert result.reason != "subblock_row_projection"
    assert result.peak is None or result.peak > 128


def test_bind_evidence_comes_from_the_original_module():
    assert subblock.baseline_route("module attributes {hivm.tile_and_bind_subblock_reverted} {") == "reverted"
    assert subblock.baseline_route("// hivm.tile_and_bind_subblock_reverted") == "unknown"
    record = _subblock_record()
    no_marker = replace(record, preplan=record.preplan.replace("hivm.tile_and_bind_subblock_reverted, ", ""))
    assert Baselines([no_marker], lower=lambda opts:
                     (BIND_STATIC, False)).forecast(OFF).reason != "subblock_row_projection"


def test_static_rebind_resets_only_the_dynamic_load_bank():
    record = _subblock_record()
    load = """
  %input = memref.alloc() : memref<4x8xbf16, #hivm.address_space<ub>>
  annotation.mark %input {hivm.multi_buffer = 2 : i32} : memref<4x8xbf16, #hivm.address_space<ub>>
  hivm.hir.load ins(%g : memref<4x8xbf16>) outs(%input : memref<4x8xbf16, #hivm.address_space<ub>>)
"""
    record = replace(record, preplan=record.preplan.replace("%slot =", load + "%slot ="))
    model = Baselines([record], lower=lambda opts: (BIND_STATIC, False))
    for options, expected in [(CV221, 2), (OFF, 1), ({**OFF, a.PRELOAD: True}, 2), ({**OFF, a.STAGES: 2}, 2)]:
        result = model.forecast(options, explain=True)
        item = next(e for e in result.trace[1]["objects"] if e.entry_id == "%input")
        assert item.fixed_count == expected
