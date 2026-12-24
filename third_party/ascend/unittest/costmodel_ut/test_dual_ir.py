"""Pure host tests. All bytes below follow from static shapes."""
import json
from dataclasses import replace

import pytest

from third_party.ascend.costmodel.ub import adapter as a
from third_party.ascend.costmodel.ub import replay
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
