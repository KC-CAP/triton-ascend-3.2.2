"""Run both cost models on the Ascend fused-attention tutorial without a device."""

import argparse
import ast
import json
import os
from dataclasses import asdict
from pathlib import Path

from third_party.ascend.costmodel.ub import UbCostModel

ROOT = Path(__file__).resolve().parents[4]
ASCEND = ROOT / "third_party" / "ascend"


def compile_attention(output_dir):
    import triton
    import triton.language as tl
    import triton.language.extra.cann.extension as extension
    from triton._C.libtriton import ir
    from triton._C.libtriton.ascend import ir as ascend_ir
    from triton.backends.ascend import _apply_ascend_patch
    from triton.backends.ascend.compiler import NPUOptions, make_ttir, min_dot_size, ttir_to_linalg
    from triton.compiler.code_generator import ast_to_ttir
    from triton.compiler.compiler import ASTSource

    _apply_ascend_patch()
    source_path = ASCEND / "tutorials" / "06-fused-attention.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    # Load the two JIT functions without importing the tutorial's NPU test harness.
    names = {"_attn_fwd_inner", "_attn_fwd"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {
        "__file__": str(source_path),
        "__name__": "costmodel_attention",
        "triton": triton,
        "tl": tl,
        "extension": extension,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source_path), "exec"), namespace)
    kernel = namespace["_attn_fwd"]
    signature = {
        "Q": "*bf16",
        "K": "*bf16",
        "V": "*bf16",
        "M": "*fp32",
        "Out": "*bf16",
        "acc": "*fp32",
        "sm_scale": "fp32",
    }
    constants = {"Z": 4, "H": 32, "N_CTX": 1024, "HEAD_DIM": 64, "BLOCK_M": 64, "BLOCK_N": 128, "STAGE": 1}
    for tensor, axes in (("q", "zhmk"), ("k", "zhnk"), ("v", "zhnk"), ("o", "zhmn")):
        constants.update({f"stride_{tensor}{axis}": stride for axis, stride in zip(axes, (2097152, 65536, 64, 1))})

    options = NPUOptions(
        arch="Ascend950PR_9579",
        enable_dynamic_cv_pipeline=True,
        enable_preload=False,
        set_workspace_multibuffer=0,
        multibuffer_mode={"ub": 1, "gm": 1, "l1": 1, "l0c": 1},
        vf_merge_level=0,
        autotune_ub_budget_bytes=224 * 1024,
        buf_slot_num_of_veccore=1,
        buf_slot_num_of_crosscore=1,
        buf_slot_num_of_gm=1,
        enable_graph_optimize=False,
    )
    context = ir.context()
    ir.load_dialects(context)
    ascend_ir.load_dialects(context)
    source = ASTSource(kernel, signature, constants)
    module = ast_to_ttir(kernel, source, context, options, {"min_dot_size": min_dot_size(None)}, {})
    metadata = vars(options).copy()
    module = make_ttir(module, metadata, options)
    ttir = str(module)
    plan_path = output_dir / "after-plan-compute-block.mlir"
    # A previous run's dump must never stand in for a failed compilation.
    if plan_path.exists():
        raise FileExistsError(f"Use a fresh output directory: {plan_path}")
    (output_dir / "attention.ttir").write_text(ttir, encoding="utf-8")
    ttadapter = ttir_to_linalg(module, metadata, options)
    plan_ir = metadata["autotune_ub_plan_ir"]
    plan_path.write_text(plan_ir, encoding="utf-8")
    (output_dir / "attention.ttadapter.mlir").write_text(ttadapter, encoding="utf-8")
    return ttir, plan_ir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hardware-config", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ttir, plan_ir = compile_attention(output_dir)

    from triton.backends.ascend.runtime.costmodel_runtime import parse_latency, run_costmodel

    os.environ["ASCEND_COSTMODEL_DYNAMIC_CV_SEGMENT_DAG_MODEL"] = "1"
    hardware_config = f" hardware-config={args.hardware_config.resolve()}" if args.hardware_config else ""
    scenarios = {
        "roofline_base":
        "",
        "workspace_2":
        "set_workspace_multibuffer=2,multibuffer=true",
        "dynamic_cv_off":
        "enable_dynamic_cv_pipeline=false",
        "dynamic_cv_3":
        "enable_dynamic_cv_pipeline=true,compile_on_910_95=true,"
        "buf_slot_num_of_veccore=3,buf_slot_num_of_crosscore=1,buf_slot_num_of_gm=1",
    }
    performance = {}
    for name, parameters in scenarios.items():
        options = f"arg-bindings=pid_x=0{hardware_config}"
        if parameters:
            options += f" compile-params={parameters}"
        result = run_costmodel(ttir, ["-ascend-perf-model", options])
        latency = parse_latency(result or "")
        if not 0 < latency < float("inf"):
            raise RuntimeError(f"{name}: TTIR cost model did not produce a positive finite latency")
        diagnostics = dict(line.split(" ", 1) for line in result.splitlines()[1:])
        performance[name] = {"latency_us": latency, "diagnostics": diagnostics}

    model = UbCostModel()
    prepared = model.prepare(plan_ir, vf_merge_level=0)
    ub_matrix = [asdict(result) for result in model.evaluate_all(prepared)]
    report = {
        "kernel": "_attn_fwd",
        "hardware_config": str(args.hardware_config) if args.hardware_config else "builtin_910b",
        "ub_matrix": ub_matrix,
        "performance": performance,
    }
    (output_dir / "model-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(result["total_from_11_bytes"] is None for result in ub_matrix):
        raise RuntimeError(f"UB analysis was inconclusive: {prepared.blockers}")
    if ub_matrix[0]["total_from_11_bytes"] != 0:
        raise RuntimeError("Expected zero UB delta at the (1,1) baseline")
    workspace = performance["workspace_2"]["diagnostics"]
    workspace_slots = int(workspace.get("ascend.workspace_multibuffer_slots", "0").split()[0])
    workspace_families = int(workspace.get("ascend.workspace_multibuffer_family_count", "0").split()[0])
    if workspace_slots != 2 or workspace_families <= 0 or workspace.get(
            "ascend.workspace_multibuffer_model_valid") != "true":
        raise RuntimeError("Fused attention did not exercise workspace multibuffer scheduling")
    dynamic = performance["dynamic_cv_3"]["diagnostics"]
    dynamic_slots = int(dynamic.get("ascend.dynamic_cv_intra_cache_count", "0").split()[0])
    if dynamic_slots != 3 or dynamic.get("ascend.dynamic_cv_eligible") != "true":
        raise RuntimeError("Fused attention did not exercise DynamicCV segment scheduling")
    print(f"UB (3,4) delta: {ub_matrix[-1]['total_from_11_bytes']} B")
    for name, result in performance.items():
        print(f"{name}: {result['latency_us']:.3f} us")


if __name__ == "__main__":
    main()
