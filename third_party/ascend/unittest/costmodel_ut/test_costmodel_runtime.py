import importlib.util
import builtins
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class DummyCacheManager:

    def __init__(self):
        self.storage = {}
        self.cache_dir = tempfile.TemporaryDirectory()

    def get_file(self, name):
        return self.storage.get(name)

    def put(self, payload, name, binary=False):
        if binary:
            raise AssertionError("costmodel cache should be text json")
        path = Path(self.cache_dir.name) / name
        path.write_text(str(payload), encoding="utf-8")
        self.storage[name] = str(path)
        return str(path)

    def cleanup(self):
        self.cache_dir.cleanup()

    def __del__(self):
        self.cleanup()


class CostmodelRuntimeTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Stub triton runtime cache before importing module under test.
        triton_mod = types.ModuleType("triton")
        runtime_mod = types.ModuleType("triton.runtime")
        cache_mod = types.ModuleType("triton.runtime.cache")

        cls.bootstrap_cache = DummyCacheManager()
        cache_mod.get_cache_manager = lambda _ns: cls.bootstrap_cache
        cache_mod.triton_key = lambda: "bootstrap-key"

        runtime_mod.cache = cache_mod
        triton_mod.runtime = runtime_mod

        sys.modules.setdefault("triton", triton_mod)
        sys.modules.setdefault("triton.runtime", runtime_mod)
        sys.modules.setdefault("triton.runtime.cache", cache_mod)

        repo_root = Path(__file__).resolve().parents[4]
        module_path = repo_root / "third_party" / "ascend" / "backend" / "runtime" / "costmodel_runtime.py"
        spec = importlib.util.spec_from_file_location("costmodel_runtime_under_test", module_path)
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        cls.cm = module

    def setUp(self):
        self.cm._COSTMODEL_MEM_CACHE.clear()

    def test_parse_latency(self):
        self.assertAlmostEqual(self.cm.parse_latency("Estimated Time: 3.25 us"), 3.25)
        self.assertEqual(self.cm.parse_latency("noise"), float("inf"))

    def test_ub_budget_excludes_overflow_from_both_lists(self):
        configs = ["fast_over_budget", "feasible", "unknown", "slow_feasible"]
        scores = dict(zip(configs, [1., 2., 3., 4.]))
        estimates = {"fast_over_budget": 2000, "feasible": 960, "slow_feasible": 900}
        primary, fallback = self.cm.select_ub_budgeted_configs(configs, scores, {}, 2, estimates, 1024, 32)
        self.assertEqual(primary, ["feasible", "unknown"])
        self.assertEqual(fallback, ["slow_feasible"])

    def test_target_ub_estimates_drive_shortlist_without_a_user_budget(self):
        configs = ["fast", "fits", "unknown"]
        prepared = {
            config: {"ttir": config, "arg_bindings": "", "compile_params": "", "target_ub_group": "same"}
            for config in configs
        }
        backend = types.SimpleNamespace(target=types.SimpleNamespace(arch="Ascend910B2"))
        with patch.object(self.cm, "_materialize_costmodel_input", side_effect=lambda _, cfg, *args: prepared[cfg]), \
                patch.object(self.cm, "costmodel_bench", side_effect=lambda item: (None, configs.index(item["ttir"]) + 1)), \
                patch.object(self.cm, "_estimate_target_ub_groups", return_value=({"fast": 220, "fits": 100}, 192)) as probe:
            primary, fallback = self.cm.prune_configs_by_costmodel(backend, None, configs, {}, {}, {"top_k": 1})
        self.assertEqual(primary, ["fits"])
        self.assertEqual(fallback, ["unknown"])
        probe.assert_called_once_with({"same": [prepared[config] for config in configs]})

    def test_target_ub_selection_can_run_without_a_ttir_timing_profile(self):
        backend = types.SimpleNamespace(target=types.SimpleNamespace(arch="UnprofiledTarget"))
        item = {"ttir": "module {}", "arg_bindings": "", "compile_params": "", "target_ub_group": "same"}
        with patch.object(self.cm, "_materialize_costmodel_input", return_value=item), \
                patch.object(self.cm, "costmodel_bench") as score, \
                patch.object(self.cm, "_estimate_target_ub_groups", return_value=({"large": 220, "small": 100}, 192)):
            with self.assertWarnsRegex(RuntimeWarning, "TTIR timing unavailable"):
                result = self.cm.prune_configs_by_costmodel(backend, None, ["large", "small", "other"], {}, {},
                                                            {"top_k": 1})
        self.assertEqual(result, (["small", "other"], []))
        score.assert_not_called()

    def test_ub_only_excludes_overflow_without_a_performance_profile(self):
        configs = ["overflow", "unknown", "fits"]
        prepared = {"ttir": "module {}", "arg_bindings": "", "compile_params": "", "target_ub_group": "same"}
        backend = types.SimpleNamespace(target=types.SimpleNamespace(arch="Ascend910B2"))
        with patch.object(self.cm, "_materialize_costmodel_input", return_value=prepared), \
                patch.object(self.cm, "resolve_autotune_hardware_config") as profile, \
                patch.object(self.cm, "costmodel_bench") as score, \
                patch.object(self.cm, "_estimate_target_ub_groups", return_value=({"overflow": 193, "fits": 192}, 192)):
            policy = {"enable_ub": True, "enable_perf": False, "top_k": 1}
            self.assertEqual(self.cm.prune_configs_by_costmodel(backend, None, configs, {}, {}, policy),
                             (["unknown", "fits"], []))
        profile.assert_not_called()
        score.assert_not_called()

    def test_joint_model_scores_only_survivors_and_uses_their_count(self):
        configs = ["bad1", "a", "bad2", "b", "bad3", "c", "d"]
        backend = types.SimpleNamespace(target=types.SimpleNamespace(arch="Ascend950PR"))
        events = []

        def prepare(_, config, *args):
            return dict(ttir=config, arg_bindings="", compile_params="", target_ub_group="same")

        def estimate(groups):
            events.append("UB")
            return {c: 193 if c.startswith("bad") else 192 for c in configs}, 192

        def score(item):
            events.append(item["ttir"])
            return None, "dbac".index(item["ttir"]) + 1

        with patch.object(self.cm, "_materialize_costmodel_input", side_effect=prepare) as frontend, \
                patch.object(self.cm, "_estimate_target_ub_groups", side_effect=estimate), \
                patch.object(self.cm, "costmodel_bench", side_effect=score):
            result = self.cm.prune_configs_by_costmodel(backend, None, configs, {}, {}, {"top_k": 0.5})
        self.assertEqual(frontend.call_count, len(configs))
        self.assertEqual(events, ["UB", "a", "b", "c", "d"])
        self.assertEqual(result, (["d", "b"], ["a", "c"]))

    def test_a5_missing_estimates_are_quarantined_before_scoring(self):
        backend = types.SimpleNamespace(target=types.SimpleNamespace(arch="Ascend950PR_9579"))
        configs = ["fits", "no_anchor", "overflow", "also_fits"]
        estimates = {"fits": 192, "also_fits": 120, "overflow": 193}
        with patch.object(self.cm, "_materialize_costmodel_input", side_effect=lambda _, c, *args: dict(
                ttir=c, arg_bindings="", compile_params="", target_ub_group="same")), \
                patch.object(self.cm, "_estimate_target_ub_groups", return_value=(estimates, 192)) as probe, \
                patch.object(self.cm, "costmodel_bench", side_effect=[(None, 2), (None, 1)]) as score:
            with self.assertWarnsRegex(RuntimeWarning, "unknown_overflow_risk"):
                selected = self.cm.prune_configs_by_costmodel(backend, None, configs, {}, {}, {"top_k": 1})
            self.assertEqual(selected, (["also_fits"], ["fits"]))
            self.assertEqual([call.args[0]["ttir"] for call in score.call_args_list], ["fits", "also_fits"])
            probe.return_value = ({}, None)
            with self.assertWarnsRegex(RuntimeWarning, "unknown_overflow_risk"):
                self.assertEqual(self.cm.prune_configs_by_costmodel(backend, None, configs, {}, {}, {"top_k": 1}),
                                 ([], []))
            self.assertEqual(score.call_count, 2)

    def test_perf_only_never_probes_ub_and_disabled_skips_frontend(self):
        configs = ["a", "b"]
        backend = types.SimpleNamespace(target=types.SimpleNamespace(arch="Ascend950PR"))
        policy = {"enable_ub": False, "enable_perf": False, "top_k": 1}
        with patch.object(self.cm, "_materialize_costmodel_input", side_effect=lambda _, c, *args: dict(
                ttir=c, arg_bindings="", compile_params="")) as frontend, \
                patch.object(self.cm, "_estimate_target_ub_groups") as probe, \
                patch.object(self.cm, "_estimate_ub_groups") as anchors, \
                patch.object(self.cm, "costmodel_bench", side_effect=[(None, 2), (None, 1)]):
            self.assertEqual(self.cm.prune_configs_by_costmodel(backend, None, configs, {}, {}, policy), (configs, []))
            frontend.assert_not_called()
            policy["enable_perf"] = True
            result = self.cm.prune_configs_by_costmodel(backend, None, configs, {}, {}, policy)
        self.assertEqual(result, (["b"], ["a"]))
        probe.assert_not_called()
        anchors.assert_not_called()

    def test_ub_applies_even_at_full_ratio_and_for_single_candidate(self):
        policy = {"top_k": 1.0, "ub_budget_bytes": 100, "ub_margin_bytes": 1}
        with patch.object(self.cm, "_materialize_costmodel_input", return_value={"ub_group": "same"}), \
                patch.object(self.cm, "_estimate_ub_groups", return_value={"over": 102, "near": 101}), \
                patch.object(self.cm, "costmodel_bench") as score:
            self.assertEqual(self.cm.prune_configs_by_costmodel(None, None, ["over"], {}, {}, policy), ([], []))
            result = self.cm.prune_configs_by_costmodel(None, None, ["over", "near", "unknown"], {}, {}, policy)
        self.assertEqual(result, (["near", "unknown"], []))
        score.assert_not_called()

    def test_automatic_ub_retains_every_candidate_when_capacity_is_unknown(self):
        configs = ["a", "b"]
        item = {"ttir": "module {}", "arg_bindings": "", "compile_params": ""}
        with patch.object(self.cm, "_materialize_costmodel_input", return_value=item), \
                patch.object(self.cm, "_estimate_target_ub_groups", return_value=({}, None)):
            self.assertEqual(self.cm.prune_configs_by_costmodel(None, None, configs, {}, {}, {"automatic_ub": True}),
                             (configs, []))

    def test_ub_model_coordinates_require_a_compatible_configuration(self):
        options = types.SimpleNamespace(enable_dynamic_cv_pipeline=True, vf_merge_level=0, multibuffer=True,
                                        enable_preload=False, enable_ubuf_saving=False,
                                        multibuffer_mode=(("gm", 1), ("l1", 1), ("l0c", 1), ("ub", 4)),
                                        buf_slot_num_of_veccore=3, buf_slot_num_of_crosscore=1, buf_slot_num_of_gm=1,
                                        set_workspace_multibuffer=0)
        self.assertEqual(self.cm.ub_model_coordinates(options), (3, 4))
        options.enable_preload = True
        self.assertIsNone(self.cm.ub_model_coordinates(options))
        options.enable_preload = False
        options.vf_merge_level = 1
        self.assertIsNone(self.cm.ub_model_coordinates(options))

    def test_compiler_peak_uses_the_maximum_allocation_and_ignores_unrelated_logs(self):
        peak = self.cm.parse_autotune_ub_peak_bits
        self.assertIsNone(peak("UB size = 8192 bits\n"))
        self.assertEqual(
            peak("[AscendNPU IR] Allocated UB size = 8192 bits\n"
                 "[AscendNPU IR] Allocated UB size = 16384 bits\n"), 16384)

    def test_ordinary_ub_group_applies_to_legacy_and_regbased_vector_paths(self):
        for regbased in (False, True):
            opts = types.SimpleNamespace(ir_override=None, enable_tla_mode=False, is_pure_simt=False,
                                         compile_on_910_95=regbased, enable_dynamic_cv_pipeline=False, multibuffer=True,
                                         multibuffer_mode=None, num_stages=2)
            self.assertEqual(self.cm._target_ub_coordinates(opts),
                             ("ordinary", 2, 2, {"num_stages", "a2_ub_recovery_options"}))
        opts.num_stages = 3
        opts.target_arch = "Ascend910B2"
        self.assertEqual(self.cm._target_ub_coordinates(opts),
                         ("ordinary", 2, 2, {"num_stages", "a2_ub_recovery_options"}))
        opts.target_arch = "Ascend950PR"
        self.assertEqual(self.cm._target_ub_coordinates(opts),
                         ("ordinary", 2, 2, {"num_stages", "a2_ub_recovery_options"}))

    def test_automatic_ub_preserves_options_outside_dynamic_delta_model(self):
        opts = types.SimpleNamespace(ir_override=None, enable_tla_mode=False, is_pure_simt=False,
                                     enable_dynamic_cv_pipeline=True, vf_merge_level=1, multibuffer=True,
                                     multibuffer_mode=None, num_stages=3)
        self.assertIsNone(self.cm._target_ub_coordinates(opts))
        self.assertEqual(self.cm._target_ub_coordinates(opts, automatic_ub=True), ("preplan", None, None, set()))
        opts.is_pure_simt = True
        self.assertIsNone(self.cm._target_ub_coordinates(opts, automatic_ub=True))

    def test_automatic_ub_uses_actual_preplan_capacity_for_both_compiler_paths(self):
        # Load the real probe and model without importing the NPU driver.
        package = types.ModuleType("triton.backends.ascend")
        root = Path(self.cm.__file__).resolve().parents[1]
        package.__path__ = [str(root), str(root.parent)]
        with patch.dict(sys.modules, {package.__name__: package}):
            spec = importlib.util.spec_from_file_location(package.__name__ + ".runtime.costmodel_runtime",
                                                          self.cm.__file__)
            runtime = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runtime)
            from triton.backends.ascend.ub_probe import active_ub_probe

            def run(*, warmup, target, suffix, copies):
                self.assertTrue(warmup)
                ir = f'''// -----// IR Dump Before PlanMemory (hivm-plan-memory{suffix})
module attributes {{hacc.target = #hacc.target<"{target}">,
  #dlti.dl_entry<"UB_SIZE", 768 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>}} {{
  func.func @kernel() {{
    %a = memref.alloc() : memref<33xi8, #hivm.address_space<ub>>
    annotation.mark %a {{hivm.multi_buffer = {copies} : i32}} : memref<33xi8, #hivm.address_space<ub>>
    return
  }}
}}'''
                active_ub_probe()["result"] = types.SimpleNamespace(returncode=0, stdout=b"", stderr=ir.encode())

            for target, suffix in (("Ascend910B2", ""), ("Ascend950PR", "-regbase")):
                fn = types.SimpleNamespace(run=run)
                request = (fn, (), dict(target=target, suffix=suffix, copies=2))
                groups = {(target, "ordinary"): [
                              dict(config="on", ub_coordinates=2, ub_anchor=request, ub_request=request),
                              dict(config="off", ub_coordinates=1, ub_request=request)
                          ]}
                self.assertEqual(runtime._estimate_target_ub_groups(groups), ({"on": 128, "off": 64}, 96))
                if suffix:
                    items = groups[(target, "ordinary")]
                    self.assertEqual(runtime._estimate_target_ub_groups({(target, "copies"): items}),
                                     ({"on": 128, "off": 64}, 96))
                    plain = (fn, (), dict(target=target, suffix=suffix, copies=1))
                    unmarked = [
                        dict(config="on", ub_coordinates=2, ub_anchor=plain, ub_request=plain),
                        dict(config="off", ub_coordinates=1, ub_request=plain)
                    ]
                    self.assertEqual(runtime._estimate_target_ub_groups({(target, "copies"): unmarked}),
                                     ({"on": 64, "off": 64}, 96))
                groups = {(target, "preplan"): [dict(config="single", ub_coordinates=None, ub_request=request)]}
                self.assertEqual(runtime._estimate_target_ub_groups(groups), ({"single": 128}, 96))

    def test_a5_warm_cache_reuses_only_matching_model_evidence(self):
        package = types.ModuleType("triton.backends.ascend")
        root = Path(self.cm.__file__).resolve().parents[1]
        package.__path__ = [str(root), str(root.parent)]
        cache = DummyCacheManager()
        self.addCleanup(cache.cleanup)
        with patch.dict(sys.modules, {package.__name__: package}):
            spec = importlib.util.spec_from_file_location(package.__name__ + ".runtime.costmodel_runtime",
                                                          self.cm.__file__)
            runtime = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runtime)
            from triton.backends.ascend.ub_probe import active_ub_probe

            target = "Ascend950PR_9579"
            kernel = types.SimpleNamespace(hash="a" * 64, metadata=types.SimpleNamespace(required_ub_bits=512))
            ir = b'''// -----// IR Dump Before PlanMemory (hivm-plan-memory)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">,
  #dlti.dl_entry<"UB_SIZE", 768 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>} {
  func.func @kernel() {
    %a = memref.alloc() : memref<33xi8, #hivm.address_space<ub>>
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : memref<33xi8, #hivm.address_space<ub>>
    return
  }
}'''

            def run(*, warmup):
                if cold:
                    active_ub_probe()["result"] = types.SimpleNamespace(returncode=0, stdout=b"", stderr=ir)
                return kernel

            request = (types.SimpleNamespace(run=run), (), {})
            item = dict(config="test", ub_coordinates=None, ub_request=request)
            groups = {(target, "preplan"): [item]}
            with patch.object(runtime, "get_cache_manager", return_value=cache):
                cold = True
                self.assertEqual(runtime._estimate_target_ub_groups(groups), ({"test": 128}, 96))
                cold = False
                # Compiled artifacts can have a measured peak that differs from the model.
                self.assertEqual(runtime._estimate_target_ub_groups(groups), ({"test": 128}, 96))
                self.assertEqual(item["ub_traces"][-1]["source"], "model_cache")
                self.assertEqual(item["ub_traces"][-1]["vendor_calls"], 0)
                copies = {(target, "copies"): [
                              dict(config="double", ub_coordinates=2, ub_anchor=request, ub_request=request),
                              dict(config="single", ub_coordinates=1, ub_request=request),
                          ]}
                self.assertEqual(runtime._estimate_target_ub_groups(copies), ({}, None))
                cold = True
                expected = ({"double": 128, "single": 64}, 96)
                self.assertEqual(runtime._estimate_target_ub_groups(copies), expected)
                cold = False
                self.assertEqual(runtime._estimate_target_ub_groups(copies), expected)
                kernel.hash = "b" * 64
                self.assertEqual(runtime._estimate_target_ub_groups(groups), ({}, None))
                self.assertEqual(item["ub_traces"][-1]["reason"], "kernel_without_evidence")
                kernel.hash = "a" * 64
                self.assertEqual(runtime._estimate_target_ub_groups({("Ascend950DT", "preplan"): [item]}), ({}, None))
                for path in cache.storage.values():
                    Path(path).write_text("{", encoding="utf-8")
                with self.assertWarnsRegex(RuntimeWarning, "UB prediction cache unavailable"):
                    self.assertEqual(runtime._estimate_target_ub_groups(groups), ({}, None))

                def fail(*, warmup):
                    active_ub_probe()["result"] = types.SimpleNamespace(
                        returncode=1, stdout=b"",
                        stderr=b"error: ub overflow, requires 1024 bits while 768 bits available")
                    raise RuntimeError("vendor failure")

                request[0].run = fail
                self.assertEqual(runtime._estimate_target_ub_groups(groups), ({}, None))
                self.assertEqual(item["ub_traces"][-1]["reason"], "no_plan_snapshot")
                self.assertEqual(item["ub_traces"][-1]["returncode"], 1)

                def fail_with_ir(*, warmup):
                    active_ub_probe()["result"] = types.SimpleNamespace(
                        returncode=1, stdout=ir,
                        stderr=b"error: ub overflow, requires 2048 bits while 768 bits available")
                    raise RuntimeError("vendor failure")

                request[0].run = fail_with_ir
                # Compiler requires 256 bytes, but the estimate must come from the IR.
                self.assertEqual(runtime._estimate_target_ub_groups(groups), ({"test": 128}, 96))
                self.assertTrue(item["ub_traces"][-1]["compiler_ub_overflow"])

    def test_model_pruning_keeps_equivalent_candidates_and_orders_fallback(self):
        configs = ["wide", "fast", "same", "unscored", "slow"]
        primary, fallback = self.cm.select_costmodel_configs(
            configs,
            {"wide": 10, "fast": 2, "same": 2, "slow": 30},
            {"fast": "shared", "same": "shared"},
            1,
        )
        self.assertEqual(primary, ["fast", "same"])
        self.assertEqual(fallback, ["wide", "slow", "unscored"])
        self.assertEqual(self.cm.select_costmodel_configs(configs, {}, {}, 0.25), (configs, []))
        self.assertEqual(self.cm.select_costmodel_configs(configs, {"fast": 2}, {}, 0.25)[0], ["fast", "wide"])

    def test_compile_params_include_current_dynamic_cv_and_workspace_flags(self):
        opts = types.SimpleNamespace(enable_dynamic_cv_pipeline=True, compile_on_910_95=True, buf_slot_num_of_veccore=3,
                                     set_workspace_multibuffer=2, multibuffer=False, tile_mix_cube_loop=None)
        self.assertEqual(
            dict(field.split("=") for field in self.cm.costmodel_compile_params(opts).split(",")), {
                "enable_dynamic_cv_pipeline": "true",
                "compile_on_910_95": "true",
                "buf_slot_num_of_veccore": "3",
                "set_workspace_multibuffer": "2",
                "multibuffer": "false",
            })

    def test_auto_profiles_match_target_and_explicit_path_overrides(self):
        self.assertTrue(self.cm.resolve_autotune_hardware_config("Ascend910_9362").endswith("ascend_910b.json"))
        self.assertTrue(self.cm.resolve_autotune_hardware_config("Ascend950PR_9579").endswith("ascend_davidv100.json"))
        with self.assertRaises(ValueError):
            self.cm.resolve_autotune_hardware_config("Ascend960")
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "device profile.json"
            profile.write_text("{}", encoding="utf-8")
            self.assertEqual(self.cm.resolve_autotune_hardware_config("Ascend960", profile), str(profile.resolve()))

    def test_score_cache_tracks_changes_to_hardware_profile_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "hardware.json"
            options = ["-ascend-perf-model", f"hardware-config={profile}"]
            profile.write_text('{"clock": {"frequency_ghz": 1.85}}', encoding="utf-8")
            before = self.cm.make_costmodel_cache_key("module {}", options, str(profile))
            profile.write_text('{"clock": {"frequency_ghz": 1.65}}', encoding="utf-8")
            after = self.cm.make_costmodel_cache_key("module {}", options, str(profile))
        self.assertNotEqual(before, after)

    def test_unavailable_native_model_is_not_cached(self):
        with patch.object(self.cm, "load_costmodel_latency", return_value=None), \
             patch.object(self.cm, "run_costmodel", return_value=None), \
             patch.object(self.cm, "store_costmodel_latency") as store:
            self.assertEqual(self.cm.costmodel_bench({"config": "a", "ttir": "module {}"}), ("a", float("inf")))
        store.assert_not_called()

    def test_cache_namespace_variants(self):
        with patch.object(self.cm, "_triton_key", None):
            key_none = self.cm._costmodel_cache_namespace()
            self.assertEqual(len(key_none), 64)

        with patch.object(self.cm, "_triton_key", lambda: "abc"):
            key_ok = self.cm._costmodel_cache_namespace()
            self.assertEqual(len(key_ok), 64)

        def _boom():
            raise RuntimeError("x")

        with patch.object(self.cm, "_triton_key", _boom):
            key_err = self.cm._costmodel_cache_namespace()
            self.assertEqual(len(key_err), 64)

    def test_store_and_load_costmodel_latency(self):
        mgr = DummyCacheManager()
        with patch.object(self.cm, "get_cache_manager", lambda _ns: mgr):
            cache_key = "k1"
            self.assertIsNone(self.cm.load_costmodel_latency(cache_key))

            self.cm.store_costmodel_latency(cache_key, 7.5)
            self.assertAlmostEqual(self.cm.load_costmodel_latency(cache_key), 7.5)

            self.cm._COSTMODEL_MEM_CACHE.clear()
            self.assertAlmostEqual(self.cm.load_costmodel_latency(cache_key), 7.5)

            payload_path = Path(mgr.storage[f"{cache_key}.json"])
            self.assertAlmostEqual(float(json.loads(payload_path.read_text())["latency"]), 7.5)

            payload_path.write_text(json.dumps({"latency": "bad-float"}), encoding="utf-8")
            self.cm._COSTMODEL_MEM_CACHE.clear()
            self.assertIsNone(self.cm.load_costmodel_latency(cache_key))

    def test_make_key_and_extra_args(self):
        k1 = self.cm.make_costmodel_cache_key("ttir_a", ["-ascend-perf-model"])
        k2 = self.cm.make_costmodel_cache_key("ttir_a", ["-ascend-perf-model", "arg-bindings=a=1"])
        self.assertNotEqual(k1, k2)

        with patch.object(self.cm, "_resolve_default_hardware_config", lambda: "/tmp/ascend_910b.json"):
            self.assertEqual(
                self.cm._build_costmodel_extra_args("arg1=3", ""),
                ["-ascend-perf-model", "arg-bindings=arg1=3"],
            )
            self.assertEqual(
                self.cm._build_costmodel_extra_args("", ""),
                ["-ascend-perf-model", "hardware-config=/tmp/ascend_910b.json"],
            )
        with patch.object(self.cm, "_resolve_default_hardware_config", lambda: ""):
            self.assertEqual(self.cm._build_costmodel_extra_args("", ""), ["-ascend-perf-model"])

    def test_run_costmodel_reads_file_and_adds_allow_unregistered_dialect(self):
        calls = []

        class AscendCapi:

            @staticmethod
            def run_costmodel_inproc(mlir_text, args):
                calls.append((mlir_text, tuple(args)))
                return "Estimated Time: 1.0 us"

        fake_libtriton = types.SimpleNamespace(ascend=AscendCapi)
        real_import = builtins.__import__

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "triton._C.libtriton":
                return fake_libtriton
            return real_import(name, globals, locals, fromlist, level)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kernel.ttir"
            path.write_text("module-from-file", encoding="utf-8")
            with patch("builtins.__import__", fake_import):
                self.assertEqual(self.cm.run_costmodel(path, ["-ascend-perf-model"]), "Estimated Time: 1.0 us")

        self.assertEqual(calls[0][0], "module-from-file")
        self.assertIn("-allow-unregistered-dialect", calls[0][1])

    def test_compile_parameters_are_forwarded_and_keyed_per_candidate(self):
        first = {
            "config": "candidate",
            "ttir": "module {}",
            "arg_bindings": "arg1=3,pid_x=0",
            "hardware_config": "/tmp/Ascend config.json",
            "compile_params": "set_workspace_multibuffer=2,multibuffer=true",
        }
        second = {**first, "compile_params": "set_workspace_multibuffer=4,multibuffer=true"}
        with patch.object(self.cm, "load_costmodel_latency", return_value=None), \
             patch.object(self.cm, "store_costmodel_latency") as store, \
             patch.object(self.cm, "run_costmodel", return_value="Estimated Time: 3.25 us") as run:
            self.assertEqual(self.cm.costmodel_bench(first), ("candidate", 3.25))
            self.assertEqual(self.cm.costmodel_bench(second), ("candidate", 3.25))

        self.assertEqual(run.call_args_list[0].kwargs["extra_args"], [
            "-ascend-perf-model",
            "arg-bindings=arg1=3,pid_x=0 hardware-config=/tmp/Ascend config.json "
            "compile-params=set_workspace_multibuffer=2,multibuffer=true",
        ])
        self.assertNotEqual(store.call_args_list[0].args[0], store.call_args_list[1].args[0])

    def test_cache_isolated_for_explicit_dynamic_cv_model_opt_in(self):
        key = "ASCEND_COSTMODEL_DYNAMIC_CV_SEGMENT_DAG_MODEL"
        with patch.dict(os.environ):
            os.environ.pop(key, None)
            unset = self.cm.make_costmodel_cache_key("module {}", [])
            os.environ[key] = ""
            enabled = self.cm.make_costmodel_cache_key("module {}", [])
        self.assertNotEqual(unset, enabled)

    def test_run_costmodel_exception_paths(self):

        class GenericFailingCapi:

            @staticmethod
            def run_costmodel_inproc(_mlir_text, _args):
                raise RuntimeError("failed to parse input MLIR module")

        fake_libtriton = types.SimpleNamespace(ascend=GenericFailingCapi)
        real_import = builtins.__import__

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "triton._C.libtriton":
                return fake_libtriton
            return real_import(name, globals, locals, fromlist, level)

        with patch("builtins.__import__", fake_import):
            self.assertIsNone(self.cm.run_costmodel("module-text", ["-ascend-perf-model"]))

    def test_normalize_item_and_eval_item(self):
        cfg1 = object()
        cfg2 = object()

        config, latency, pending = self.cm._normalize_costmodel_item(
            {"config": cfg1, "ttir": "ttir1", "arg_bindings": "a=1", "hardware_config": "h1"})
        self.assertIs(config, cfg1)
        self.assertIsNone(latency)
        self.assertEqual(pending, (cfg1, "ttir1", "a=1", "h1", ""))

        config, latency, pending = self.cm._normalize_costmodel_item({"config": cfg2, "ttir": ""})
        self.assertIs(config, cfg2)
        self.assertEqual(latency, float("inf"))
        self.assertIsNone(pending)

        config, latency, pending = self.cm._normalize_costmodel_item(123)
        self.assertIsNone(config)
        self.assertEqual(latency, float("inf"))
        self.assertIsNone(pending)

        with patch.object(self.cm, "load_costmodel_latency", lambda _k: 1.23):
            cfg, t = self.cm._eval_one_costmodel_item((cfg1, "ttir1", "a=1", "h1", ""))
            self.assertIs(cfg, cfg1)
            self.assertAlmostEqual(t, 1.23)

    def test_eval_item_miss(self):
        cfg1, cfg2 = object(), object()
        calls = []

        def fake_run(ttir_or_path, extra_args=None, dump_ir_on_error=False):
            calls.append((ttir_or_path, tuple(extra_args or [])))
            if "ttir1" in ttir_or_path:
                return "Estimated Time: 9.9 us"
            return None

        with patch.object(self.cm, "load_costmodel_latency", lambda _k: None), patch.object(
                self.cm, "store_costmodel_latency",
                lambda *_args, **_kwargs: None), patch.object(self.cm, "run_costmodel", fake_run):
            out1 = self.cm._eval_one_costmodel_item((cfg1, "ttir1", "arg=1", "", ""))
            out2 = self.cm._eval_one_costmodel_item((cfg2, "ttir2", "", "", ""))

        self.assertIs(out1[0], cfg1)
        self.assertAlmostEqual(out1[1], 9.9)
        self.assertIs(out2[0], cfg2)
        self.assertEqual(out2[1], float("inf"))
        self.assertEqual(len(calls), 2)

    def test_costmodel_bench_paths(self):
        self.assertEqual(self.cm.costmodel_bench([]), (None, float("inf")))

        cfg1, cfg2 = object(), object()

        with patch.object(self.cm, "_eval_one_costmodel_item", lambda _pending: (cfg1, 0.88)):
            result = self.cm.costmodel_bench({"config": cfg1, "ttir": "t1"})
        self.assertIs(result[0], cfg1)
        self.assertAlmostEqual(result[1], 0.88)

        result = self.cm.costmodel_bench({"config": cfg2, "ttir": ""})
        self.assertIs(result[0], cfg2)
        self.assertEqual(result[1], float("inf"))

        def explode(*_args, **_kwargs):
            raise RuntimeError("oops")

        with patch.object(self.cm, "_normalize_costmodel_item", explode):
            fallback = self.cm.costmodel_bench({"config": cfg1, "ttir": "t1"})
        self.assertIs(fallback[0], cfg1)
        self.assertEqual(fallback[1], float("inf"))


if __name__ == "__main__":
    unittest.main()
