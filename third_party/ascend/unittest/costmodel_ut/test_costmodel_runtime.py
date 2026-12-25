import importlib.util
import builtins
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack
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

    def test_cv_ttir_seed_reparsed_only_for_same_specialization(self):
        ns = types.SimpleNamespace
        calls = []

        def build():
            calls.append(1)
            return "normalized module"

        def parse(path, ctx):
            self.assertEqual(Path(path).read_text(), "normalized module")
            return ns()

        with ExitStack() as stack:
            cache = {"stack": stack}

            def lower(slot, signature="same", stages=1):
                opts = ns(buf_slot_num_of_crosscore=slot, num_stages=stages)
                return self.cm._adapter_ttir(ns(hash=lambda: signature), opts, "950", "ctx",
                                             ns(parse_mlir_module=parse), build, cache)

            lower(1)
            self.assertEqual(lower(2).context, "ctx")
            self.assertEqual(cache["hits"], 1)
            lower(2, "other")
            lower(2, stages=2)
            self.assertEqual(len(calls), 3)
        self.assertFalse(Path(cache["path"]).exists())

    def test_supplemental_lowering_stops_at_adapter_and_reports_effective_route(self):
        ns = types.SimpleNamespace
        events = []

        def lower(module, metadata):
            events.append("ttadapter")
            self.assertTrue(metadata["enable_dynamic_cv_pipeline"])
            metadata["enable_dynamic_cv_pipeline"] = False
            return "reverted layout"

        def stages(table, options, language):
            table.update(ttir=lambda m, md: events.append("ttir") or m, ttadapter=lower,
                         npubin=lambda *a: self.fail("unexpected NPUIR compilation"))

        backend = ns(add_stages=stages, load_dialects=lambda c: None, get_codegen_implementation=lambda o: {},
                     get_module_map=lambda: {})
        fn = ns(pre_run_hooks=[], debug=False, arg_names=["x"],
                device_caches=[(None, None, ns(arch="Ascend950"), backend, lambda *a, **kw:
                                ({}, {}, kw))], _pack_args=lambda b, kw, *a: (ns(**kw), {}, {}, {}),
                ASTSource=lambda *a: ns(language="tt", make_ir=lambda *a: "source"))
        config = ns(kwargs={}, all_kwargs=lambda: {"enable_dynamic_cv_pipeline": True}, pre_hook=None)
        modules = {
            "triton": ns(knobs=ns(runtime=ns(debug=False), compilation=ns(instrumentation_mode=""))),
            "triton._C.libtriton": ns(ir=ns(context=object, load_dialects=lambda c: None)),
            "triton.runtime.autotuner": ns(Heuristics=type("Heuristics", (), {})),
            "triton.runtime.jit": ns(JITFunction=ns),
            "triton.runtime.driver": ns(driver=ns(active=ns(get_current_device=lambda: 0))),
        }
        with patch.dict(sys.modules, modules):
            result = self.cm._materialize_costmodel_input(fn, config, {"x": 1}, {}, adapter_only=True)
        self.assertEqual(result, ("reverted layout", False))
        self.assertEqual(events, ["ttir", "ttadapter"])

    def test_rescue_shares_ttir_but_scores_all_distinct_inputs_at_full_ratio(self):
        from collections import Counter

        class Candidate:

            def __init__(self, stages, vf):
                self.num_stages = stages
                self.kwargs = {"vf_fusion_mode": vf, "multibuffer": stages != 1}

        candidates = [Candidate(1, "max-parallel"), Candidate(1, "all-op"), Candidate(2, "all-op")]
        item = {"arch": "Ascend950PR", "options": {}, "ttir": "test"}
        stats = Counter()
        with patch.object(self.cm, "_materialize_costmodel_input", return_value=item) as frontend, \
                patch.object(self.cm, "costmodel_bench", side_effect=[(None, 2.), (None, 1.)]) as bench:
            costs = {key: {"ttir_seconds": 0.0} for key in candidates}
            scores, keys = self.cm.score_rescue_configs(None, "base", {}, {}, candidates, {"top_k": 1.0}, stats,
                                                        costs=costs)
        self.assertTrue(all(row["score_seconds"] >= 0 for row in costs.values()))
        self.assertEqual(costs[candidates[1]]["ttir_seconds"], 0.0)
        frontend.assert_called_once()
        self.assertEqual(stats["score_calls"], 2)
        self.assertEqual(bench.call_count, 2)
        self.assertEqual(list(scores.values()), [2., 2., 1.])
        self.assertEqual(keys[candidates[0]], keys[candidates[1]])
        self.assertNotEqual(keys[candidates[0]], keys[candidates[2]])

    def test_rescue_ttir_unavailable(self):
        with patch.object(self.cm, "_materialize_costmodel_input", side_effect=ValueError("no TTIR")), \
                self.assertWarns(RuntimeWarning):
            self.assertEqual(self.cm.score_rescue_configs(None, "base", {}, {}, [1], {}, {}), ({}, {}))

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
