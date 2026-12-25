import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from third_party.ascend.costmodel.npu_compare import collect, compare, parse_plan_memory_peak, plan_memory_ub_address_span


def sample():
    manifest = {
        "case": {"grid": [1]},
        "baseline": "base",
        "timing_basis": "single_program",
        "configs": {
            "base": {"expected": {"d": 1}},
            "candidate": {"expected": {"d": 3}},
        },
    }
    predictions = {
        "base": {"ub_delta_bytes": 0, "body_us": 100.0},
        "candidate": {"ub_delta_bytes": 256, "body_us": 80.0},
    }
    measurements = {
        "base": {
            "compile_status": "ok",
            "effective": {"d": 1},
            "correct": True,
            "peak_bytes": 1024,
            "no_reuse_bytes": 1024,
            "reused": False,
            "launches_per_call": 1,
            "round_us": [99, 100, 101],
        },
        "candidate": {
            "compile_status": "ok",
            "effective": {"d": 3},
            "correct": True,
            "peak_bytes": 1248,
            "no_reuse_bytes": 1248,
            "reused": False,
            "launches_per_call": 1,
            "round_us": [89, 90, 91],
        },
    }
    return manifest, predictions, measurements


def joint_sample():
    manifest, predictions, measurements = sample()
    manifest["joint_ranking"] = {
        "ub_budgets_bytes": [1200, 1300],
        "budget_pcts": [50],
        "tolerance_pct": 2,
        "ub_margin_bytes": 16,
        "verify_candidates": 0,
    }
    predictions["base"]["plan_ir_sha256"] = "same-plan"
    measurements["base"]["plan_ir_sha256"] = "same-plan"
    return manifest, predictions, measurements


class NpuComparisonTest(unittest.TestCase):

    def test_ub_address_span_uses_bytes_for_offsets_and_bits_for_extents(self):
        report = {
            "Record": [
                {
                    "scope": "ub", "status": "success", "memory_info_array": [{"offset": [32, 64], "extent": 136},
                                                                              {"offset": [0], "extent": 256}]
                },
                {"scope": "cbuf", "status": "success", "memory_info_array": [{"offset": [0], "extent": 12000}]},
            ]
        }
        self.assertEqual(plan_memory_ub_address_span(report), 81)
        report["Record"][0]["status"] = "fail"
        self.assertIsNone(plan_memory_ub_address_span(report))
        report["Record"][0]["status"] = "success"
        report["Record"][0]["memory_info_array"][0]["offset"] = []
        self.assertIsNone(plan_memory_ub_address_span(report))

    def test_reports_paired_deltas_and_gain_error(self):
        result = compare(*sample())
        row = result["rows"]["candidate"]
        self.assertEqual(row["observed_peak_delta_bytes"], 224)
        self.assertEqual(row["estimated_peak_bytes"], 1280)
        self.assertEqual(row["ub_peak_delta_error_bytes"], 32)
        self.assertEqual(row["ub_no_reuse_delta_error_bytes"], 32)
        self.assertEqual(row["observed_launch_us"], 90)
        self.assertAlmostEqual(row["gain_error_pp"], 10)

    def test_ignores_fallback_even_if_it_has_a_size_and_time(self):
        manifest, predictions, measurements = sample()
        measurements["candidate"]["compile_status"] = "fallback"
        row = compare(manifest, predictions, measurements)["rows"]["candidate"]
        self.assertEqual(row["measurement_status"], "fallback")
        self.assertIsNone(row["observed_peak_delta_bytes"])
        self.assertIsNone(row["observed_launch_us"])

    def test_ignores_a_config_with_unexpected_effective_flags(self):
        manifest, predictions, measurements = sample()
        measurements["candidate"]["effective"] = {"d": 1}
        row = compare(manifest, predictions, measurements)["rows"]["candidate"]
        self.assertEqual(row["measurement_status"], "effective_options_mismatch")
        self.assertIsNone(row["observed_peak_delta_bytes"])

    def test_multi_program_proxy_does_not_report_absolute_error_or_regret(self):
        manifest, predictions, measurements = sample()
        manifest["case"]["grid"] = [64, 4]
        manifest["timing_basis"] = "same_grid_proxy"
        result = compare(manifest, predictions, measurements)
        row = result["rows"]["candidate"]
        self.assertAlmostEqual(row["gain_error_pp"], 10)
        self.assertIsNone(row["latency_error_us"])
        self.assertIsNone(result["winner"])
        self.assertEqual(row["timing_comparison"], "same_grid_proxy")

    def test_mixed_reuse_is_visible_in_the_ub_result(self):
        manifest, predictions, measurements = sample()
        measurements["candidate"].update(reused=True, no_reuse_bytes=256000)
        row = compare(manifest, predictions, measurements)["rows"]["candidate"]
        self.assertEqual(row["reuse_regime"], "changed")
        self.assertEqual(row["observed_peak_delta_bytes"], 224)
        self.assertEqual(row["observed_no_reuse_delta_bytes"], 254976)

    def test_mismatched_ttir_is_not_used_for_timing_comparison(self):
        manifest, predictions, measurements = sample()
        predictions["candidate"]["ttir_sha256"] = "expected-ttir"
        measurements["candidate"]["ttir_sha256"] = "different-ttir"
        row = compare(manifest, predictions, measurements)["rows"]["candidate"]
        self.assertEqual(row["timing_reason"], "ttir_identity_mismatch")
        self.assertIsNone(row["gain_error_pp"])
        self.assertIsNone(row["latency_error_us"])

    def test_mismatched_plan_memory_baseline_is_not_used_for_ub_comparison(self):
        manifest, predictions, measurements = sample()
        predictions["base"]["plan_ir_sha256"] = "expected-plan"
        measurements["base"]["plan_ir_sha256"] = "different-plan"
        row = compare(manifest, predictions, measurements)["rows"]["candidate"]
        self.assertEqual(row["ub_comparison_status"], "plan_ir_identity_mismatch")
        self.assertIsNone(row["observed_peak_delta_bytes"])

    def test_ranking_uses_the_original_candidate_budget_and_valid_npu_winner(self):
        manifest, predictions, measurements = sample()
        manifest["timing_basis"] = "unmapped"
        manifest["case"]["grid"] = [64, 4]
        manifest["ranking"] = {"budget_pcts": [25, 50, 100], "tolerance_pct": 2}
        manifest["configs"].update(overflow={"expected": {"d": 4}}, unscored={"expected": {"d": 2}})
        predictions["overflow"] = {"body_us": 60}
        measurements["overflow"] = {"compile_status": "ub_overflow"}
        measurements["unscored"] = {**measurements["base"], "effective": {"d": 2}, "round_us": [90.9]}
        measurements["base"]["round_us"] = [89]
        ranking = compare(manifest, predictions, measurements)["ranking"]
        self.assertEqual(ranking["ranked_configs"], ["overflow", "candidate", "base", "unscored"])
        self.assertEqual(ranking["oracle_best_config"], "base")
        self.assertEqual(ranking["oracle_best_model_rank"], 3)
        first, second, full = ranking["budgets"]
        self.assertEqual(first["k"], 1)
        self.assertIsNone(first["regret_pct"])
        self.assertEqual(second["k"], 2)
        self.assertFalse(second["exact_hit"])
        self.assertTrue(second["within_tolerance"])
        self.assertAlmostEqual(second["regret_pct"], 100 / 89)
        self.assertEqual(second["candidate_reduction_pct"], 50)
        self.assertTrue(full["exact_hit"])

    def test_unmeasured_valid_candidate_keeps_oracle_incomplete(self):
        manifest, predictions, measurements = sample()
        manifest["ranking"] = {"budget_pcts": [50], "tolerance_pct": 1}
        measurements["base"].pop("round_us")
        ranking = compare(manifest, predictions, measurements)["ranking"]
        self.assertEqual(ranking["status"], "oracle_incomplete")
        self.assertEqual(ranking["unresolved_configs"], ["base"])

    def test_ranking_with_mismatched_ttir_marks_oracle_incomplete(self):
        manifest, predictions, measurements = sample()
        manifest["ranking"] = {"budget_pcts": [50], "tolerance_pct": 1}
        predictions["candidate"]["ttir_sha256"] = "modeled"
        measurements["candidate"]["ttir_sha256"] = "different"
        ranking = compare(manifest, predictions, measurements)["ranking"]
        self.assertEqual(ranking["status"], "oracle_incomplete")
        self.assertEqual(ranking["unresolved_configs"], ["candidate"])

    def test_plan_memory_print_is_in_bits(self):
        self.assertEqual(parse_plan_memory_peak("[AscendNPU IR] Allocated UB size = 8192 bits"), 1024)
        with self.assertRaises(ValueError):
            parse_plan_memory_peak("[AscendNPU IR] Allocated UB size = 8192 bits\n"
                                   "[AscendNPU IR] Allocated UB size = 8192 bits")

    def test_collect_records_memory_display_as_an_address_span(self):
        manifest, _, _ = sample()

        def prepare(*args):
            return {
                "compile_status": "ub_overflow", "plan_memory_display": {
                    "Record":
                    [{"scope": "ub", "status": "success", "memory_info_array": [{"offset": [32], "extent": 72}]}]
                }
            }

        with TemporaryDirectory() as directory, patch(
                "third_party.ascend.costmodel.npu_compare.importlib.import_module") as module:
            module.return_value.prepare = prepare
            root = Path(directory)
            point = collect(manifest, root / "manifest.json", "adapter:prepare", root / "output", 1, 1, 1,
                            ["base"])["rows"]["base"]
        self.assertEqual(point, {"compile_status": "ub_overflow", "ub_address_span_bytes": 41})

    def test_joint_replay_filters_before_top_k_and_tracks_budget_specific_oracles(self):
        small, large = compare(*joint_sample())["joint_ranking"]["ub_budgets"]
        self.assertEqual(small["oracle_best_config"], "base")
        self.assertEqual(small["points"]["candidate"]["model_ub_state"], "over_budget")
        trial = small["search_budgets"][0]
        self.assertEqual(trial["k"], 1)
        self.assertEqual(trial["joint"]["attempted_configs"], ["base"])
        self.assertTrue(trial["joint"]["exact_hit"])
        self.assertIsNone(trial["performance_only"]["selected_config"])
        self.assertEqual(large["oracle_best_config"], "candidate")
        self.assertEqual(large["search_budgets"][0]["joint"]["full_compiles_including_anchor"], 2)
        self.assertAlmostEqual(large["search_budgets"][0]["joint"]["gain_vs_feasible_baseline_pct"], 10)

    def test_boundary_and_unknown_points_can_use_reserved_compile_slots(self):
        manifest, predictions, measurements = joint_sample()
        manifest["configs"]["unknown"] = {"expected": {"d": 2}}
        predictions["unknown"] = {"body_us": 50}
        measurements["unknown"] = {
            **measurements["candidate"], "effective": {"d": 2}, "round_us": [80], "peak_bytes": 1250
        }
        manifest["joint_ranking"].update(ub_budgets_bytes=[1280], budget_pcts=[66], verify_candidates=1)
        report = compare(manifest, predictions, measurements)["joint_ranking"]["ub_budgets"][0]
        self.assertEqual(report["points"]["candidate"]["model_ub_state"], "verify")
        self.assertEqual(report["points"]["unknown"]["model_ub_state"], "verify")
        trial = report["search_budgets"][0]["joint"]
        self.assertEqual(trial["attempted_configs"], ["base", "unknown"])
        self.assertEqual(trial["verified_configs"], ["unknown"])
        self.assertEqual(trial["selected_config"], "unknown")

    def test_joint_replay_requires_the_matching_plan_memory_anchor(self):
        manifest, predictions, measurements = joint_sample()
        measurements["base"]["plan_ir_sha256"] = "different"
        result = compare(manifest, predictions, measurements)["joint_ranking"]
        self.assertEqual(result["status"], "anchor_unavailable")

    def test_joint_tracks_wrong_ub_predictions_without_using_truth_to_rank(self):
        manifest, predictions, measurements = joint_sample()
        manifest["joint_ranking"]["ub_budgets_bytes"] = [1200]
        predictions["candidate"]["ub_delta_bytes"] = 32
        report = compare(manifest, predictions, measurements)["joint_ranking"]["ub_budgets"][0]
        self.assertEqual(report["false_accept_configs"], ["candidate"])
        self.assertEqual(report["search_budgets"][0]["joint"]["attempted_configs"], ["candidate"])
        self.assertIsNone(report["search_budgets"][0]["joint"]["selected_config"])
        manifest["joint_ranking"]["ub_budgets_bytes"] = [1250]
        predictions["candidate"]["ub_delta_bytes"] = 300
        report = compare(manifest, predictions, measurements)["joint_ranking"]["ub_budgets"][0]
        self.assertEqual(report["false_reject_configs"], ["candidate"])
        self.assertGreater(report["search_budgets"][0]["joint"]["regret_pct"], 0)

    def test_above_budget_timing_is_optional_but_missing_ub_blocks_oracle(self):
        manifest, predictions, measurements = joint_sample()
        measurements["candidate"].pop("round_us")
        small, large = compare(manifest, predictions, measurements)["joint_ranking"]["ub_budgets"]
        self.assertEqual(small["status"], "ok")
        self.assertEqual(large["status"], "oracle_incomplete")
        measurements["candidate"].pop("peak_bytes")
        small = compare(manifest, predictions, measurements)["joint_ranking"]["ub_budgets"][0]
        self.assertEqual(small["unresolved_configs"], ["candidate"])

    def test_anchor_only_yields_same_shortlist_without_claiming_an_oracle(self):
        manifest, predictions, measurements = joint_sample()
        full = compare(manifest, predictions, measurements)["joint_ranking"]["ub_budgets"]
        anchor_only = compare(manifest, predictions, {"base": measurements["base"]})["joint_ranking"]["ub_budgets"]
        for full_report, partial_report in zip(full, anchor_only):
            self.assertEqual(partial_report["status"], "oracle_incomplete")
            self.assertIsNone(partial_report["oracle_best_config"])
            partial_trial = partial_report["search_budgets"][0]["joint"]
            self.assertEqual(partial_trial["attempted_configs"],
                             full_report["search_budgets"][0]["joint"]["attempted_configs"])
            self.assertIsNone(partial_trial["regret_pct"])


if __name__ == "__main__":
    unittest.main()
