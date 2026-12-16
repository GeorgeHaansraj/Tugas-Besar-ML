"""Unit tests for frontend backend adapters (src/backend/inference.py and simulator.py)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.backend import (
    SimulationConfig,
    build_end_summary,
    create_simulation,
    daily_dataframe,
    discover_experiments,
    get_policy_availability,
    get_today_slots,
    history_dataframe,
    load_all_experiments_benchmark,
    load_benchmark_results,
    load_catalog_df,
    load_demo_episode_text,
    predict_action,
    resolve_model_artifact,
    run_full_month,
    slot_label,
    step_day,
    step_once,
)


class TestFrontendBackendAdapters(unittest.TestCase):
    def test_slot_labels_for_2x_and_3x(self) -> None:
        self.assertEqual([slot_label(i, 2) for i in (1, 2)], ["Pagi", "Malam"])
        self.assertEqual([slot_label(i, 3) for i in (1, 2, 3)], ["Pagi", "Siang", "Malam"])

    def test_invalid_meals_per_day_raises(self) -> None:
        with self.assertRaises(ValueError):
            create_simulation(SimulationConfig(meals_per_day=4))

    def test_policy_availability_and_missing_override_fallback(self) -> None:
        avail = get_policy_availability()
        self.assertTrue(avail["ppo"]["available"])
        self.assertTrue(avail["mc"]["available"])
        self.assertTrue(avail["rule"]["available"])
        self.assertTrue(avail["manual"]["available"])

        # Missing explicit PPO path falls back to Monte-Carlo when MC Q-table exists
        state_mc_fb = create_simulation(
            SimulationConfig(policy_type="ppo", model_path="models/does_not_exist.zip")
        )
        self.assertIsNotNone(state_mc_fb.fallback_notice)
        step_once(state_mc_fb)
        self.assertEqual(state_mc_fb.effective_policy, "mc")

        # Missing both PPO and MC overrides falls back to Rule Pace-Gizi
        state_rule_fb = create_simulation(
            SimulationConfig(
                policy_type="ppo",
                model_path="models/does_not_exist.zip",
                qtable_path="models/does_not_exist.npy",
            )
        )
        self.assertIsNotNone(state_rule_fb.fallback_notice)
        step_once(state_rule_fb)
        self.assertEqual(state_rule_fb.effective_policy, "rule")

    def test_temp_mc_qtable_inference_without_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            q_path = pathlib.Path(tmpdir) / "qtable_mc_seed0.npy"
            np.save(q_path, np.zeros((520, 3)))
            state = create_simulation(SimulationConfig(policy_type="mc", qtable_path=str(q_path)))
            self.assertIsNone(state.fallback_notice)
            action = predict_action("mc", state.env, state.obs, qtable_path=str(q_path))
            self.assertIn(action, (0, 1, 2))
            step_once(state)
            self.assertEqual(state.effective_policy, "mc")

    def test_2x_mode_compatibility_note_and_day_boundaries(self) -> None:
        state = create_simulation(SimulationConfig(policy_type="ppo", budget_awal=1_000_000, meals_per_day=2))
        self.assertIsNotNone(state.model_compatibility_note)
        self.assertEqual([s["slot_label"] for s in get_today_slots(state)], ["Pagi", "Malam"])
        self.assertTrue(all(s["pending"] for s in get_today_slots(state)))

        step_once(state)
        slots_mid = get_today_slots(state)
        self.assertFalse(slots_mid[0]["pending"])
        self.assertTrue(slots_mid[1]["pending"])

        step_day(state)  # Finishes remaining slot of Day 1
        self.assertEqual(len(state.history), 2)
        slots_end_day1 = get_today_slots(state)
        self.assertEqual(slots_end_day1[0]["day"], 1)
        self.assertTrue(all(not s["pending"] for s in slots_end_day1))

        run_full_month(state)
        self.assertTrue(state.done)
        self.assertEqual(len(state.history), 60)

    def test_end_summary_graduation_statuses(self) -> None:
        s_lulus = create_simulation(
            SimulationConfig(policy_type="ppo", budget_awal=1_500_000, target_gizi_min=70)
        )
        run_full_month(s_lulus)
        sum_lulus = build_end_summary(s_lulus)
        self.assertEqual(sum_lulus["graduation_status"], "lulus")
        self.assertEqual(len(history_dataframe(s_lulus)), 90)
        self.assertEqual(len(daily_dataframe(s_lulus)), 30)

        s_below = create_simulation(
            SimulationConfig(policy_type="ppo", budget_awal=1_300_000, target_gizi_min=80)
        )
        run_full_month(s_below)
        self.assertEqual(build_end_summary(s_below)["graduation_status"], "bertahan_bawah_target")

        s_sakit = create_simulation(
            SimulationConfig(policy_type="always_2", budget_awal=25_000, gizi_awal=40)
        )
        run_full_month(s_sakit)
        sum_sakit = build_end_summary(s_sakit)
        self.assertEqual(sum_sakit["graduation_status"], "sakit")
        self.assertGreater(sum_sakit["n_skip"], 0)
        self.assertTrue(any(r["skipped"] for r in s_sakit.history))

        prev_len = len(s_sakit.history)
        step_once(s_sakit)
        self.assertEqual(len(s_sakit.history), prev_len)

    def test_manual_mode_validation(self) -> None:
        state = create_simulation(SimulationConfig(policy_type="manual"))
        with self.assertRaises(ValueError):
            step_once(state)
        with self.assertRaises(ValueError):
            step_day(state)
        with self.assertRaises(ValueError):
            run_full_month(state)

        step_once(state, manual_action=1)
        self.assertEqual(len(state.history), 1)
        self.assertEqual(state.effective_policy, "manual")

    def test_cached_loaders_handle_missing_and_corrupt_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            missing_json = tmp / "missing.json"
            bad_json = tmp / "bad.json"
            bad_json.write_text("{invalid json", encoding="utf-8")

            self.assertIsNone(load_benchmark_results(str(missing_json)))
            self.assertIsNone(load_benchmark_results(str(bad_json)))

            ok_json = tmp / "ok.json"
            ok_json.write_text(json.dumps({"baseline": {}}), encoding="utf-8")
            self.assertEqual(load_benchmark_results(str(ok_json)), {"baseline": {}})

            missing_csv = tmp / "missing.csv"
            empty_csv = tmp / "empty.csv"
            empty_csv.write_text("", encoding="utf-8")
            self.assertTrue(load_catalog_df(catalog_path=str(missing_csv)).empty)
            self.assertTrue(load_catalog_df(catalog_path=str(empty_csv)).empty)

    def test_uses_root_env_with_streak_penalty(self) -> None:
        state = create_simulation(SimulationConfig(policy_type="manual", budget_awal=1_500_000, gizi_awal=80.0))
        for _ in range(3):
            step_once(state, manual_action=0)
        self.assertEqual(state.history[-1]["streak_darurat"], 3)
        # On step 3 (streak_darurat >= 2 before step), root env.py deducts 0.05 from step reward
        r3 = state.history[-1]
        expected_without_streak = state.env.cfg.w_gizi * (r3["gizi"] - r3["gizi_before"]) / 10.0
        self.assertAlmostEqual(r3["reward"], expected_without_streak - 0.05, places=6)

    def test_experiment_discovery_and_best_seed_resolution(self) -> None:
        exps = discover_experiments()
        self.assertGreaterEqual(len(exps), 13)
        ppo_off = resolve_model_artifact("ppo", experiment_id="auto", seed_choice="best", enable_events=False)
        self.assertTrue(ppo_off["available"])
        self.assertEqual(ppo_off["experiment_id"], "ppo-pinaltyStreak-eventsOff")
        self.assertEqual(ppo_off["seed_used"], 2)

        ppo_on = resolve_model_artifact("ppo", experiment_id="auto", seed_choice="best", enable_events=True)
        self.assertTrue(ppo_on["available"])
        self.assertEqual(ppo_on["experiment_id"], "ppo-entCoef0.002-pinaltyStreak-eventsOn")
        self.assertEqual(ppo_on["seed_used"], 0)

        mc_state = create_simulation(SimulationConfig(policy_type="mc"))
        self.assertIsNone(mc_state.fallback_notice)
        step_once(mc_state)
        self.assertEqual(mc_state.effective_policy, "mc")

    def test_ppo_ensemble_majority_voting(self) -> None:
        state = create_simulation(
            SimulationConfig(
                policy_type="ppo",
                experiment_id="ppo-pinaltyStreak-eventsOff",
                seed_choice="ensemble",
                budget_awal=1_400_000,
            )
        )
        self.assertIsNone(state.fallback_notice)
        self.assertIn("Ensemble", state.resolved_model_label or "")
        run_full_month(state)
        self.assertTrue(state.done)
        self.assertEqual(state.effective_policy, "ppo")
        self.assertGreater(len(state.history), 0)

    def test_all_experiments_benchmark_and_demo_loader(self) -> None:
        bundle = load_all_experiments_benchmark()
        self.assertGreaterEqual(len(bundle["summary_rows"]), 13)
        demo_txt = load_demo_episode_text("ppo-entCoef0.002-pinaltyStreak-eventsOn")
        self.assertIsNotNone(demo_txt)
        self.assertIn("AKHIR:", demo_txt or "")
        self.assertIsNone(load_demo_episode_text("../secret"))
        self.assertIsNone(load_demo_episode_text("does-not-exist"))


if __name__ == "__main__":
    unittest.main()
