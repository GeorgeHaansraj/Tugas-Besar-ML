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
    get_policy_availability,
    get_today_slots,
    history_dataframe,
    load_benchmark_results,
    load_catalog_df,
    predict_action,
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
        self.assertTrue(avail["rule"]["available"])
        self.assertTrue(avail["manual"]["available"])

        state_missing = create_simulation(
            SimulationConfig(policy_type="ppo", model_path="models/does_not_exist.zip")
        )
        self.assertIsNotNone(state_missing.fallback_notice)
        step_once(state_missing)
        self.assertEqual(state_missing.effective_policy, "rule")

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
            SimulationConfig(policy_type="ppo", budget_awal=1_300_000, target_gizi_min=70)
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


if __name__ == "__main__":
    unittest.main()
