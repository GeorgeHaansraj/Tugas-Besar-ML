"""End-to-end Streamlit AppTest suite for all 4 frontend tabs and UI edge cases."""
from __future__ import annotations

import pathlib
import sys
import time
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.backend as backend_mod
import src.ui.benchmark_view as benchmark_view
import src.ui.catalog_view as catalog_view

APP_PATH = str(REPO_ROOT / "src" / "app.py")


class TestStreamlitFrontendE2E(unittest.TestCase):
    def test_initial_render_and_empty_states(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)
        # Benchmark (main + per-seed) + Catalog render on load without running simulation
        self.assertEqual(len(at.dataframe), 3)

    def test_full_month_step_and_reset_flows(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()

        t0 = time.perf_counter()
        at.button(key="btn_run_month").click().run()
        elapsed = time.perf_counter() - t0
        self.assertFalse(at.exception)
        self.assertLess(elapsed, 3.0)
        self.assertEqual(len(at.dataframe), 5)
        self.assertEqual(len(at.dataframe[0].value), 90)
        self.assertEqual(len(at.dataframe[1].value), 90)

        # Reset button clears history cleanly
        at.button(key="btn_reset_main").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["survive_sim_state"].history), 0)

        # Step +1 meal then +1 day
        at.button(key="btn_step_meal").click().run()
        self.assertEqual(len(at.session_state["survive_sim_state"].history), 1)
        at.button(key="btn_step_day").click().run()
        self.assertEqual(len(at.session_state["survive_sim_state"].history), 3)

    def test_all_policies_and_2x_3x_modes(self) -> None:
        # Warm @st.cache_resource PPO model load once before measuring cached rollout latency
        at_warm = AppTest.from_file(APP_PATH, default_timeout=30)
        at_warm.run()
        at_warm.button(key="btn_run_month").click().run()
        self.assertFalse(at_warm.exception)

        for meal_label, max_steps in (
            ("3x sehari (Pagi, Siang, Malam: 90 langkah)", 90),
            ("2x sehari (Pagi & Malam: 60 langkah)", 60),
        ):
            for pol in ("ppo", "mc", "rule", "always_0", "always_1", "always_2"):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                at.radio(key="sb_meal_mode").set_value(meal_label)
                at.selectbox(key="sb_policy_type").set_value(pol)
                at.run()
                self.assertFalse(at.exception)

                t0 = time.perf_counter()
                at.button(key="btn_run_month").click().run()
                dt = time.perf_counter() - t0
                self.assertFalse(at.exception)
                state = at.session_state["survive_sim_state"]
                self.assertTrue(state.done)
                self.assertLessEqual(len(state.history), max_steps)
                # Full 4-tab AppTest re-render (4 Plotly charts + tables + SVG grids) under 2.5s
                self.assertLess(dt, 2.5)

        # Verify pure cached backend PPO rollout latency directly (< 0.5s for 90 steps)
        sim_state = backend_mod.create_simulation(backend_mod.SimulationConfig(policy_type="ppo"))
        t_sim = time.perf_counter()
        backend_mod.run_full_month(sim_state)
        self.assertLess(time.perf_counter() - t_sim, 0.5)

    def test_manual_play_including_zero_balance_skip(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.selectbox(key="sb_policy_type").set_value("manual")
        at.slider(key="sb_budget_awal").set_value(500_000)
        at.run()
        self.assertFalse(at.exception)

        at.button(key="btn_manual_t1").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["survive_sim_state"].history), 1)

        # Force low balance so all tiers become unaffordable and btn_manual_skip appears
        state = at.session_state["survive_sim_state"]
        state.env.saldo = 1000.0
        at.run()
        self.assertFalse(at.exception)
        at.button(key="btn_manual_skip").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["survive_sim_state"].history[-1]["skipped"])

    def test_analytics_and_catalog_filters_including_empty_matches(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.button(key="btn_run_month").click().run()

        # Analytics non-matching search safely yields 0 rows without crash
        at.text_input(key="analytics_search_menu").set_value("__tidak_ada__").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe[1].value), 0)

        # Catalog search + rice pairing filter
        at.text_input(key="cat_search").set_value("tempe")
        at.checkbox(key="cat_rice_only").set_value(True)
        at.run()
        self.assertFalse(at.exception)
        cat_df = at.dataframe[-1].value
        self.assertGreater(len(cat_df), 0)
        self.assertTrue(all("tempe" in n.lower() for n in cat_df["Nama Menu"]))

    def test_benchmark_missing_and_empty_json_edge_cases(self) -> None:
        for fake_payload in (None, {}, {"baseline": {}, "rl_mean": {}, "args": {"n_eval": None}}):
            with patch.object(benchmark_view, "load_benchmark_results", return_value=fake_payload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                self.assertFalse(at.exception)

    def test_catalog_partial_and_empty_dataset_edge_cases(self) -> None:
        partial_df = pd.DataFrame(
            [
                {
                    "menu_id": "MNU_TEST_1",
                    "name": "Nasi Uji",
                    "tier_id": 1,
                    "tier_name": "Mode Warteg",
                    "estimated_price_idr": 15000.0,
                    "calories": 350.0,
                    "proteins": 0.0,
                    "fat": 5.0,
                    "carbohydrate": 60.0,
                    "nutrition_score": 55.0,
                    "health_delta": 2,
                }
            ]
        )
        for fake_df in (pd.DataFrame(), partial_df):
            with patch.object(catalog_view, "load_catalog_df", return_value=fake_df):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                self.assertFalse(at.exception)

    def test_events_icons_and_interactive_indicators_render_cleanly(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.checkbox(key="sb_enable_events").check()
        at.run()
        at.button(key="btn_run_month").click().run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 5)
        self.assertTrue(at.session_state["survive_sim_state"].done)

        md_joined = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn("Budget Pacing Meter", md_joined)
        self.assertIn("fnb-nori-card", md_joined)
        self.assertIn("Asisten AI Nori", md_joined)
        self.assertIn("fnb-streak-dot", md_joined)
        self.assertIn("data:image/svg+xml;base64,", md_joined)
        self.assertIn("fnb-cal-grid", md_joined)
        self.assertIn("H30", md_joined)
        self.assertIn("fnb-event-strip", md_joined)
        self.assertIn("Tier 0: Mode Darurat", md_joined)
        self.assertGreaterEqual(len(at.expander), 4)


if __name__ == "__main__":
    unittest.main()
