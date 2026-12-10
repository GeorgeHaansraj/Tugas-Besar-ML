"""Unit tests for Fresh Nutri-Bento CSS tokens, WCAG 2.2 AA contrast, and UI boundaries."""
from __future__ import annotations

import pathlib
import sys
import unittest

import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ui.components import (
    ALLOWED_ICON_NAMES,
    ALLOWED_MASCOT_NAMES,
    build_agent_legend_html,
    build_event_timeline_html,
    build_nori_assistant_card_html,
    load_icon_data_uri,
    load_mascot_data_uri,
    render_plus_nasi_pill,
    slot_icon_name,
    tier_icon_name,
)
from src.ui.styles import MACROS, PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = sorted([_relative_luminance(fg), _relative_luminance(bg)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


class TestUiStylesAndGuardrails(unittest.TestCase):
    def test_fmt_idr_formatting(self) -> None:
        self.assertEqual(fmt_idr(0), "Rp0")
        self.assertEqual(fmt_idr(1_300_000), "Rp1.300.000")
        self.assertEqual(fmt_idr(19_917.4), "Rp19.917")

    def test_required_design_tokens_present(self) -> None:
        for key in (
            "primary",
            "primary_action",
            "primary_action_hover",
            "primary_soft",
            "primary_text",
            "forest",
            "teal",
            "bg",
            "surface",
            "surface_alt",
            "border",
            "text",
            "text_muted",
            "warning",
            "warning_soft",
            "error",
            "error_soft",
            "info",
            "info_soft",
        ):
            self.assertIn(key, PALETTE)
        self.assertEqual(set(MACROS.keys()), {"carbs", "protein", "fat"})
        self.assertEqual(set(TIER_STYLES.keys()), {0, 1, 2, "skip"})
        self.assertEqual(set(STATUS_TONES.keys()), {"success", "warning", "error", "info"})

    def test_wcag_aa_text_contrast(self) -> None:
        pairs = [
            (PALETTE["text"], PALETTE["bg"]),
            (PALETTE["text"], PALETTE["surface"]),
            (PALETTE["text_muted"], PALETTE["bg"]),
            (PALETTE["text_muted"], PALETTE["surface"]),
            (PALETTE["text_on_primary"], PALETTE["primary_action"]),
            (PALETTE["text_on_primary"], PALETTE["primary_action_hover"]),
            (PALETTE["text_on_primary"], PALETTE["forest"]),
            (PALETTE["primary_text"], PALETTE["surface"]),
            (PALETTE["primary_text"], PALETTE["primary_soft"]),
            (TIER_STYLES[0]["text"], TIER_STYLES[0]["bg"]),
            (TIER_STYLES[1]["text"], TIER_STYLES[1]["bg"]),
            (TIER_STYLES[2]["text"], TIER_STYLES[2]["bg"]),
            (TIER_STYLES["skip"]["text"], TIER_STYLES["skip"]["bg"]),
            (STATUS_TONES["info"][1], STATUS_TONES["info"][0]),
        ]
        for fg, bg in pairs:
            ratio = _contrast_ratio(fg, bg)
            self.assertGreaterEqual(ratio, 4.5, f"Contrast too low ({ratio:.2f}:1) for {fg} on {bg}")

    def test_ui_modules_respect_separation_and_anti_patterns(self) -> None:
        ui_files = [REPO_ROOT / "src" / "app.py"] + sorted((REPO_ROOT / "src" / "ui").glob("*.py"))
        forbidden_tokens = (
            "import torch",
            "from torch",
            "sb3_contrib",
            "stable_baselines3",
            "use_container_width",
            "#000000",
            "Kamu gagal",
            "Boros!",
        )
        for path in ui_files:
            content = path.read_text(encoding="utf-8")
            for token in forbidden_tokens:
                self.assertNotIn(token, content, f"Forbidden token {token!r} found in {path.name}")

    def test_hero_ring_card_uses_native_container_not_split_div(self) -> None:
        sim_view = (REPO_ROOT / "src" / "ui" / "simulator_view.py").read_text(encoding="utf-8")
        self.assertIn("with st.container(border=True):", sim_view)
        self.assertNotIn('st.markdown("<div class=\'fnb-card\'', sim_view)

    def test_figcraft_icon_svgs_exist_and_use_allowlist(self) -> None:
        icons_dir = REPO_ROOT / "assets" / "icons"
        self.assertEqual(len(ALLOWED_ICON_NAMES), 9)
        for name in sorted(ALLOWED_ICON_NAMES):
            svg_path = icons_dir / f"{name}.svg"
            self.assertTrue(svg_path.is_file(), f"Missing exported SVG: {svg_path}")
            raw = svg_path.read_text(encoding="utf-8")
            self.assertIn("<svg", raw)
            self.assertNotIn("<script", raw.lower())
            uri = load_icon_data_uri(name)
            self.assertTrue(uri.startswith("data:image/svg+xml;base64,"))

        with self.assertRaises(ValueError):
            load_icon_data_uri("../secret")

        self.assertEqual(tier_icon_name(0), "tier-darurat")
        self.assertEqual(tier_icon_name(1), "tier-warteg")
        self.assertEqual(tier_icon_name(2), "tier-sultan")
        self.assertEqual(tier_icon_name(None, skipped=True), "tier-puasa")
        self.assertIsNone(tier_icon_name(None, skipped=False))
        self.assertEqual(slot_icon_name("Pagi"), "slot-pagi")
        self.assertEqual(slot_icon_name("Siang"), "slot-siang")
        self.assertEqual(slot_icon_name("Malam"), "slot-malam")
        self.assertIn("+Nasi Putih", render_plus_nasi_pill())

    def test_shared_event_timeline_and_agent_legend_html(self) -> None:
        self.assertEqual(build_event_timeline_html(pd.DataFrame(), enable_events=False), "")
        df_no_ev = pd.DataFrame([{"day": 1, "event_kiriman": 0.0, "event_pengeluaran": 0.0}])
        self.assertEqual(build_event_timeline_html(df_no_ev, enable_events=False), "")
        self.assertIn("Event Acak Aktif", build_event_timeline_html(df_no_ev, enable_events=True))

        df_ev = pd.DataFrame(
            [
                {"day": 12, "event_kiriman": 250_000.0, "event_pengeluaran": 0.0},
                {"day": 19, "event_kiriman": 0.0, "event_pengeluaran": 45_000.0},
            ]
        )
        ev_html = build_event_timeline_html(df_ev, enable_events=True)
        self.assertIn("+Kiriman H12: +Rp250.000", ev_html)
        self.assertIn("-Pengeluaran H19: -Rp45.000", ev_html)

        legend_html = build_agent_legend_html()
        self.assertIn("Tier 0: Mode Darurat", legend_html)
        self.assertIn("Tier 1: Mode Warteg", legend_html)
        self.assertIn("Tier 2: Mode Sehat / Sultan", legend_html)
        self.assertIn("data:image/svg+xml;base64,", legend_html)

    def test_nori_ai_assistant_mascot_svgs_and_card_html(self) -> None:
        mascot_dir = REPO_ROOT / "assets" / "mascot"
        self.assertEqual(ALLOWED_MASCOT_NAMES, frozenset({"nori-assistant", "nori-float-body"}))
        for name in sorted(ALLOWED_MASCOT_NAMES):
            svg_path = mascot_dir / f"{name}.svg"
            self.assertTrue(svg_path.is_file(), f"Missing mascot SVG: {svg_path}")
            self.assertIn("<svg", svg_path.read_text(encoding="utf-8"))
            self.assertTrue(load_mascot_data_uri(name).startswith("data:image/svg+xml;base64,"))

        with self.assertRaises(ValueError):
            load_mascot_data_uri("unknown-mascot")

        card = build_nori_assistant_card_html("Judul <Uji>", "Saran & tips", "MaskablePPO")
        self.assertIn("fnb-nori-card", card)
        self.assertIn("fnb-nori-body", card)
        self.assertIn("Judul &lt;Uji&gt;", card)
        self.assertIn("data:image/svg+xml;base64,", card)


if __name__ == "__main__":
    unittest.main()
