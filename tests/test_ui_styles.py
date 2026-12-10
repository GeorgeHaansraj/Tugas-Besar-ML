"""Unit tests for Fresh Nutri-Bento CSS tokens, WCAG 2.2 AA contrast, and UI boundaries."""
from __future__ import annotations

import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


if __name__ == "__main__":
    unittest.main()
