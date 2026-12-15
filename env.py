"""
env.py — Environment RL "Survive Akhir Bulan" (Kalibrasi Dataset v4)

Satu episode = 1 bulan (30 hari x 3x makan = 90 step).
Setiap step agen memilih tier makan: 0 Darurat | 1 Warteg | 2 Sehat / Sultan.
Menu sebenarnya (nama, harga, makronutrisi, status nasi, health_delta) diambil acak
dari data/menu_catalog_clean.csv (katalog v4 audited: 331 menu siap makan).

Isi file (urut dari atas):
  1. EnvConfig            -> konfigurasi parameter environment & reward
  2. MenuCatalog          -> loader, validasi skema v4, statistik & sampler per tier
  3. SurviveAkhirBulanEnv -> reset / step / observation / reward / action_masks / render
  4. evaluate & __main__  -> ringkasan katalog v4 + smoke test 5 policy baseline
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

TIER_NAMES = ["Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan"]


# ----------------------------------------------------------------------------
# 1. CONFIG
# ----------------------------------------------------------------------------
@dataclass
class EnvConfig:
    # --- data (katalog v4 sudah melalui strict filtering & pairing nasi) ---
    catalog_path: str = "data/menu_catalog_clean.csv"
    exclude_name_pattern: Optional[str] = (
        None  # opsional untuk kompatibilitas CLI --exclude-raw
    )

    # --- waktu & uang (dikalibrasi untuk harga rata-rata Warteg v4 = Rp 19.917/makan) ---
    n_days: int = 30
    meals_per_day: int = 3
    budget_range: tuple[float, float] = (1_200_000.0, 1_600_000.0)

    # --- gizi ---
    gizi_awal: float = 70.0
    gizi_aman: float = 50.0  # di bawah batas ini kena penalti tiap step
    skip_meal_delta: float = -10.0  # uang habis -> terpaksa puasa

    # --- reward ---
    w_gizi: float = 1.0  # reward = w * (perubahan gizi efektif / 10)
    w_gizi_rendah: float = 1.0  # penalti proporsional jika gizi < gizi_aman
    w_skip: float = 0.5  # penalti tambahan saat terpaksa puasa
    bonus_survive: float = 10.0  # sampai hari ke-30 tanpa "sakit"
    bonus_gizi_akhir: float = 5.0  # x (gizi_akhir / 100)
    bonus_sisa_uang: float = (
        2.0  # x (sisa_uang / budget_awal), sengaja kecil agar tidak menimbun
    )
    penalty_sakit: float = 10.0  # gizi menyentuh 0 -> episode berakhir

    # --- event acak (opsional; matikan untuk baseline) ---
    enable_events: bool = False
    kiriman_range: tuple[float, float] = (
        150_000.0,
        400_000.0,
    )  # kiriman 1x/bulan (hari 10-20)
    p_pengeluaran_mendadak: float = 0.05  # peluang per hari
    pengeluaran_range: tuple[float, float] = (20_000.0, 80_000.0)


# ----------------------------------------------------------------------------
# 2. KATALOG MENU (Skema v4: 12 kolom)
# ----------------------------------------------------------------------------
class MenuCatalog:
    REQUIRED = {
        "menu_id",
        "name",
        "calories",
        "proteins",
        "fat",
        "carbohydrate",
        "paired_with_rice",
        "nutrition_score",
        "tier_id",
        "tier_name",
        "estimated_price_idr",
        "health_delta",
    }

    def __init__(self, path: str | Path, exclude_pattern: Optional[str] = None):
        resolved = self._resolve_path(path)
        df = pd.read_csv(resolved)
        missing = self.REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"Kolom katalog v4 hilang: {sorted(missing)}")

        if exclude_pattern:
            df = df[
                ~df["name"]
                .astype(str)
                .str.contains(exclude_pattern, case=False, regex=True)
            ]

        df = df.reset_index(drop=True)
        df["tier_id"] = df["tier_id"].astype(int)
        df["paired_with_rice"] = df["paired_with_rice"].map(
            lambda x: str(x).strip().lower() in {"true", "1", "yes"}
        )
        for col in (
            "calories",
            "proteins",
            "fat",
            "carbohydrate",
            "nutrition_score",
            "estimated_price_idr",
            "health_delta",
        ):
            df[col] = df[col].astype(float)

        self.path = resolved
        self.df = df
        self._records = {
            int(t): g.to_dict("records") for t, g in self.df.groupby("tier_id")
        }
        for t in range(3):
            if t not in self._records or len(self._records[t]) == 0:
                raise ValueError(f"Tier {t} kosong setelah filtering pada {resolved}")

        self._prices = {
            t: np.array([r["estimated_price_idr"] for r in rec], dtype=float)
            for t, rec in self._records.items()
        }
        self.counts = {t: len(rec) for t, rec in self._records.items()}
        self.tier_names = {
            t: str(rec[0]["tier_name"]) for t, rec in self._records.items()
        }
        self.min_price = {t: float(p.min()) for t, p in self._prices.items()}
        self.max_price = {t: float(p.max()) for t, p in self._prices.items()}
        self.mean_price = {t: float(p.mean()) for t, p in self._prices.items()}
        self.mean_delta = {
            t: float(np.mean([r["health_delta"] for r in rec]))
            for t, rec in self._records.items()
        }
        self.mean_calories = {
            t: float(np.mean([r["calories"] for r in rec]))
            for t, rec in self._records.items()
        }
        self.mean_proteins = {
            t: float(np.mean([r["proteins"] for r in rec]))
            for t, rec in self._records.items()
        }
        self.mean_nutrition_score = {
            t: float(np.mean([r["nutrition_score"] for r in rec]))
            for t, rec in self._records.items()
        }
        self.rice_ratio = {
            t: float(np.mean([1.0 if r["paired_with_rice"] else 0.0 for r in rec]))
            for t, rec in self._records.items()
        }

    @staticmethod
    def _resolve_path(path: str | Path) -> Path:
        p = Path(path)
        if p.exists():
            return p
        if not p.is_absolute():
            candidate = Path(__file__).resolve().parent / p
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"File katalog tidak ditemukan: {path}")

    def summary(self) -> list[dict]:
        """Ringkasan statistik per tier untuk inspeksi / logging."""
        return [
            {
                "tier_id": t,
                "tier_name": self.tier_names[t],
                "count": self.counts[t],
                "min_price": self.min_price[t],
                "max_price": self.max_price[t],
                "mean_price": self.mean_price[t],
                "mean_delta": self.mean_delta[t],
                "mean_calories": self.mean_calories[t],
                "mean_proteins": self.mean_proteins[t],
                "mean_nutrition_score": self.mean_nutrition_score[t],
                "rice_ratio": self.rice_ratio[t],
            }
            for t in range(3)
        ]

    def sample(
        self, tier: int, rng: np.random.Generator, max_price: Optional[float] = None
    ) -> Optional[dict]:
        """Ambil 1 menu acak dari tier (opsional: harga <= max_price). None jika tak ada."""
        prices = self._prices[tier]
        ok = (
            np.flatnonzero(prices <= max_price)
            if max_price is not None
            else np.arange(len(prices))
        )
        if ok.size == 0:
            return None
        return self._records[tier][int(rng.choice(ok))]


# ----------------------------------------------------------------------------
# 3. ENVIRONMENT
# ----------------------------------------------------------------------------
class SurviveAkhirBulanEnv(gym.Env):
    """
    Action  : Discrete(3)  -> tier makan (0 Darurat, 1 Warteg, 2 Sehat / Sultan)
    Obs     : Box(10,) float32
        0 saldo_ratio     sisa_uang / budget_awal                 [0, 2]
        1 gizi            skor_gizi / 100                         [0, 1]
        2 progress        step / total_step                       [0, 1]
        3 meal_slot       slot makan hari ini (0..meals-1) norm.  [0, 1]
        4 pace            (sisa_uang / sisa_makan) / harga_warteg [0, 1]  (1.0 = bisa Warteg terus)
        5 gizi_trend      (gizi - gizi 3 makan lalu) / 30         [-1, 1]
        6 streak_darurat  makan Darurat beruntun (maks 6) / 6     [0, 1]
        7-9 last_action   one-hot aksi sebelumnya (nol saat awal) {0, 1}
    Akhir   : terminated saat gizi <= 0 ("sakit") ATAU hari ke-30 selesai ("selamat").
    """

    metadata = {"render_modes": ["ansi", "human"]}

    def __init__(
        self, config: Optional[EnvConfig] = None, render_mode: Optional[str] = None
    ):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self.catalog = MenuCatalog(self.cfg.catalog_path, self.cfg.exclude_name_pattern)

        self.total_steps = self.cfg.n_days * self.cfg.meals_per_day
        self.ref_price = self.catalog.mean_price[
            1
        ]  # patokan harga Warteg dari katalog v4

        self.action_space = spaces.Discrete(3)
        low = np.array([0, 0, 0, 0, 0, -1, 0, 0, 0, 0], dtype=np.float32)
        high = np.array([2, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

    # ---------------- API Gymnasium ----------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        c = self.cfg

        budget = float(options.get("budget", self.np_random.uniform(*c.budget_range)))
        if budget <= 0.0:
            raise ValueError(f"Budget awal harus > 0, diterima: {budget}")

        self.budget_awal = budget
        self.saldo = self.budget_awal
        self.gizi = float(np.clip(options.get("gizi_awal", c.gizi_awal), 0.0, 100.0))
        self.t = 0
        self.last_action: Optional[int] = None
        self.streak_darurat = 0
        self.gizi_hist = [self.gizi]
        self.kiriman_day = (
            int(self.np_random.integers(10, 21)) if c.enable_events else None
        )
        self.n_skip = 0

        # Akumulator nutrisi & pengeluaran sepanjang episode (v4)
        self.total_spent = 0.0
        self.total_calories = 0.0
        self.total_proteins = 0.0
        self.total_fat = 0.0
        self.total_carbohydrate = 0.0
        self.n_meals_eaten = 0
        self.n_paired_with_rice = 0
        self.tier_counts = [0, 0, 0]
        self.last_event: Optional[dict[str, float]] = None

        info = self._info(
            menu=None,
            price=0.0,
            delta=0.0,
            tier_requested=None,
            tier_used=None,
            skipped=False,
            event=None,
            end_reason=None,
        )
        return self._get_obs(), info

    def step(self, action: int):
        c = self.cfg
        action = int(action)
        assert self.action_space.contains(action), f"Aksi tidak valid: {action}"

        # 1) pilih menu: coba tier yang diminta, kalau saldo kurang turun ke tier lebih murah
        menu: Optional[dict] = None
        tier_used: Optional[int] = None
        for t in range(action, -1, -1):
            menu = self.catalog.sample(t, self.np_random, max_price=self.saldo)
            if menu is not None:
                tier_used = t
                break
        skipped = menu is None

        # 2) bayar, catat nutrisi, & update gizi
        price = 0.0 if skipped else float(menu["estimated_price_idr"])
        delta = float(c.skip_meal_delta) if skipped else float(menu["health_delta"])
        self.saldo -= price
        gizi_before = self.gizi
        self.gizi = float(np.clip(self.gizi + delta, 0.0, 100.0))
        gizi_efektif = self.gizi - gizi_before  # 0 jika sudah mentok 100

        if skipped:
            self.n_skip += 1
        else:
            self.total_spent += price
            self.total_calories += float(menu["calories"])
            self.total_proteins += float(menu["proteins"])
            self.total_fat += float(menu["fat"])
            self.total_carbohydrate += float(menu["carbohydrate"])
            self.n_meals_eaten += 1
            if menu["paired_with_rice"]:
                self.n_paired_with_rice += 1
            self.tier_counts[tier_used] += 1

        # 3) reward per-step
        reward = c.w_gizi * gizi_efektif / 10.0
        if self.gizi < c.gizi_aman:
            reward -= c.w_gizi_rendah * (c.gizi_aman - self.gizi) / c.gizi_aman
        if skipped:
            reward -= c.w_skip
        if (
            not skipped and tier_used == 0 and self.streak_darurat >= 2
        ):  # step ke-3 dst berturut-turut
            reward -= 0.05

        # 4) majukan waktu + bookkeeping + event harian
        self.t += 1
        self.last_action = action
        self.streak_darurat = (
            self.streak_darurat + 1 if (not skipped and tier_used == 0) else 0
        )
        self.gizi_hist.append(self.gizi)

        self.last_event = None
        if c.enable_events and self.t % c.meals_per_day == 0:
            self.last_event = self._daily_events()

        # 5) terminasi + reward terminal
        sakit = self.gizi <= 0.0
        selesai = self.t >= self.total_steps
        terminated = bool(sakit or selesai)
        end_reason = None
        if sakit:
            reward -= c.penalty_sakit
            end_reason = "sakit"
        elif selesai:
            reward += (
                c.bonus_survive
                + c.bonus_gizi_akhir * self.gizi / 100.0
                + c.bonus_sisa_uang * max(self.saldo, 0.0) / self.budget_awal
            )
            end_reason = "selamat"

        info = self._info(
            menu=menu,
            price=price,
            delta=delta,
            tier_requested=action,
            tier_used=tier_used,
            skipped=skipped,
            event=self.last_event,
            end_reason=end_reason,
        )
        if terminated:
            info["episode_summary"] = self.episode_summary()

        if self.render_mode == "human":
            print(self.render())
        return self._get_obs(), float(reward), terminated, False, info

    def affordable_tiers(self) -> np.ndarray:
        """Tier yang benar-benar terjangkau oleh saldo saat ini (bisa semua False jika saldo habis)."""
        return np.array(
            [self.saldo >= self.catalog.min_price[t] for t in range(3)], dtype=bool
        )

    def action_masks(self) -> np.ndarray:
        """Mask untuk MaskablePPO: fallback ke [True, False, False] saat saldo habis agar tidak NaN."""
        mask = self.affordable_tiers()
        if not mask.any():
            return np.array([True, False, False], dtype=bool)
        return mask

    def episode_summary(self) -> dict:
        """Ringkasan konsumsi nutrisi & pengeluaran episode berjalan/selesai."""
        n = max(self.n_meals_eaten, 1)
        return {
            "budget_awal": self.budget_awal,
            "sisa_uang": self.saldo,
            "total_spent": self.total_spent,
            "gizi_akhir": self.gizi,
            "steps": self.t,
            "meals_eaten": self.n_meals_eaten,
            "n_skip": self.n_skip,
            "tier_counts": list(self.tier_counts),
            "avg_calories": self.total_calories / n if self.n_meals_eaten else 0.0,
            "avg_proteins": self.total_proteins / n if self.n_meals_eaten else 0.0,
            "avg_fat": self.total_fat / n if self.n_meals_eaten else 0.0,
            "avg_carbohydrate": (
                self.total_carbohydrate / n if self.n_meals_eaten else 0.0
            ),
            "paired_with_rice_ratio": (
                self.n_paired_with_rice / n if self.n_meals_eaten else 0.0
            ),
        }

    def render(self) -> str:
        i = self._last_info
        event_txt = ""
        if i["event"]:
            parts = []
            if i["event"].get("kiriman", 0.0) > 0:
                parts.append(f"+kiriman Rp{i['event']['kiriman']:,.0f}")
            if i["event"].get("pengeluaran", 0.0) > 0:
                parts.append(f"-mendadak Rp{i['event']['pengeluaran']:,.0f}")
            if parts:
                event_txt = f" | EVENT: {', '.join(parts)}"

        if i["skipped"]:
            return (
                f"Hari {i['day']:>2} slot {i['slot']} | {'[PUASA - SALDO HABIS]':<20} | "
                f"{'Tidak makan':<28} Rp{0:>6,.0f} | dGizi {i['health_delta']:+.0f} | "
                f"saldo Rp{i['saldo']:>9,.0f} | gizi {i['gizi']:.0f}{event_txt}"
            )
        if i["menu_id"] is None:
            return f"Hari {i['day']:>2} slot {i['slot']} | saldo Rp{i['saldo']:>9,.0f} | gizi {i['gizi']:.0f}"

        tier_label = i["tier_name"] or TIER_NAMES[i["tier_used"]]
        return (
            f"Hari {i['day']:>2} slot {i['slot']} | {tier_label:<20} | "
            f"{i['name'][:28]:<28} Rp{i['price']:>6,.0f} | {i['calories']:>3.0f}kkal {i['proteins']:>4.1f}gP | "
            f"dGizi {i['health_delta']:+.0f} | saldo Rp{i['saldo']:>9,.0f} | gizi {i['gizi']:.0f}{event_txt}"
        )

    # ---------------- internal ----------------
    def _get_obs(self) -> np.ndarray:
        c = self.cfg
        meals_left = max(self.total_steps - self.t, 1)
        pace = (self.saldo / meals_left) / self.ref_price
        gizi_lalu = self.gizi_hist[max(0, len(self.gizi_hist) - 4)]
        onehot = np.zeros(3, dtype=np.float32)
        if self.last_action is not None:
            onehot[self.last_action] = 1.0
        obs = np.concatenate(
            [
                [
                    self.saldo / self.budget_awal,
                    self.gizi / 100.0,
                    self.t / self.total_steps,
                    (self.t % c.meals_per_day) / max(c.meals_per_day - 1, 1),
                    pace,
                    (self.gizi - gizi_lalu) / 30.0,
                    min(self.streak_darurat, 6) / 6.0,
                ],
                onehot,
            ]
        ).astype(np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _info(
        self,
        menu: Optional[dict],
        price: float,
        delta: float,
        tier_requested: Optional[int],
        tier_used: Optional[int],
        skipped: bool,
        event: Optional[dict[str, float]],
        end_reason: Optional[str],
    ) -> dict:
        c = self.cfg
        step_idx = max(self.t - 1, 0) if (menu is not None or self.t > 0) else 0
        self._last_info = {
            "day": step_idx // c.meals_per_day + 1,
            "slot": step_idx % c.meals_per_day + 1,
            "tier_requested": tier_requested,
            "tier_used": tier_used,
            "tier_name": None if menu is None else menu["tier_name"],
            "menu_id": None if menu is None else menu["menu_id"],
            "name": None if menu is None else menu["name"],
            "calories": None if menu is None else float(menu["calories"]),
            "proteins": None if menu is None else float(menu["proteins"]),
            "fat": None if menu is None else float(menu["fat"]),
            "carbohydrate": None if menu is None else float(menu["carbohydrate"]),
            "paired_with_rice": (
                None if menu is None else bool(menu["paired_with_rice"])
            ),
            "nutrition_score": None if menu is None else float(menu["nutrition_score"]),
            "price": float(price),
            "health_delta": float(delta),
            "skipped": bool(skipped),
            "saldo": float(self.saldo),
            "gizi": float(self.gizi),
            "event": event,
            "end_reason": end_reason,
        }
        return dict(self._last_info)

    def _daily_events(self) -> Optional[dict[str, float]]:
        c = self.cfg
        hari = self.t // c.meals_per_day
        ev: dict[str, float] = {}
        if self.kiriman_day is not None and hari == self.kiriman_day:
            amount = float(self.np_random.uniform(*c.kiriman_range))
            self.saldo += amount
            ev["kiriman"] = amount
        if self.np_random.random() < c.p_pengeluaran_mendadak:
            cost = float(self.np_random.uniform(*c.pengeluaran_range))
            self.saldo = max(self.saldo - cost, 0.0)
            ev["pengeluaran"] = cost
        return ev or None


# ----------------------------------------------------------------------------
# 4. SMOKE TEST  ->  python env.py [path/ke/menu_catalog_clean.csv]
# ----------------------------------------------------------------------------
def evaluate(
    env: SurviveAkhirBulanEnv, policy, n_episodes: int = 200, seed0: int = 0
) -> dict[str, float]:
    rows = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        done, ret = False, 0.0
        while not done:
            obs, r, done, _, info = env.step(policy(obs))
            ret += r
        rows.append(
            (ret, info["end_reason"] == "selamat", env.gizi, env.saldo, env.n_skip)
        )
    a = np.array(rows, dtype=float)
    return {
        "return_": float(a[:, 0].mean()),
        "survive": float(a[:, 1].mean()),
        "gizi_akhir": float(a[:, 2].mean()),
        "sisa_uang": float(a[:, 3].mean()),
        "puasa": float(a[:, 4].mean()),
    }


if __name__ == "__main__":
    import sys

    cfg = EnvConfig(catalog_path=sys.argv[1]) if len(sys.argv) > 1 else EnvConfig()
    env = SurviveAkhirBulanEnv(cfg)

    print(
        f"Katalog v4: {env.catalog.path.name} ({len(env.catalog.df)} menu) | "
        f"budget_range=Rp{cfg.budget_range[0]:,.0f}-Rp{cfg.budget_range[1]:,.0f} | "
        f"ref_price(Warteg)=Rp{env.ref_price:,.0f}"
    )
    for s in env.catalog.summary():
        print(
            f"  Tier {s['tier_id']} ({s['tier_name']:<20}): {s['count']:>3} menu | "
            f"harga Rp{s['min_price']:,.0f}-Rp{s['max_price']:,.0f} (mean Rp{s['mean_price']:,.0f}) | "
            f"dGizi mean {s['mean_delta']:+.2f} | +Nasi {s['rice_ratio']:.0%}"
        )

    def rule(obs):  # heuristik sederhana berbasis pace & gizi
        gizi, pace = obs[1] * 100, obs[4]
        if gizi < 55:
            return 1 if pace < 0.9 else 2
        return 0 if pace < 0.8 else 1

    policies = {
        "random": lambda o: env.action_space.sample(),
        "always_0": lambda o: 0,
        "always_1": lambda o: 1,
        "always_2": lambda o: 2,
        "rule_pace_gizi": rule,
    }
    print("\nSmoke test (200 episode):")
    for name, pol in policies.items():
        print(f"  {name:<15}", {k: round(v, 2) for k, v in evaluate(env, pol).items()})
