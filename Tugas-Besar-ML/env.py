"""
env.py — Environment RL "Survive Akhir Bulan"

Satu episode = 1 bulan (30 hari x 3x makan = 90 step).
Setiap step agen memilih tier makan: 0 Darurat | 1 Warteg | 2 Sehat/Sultan.
Menu sebenarnya (nama, harga, health_delta) diambil acak dari
menu_catalog_clean.csv pada tier yang dipilih.

Isi file (urut dari atas):
  1. EnvConfig      -> semua angka yang boleh di-tuning (tanpa ubah kode env)
  2. MenuCatalog    -> loader + sampler katalog per tier
  3. SurviveAkhirBulanEnv -> reset / step / observation / reward / render
  4. __main__       -> smoke test dengan 3 policy sederhana
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

TIER_NAMES = ["Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan"]


# ----------------------------------------------------------------------------
# 1. CONFIG
# ----------------------------------------------------------------------------
@dataclass
class EnvConfig:
    # --- data ---
    catalog_path: str = "Dataset/menu_catalog_clean.csv"
    exclude_name_pattern: Optional[str] = None  # regex; mis. r"segar|mentah|bungkil" untuk buang bahan mentah

    # --- waktu & uang ---
    n_days: int = 30
    meals_per_day: int = 3
    budget_range: tuple = (1_100_000, 1_500_000)  # di-sample uniform tiap reset -> policy tidak hafal 1 angka

    # --- gizi ---
    gizi_awal: float = 70.0
    gizi_aman: float = 50.0           # di bawah ini kena penalti tiap step
    skip_meal_delta: float = -10.0    # uang habis -> terpaksa puasa

    # --- reward (titik awal, tuning belakangan) ---
    w_gizi: float = 1.0               # reward = w * (perubahan gizi efektif / 10)
    w_gizi_rendah: float = 1.0        # penalti proporsional jika gizi < gizi_aman
    w_skip: float = 0.5               # penalti tambahan puasa
    bonus_survive: float = 10.0       # sampai hari ke-30 tanpa "sakit"
    bonus_gizi_akhir: float = 5.0     # x (gizi_akhir/100)
    bonus_sisa_uang: float = 2.0      # x (sisa_uang/budget_awal), sengaja kecil agar tidak menimbun
    penalty_sakit: float = 10.0       # gizi menyentuh 0 -> episode berakhir

    # --- event acak (opsional; matikan dulu untuk baseline) ---
    enable_events: bool = False
    kiriman_range: tuple = (150_000, 400_000)   # uang kiriman 1x/bulan, hari 10-20
    p_pengeluaran_mendadak: float = 0.05        # per hari
    pengeluaran_range: tuple = (20_000, 80_000)


# ----------------------------------------------------------------------------
# 2. KATALOG MENU
# ----------------------------------------------------------------------------
class MenuCatalog:
    REQUIRED = {"menu_id", "name", "calories", "proteins", "tier_id",
                "estimated_price_idr", "health_delta"}

    def __init__(self, path: str, exclude_pattern: Optional[str] = None):
        df = pd.read_csv(path)
        missing = self.REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"Kolom katalog hilang: {missing}")
        if exclude_pattern:
            df = df[~df["name"].str.contains(exclude_pattern, case=False, regex=True)]
        self.df = df.reset_index(drop=True)

        self._records = {t: g.to_dict("records") for t, g in self.df.groupby("tier_id")}
        self._prices = {t: np.array([r["estimated_price_idr"] for r in rec])
                        for t, rec in self._records.items()}
        for t in range(3):
            if t not in self._records:
                raise ValueError(f"Tier {t} kosong setelah filtering")

        self.min_price = {t: float(p.min()) for t, p in self._prices.items()}
        self.mean_price = {t: float(p.mean()) for t, p in self._prices.items()}

    def sample(self, tier: int, rng: np.random.Generator, max_price: Optional[float] = None):
        """Ambil 1 menu acak dari tier (opsional: hanya yang harganya <= max_price). None jika tak ada."""
        prices = self._prices[tier]
        ok = np.flatnonzero(prices <= max_price) if max_price is not None else np.arange(len(prices))
        if ok.size == 0:
            return None
        return self._records[tier][int(rng.choice(ok))]


# ----------------------------------------------------------------------------
# 3. ENVIRONMENT
# ----------------------------------------------------------------------------
class SurviveAkhirBulanEnv(gym.Env):
    """
    Action  : Discrete(3)  -> tier makan
    Obs     : Box(10,) float32
        0 saldo_ratio     sisa_uang / budget_awal                 [0, 2]
        1 gizi            skor_gizi / 100                          [0, 1]
        2 progress        step / total_step                        [0, 1]
        3 meal_slot       slot makan hari ini (0..meals-1) normal. [0, 1]
        4 pace            (sisa_uang / sisa_makan) / harga_warteg  [0, 1]  (1.0 = bisa Warteg terus)
        5 gizi_trend      (gizi - gizi 3 makan lalu) / 30          [-1, 1]
        6 streak_darurat  makan Darurat beruntun (maks 6) / 6      [0, 1]
        7-9 last_action   one-hot aksi sebelumnya (nol saat awal)  {0, 1}
    Akhir   : terminated saat gizi <= 0 ("sakit") ATAU hari ke-30 selesai ("selamat").
              Akhir bulan dianggap terminated (bukan truncated) karena `progress` ada di observasi.
    """

    metadata = {"render_modes": ["ansi", "human"]}

    def __init__(self, config: Optional[EnvConfig] = None, render_mode: Optional[str] = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self.catalog = MenuCatalog(self.cfg.catalog_path, self.cfg.exclude_name_pattern)

        self.total_steps = self.cfg.n_days * self.cfg.meals_per_day
        self.ref_price = self.catalog.mean_price[1]  # patokan "harga Warteg" untuk fitur pace

        self.action_space = spaces.Discrete(3)
        low = np.array([0, 0, 0, 0, 0, -1, 0, 0, 0, 0], dtype=np.float32)
        high = np.array([2, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

    # ---------------- API Gymnasium ----------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        c = self.cfg

        self.budget_awal = float(options.get("budget", self.np_random.uniform(*c.budget_range)))
        self.saldo = self.budget_awal
        self.gizi = float(options.get("gizi_awal", c.gizi_awal))
        self.t = 0
        self.last_action = None
        self.streak_darurat = 0
        self.gizi_hist = [self.gizi]
        self.kiriman_day = int(self.np_random.integers(10, 21)) if c.enable_events else None
        self.n_skip = 0

        return self._get_obs(), self._info(menu=None, price=0, delta=0, tier_used=None, skipped=False)

    def step(self, action: int):
        c = self.cfg
        action = int(action)
        assert self.action_space.contains(action), f"Aksi tidak valid: {action}"

        # 1) pilih menu: coba tier yang diminta, kalau uang kurang turun ke tier lebih murah
        menu, tier_used = None, action
        for t in range(action, -1, -1):
            menu = self.catalog.sample(t, self.np_random, max_price=self.saldo)
            if menu is not None:
                tier_used = t
                break
        skipped = menu is None

        # 2) bayar & update gizi
        price = 0.0 if skipped else float(menu["estimated_price_idr"])
        delta = c.skip_meal_delta if skipped else float(menu["health_delta"])
        self.saldo -= price
        gizi_before = self.gizi
        self.gizi = float(np.clip(self.gizi + delta, 0.0, 100.0))
        gizi_efektif = self.gizi - gizi_before  # 0 jika sudah mentok 100 -> tak ada reward untuk "kekenyangan"

        # 3) reward per-step
        reward = c.w_gizi * gizi_efektif / 10.0
        if self.gizi < c.gizi_aman:
            reward -= c.w_gizi_rendah * (c.gizi_aman - self.gizi) / c.gizi_aman
        if skipped:
            reward -= c.w_skip
            self.n_skip += 1

        # 4) majukan waktu + bookkeeping
        self.t += 1
        self.last_action = action
        self.streak_darurat = self.streak_darurat + 1 if tier_used == 0 else 0
        self.gizi_hist.append(self.gizi)
        if c.enable_events and self.t % c.meals_per_day == 0:
            self._daily_events()

        # 5) terminasi + reward terminal
        sakit = self.gizi <= 0.0
        selesai = self.t >= self.total_steps
        terminated = sakit or selesai
        end_reason = None
        if sakit:
            reward -= c.penalty_sakit
            end_reason = "sakit"
        elif selesai:
            reward += (c.bonus_survive
                       + c.bonus_gizi_akhir * self.gizi / 100.0
                       + c.bonus_sisa_uang * max(self.saldo, 0.0) / self.budget_awal)
            end_reason = "selamat"

        info = self._info(menu, price, delta, tier_used, skipped)
        info["tier_requested"] = action
        info["end_reason"] = end_reason
        if self.render_mode == "human":
            print(self.render())
        return self._get_obs(), float(reward), terminated, False, info

    def action_masks(self) -> np.ndarray:
        """Untuk MaskablePPO (sb3-contrib): tier valid jika uang cukup membeli menu termurah di tier itu."""
        return np.array([self.saldo >= self.catalog.min_price[t] for t in range(3)], dtype=bool)

    def render(self):
        i = self._last_info
        if i["menu_id"] is None:
            return f"Hari {i['day']} slot {i['slot']} | saldo Rp{i['saldo']:,.0f} | gizi {i['gizi']:.0f}"
        return (f"Hari {i['day']:>2} slot {i['slot']} | {TIER_NAMES[i['tier_used']]:<20} | "
                f"{i['name'][:28]:<28} Rp{i['price']:>6,.0f} | dGizi {i['health_delta']:+.0f} | "
                f"saldo Rp{i['saldo']:>9,.0f} | gizi {i['gizi']:.0f}")

    # ---------------- internal ----------------
    def _get_obs(self) -> np.ndarray:
        c = self.cfg
        meals_left = max(self.total_steps - self.t, 1)
        pace = (self.saldo / meals_left) / self.ref_price
        gizi_lalu = self.gizi_hist[max(0, len(self.gizi_hist) - 4)]
        onehot = np.zeros(3, dtype=np.float32)
        if self.last_action is not None:
            onehot[self.last_action] = 1.0
        obs = np.concatenate([[
            self.saldo / self.budget_awal,
            self.gizi / 100.0,
            self.t / self.total_steps,
            (self.t % c.meals_per_day) / max(c.meals_per_day - 1, 1),
            pace,
            (self.gizi - gizi_lalu) / 30.0,
            min(self.streak_darurat, 6) / 6.0,
        ], onehot]).astype(np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _info(self, menu, price, delta, tier_used, skipped) -> dict:
        c = self.cfg
        step_idx = max(self.t - 1, 0) if menu is not None or self.t > 0 else 0
        self._last_info = {
            "day": step_idx // c.meals_per_day + 1,
            "slot": step_idx % c.meals_per_day + 1,
            "tier_used": tier_used,
            "menu_id": None if menu is None else menu["menu_id"],
            "name": None if menu is None else menu["name"],
            "calories": None if menu is None else menu["calories"],
            "proteins": None if menu is None else menu["proteins"],
            "price": price,
            "health_delta": delta,
            "skipped": skipped,
            "saldo": self.saldo,
            "gizi": self.gizi,
        }
        return dict(self._last_info)

    def _daily_events(self):
        c = self.cfg
        hari = self.t // c.meals_per_day
        if self.kiriman_day is not None and hari == self.kiriman_day:
            self.saldo += float(self.np_random.uniform(*c.kiriman_range))
        if self.np_random.random() < c.p_pengeluaran_mendadak:
            self.saldo -= float(self.np_random.uniform(*c.pengeluaran_range))
            self.saldo = max(self.saldo, 0.0)


# ----------------------------------------------------------------------------
# 4. SMOKE TEST  ->  python env.py [path/ke/menu_catalog_clean.csv]
# ----------------------------------------------------------------------------
def evaluate(env, policy, n_episodes=200, seed0=0):
    rows = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        done, ret = False, 0.0
        while not done:
            obs, r, done, _, info = env.step(policy(obs))
            ret += r
        rows.append((ret, info["end_reason"] == "selamat", env.gizi, env.saldo, env.n_skip))
    a = np.array(rows, dtype=float)
    return dict(return_=a[:, 0].mean(), survive=a[:, 1].mean(), gizi_akhir=a[:, 2].mean(),
                sisa_uang=a[:, 3].mean(), puasa=a[:, 4].mean())


if __name__ == "__main__":
    import sys
    cfg = EnvConfig(catalog_path=sys.argv[1]) if len(sys.argv) > 1 else EnvConfig()
    env = SurviveAkhirBulanEnv(cfg)

    def rule(obs):  # heuristik sederhana berbasis pace & gizi
        gizi, pace = obs[1] * 100, obs[4]
        if gizi < 55:
            return 1 if pace < 0.9 else 2
        return 0 if pace < 0.8 else 1

    policies = {
        "random": lambda o: env.action_space.sample(),
        "always_0": lambda o: 0, "always_1": lambda o: 1, "always_2": lambda o: 2,
        "rule_pace_gizi": rule,
    }
    for name, pol in policies.items():
        print(f"{name:<15}", {k: round(v, 2) for k, v in evaluate(env, pol).items()})
