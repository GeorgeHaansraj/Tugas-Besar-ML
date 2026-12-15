"""
train_baseline.py — Baseline RL untuk "Survive Akhir Bulan"

Dua algoritma, satu pipeline evaluasi:
  --algo ppo   MaskablePPO (sb3-contrib). Model utama. Butuh torch + sb3-contrib.
  --algo mc    Monte-Carlo control tabular (numpy saja). Pembanding sederhana / fallback.

Catatan penting dari uji coba: Q-learning TD(0) 1-step GAGAL di env ini (survive 0%).
Alasannya: reward "selamat/sakit" baru muncul ~90 step kemudian dan "boros di Sultan lalu
sakit belakangan" (return ~ -13) lebih baik daripada "Darurat terus" (return ~ -25), sehingga
agen terjebak di optimum lokal. Target return Monte-Carlo (dan GAE di PPO) menyebarkan sinyal
akhir bulan ke seluruh episode, sehingga itulah yang dipakai di sini.

Kenapa PPO + action masking cocok untuk kasus ini:
  * aksi diskrit kecil (3 tier), observasi vektor kontinu 10-dim
  * env stokastik (menu acak, budget acak tiap reset)  -> policy-gradient lebih stabil
  * env.py sudah menyediakan action_masks()             -> tier yang tak terjangkau disaring

Evaluasi SELALU memakai seed 10_000+ (terpisah dari seed training) dan dibandingkan
dengan 5 baseline non-RL (random, always_0/1/2, rule_pace_gizi).

Contoh:
  pip install gymnasium stable-baselines3 sb3-contrib pandas numpy
  python train_baseline.py --algo ppo --timesteps 600000 --seeds 3
  python train_baseline.py --algo mc --episodes 30000 --seeds 3
  python train_baseline.py --algo ppo --exclude-raw          # buang bahan mentah/minyak dari katalog
  python train_baseline.py --algo mc --demo                  # simpan 1 episode contoh ke demo_episode.txt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from env import EnvConfig, SurviveAkhirBulanEnv, TIER_NAMES

EVAL_SEED0 = 10_000  # seed evaluasi, jangan dipakai untuk training
RAW_PATTERN = r"segar|mentah|bungkil|minyak|lemak|tepung"  # opsional --exclude-raw


# ----------------------------------------------------------------------------
# Evaluasi (dipakai semua policy: baseline, PPO, MC)
# ----------------------------------------------------------------------------
def run_eval(env, policy, n_episodes: int, seed0: int = EVAL_SEED0) -> dict:
    rows, usage = [], np.zeros(4)  # tier 0,1,2 + puasa
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        done, ret = False, 0.0
        while not done:
            obs, r, done, _, info = env.step(policy(obs))
            ret += r
            usage[3 if info["skipped"] else info["tier_used"]] += 1
        rows.append(
            (ret, info["end_reason"] == "selamat", env.gizi, env.saldo, env.n_skip)
        )
    a = np.array(rows, dtype=float)
    share = usage / usage.sum()
    return {
        "return": float(a[:, 0].mean()),
        "survive": float(a[:, 1].mean()),
        "gizi_akhir": float(a[:, 2].mean()),
        "sisa_uang": float(a[:, 3].mean()),
        "puasa": float(a[:, 4].mean()),
        "pakai_t0": float(share[0]),
        "pakai_t1": float(share[1]),
        "pakai_t2": float(share[2]),
    }


def heuristic_policies(env) -> dict:
    rng = np.random.default_rng(0)

    def rule(obs):  # sama dengan rule_pace_gizi di env.py
        gizi, pace = obs[1] * 100, obs[4]
        if gizi < 55:
            return 1 if pace < 0.9 else 2
        return 0 if pace < 0.8 else 1

    return {
        "random": lambda o: int(rng.integers(3)),
        "always_0": lambda o: 0,
        "always_1": lambda o: 1,
        "always_2": lambda o: 2,
        "rule_pace_gizi": rule,
    }


# ----------------------------------------------------------------------------
# Monte-Carlo control tabular
# ----------------------------------------------------------------------------
class Discretizer:
    """Obs kontinu -> 1 indeks state. Hanya 3 fitur yang paling menentukan keputusan."""

    GIZI = np.array([10, 25, 40, 50, 60, 70, 85])  # 8 bin (skala 0-100)
    PACE = np.linspace(0.4, 0.98, 12)  # 13 bin halus (obs[4] di-clip max 1.0 oleh env;
    # 1 kali makan hanya menggeser pace ~0.01)
    PROG = np.array([0.2, 0.4, 0.6, 0.8])  # 5 bin (progress bulan) -> total 520 state

    def __init__(self):
        self.shape = (len(self.GIZI) + 1, len(self.PACE) + 1, len(self.PROG) + 1)
        self.n_states = int(np.prod(self.shape))

    def __call__(self, obs) -> int:
        idx = (
            np.searchsorted(self.GIZI, obs[1] * 100, side="right"),
            np.searchsorted(self.PACE, obs[4], side="right"),
            np.searchsorted(self.PROG, obs[2], side="right"),
        )
        return int(np.ravel_multi_index(idx, self.shape))


def valid_actions(env) -> np.ndarray:
    mask = env.action_masks()
    return (
        np.flatnonzero(mask) if mask.any() else np.array([0])
    )  # uang habis -> env akan puasa


def train_mc(cfg: EnvConfig, seed: int, episodes: int, log_every: int = 6000):
    """Every-visit Monte-Carlo control, epsilon-greedy dengan action mask."""
    env = SurviveAkhirBulanEnv(cfg)
    disc = Discretizer()
    rng = np.random.default_rng(seed)
    Q = np.zeros((disc.n_states, 3))
    N = np.zeros_like(Q)
    gamma, alpha_min = 0.99, 0.02
    eps_hi, eps_lo, decay_ep = 1.0, 0.02, int(episodes * 0.7)
    recent = []

    for ep in range(episodes):
        eps = max(eps_lo, eps_hi - (eps_hi - eps_lo) * ep / max(decay_ep, 1))
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        done, traj = False, []
        while not done:
            s = disc(obs)
            ok = valid_actions(env)
            a = (
                int(rng.choice(ok))
                if rng.random() < eps
                else int(ok[np.argmax(Q[s, ok])])
            )
            obs, r, done, _, info = env.step(a)
            traj.append((s, a, r))
        G = 0.0
        for s, a, r in reversed(traj):  # return dihitung mundur dari akhir episode
            G = r + gamma * G
            N[s, a] += 1
            Q[s, a] += max(alpha_min, 1.0 / N[s, a]) * (G - Q[s, a])
        recent.append(info["end_reason"] == "selamat")
        if (ep + 1) % log_every == 0:
            print(
                f"    [mc seed {seed}] ep {ep + 1:>6}/{episodes} eps={eps:.2f} "
                f"survive(last {log_every})={np.mean(recent[-log_every:]):.2f}"
            )

    def policy_factory(eval_env):
        def policy(obs):
            ok = valid_actions(eval_env)
            return int(ok[np.argmax(Q[disc(obs), ok])])

        return policy

    return Q, policy_factory


def safe_action_masks(env) -> np.ndarray:
    """Pastikan minimal satu aksi valid saat saldo habis agar MaskablePPO tidak NaN."""
    mask = env.unwrapped.action_masks()
    if not mask.any():
        return np.array([True, False, False], dtype=bool)
    return mask


# ----------------------------------------------------------------------------
# MaskablePPO
# ----------------------------------------------------------------------------
def train_ppo(cfg: EnvConfig, seed: int, timesteps: int, n_envs: int = 8):
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    def make():
        e = Monitor(SurviveAkhirBulanEnv(cfg))
        return ActionMasker(e, safe_action_masks)

    venv = DummyVecEnv([make for _ in range(n_envs)])
    n_steps = 270  # = 3 episode per env per rollout (90 step/episode)
    model = MaskablePPO(
        "MlpPolicy",
        venv,
        seed=seed,
        verbose=0,
        n_steps=n_steps,
        batch_size=n_envs * n_steps // 3,
        n_epochs=10,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        learning_rate=3e-4,
        policy_kwargs=dict(
            net_arch=[64, 64]
        ),  # AUDIT: ubah ke net_arch=[64], karena net_arch=[64, 64] masuk ke konsep deep RL (deep learning)
    )
    model.learn(total_timesteps=timesteps, progress_bar=False)

    def policy_factory(eval_env):
        def policy(obs):
            a, _ = model.predict(
                obs, action_masks=safe_action_masks(eval_env), deterministic=True
            )
            return int(np.asarray(a).item())

        return policy

    return model, policy_factory


# ----------------------------------------------------------------------------
# Demo 1 episode (untuk dicek manual / bahan UI Streamlit)
# ----------------------------------------------------------------------------
def write_demo(env, policy, path: Path, seed: int = EVAL_SEED0):
    obs, _ = env.reset(seed=seed)
    lines, done = [
        f"budget awal Rp{env.budget_awal:,.0f} | gizi awal {env.gizi:.0f}"
    ], False
    while not done:
        obs, _, done, _, info = env.step(policy(obs))
        lines.append(env.render())
    lines.append(
        f"AKHIR: {info['end_reason']} | gizi {env.gizi:.0f} | sisa Rp{env.saldo:,.0f} | puasa {env.n_skip}x"
    )
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def fmt_row(name: str, m: dict, std: dict | None = None) -> str:
    def f(k, spec):
        s = format(m[k], spec)
        return f"{s}±{format(std[k], spec)}" if std else s

    return (
        f"{name:<16}{f('return', '.1f'):>14}{f('survive', '.0%'):>13}{f('gizi_akhir', '.1f'):>13}"
        f"{f('sisa_uang', ',.0f'):>15}{f('puasa', '.1f'):>9}   "
        f"{m['pakai_t0']:.0%}/{m['pakai_t1']:.0%}/{m['pakai_t2']:.0%}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "mc"], default="ppo")
    ap.add_argument("--catalog", default=None, help="path menu_catalog_clean.csv")
    ap.add_argument("--timesteps", type=int, default=600_000, help="khusus ppo")
    ap.add_argument("--episodes", type=int, default=30_000, help="khusus mc")
    ap.add_argument(
        "--seeds", type=int, default=3, help="jumlah seed training independen"
    )
    ap.add_argument(
        "--n-eval", type=int, default=300, help="episode evaluasi per model"
    )
    ap.add_argument(
        "--exclude-raw",
        action="store_true",
        help="buang bahan mentah/minyak dari katalog",
    )
    ap.add_argument(
        "--enable-events",
        action="store_true",
        help="aktifkan kiriman uang & pengeluaran mendadak",
    )
    ap.add_argument(
        "--demo",
        action="store_true",
        help="simpan 1 episode contoh dari model seed pertama",
    )
    ap.add_argument("--out", default="models/baseline_results")
    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parent
    catalog = args.catalog or next(
        (
            p
            for p in [
                "menu_catalog_clean.csv",
                "data/menu_catalog_clean.csv",
                str(base_dir / "Dataset" / "menu_catalog_clean.csv"),
            ]
            if Path(p).exists()
        ),
        None,
    )
    if catalog is None:
        raise SystemExit(
            "Katalog tidak ketemu. Pakai --catalog path/ke/menu_catalog_clean.csv"
        )
    cfg = EnvConfig(
        catalog_path=catalog,
        exclude_name_pattern=RAW_PATTERN if args.exclude_raw else None,
        enable_events=args.enable_events,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    eval_env = SurviveAkhirBulanEnv(cfg)
    print(
        f"Katalog: {catalog} ({len(eval_env.catalog.df)} menu) | algo={args.algo} | "
        f"events={'on' if args.enable_events else 'off'} | exclude_raw={args.exclude_raw}"
    )

    # --- baseline non-RL ---
    results = {
        name: run_eval(eval_env, pol, args.n_eval)
        for name, pol in heuristic_policies(eval_env).items()
    }

    # --- training RL, beberapa seed ---
    per_seed, t0 = [], time.time()
    for seed in range(args.seeds):
        print(f"\n== Training {args.algo} seed {seed} ==")
        if args.algo == "ppo":
            model, factory = train_ppo(cfg, seed, args.timesteps)
            model.save(str(out / f"ppo_seed{seed}"))
        else:
            Q, factory = train_mc(cfg, seed, args.episodes)
            np.save(out / f"qtable_mc_seed{seed}.npy", Q)
        policy = factory(eval_env)
        m = run_eval(eval_env, policy, args.n_eval)
        per_seed.append(m)
        print(
            f"   hasil eval seed {seed}: survive={m['survive']:.0%} return={m['return']:.1f} "
            f"gizi={m['gizi_akhir']:.1f} sisa=Rp{m['sisa_uang']:,.0f}"
        )
        if args.demo and seed == 0:
            write_demo(eval_env, policy, out / "demo_episode.txt")

    keys = per_seed[0].keys()
    mean = {k: float(np.mean([m[k] for m in per_seed])) for k in keys}
    std = {k: float(np.std([m[k] for m in per_seed])) for k in keys}
    label = "MaskablePPO" if args.algo == "ppo" else "MonteCarlo"

    # --- tabel akhir ---
    print(
        f"\n{'=' * 100}\nEvaluasi: {args.n_eval} episode, seed {EVAL_SEED0}+ | RL = rata-rata±std dari {args.seeds} seed "
        f"| waktu training {time.time() - t0:.0f}s"
    )
    print(
        f"{'policy':<16}{'return':>14}{'survive':>13}{'gizi akhir':>13}{'sisa uang':>15}{'puasa':>9}   tier 0/1/2"
    )
    for name, m in results.items():
        print(fmt_row(name, m))
    print(fmt_row(label, mean, std))

    (out / "results.json").write_text(
        json.dumps(
            {
                "baseline": results,
                "rl_mean": mean,
                "rl_std": std,
                "rl_per_seed": per_seed,
                "args": vars(args),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nTersimpan di: {out.resolve()}")


if __name__ == "__main__":
    main()
