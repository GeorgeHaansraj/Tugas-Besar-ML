# Backend (`src/backend`)

Folder ini berperan sebagai lapisan adaptor antara antarmuka Streamlit di `src/ui` dan environment Reinforcement Learning `SurviveAkhirBulanEnv` (`env.py`) beserta artefak pelatihan di `models/` dan `train_baseline.py`. Seluruh fisika simulasi, pembaruan saldo, perhitungan skor gizi, action masking, serta event acak tetap didelegasikan penuh ke `SurviveAkhirBulanEnv`.

## Alur Ketergantungan

```text
src/ui/*  --->  src/backend/__init__.py
                     ├── simulator.py   (siklus episode, log DataFrame, ringkasan, loader data)
                     ├── inference.py   (registri eksperimen, resolusi bobot, prediksi + fallback)
                     └── _env_compat.py (jembatan impor env.py dan train_baseline.py di root)
```

## Daftar File

| File | Baris | Fungsi Utama |
|---|---:|---|
| `__init__.py` | 66 | Pintu impor tunggal yang mengekspor 28 simbol publik dari `inference.py` dan `simulator.py` melalui `__all__`. |
| `_env_compat.py` | 43 | Menambahkan root repositori ke `sys.path` lalu mengimpor `SurviveAkhirBulanEnv`, `EnvConfig`, `TIER_NAMES`, `Discretizer`, `EVAL_SEED0`, `safe_action_masks`, dan `valid_actions` dengan fallback ke `src.env` dan `src.train`. |
| `inference.py` | 725 | Mengelola preset eksperimen (`EXPERIMENT_PRESETS`, `DEFAULT_EXPERIMENT_MAP`, `POLICY_LABELS`), memindai folder `models/*/`, memilih checkpoint terbaik atau ensemble 3 seed, memuat model MaskablePPO dan Q-table Monte-Carlo dengan cache Streamlit, serta menjalankan `predict_action()` lengkap dengan fallback bertingkat. |
| `simulator.py` | 615 | Mendefinisikan `SimulationConfig` dan `SimulationState`, mengendalikan episode (`create_simulation`, `step_once`, `step_day`, `run_full_month`), menyusun `history_dataframe()`, `daily_dataframe()`, `get_today_slots()`, dan `build_end_summary()`, serta memuat katalog CSV dan JSON hasil benchmark. |

## Kontrak dan Mekanisme Penting

1. **Skema fallback inferensi (`predict_action_with_meta`)**:
   - Jika `policy_type="ppo"` gagal memuat bobot atau paket `sb3_contrib`/`torch` tidak tersedia, sistem beralih ke Monte-Carlo Tabular.
   - Jika Q-table Monte-Carlo juga belum tersedia atau gagal dimuat, sistem memakai heuristik `rule_pace_gizi`.
2. **Ensemble dan pemilihan seed (`resolve_model_artifact`)**:
   - Mode `"best"` memilih seed dengan nilai `return` evaluasi tertinggi di `results.json`.
   - Mode `"ensemble"` (khusus PPO) menggabungkan prediksi seluruh seed yang tersedia melalui majority voting, dengan pemecah seri mengacu ke `best_seed`.
3. **Skema log (`HISTORY_COLUMNS`)**:
   - Setiap langkah simulasi dicatat dalam 30 kolom tetap pada `SimulationState.history`, mencakup identitas waktu makan, policy efektif, tier diminta vs dipakai, status downgrade/puasa, nilai gizi menu, saldo, skor gizi, pace anggaran, event acak, dan alasan berakhirnya episode.
4. **Caching Streamlit**:
   - `load_ppo_model` dan `load_mc_qtable` memakai `@st.cache_resource` agar bobot hanya dimuat satu kali per proses server.
   - `discover_experiments`, `load_catalog_df`, `load_benchmark_results`, `load_all_experiments_benchmark`, dan `load_demo_episode_text` memakai `@st.cache_data`.
