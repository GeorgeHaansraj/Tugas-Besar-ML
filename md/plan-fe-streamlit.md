# Frontend Architecture Plan — Survive Akhir Bulan (Streamlit)

> **Project:** Simulator & Pengatur Budget Makan (*"Survive Akhir Bulan"*)  
> **Role:** Frontend & Streamlit Architecture (`Andryano`)  
> **Target File:** `md/plan-fe-streamlit.md`

---

## Referensi Design

![alt text](../assets/referensi-design-1.png)

![alt text](../assets/referensi-design-2.png)

![alt text](../assets/referensi-design-3.png)

## 1. Title & Description

### Title
**Survive Akhir Bulan — Interactive RL Meal-Budget Simulator & Analytics Dashboard**

### Description
A Streamlit web application that serves as the interactive frontend for the **"Survive Akhir Bulan"** Reinforcement Learning project. It allows users (and evaluators/lecturers during demos) to:
1. **Simulate a 30-day student meal plan (90 meal steps: Pagi, Siang, Malam)** using trained RL agents (`MaskablePPO` or tabular `MonteCarlo`), a heuristic baseline (`rule_pace_gizi`), or **Manual Play Mode**.
2. **Inspect real-time meal recommendations** sampled from `data/menu_catalog_clean.csv` across 3 discrete tiers (`0: Mode Darurat`, `1: Mode Warteg`, `2: Mode Sehat / Sultan`), complete with estimated price (IDR), calories, protein, and `health_delta`.
3. **Visualize financial & nutritional trajectories** (`saldo` vs `skor_gizi`) across the month, including random events (*kiriman uang* & *pengeluaran mendadak*) and tier affordability masking (`action_masks()`).
4. **Compare RL vs Baseline performance** from `results.json` and explore the cleaned Indonesian student menu catalog.

---

## 2. Design System & Visual Style (Berdasarkan Referensi `assets/`)

### Nama Gaya Frontend
**Fresh Nutri-Bento (Clean Light Bento Dashboard + Wellness Nutrition Tracker)**

Gaya ini menggabungkan tiga referensi visual di folder `assets/`:
1. **`referensi-design-1.png` (*Sintesa*):** Hero header bernuansa *deep forest green* dengan pola grid halus, kartu putih *elevated* bersudut membulat, tombol aksi cepat berlatar *soft sage*, serta filter chip berbentuk pil (*pill chips*).
2. **`referensi-design-2.png` (*AKTIVATE.*):** Tata letak *Light Bento Dashboard* di atas kanvas putih bersih, sidebar kiri dengan tombol navigasi aktif berwarna *emerald green*, grid KPI 2x2 dengan kartu sudut membulat + garis tepi tipis (*hairline border*), serta grafik batang berujung membulat (*rounded bars*) dengan aksen warna lembut.
3. **`referensi-design-3.png` (*Nutrition Tracker*):** Kartu 3 slot makan harian (*Breakfast / Lunch / Dinner* yang dipetakan langsung ke **Pagi / Siang / Malam**), *circular radial progress ring* untuk indikator gizi/kalori, serta *rounded pill tags* untuk detail makronutrisi (`Calories`, `Fat`, `Protein`, `Carbohydrate`).

---

### Color Palette (Token Warna)

#### A. Kanvas, Permukaan & Tipografi
| Token | Hex | Kegunaan di Streamlit UI | Referensi Asal |
| :--- | :--- | :--- | :--- |
| `bg-canvas` | `#F8FAF9` | Latar belakang utama aplikasi (off-white bernuansa mint lembut) | `design-2`, `design-3` |
| `bg-surface` | `#FFFFFF` | Permukaan kartu (*card*), tabel, container grafik | `design-1`, `design-2`, `design-3` |
| `bg-subtle` | `#F2F6F1` | Latar sidebar, *icon well*, dan *pill tag* netral | `design-1` |
| `border-hairline` | `#E8ECEF` | Garis tepi kartu (`1px solid #E8ECEF`) | `design-2` |
| `text-primary` | `#111827` | Judul halaman, angka KPI utama | `design-2`, `design-3` |
| `text-secondary` | `#4B5563` | Deskripsi menu, label metrik | `design-2`, `design-3` |
| `text-muted` | `#9CA3AF` | Sub-label, caption hari/slot, garis grid grafik | `design-2` |

#### B. Warna Brand & Aksi Utama
| Token | Hex | Kegunaan di Streamlit UI | Referensi Asal |
| :--- | :--- | :--- | :--- |
| `brand-emerald` | `#20B46A` | Tombol aksi utama, tab/nav aktif, status sehat (`Selamat`) | `design-2` |
| `brand-forest` | `#1B5E3A` | Hero banner header, penekanan ringkasan bulan | `design-1` |
| `brand-teal` | `#1F9EA8` | Seri grafik sekunder (`saldo`), highlight netral | `design-1`, `design-2` |
| `accent-sky` | `#38B6FF` | Aksen tombol `+` / info protein / badge simulasi | `design-3` |

#### C. Warna Semantik Tier & Status RL
| Status / Tier RL | Warna Utama | Latar Lembut (*Soft Pill*) | Makna di Aplikasi |
| :--- | :--- | :--- | :--- |
| **Tier 0 — Mode Darurat** | `#F59E0B` / `#F6B87E` | `#FEF3C7` | Hemat ekstrem, `health_delta` negatif (`-5` s.d. `-3`) |
| **Tier 1 — Mode Warteg** | `#20B46A` | `#DCFCE7` | Seimbang & terjangkau, `health_delta` positif (`+1` s.d. `+5`) |
| **Tier 2 — Mode Sehat / Sultan** | `#1B5E3A` / `#5C54E8` | `#E6F4EA` / `#EEF2FF` | Tinggi protein & skor gizi (`+5` s.d. `+8`), biaya tinggi |
| **Waspada Gizi (`< 50`) / Puasa / `Sakit`** | `#F75583` / `#F43F5E` | `#FFE4E6` | Penalti `gizi < gizi_aman`, `skipped=True`, atau `gizi <= 0` |
| **Kalori / Energi** | `#9CE65A` | `#F0FDF4` | Indikator energi harian (*ring gauge* di kartu gizi) |

---

### Tipografi, Bentuk & Aturan Layout
- **Font Family:** `Plus Jakarta Sans` atau `Inter` (dimuat via CSS di `src/ui/styles.py`, fallback `sans-serif`), dengan `font-variant-numeric: tabular-nums;` agar nominal `Rp` dan skor gizi sejajar rapi saat step berubah.
- **Border Radius & Elevation:**
  - Kartu utama & container: `border-radius: 16px`, `border: 1px solid #E8ECEF`, bayangan lembut `box-shadow: 0 4px 16px rgba(17, 24, 39, 0.04)`.
  - Tombol utama, badge tier, dan tag nutrisi: *pill-shaped* (`border-radius: 9999px`).
- **Pemetaan Komponen Referensi ke Streamlit:**
  - **Greeting Hero Card (`design-1`):** Banner `#1B5E3A` di atas *Live Simulator* menampilkan *Hari ke-X / 30*, status *Pace Budget*, dan ringkasan target bulan.
  - **Todays Meals 3-Slot Row (`design-3`):** 3 kartu sejajar (`Pagi`, `Siang`, `Malam`) yang terisi otomatis saat agen melangkah dalam 1 hari.
  - **2x2 / 4-Column Bento KPI Strip (`design-2`):** Kartu ringkas untuk `Sisa Saldo`, `Skor Gizi`, `Total Puasa`, dan `Streak Darurat`.
  - **Macro Pill Chips & Radial Gauge (`design-3`):** Chip bulat untuk `Calories`, `Protein`, `Fat`, `Carbohydrate`, `Price (Rp)` + Plotly *donut/radial gauge* untuk `Skor Gizi` (garis aman di `50`).
  - **Rounded Bar & Trajectory Chart (`design-2`):** Grafik Plotly dengan latar transparan (`paper_bgcolor="rgba(0,0,0,0)"`), sudut bar membulat (*rounded corners* / styling bersih), dan warna konsisten per tier.

### Konfigurasi Tema Streamlit (`.streamlit/config.toml`)
```toml
[theme]
base = "light"
primaryColor = "#20B46A"
backgroundColor = "#F8FAF9"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#111827"
font = "sans serif"
```

---

## 3. Tech Stack

### Core Frontend & Visualization
| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Web Framework** | `streamlit` | Multi-page / tabbed UI, `st.session_state` episode controller, caching (`@st.cache_resource`, `@st.cache_data`) |
| **Interactive Charts** | `plotly` | Dual-axis trajectory charts (`saldo` vs `skor_gizi`), tier usage donuts/bars, benchmark comparisons |
| **Data Manipulation** | `pandas`, `numpy` | Catalog filtering, episode step-log DataFrames, metric aggregation |

### Backend / RL Integration (from `origin/Ezra`)
| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **RL Environment** | `gymnasium` (`SurviveAkhirBulanEnv`) | 90-step monthly simulation, `EnvConfig`, `MenuCatalog`, `action_masks()` |
| **Primary RL Agent** | `sb3-contrib` (`MaskablePPO`), `stable-baselines3`, `torch` | Inference from `ppo_seed*.zip` with safe action masking |
| **Fallback RL Agent** | `numpy` (`Discretizer` + Q-table `.npy`) | Lightweight tabular Monte-Carlo inference (`qtable_mc_seed*.npy`) without PyTorch overhead |

> **Deployment Note:** If deploying to Streamlit Community Cloud with limited RAM/CPU, `torch` CPU wheel (`--index-url https://download.pytorch.org/whl/cpu`) or a graceful fallback to `MonteCarlo` (`.npy`) + `rule_pace_gizi` ensures the app remains runnable even if `MaskablePPO` weights or `torch` are unavailable.

---

## 4. Recommended Folder Tree

Aligning the existing `main` repository skeleton (`data/`, `models/`, `notebooks/`, `src/`) with `origin/Ezra` and `origin/sandi`:

```text
Tugas-Besar-ML/
├── README.md
├── LOG.md
├── requirements.txt                  # Unified deps (RL + streamlit + plotly)
│
├── .streamlit/
│   └── config.toml                   # Fresh Nutri-Bento light theme tokens
│
├── assets/
│   ├── referensi-design-1.png
│   ├── referensi-design-2.png
│   └── referensi-design-3.png
│
├── md/
│   └── plan-fe-streamlit.md          # This frontend architecture plan
│
├── data/
│   ├── raw_dataset.csv               # Original Kaggle TKPI dataset
│   └── menu_catalog_clean.csv        # Synced 331-menu catalog from origin/sandi
│
├── models/                           # Trained artifacts from train_baseline.py
│   ├── README-models.md
│   ├── ppo_seed0.zip                 # MaskablePPO weights (primary)
│   ├── qtable_mc_seed0.npy           # Tabular Monte-Carlo Q-table (fallback)
│   ├── results.json                  # Offline evaluation summary (RL vs 5 baselines)
│   └── demo_episode.txt              # Optional reference rollout log
│
├── notebooks/
│   ├── 01_eda_dan_katalog_menu.ipynb
│   ├── eda_katalog_menu_kos.png
│   └── README-eda_katalog_menu_kos.md
│
└── src/
    ├── README-src.md
    ├── env.py                        # Merged from origin/Ezra (default catalog -> data/menu_catalog_clean.csv)
    ├── train.py                      # Merged from origin/Ezra (train_baseline.py)
    ├── app.py                        # Streamlit entry point & page router / layout
    │
    ├── backend/                      # Thin adapter layer between Streamlit UI and RL env/models
    │   ├── __init__.py
    │   ├── inference.py              # Cached loaders & unified predict_action() for PPO / MC / Heuristic
    │   └── simulator.py              # Episode state manager, step runner, history DataFrame builder
    │
    └── ui/                           # Modular Streamlit view components
        ├── __init__.py
        ├── styles.py                 # Custom CSS (Fresh Nutri-Bento cards, pill tags, hero banner, typography)
        ├── sidebar.py                # Simulation config controls (budget, gizi, policy, events, seed)
        ├── simulator_view.py         # Live simulation, 3-slot daily meal cards, manual play, Bento KPIs
        ├── analytics_view.py         # Saldo & Gizi trajectory charts, tier breakdown, step log table
        ├── benchmark_view.py         # RL vs Baseline comparison from results.json
        └── catalog_view.py           # Interactive Menu Catalog explorer (search & tier filter)
```

---

## 5. Architecture & Data Flow

### Design Principles
1. **Strict Separation of Concerns:** `src/app.py` and `src/ui/*` never import `torch` or `sb3_contrib` directly, and never re-implement reward/nutrition math. All simulation physics stay inside `SurviveAkhirBulanEnv` (`src/env.py`).
2. **Zero-Reload Performance:**
   - `@st.cache_resource` loads `MaskablePPO.load(...)` and `np.load(...)` Q-tables once per server process.
   - `@st.cache_data` loads `data/menu_catalog_clean.csv` and `models/results.json`.
3. **Deterministic & Reproducible State (`st.session_state`):**
   - Store the active `SurviveAkhirBulanEnv` instance, current `obs`, `done` flag, `step_history: list[dict]`, and `last_info` inside `st.session_state` so Streamlit button clicks (*Next Meal*, *Next Day*, *Run Full Month*, *Reset*) step cleanly without resetting the episode.

### Data Flow Diagram

```text
[Sidebar Config] (budget, gizi_awal, policy, enable_events, seed)
       │
       ▼
[simulator.py] ──reset()──▶ [SurviveAkhirBulanEnv (env.py)]
       │                            │
       │◀── obs (Box 10), info ─────┘
       │
       ▼ (AI Mode)                        ▼ (Manual Mode)
[inference.py]                      [ui/simulator_view.py]
 - safe_action_masks(env)            - 3 Tier Buttons (disabled via action_masks())
 - MaskablePPO / MC / Heuristic
       │                                  │
       └──────────────┬───────────────────┘
                      ▼ action ∈ {0, 1, 2}
             env.step(action)
                      │
                      ▼
       info dict + reward + terminated
       (day, slot, menu_id, name, calories, proteins, price, health_delta, saldo, gizi, end_reason)
                      │
                      ▼
        Append to st.session_state["history"]
                      │
                      ▼
      Render KPI Cards + Menu Card + Plotly Charts
```

### Key Backend Contract (`src/backend/inference.py`)
Every policy exposes the same signature so the UI stays policy-agnostic:

```python
def predict_action(policy_type: str, env: SurviveAkhirBulanEnv, obs: np.ndarray) -> int:
    ...
```

- **`"ppo"` (`MaskablePPO`):** Uses `safe_action_masks(env)` (returns `[True, False, False]` if all tiers exceed `saldo`) and calls `model.predict(obs, action_masks=mask, deterministic=True)`.
- **`"mc"` (Tabular Monte-Carlo):** Discretizes `(obs[1]*100, obs[4], obs[2])` via `Discretizer` (520 states) and picks `argmax` over `valid_actions(env)`.
- **`"rule"` (`rule_pace_gizi`):** Heuristic using `gizi = obs[1] * 100` and `pace = obs[4]`.
- **`"always_0"` / `"always_1"` / `"always_2"`:** Baseline comparison policies.
- **`"manual"`:** Action comes from user button clicks in `simulator_view.py`, with unaffordable tiers flagged/disabled using `env.action_masks()`.

---

## 6. UI Layout & Feature Specification

### Sidebar (`src/ui/sidebar.py`)
- **Policy Selector:** `MaskablePPO (RL)`, `MonteCarlo (RL)`, `Rule Pace-Gizi (Heuristic)`, `Always Darurat / Warteg / Sultan`, `Manual Play (User)`.
- **Initial Parameters:**
  - `Budget Awal (Rp)`: Slider `500_000` – `2_500_000` (step `50_000`, default `1_300_000`).
  - `Gizi Awal`: Slider `30` – `100` (default `70`).
  - `Random Seed`: Number input (default `10000`, matching `EVAL_SEED0`).
- **Environment Toggles:**
  - `Enable Random Events` (`enable_events`: mid-month allowance *kiriman* & *pengeluaran mendadak*).
  - `Exclude Raw Ingredients` (`exclude_name_pattern` regex filter, if using older catalog).
- **Reset / New Simulation** button.

### Main Area (4 Tabs)
1. **Tab 1 — Live Simulator (`simulator_view.py`)**
   - **Top KPI Strip (`st.columns(4)`):**
     - `Hari / Makan`: e.g., `Hari 12 / 30 — Siang (Step 35/90)`
     - `Sisa Saldo`: `Rp xxx.xxx` (delta vs previous step)
     - `Skor Gizi`: `xx / 100` with safety indicator (`>= 50 Aman` vs `< 50 Waspada` vs `0 Sakit`)
     - `Total Puasa / Streak Darurat`
   - **Controls:**
     - In **AI Mode**: `Next Meal (+1 Step)`, `Next Day (+3 Steps)`, `Simulate Full Month (Until End)`.
     - In **Manual Mode**: 3 Action Cards/Buttons (`Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`) showing estimated price range & disabled/warned state when `action_masks()[t] == False`.
   - **Current Meal Recommendation Card:** Displays `name`, `tier_name`, `estimated_price_idr`, `calories`, `proteins`, `health_delta`, and alert banners if downgraded (`tier_used < tier_requested`) or forced to skip (`skipped == True`).
   - **Live Dual Chart:** Running `saldo` (IDR) and `skor_gizi` (0–100, with dashed threshold line at `gizi_aman = 50`).

2. **Tab 2 — Monthly Analytics & Log (`analytics_view.py`)**
   - **End-of-Month Summary Banner:** `SELAMAT` (survived 30 days) or `SAKIT` (`gizi <= 0`).
   - **Tier Distribution Chart:** Breakdown of meals eaten across `Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`, and `Puasa`.
   - **Daily Spending & Nutrition Delta Chart:** Daily stacked/bar chart of food expenditure vs nutrition gain/loss.
   - **Full 90-Step Meal Log (`st.dataframe`):** Filterable table of every meal taken (`day`, `slot`, `tier_used`, `name`, `price`, `calories`, `proteins`, `health_delta`, `saldo`, `gizi`) + CSV download button.

3. **Tab 3 — RL vs Baseline Benchmark (`benchmark_view.py`)**
   - Reads `models/results.json` produced by `train_baseline.py`.
   - Comparison table & grouped bar charts comparing `MaskablePPO` / `MonteCarlo` against `random`, `always_0`, `always_1`, `always_2`, and `rule_pace_gizi` across:
     - `survive` (%)
     - `return`
     - `gizi_akhir`
     - `sisa_uang` (IDR)
     - `puasa` count & tier proportions (`pakai_t0`, `pakai_t1`, `pakai_t2`).

4. **Tab 4 — Menu Catalog Explorer (`catalog_view.py`)**
   - Interactive explorer for `data/menu_catalog_clean.csv`.
   - Search by menu name, filter by `tier_id`, price slider, and minimum protein.
   - Displays summary statistics per tier (count, average price, average calories, average protein).

---

## 7. Phased Implementation Roadmap (Fase-Fase Pengembangan)

### Phase 1: Repository Sync & Dependency Alignment (Prerequisites)
- [ ] Merge `origin/sandi`'s updated 331-row `menu_catalog_clean.csv` (12 columns, including `paired_with_rice`) into `data/menu_catalog_clean.csv`.
- [ ] Merge `origin/Ezra`'s `env.py` and `train_baseline.py` into `src/env.py` and `src/train.py`, updating default `catalog_path` to `data/menu_catalog_clean.csv`.
- [ ] Generate/commit baseline trained artifacts into `models/` (`ppo_seed0.zip`, `qtable_mc_seed0.npy`, `results.json`).
- [ ] Create root `requirements.txt` combining RL packages (`numpy`, `pandas`, `gymnasium`, `torch`, `stable-baselines3`, `sb3-contrib`) with frontend packages (`streamlit`, `plotly`).
- [ ] Add `.streamlit/config.toml` and `src/ui/styles.py` with the **Fresh Nutri-Bento** color palette and card tokens.

### Phase 2: Backend Adapter & State Engine (`src/backend/`)
- [ ] Implement `src/backend/inference.py` with `@st.cache_resource` loaders for `MaskablePPO` and Monte-Carlo Q-table, reusing `Discretizer` and `safe_action_masks` logic.
- [ ] Implement `src/backend/simulator.py` to initialize `SurviveAkhirBulanEnv` with user overrides (`options={"budget": ..., "gizi_awal": ...}`), step 1/3/N steps, and record structured step history for Pandas/Plotly.
- [ ] Verify edge cases: `saldo == 0` (forced fasting / `skipped=True`), `gizi <= 0` early termination (`"sakit"`), missing `ppo_seed0.zip` graceful fallback.

### Phase 3: Core Streamlit App & Interactive Simulator (`src/app.py`, `src/ui/sidebar.py`, `src/ui/simulator_view.py`)
- [ ] Build `src/app.py` with wide page config, header, and tab navigation.
- [ ] Build `src/ui/sidebar.py` and wire `st.session_state` reset/re-init behavior.
- [ ] Build `src/ui/simulator_view.py` with the forest-green hero status card, 3-slot daily meal cards (`Pagi / Siang / Malam`), radial nutrition gauge, macro pill chips, and both **AI Auto-Pilot** + **Manual Play** (`action_masks()`).

### Phase 4: Analytics, Benchmark & Catalog Views (`src/ui/analytics_view.py`, `benchmark_view.py`, `catalog_view.py`)
- [ ] Implement Plotly dual-axis `Saldo vs Skor Gizi` chart with `gizi_aman = 50` reference line and tier color markers matching the Fresh Nutri-Bento palette.
- [ ] Implement `benchmark_view.py` consuming `models/results.json` (and handling missing `results.json` gracefully with instructions to run `train.py`).
- [ ] Implement `catalog_view.py` for browsing `data/menu_catalog_clean.csv` with tier pill badges.

### Phase 5: Polish, Testing & Deployment Readiness
- [ ] Test local execution via `streamlit run src/app.py` on Windows `.venv` across all policies (`MaskablePPO`, `MonteCarlo`, `rule_pace_gizi`, `Manual`).
- [ ] Verify latency (ensure model caching works and full-month auto-simulation runs in < 1 second).
- [ ] Update root `README.md` with setup & `streamlit run src/app.py` launch instructions for final project submission.
