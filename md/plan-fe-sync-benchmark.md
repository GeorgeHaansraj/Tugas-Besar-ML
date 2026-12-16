# Rencana Sinkronisasi Frontend dan Peningkatan Benchmark RL (Prioritas 1 & 2)

**Peran:** Frontend Developer (`Andryano`)  
**Cakupan:** Prioritas 1 (Sinkronisasi backend adapter & model Eksperimen 1 sampai 3) dan Prioritas 2 (Upgrade Tab 3 Benchmark RL vs Baseline)  
**Target Selesai:** 16 Desember 2026 (tenggat laporan PDF dan video demo pada `ML_Project_Todo.md`)  
**Basis Kode:** `origin/main` (`6f4e852`), `ML_Project_Todo.md`, `md/eksperimen.md`, `md/plan-fe-streamlit.md`

---

## 1. Kondisi Awal dan Masalah yang Harus Diselesaikan

Setelah branch `andryano` melakukan fast-forward ke `origin/main` (`6f4e852`), ditemukan lima kesenjangan teknis antara kode frontend di `src/` dengan pembaruan backend dan model tim di root repositori:

1. **Sumber kebenaran modul RL berpindah ke root dan belum sinkron:**
   - Git pada `origin/main` melacak `env.py` dan `train_baseline.py` di root repositori, sedangkan `src/env.py` dan `src/train.py` berstatus *untracked* (sisa salinan lokal sebelum PR #1).
   - `env.py` di root sudah memuat penalti beruntun pada `step()` (commit `36a32e1`: `if not skipped and tier_used == 0 and self.streak_darurat >= 2: reward -= 0.05`). Salinan lokal `src/env.py` belum memuat aturan ini.
   - `train_baseline.py` di root mengubah arsitektur `MaskablePPO` dari `net_arch=[64, 64]` menjadi `net_arch=[64]` (`1939586`), menambahkan `--ent-coef` (`4fdd11f`), serta **menghapus `RAW_PATTERN` dan `--exclude-raw`** (`96bc680`) karena `data/menu_catalog_clean.csv` v4 (331 menu, 12 kolom) sudah bersih.
2. **Risiko `ImportError` pada clone bersih `origin/main`:**
   - `src/backend/simulator.py` baris 25 dan 33 masih mengimpor `RAW_PATTERN` dari `src.train` / `train`. Pada clone bersih tanpa file *untracked* `src/train.py`, aplikasi Streamlit langsung gagal saat impor.
   - `src/backend/inference.py` baris 17 sampai 21 hanya mencoba mengimpor `src.env`/`env` dan `src.train`/`train`, belum merujuk ke `train_baseline.py` dan belum memastikan root repositori (`REPO_ROOT`) masuk ke `sys.path`.
3. **Model terlatih terbaru di `models/*/` belum terhubung ke frontend:**
   - Di root `models/` hanya ada file *untracked* lama (`ppo_seed0..2.zip` ukuran 150 KB dengan `net_arch=[64, 64]`, serta `results.json` pra-eksperimen). Tidak ada `qtable_mc_seed0.npy` di root `models/`.
   - Sebaliknya, `origin/main` sudah melacak **13 folder eksperimen resmi** dari Eksperimen 1 sampai 3 (`md/eksperimen.md`):
     - 8 folder `MaskablePPO` (`net_arch=[64]`, ukuran 46 KB/seed): `ppo-eventsOff`, `ppo-eventsOn`, `ppo-pinaltyStreak-eventsOff`, `ppo-pinaltyStreak-eventsOn`, `ppo-entCoef0.002-eventsOff`, `ppo-entCoef0.002-eventsOn`, `ppo-entCoef0.002-pinaltyStreak-eventsOff`, `ppo-entCoef0.002-pinaltyStreak-eventsOn` (2 folder terakhir juga menyimpan `demo_episode.txt`).
     - 4 folder `MonteCarlo` (Q-table `520 x 3`, ukuran 12,6 KB/seed): `mc-eventsOff`, `mc-eventsOn`, `mc-pinaltyStreak-eventsOff`, `mc-pinaltyStreak-eventsOn`.
     - 1 folder pembanding lama (`net_arch=[64, 64]`): `deep-ppo-eventsOff`.
   - Karena `src/backend/inference.py` hanya memeriksa root `models/`, opsi **Monte-Carlo Tabular** di sidebar selalu jatuh ke fallback `Rule Pace-Gizi`, dan **MaskablePPO** masih memuat bobot lama 150 KB.
4. **Tab 3 (`src/ui/benchmark_view.py`) belum membaca 13 hasil eksperimen:**
   - `benchmark_view.py` hanya membaca satu file `models/results.json`. Pengguna atau penguji tidak bisa melihat perbandingan Eksperimen 1 sampai 3 (`eventsOff` vs `eventsOn`, `PPO [64]` vs `Deep PPO [64, 64]` vs `MonteCarlo`, pengaruh `ent_coef=0.002`, dan pengaruh `pinaltyStreak`) atau membuka `demo_episode.txt`.
5. **Satu test E2E gagal pada pemeriksaan latensi:**
   - Hasil uji awal `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`: **23 lulus, 1 gagal**.
   - Kegagalan terjadi pada `tests/test_app_e2e.py:89` (`test_all_policies_and_2x_3x_modes`): rollout PPO 90 langkah memakan `1.445s` melawan batas `< 0.5s` saat memakai bobot lama `[64, 64]`.

---

## 2. Referensi Data Eksperimen Resmi (`origin/main`)

Seluruh nilai di bawah berasal dari masing-masing `models/<eksperimen>/results.json` (evaluasi `300` episode pada `EVAL_SEED0 = 10_000+`, rata-rata dari `3` seed):

| Folder Eksperimen | Algo & Arsitektur | Events | Penalty Streak | `ent_coef` | Survive RL | Return RL | Gizi Akhir RL | Sisa Uang RL | Best Seed (Return) | Ada `demo_episode.txt` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ppo-eventsOff` | PPO `[64]` | Off | Tidak | `0.01` | `99.8%` | `14.70` | `80.1` | `Rp65.749` | Seed `2` (`14.87`) | Tidak |
| `ppo-pinaltyStreak-eventsOff` | PPO `[64]` | Off | Ya | `0.01` | `99.9%` | `14.71` | `80.1` | `Rp69.604` | Seed `2` (`14.84`) | Tidak |
| `ppo-entCoef0.002-eventsOff` | PPO `[64]` | Off | Tidak | `0.002` | `99.8%` | `14.54` | `79.6` | `Rp65.824` | Seed `1` (`14.68`) | Tidak |
| `ppo-entCoef0.002-pinaltyStreak-eventsOff` | PPO `[64]` | Off | Ya | `0.002` | `99.9%` | `14.54` | `80.3` | `Rp61.740` | Seed `1` (`14.58`) | Tidak |
| `deep-ppo-eventsOff` | PPO `[64, 64]` | Off | Tidak | `0.01` (`None` di JSON) | `100.0%` | `14.42` | `81.5` | `Rp5.650` | Seed `1` (`14.79`) | Tidak |
| `mc-eventsOff` | MonteCarlo | Off | Tidak | - | `94.8%` | `12.79` | `76.6` | `Rp6.691` | Seed `1` (`13.81`) | Tidak |
| `mc-pinaltyStreak-eventsOff` | MonteCarlo | Off | Ya | - | `85.3%` | `8.87` | `70.5` | `Rp8.001` | Seed `2` (`11.62`) | Tidak |
| `ppo-eventsOn` | PPO `[64]` | On | Tidak | `0.01` | `99.7%` | `17.16` | `94.0` | `Rp204.171` | Seed `1` (`17.31`) | Tidak |
| `ppo-pinaltyStreak-eventsOn` | PPO `[64]` | On | Ya | `0.01` | `99.7%` | `17.06` | `93.6` | `Rp185.274` | Seed `2` (`17.14`) | Tidak |
| `ppo-entCoef0.002-eventsOn` | PPO `[64]` | On | Tidak | `0.002` | `99.6%` | `17.12` | `93.9` | `Rp197.996` | Seed `2` (`17.19`) | Ya |
| `ppo-entCoef0.002-pinaltyStreak-eventsOn` | PPO `[64]` | On | Ya | `0.002` | `99.7%` | `17.14` | `93.9` | `Rp201.381` | Seed `0` (`17.30`) | Ya |
| `mc-eventsOn` | MonteCarlo | On | Tidak | - | `95.4%` | `14.35` | `84.4` | `Rp117.804` | Seed `1` (`16.05`) | Tidak |
| `mc-pinaltyStreak-eventsOn` | MonteCarlo | On | Ya | - | `96.7%` | `14.66` | `87.7` | `Rp75.436` | Seed `0` (`15.29`) | Tidak |

Pembanding `rule_pace_gizi`:
- Pada `events=Off`: `return 14.87` (tanpa penalty streak) / `14.76` (dengan penalty streak), `survive 99.7%`, `gizi 81.8`, `sisa Rp2.330`.
- Pada `events=On`: `return 17.40` (tanpa penalty streak) / `17.20` (dengan penalty streak), `survive 100.0%`, `gizi 95.9`, `sisa Rp58.796`.

Implikasi bagi UI dan pemilihan model default:
- Model `ppo-pinaltyStreak-eventsOff` (dengan `env.py` saat ini yang mengaktifkan penalty streak) sangat dekat dengan `rule_pace_gizi` (`14.71` vs `14.76`), unggul pada `survive` (`99.9%` vs `99.7%`), dan paling hemat puasa (`0.22` vs `0.41`).
- Model `ppo-entCoef0.002-pinaltyStreak-eventsOn` (best seed `0`: `return 17.30`, `survive 100%`) lebih tinggi dari `rule_pace_gizi` (`17.20`) pada lingkungan `events=On` dengan penalty streak!

---

## 3. Aturan Desain dan Batasan Teknis Wajib

Seluruh perubahan kode pada Fase 1 sampai Fase 5 wajib memenuhi batasan yang sudah dijaga oleh suite `tests/`:

1. **Pemisahan lapisan (`tests/test_ui_styles.py:95-110`):** `src/app.py` dan seluruh file di `src/ui/*.py` **dilarang** mengandung string `import torch`, `from torch`, `sb3_contrib`, `stable_baselines3`, `use_container_width`, `#000000`, `Kamu gagal`, atau `Boros!`.
2. **Atribut lebar komponen Streamlit:** Seluruh `st.button`, `st.plotly_chart`, `st.dataframe`, dan `st.download_button` menggunakan `width="stretch"`, bukan `use_container_width`.
3. **Palet dan aksesibilitas:** Pakai token `PALETTE`, `TIER_STYLES`, `STATUS_TONES`, dan `fmt_idr()` dari `src/ui/styles.py`, jaga kontras teks `>= 4.5:1` (WCAG 2.2 AA), gunakan kelas `.tabular-nums` untuk angka, serta hindari HTML `div` terpecah pada wrapper container.
4. **Impor ganda yang aman:** Pertahankan pola `try: from src.... except ImportError: from ...` di `src/backend/*.py` dan `src/ui/*.py` agar jalan baik via `streamlit run src/app.py` maupun `python -m unittest`.
5. **Kompatibilitas tanda tangan fungsi lama:** Semua tanda tangan publik eksisting (`SimulationConfig`, `create_simulation`, `predict_action`, `predict_action_with_meta`, `get_policy_availability`, `load_benchmark_results`, `render_benchmark_view`) tetap menerima argumen default lama agar unit test yang ada tidak rusak.

---

## 4. Rencana Implementasi Fase per Fase

### Fase 1: Sinkronisasi Modul Environment & Train (`src/backend/`)

**Tujuan:** Membuat frontend memakai `env.py` dan `train_baseline.py` yang dilacak di root `origin/main` secara otomatis pada clone bersih maupun working tree lokal, tanpa ketergantungan pada file *untracked* `src/env.py`, `src/train.py`, atau simbol `RAW_PATTERN` yang sudah dihapus.

#### 1.1 Buat modul utilitas impor internal `src/backend/_env_compat.py` (atau helper di `inference.py`)
Tambahkan fungsi `ensure_repo_root_on_path()` yang memasukkan `REPO_ROOT = Path(__file__).resolve().parents[2]` ke indeks awal `sys.path` bila belum ada.
- **Alasan:** Saat menjalankan `streamlit run src/app.py` tanpa `PYTHONPATH=.`, Python hanya menambahkan direktori `src/` ke `sys.path`, bukan root repositori. Menyisipkan `REPO_ROOT` membuat `import env` dan `import train_baseline` berhasil di semua cara eksekusi, sekaligus memastikan `from env import ...` di dalam `train_baseline.py` baris 38 menemukan `env.py` di root.

#### 1.2 Perbarui urutan impor di `src/backend/inference.py` (baris 16 sampai 22)
Ubah blok impor menjadi:
```python
ensure_repo_root_on_path()
try:
    from env import SurviveAkhirBulanEnv
    from train_baseline import Discretizer, safe_action_masks, valid_actions
except ImportError:
    from src.env import SurviveAkhirBulanEnv
    from src.train import Discretizer, safe_action_masks, valid_actions
```
- **Dampak:** Root `env.py` (dengan penalti `streak_darurat >= 2`) dan `train_baseline.py` menjadi prioritas pertama, sedangkan `src.env` / `src.train` hanya menjadi cadangan.

#### 1.3 Perbarui impor dan `RAW_PATTERN` di `src/backend/simulator.py` (baris 18 sampai 36)
1. Impor `EnvConfig` dan `SurviveAkhirBulanEnv` dari `env` (prioritas root) dengan fallback `src.env`.
2. Impor `EVAL_SEED0` dari `train_baseline` (prioritas root) dengan fallback `src.train`.
3. **Hapus impor `RAW_PATTERN` dari `train`/`train_baseline`.** Definisikan `RAW_PATTERN = r"segar|mentah|bungkil|minyak|lemak|tepung"` langsung sebagai konstanta di `src/backend/simulator.py`.
   - **Alasan:** `train_baseline.py` sengaja menghapus `RAW_PATTERN` pada commit `96bc680` karena katalog v4 sudah bersih. Mendefinisikannya secara lokal menjaga fitur opsional `exclude_raw` pada `SimulationConfig` dan `load_catalog_df(exclude_raw=...)` tetap jalan tanpa mematahkan impor dari `train_baseline.py`.

#### 1.4 Kriteria Selesai Fase 1
- Menghapus/menyembunyikan sementara `src/env.py` dan `src/train.py` tidak menimbulkan `ImportError` saat mengimpor `src.backend` atau menjalankan `src/app.py`.
- Simulasi 3 kali berturut-turut Tier 0 dengan `env` yang dibuat oleh `create_simulation()` mencatat penalti reward `-0.05` ekstra pada langkah ke-3 (membuktikan root `env.py` aktif).

---

### Fase 2: Registri Eksperimen & Resolusi Model Eksperimen 1 sampai 3 (`src/backend/`)

**Tujuan:** Menghubungkan 13 folder eksperimen di `models/*/` ke adapter inferensi (`inference.py`) dan pengelola simulasi (`simulator.py`), sehingga baik `MaskablePPO [64]` maupun `MonteCarlo` memakai artefak terlatih resmi, bisa memilih varian eksperimen dan seed, serta mendukung ensemble voting opsional.

#### 2.1 Definisikan metadata eksperimen dan scanner ter-cache di `src/backend/inference.py`
Tambahkan konstanta dan fungsi baru berikut:
1. **`EXPERIMENT_PRESETS: dict[str, dict]`** berisi pemetaan deskriptif untuk 13 folder resmi di `models/` (agar label di UI ringkas, konsisten, dan tidak bergantung pada parsing string nama folder yang rapuh). Setiap entri memuat:
   - `label`: nama ramah pengguna (mis. `"PPO [64] • Streak Penalty • Events On (ent=0.002)"`).
   - `algo`: `"ppo"` atau `"mc"`.
   - `net_arch`: `"[64]"`, `"[64, 64]"`, atau `"Tabular (520 state)"`.
   - `events`: `bool`.
   - `penalty_streak`: `bool`.
   - `ent_coef`: `float | None` (`0.01`, `0.002`, atau `None`).
   - `recommended_for_app`: `bool` (penanda kandidat utama produksi).
2. **`discover_experiments(models_dir: Path | None = None) -> list[dict]`** (atau `@st.cache_data`):
   - Memindai subdirektori di `models/` secara terurut.
   - Membaca `results.json` jika ada (dengan penjagaan `OSError` dan `json.JSONDecodeError`).
   - Menghitung `best_seed` dari indeks `rl_per_seed` dengan nilai `return` tertinggi (fallback ke `0`).
   - Mendeteksi berkas seed yang benar-benar ada di disk: `ppo_seed0..2.zip` atau `qtable_mc_seed0..2.npy`.
   - Mendeteksi keberadaan `demo_episode.txt`.
   - Menormalkan `ent_coef`: jika `args.get("ent_coef")` tidak ada (seperti di `deep-ppo-eventsOff/results.json`), tampilkan default `"0.01 (default lama)"` / `None` dengan aman tanpa `KeyError`.
3. **Pilihan default otomatis (`DEFAULT_EXPERIMENT_MAP`)**:
   - `("ppo", False)` -> `"ppo-pinaltyStreak-eventsOff"` (paling selaras dengan `env.py` terkini yang memiliki penalti streak, `survive 99.9%`, best seed `2` return `14.84`). Fallback berurutan: `"ppo-eventsOff"`, lalu root `DEFAULT_MODEL_CANDIDATES`.
   - `("ppo", True)` -> `"ppo-entCoef0.002-pinaltyStreak-eventsOn"` (best seed `0` return `17.30` mengalahkan `rule_pace_gizi` `17.20`, punya `demo_episode.txt`). Fallback: `"ppo-eventsOn"`, lalu `"ppo-pinaltyStreak-eventsOn"`.
   - `("mc", False)` -> `"mc-eventsOff"` (best seed `1` return `13.81`, `survive 96.3%`, unggul jauh di atas `mc-pinaltyStreak-eventsOff` yang `85.3%`). Fallback: `"mc-pinaltyStreak-eventsOff"`.
   - `("mc", True)` -> `"mc-eventsOn"` (best seed `1` return `16.05`) atau `"mc-pinaltyStreak-eventsOn"` (mean `survive 96.7%`, best seed `0` return `15.29`).

#### 2.2 Perbarui `resolve_model_artifact()` dan `get_policy_availability()` di `src/backend/inference.py`
1. Ubah `resolve_model_artifact(...)` menerima parameter opsional:
   - `policy_type: str` (`"ppo"` / `"mc"`)
   - `experiment_id: str = "auto"`
   - `seed_choice: str | int = "best"` (`"best"`, `0`, `1`, `2`, atau `"ensemble"` khusus PPO)
   - `enable_events: bool = False`
   - `explicit_path: str | Path | None = None`
2. Aturan resolusi:
   - Jika `explicit_path` diberikan (dipakai oleh unit test atau override manual), pakai jalur eksplisit itu saja (jangan diam-diam mengganti ke folder eksperimen lain bila path eksplisit sengaja dites tidak ada).
   - Jika `experiment_id == "auto"`, pilih folder dari `DEFAULT_EXPERIMENT_MAP[(policy_type, enable_events)]`.
   - Jika `seed_choice == "best"`, baca `best_seed` dari `results.json` eksperimen tersebut dan muat `ppo_seed{best_seed}.zip` atau `qtable_mc_seed{best_seed}.npy`.
   - Jika `seed_choice == "ensemble"` untuk `"ppo"` dan minimal 2 seed `.zip` tersedia di folder eksperimen tersebut: muat `ppo_seed0..2.zip` (masing-masing ter-cache oleh `load_ppo_model`), ambil aksi deterministik tiap model dengan `safe_action_masks(env)`, lalu pilih aksi **Majority Voting** dengan tie-breaker dari seed bernilai `return` tertinggi di `rl_per_seed` (mendukung langsung Eksperimen 4 pada `md/eksperimen.md` baris 116 sampai 124).
3. Perbarui `get_policy_availability(...)`:
   - Terima parameter opsional `experiment_id: str = "auto"`, `mc_experiment_id: str = "auto"`, `seed_choice: str | int = "best"`, `enable_events: bool = False` (tetap bisa dipanggil tanpa argumen seperti `get_policy_availability()` di `tests/test_backend_adapters.py:44`).
   - Kembalikan informasi tambahan `experiment_id`, `seed_used`, dan `net_arch` di dalam dict status `"ppo"` dan `"mc"`.
   - Pastikan ketika file di `models/ppo-*/ppo_seed*.zip` dan `models/mc-*/qtable_mc_seed*.npy` ada, baik `avail["ppo"]["available"]` maupun `avail["mc"]["available"]` bernilai **`True`**.

#### 2.3 Perbarui `predict_action_with_meta()` dan `predict_action()` di `src/backend/inference.py`
- Tambahkan parameter opsional `experiment_id: str = "auto"`, `seed_choice: str | int = "best"`, dan `enable_events: bool = False` dengan default aman agar panggilan lama `predict_action(policy_type, env, obs, model_path=..., qtable_path=...)` tetap 100% kompatibel.
- Saat memanggil `predict_action_with_meta` dengan `policy_type="ppo"` dan `seed_choice="ensemble"`, lakukan majority voting 3 seed memakai `np.bincount` / penghitung suara dengan tie-breaker `best_seed`.

#### 2.4 Perbarui `SimulationConfig`, `SimulationState`, dan loader Tab 3 di `src/backend/simulator.py`
1. Tambahkan field pada `SimulationConfig`:
   - `experiment_id: str = "auto"` (ID eksperimen PPO atau MC terpilih, atau `"auto"`).
   - `seed_choice: str = "best"` (`"best"`, `"0"`, `"1"`, `"2"`, atau `"ensemble"`).
2. Tambahkan field pada `SimulationState`:
   - `resolved_experiment: Optional[str] = None` (mis. `"ppo-pinaltyStreak-eventsOff"`).
   - `resolved_model_label: Optional[str] = None` (mis. `"PPO [64] • Seed 2"` atau `"MC • Seed 1"`).
3. Perbarui `create_simulation()` dan `step_once()` untuk meneruskan `experiment_id`, `seed_choice`, `enable_events` ke `get_policy_availability()` dan `predict_action_with_meta()`.
4. Tambahkan fungsi ter-cache `@st.cache_data(show_spinner=False)` baru di `src/backend/simulator.py`:
   - `load_all_experiments_benchmark(models_dir: str | None = None) -> dict`:
     - Mengembalikan dict berisi:
       - `"experiments"`: list metadata + isi `results.json` dari seluruh folder di `models/*/` (plus fallback ke `models/results.json` jika ada dan folder eksperimen kosong).
       - `"summary_rows"`: list ringkasan siap tabel untuk membandingkan 13 eksperimen (`exp_id`, `label`, `algo`, `net_arch`, `enable_events`, `penalty_streak`, `ent_coef`, `timesteps`, `episodes`, `n_eval`, `seeds`, `survive`, `return`, `return_std`, `gizi_akhir`, `sisa_uang`, `puasa`, `pakai_t0`, `pakai_t1`, `pakai_t2`, `rule_return`, `delta_vs_rule`, `best_seed`, `has_demo`).
   - `load_demo_episode_text(exp_id: str, models_dir: str | None = None) -> Optional[str]`:
     - Membaca `models/<exp_id>/demo_episode.txt` dengan validasi nama folder terhadap daftar eksperimen yang diizinkan (mencegah *path traversal*).
   - Pertahankan `load_benchmark_results(results_path: str | None = None)` agar tetap bekerja jika dipanggil langsung atau di-mock oleh unit test: jika `results_path is None` dan `models/results.json` tidak ada, jatuhkan ke `results.json` milik eksperimen default (`ppo-pinaltyStreak-eventsOff/results.json`).

#### 2.5 Perbarui ekspor di `src/backend/__init__.py`
Ekspor `EXPERIMENT_PRESETS`, `discover_experiments`, `load_all_experiments_benchmark`, dan `load_demo_episode_text`.

#### 2.6 Kriteria Selesai Fase 2
- `get_policy_availability()` pada repo bersih `origin/main` mengembalikan `available=True` untuk `"ppo"` dan `"mc"`.
- `create_simulation(SimulationConfig(policy_type="mc"))` berjalan murni dengan `.npy` dari `models/mc-eventsOff/` tanpa `fallback_notice`.
- `create_simulation(SimulationConfig(policy_type="ppo", enable_events=True))` memuat model 46 KB dari `models/ppo-entCoef0.002-pinaltyStreak-eventsOn/` dan mencatat `resolved_experiment` serta `resolved_model_label` dengan benar.
- Mode `seed_choice="ensemble"` mengembalikan aksi valid pada `ppo` untuk kedua mode `2x` dan `3x`.

---

### Fase 3: Pembaruan Sidebar & Indikator Model di Live Simulator (`src/ui/sidebar.py`, `src/ui/simulator_view.py`)

**Tujuan:** Memungkinkan pengguna memilih varian eksperimen dan seed RL dari UI sidebar sesuai kebutuhan demo dan analisis laporan, sambil menjaga tampilan MVP tetap bersih dan mudah dipahami.

#### 3.1 Tambah kontrol varian model di `src/ui/sidebar.py`
1. Letakkan kontrol pemilihan model di dalam blok `if policy_type in ("ppo", "mc"):` (atau di dalam expander `Pengaturan Lanjutan (Pendukung)` bila ingin menjaga area atas sidebar tetap ringkas untuk MVP):
   - **Opsi terbaik untuk keseimbangan MVP & demo:** Tampilkan selectbox **"Varian Model Eksperimen"** tepat di bawah pilihan Strategi hanya ketika `policy_type in ("ppo", "mc")`, dengan default `"auto"` (`"Otomatis (Terbaik sesuai Event)"`), diikuti daftar eksperimen yang sesuai dengan `policy_type` (`ppo-*` atau `deep-ppo-*` untuk PPO; `mc-*` untuk Monte-Carlo).
   - Tambahkan selectbox **"Mode Seed Model"** (default `"best"` = `"Seed Terbaik"`, diikuti `"ensemble"` = `"Majority Voting 3-Seed"` khusus PPO, `"0"`, `"1"`, `"2"`).
2. Perbarui `_config_signature(cfg)` (baris 37 sampai 47) untuk menyertakan `cfg.experiment_id` dan `cfg.seed_choice`, sehingga mengganti eksperimen atau seed langsung memanggil `create_simulation(config)` baru.
3. Perbaiki pesan pada `if not availability[policy_type]["available"]:` (baris 67 sampai 71) agar tidak selalu menyebut `"Rule Pace-Gizi"` jika fallback yang aktif adalah `"mc"` (gunakan pesan spesifik dari `availability` atau `existing.fallback_notice`).
4. Perbarui footer sidebar (baris 163) untuk menampilkan 2 baris ringkas:
   - `Katalog: data/menu_catalog_clean.csv (331 menu)`
   - `Model aktif: {existing.resolved_model_label}` (jika `ppo`/`mc`).
5. Perbarui teks bantuan `Saring Kata Bahan Mentah` (`exclude_raw`, baris 130 sampai 135) untuk menjelaskan bahwa opsi ini bersifat opsional/legacy karena `train_baseline.py` sudah tidak memakai `--exclude-raw` pada katalog v4.

#### 3.2 Tambah indikator kecocokan `events` & info varian di `src/ui/simulator_view.py`
1. Pada `_render_hero_section()` atau `_render_nori_assistant()`, tampilkan pill/sub-label varian model aktif saat mode RL (`resolved_experiment` + `seed_choice`), misalnya `MaskablePPO • ppo-pinaltyStreak-eventsOff (Seed 2)`.
2. Pada `_render_notices()`, tambahkan notice bertone `"info"` (`#E8F0FE`) apabila pengguna secara manual memilih eksperimen `eventsOff` saat checkbox `enable_events=True` aktif (atau memilih eksperimen `eventsOn` saat `enable_events=False`), agar perilaku agen mudah dijelaskan saat demo.

#### 3.3 Kriteria Selesai Fase 3
- Mengganti varian eksperimen dari `ppo-eventsOff` ke `ppo-entCoef0.002-pinaltyStreak-eventsOn` atau `deep-ppo-eventsOff` di sidebar langsung mereset simulasi dan mengganti bobot yang dipakai.
- Memilih `Monte-Carlo Tabular` tidak lagi memunculkan kotak info biru fallback di sidebar.
- Tidak ada satupun pelanggaran aturan CSS/guardrail pada `test_ui_styles.py`.

---

### Fase 4: Upgrade Tab 3 Benchmark RL vs Baseline (`src/ui/benchmark_view.py`)

**Tujuan:** Mengubah Tab 3 dari pembaca satu berkas `models/results.json` menjadi dasbor perbandingan multi-eksperimen yang mencakup seluruh 13 hasil Eksperimen 1 sampai 3 (`md/eksperimen.md`), lengkap dengan grafik komparasi, tabel analisis, ekspor CSV untuk bahan laporan PDF, serta penampil `demo_episode.txt`.

#### 4.1 Struktur Tata Letak Baru di `src/ui/benchmark_view.py`
Susun Tab 3 menjadi **3 blok terstruktur** (tetap patuh pada gaya kartu Fresh Nutri-Bento):

1. **Blok 1: Ringkasan Lintas Eksperimen (Eksperimen 1 sampai 3):**
   - Header ringkas: jumlah eksperimen terbaca (mis. `13 Konfigurasi Eksperimen • Evaluasi 300 Episode/Seed • Seed Uji 10.000+`).
   - **Kontrol Filter Skenario (`st.radio` horizontal atau `st.segmented_control` / `st.selectbox`):**
     - `Filter Skenario Event`: `"Semua"`, `"Events Off (Lingkungan Statis)"`, `"Events On (Kiriman & Pengeluaran Acak)"`.
     - `Filter Algoritma`: multiselect `["MaskablePPO [64]", "Deep PPO [64, 64]", "Monte-Carlo Tabular"]` (default semua terpilih).
   - **Strip KPI Pemenang Skenario (4 kolom `st.metric`):**
     - `Return RL Terbaik` (menampilkan nama eksperimen pemenang + delta vs `Rule Pace-Gizi` pada skenario yang sama)
     - `Survival Rate Tertinggi`
     - `Skor Gizi Akhir Terbaik`
     - `Selisih Terbaik vs Rule Pace-Gizi` (menunjukkan seberapa dekat/unggul RL dibanding aturan manual `rule_pace_gizi`)
   - **Grafik Komparasi Lintas Eksperimen (Plotly):**
     - 2 grafik berdampingan (`st.columns(2, gap="medium")`) dengan `paper_bgcolor="rgba(0,0,0,0)"`, `barcornerradius=6`, dan label jelas:
       - **Kiri:** `Perbandingan Return Rata-rata Lintas Eksperimen` (horizontal atau vertical bar dengan error bar `± rl_std["return"]` jika tersedia, warna berbeda per grup: `#1DB954` untuk `PPO [64]`, `#1B5E3A` untuk `Deep PPO [64, 64]`, `#1F9EA8` untuk `MonteCarlo`, serta garis putus-putus acuan `Rule Pace-Gizi` `#F5A524` saat skenario tunggal `Events Off` atau `Events On` dipilih).
       - **Kanan:** `Survival Rate (%) & Skor Gizi Akhir Lintas Eksperimen` (grouped bar dengan `range=[0, 108]`).
   - **Tabel Ringkasan Lintas Eksperimen (`st.dataframe`) + Tombol Unduh CSV:**
     - Kolom: `Eksperimen`, `Algo`, `Arsitektur`, `Events`, `Streak Penalty`, `ent_coef`, `Survival (%)`, `Return`, `Std Return`, `Skor Gizi`, `Sisa Uang (Rp)`, `Puasa`, `T0/T1/T2 (%)`, `Rule Return`, `Selisih vs Rule`.
     - Tombol `st.download_button("Unduh Rekap Eksperimen (CSV)", ...)` agar tim mudah menyalin angka ke laporan PDF.

2. **Blok 2: Inspeksi Detail Satu Eksperimen vs 5 Baseline:**
   - Selectbox **`Pilih Eksperimen untuk Rincian vs Baseline`** (diisi daftar eksperimen hasil filter atau seluruh eksperimen, default ke `ppo-pinaltyStreak-eventsOff` atau eksperimen terbaik pada filter aktif).
   - Pill strip spesifikasi eksperimen terpilih (`Algo`, `net_arch`, `timesteps`/`episodes`, `ent_coef`, `enable_events`, `penalty_streak`, `n_eval`, `seeds`).
   - Tampilkan komponen detail yang sudah teruji:
     - Banner header hijau lembut (`PALETTE["primary_soft"]`) dengan info evaluasi.
     - 4 kartu KPI (`Survival`, `Skor Gizi Akhir`, `Sisa Uang Akhir`, `Rata-rata Puasa` + `Return`).
     - 2 grafik Plotly berdampingan: `Survival Rate (%) & Skor Gizi Akhir` (RL vs 5 baseline) dan `Proporsi Pilihan Tier per Strategi (%)`.
     - Tabel komparasi lengkap (`RL` vs `rule_pace_gizi`, `random`, `always_0`, `always_1`, `always_2`).
     - Expander `Rincian Evaluasi Per Seed` (menandai `Best Seed` pada kolom tambahan `"Status"` seperti `"Terbaik"` / `"-"`).

3. **Blok 3: Log Episode Contoh (`demo_episode.txt`) & Panduan 3 Tier:**
   - Jika eksperimen terpilih memiliki `demo_episode.txt` (seperti `ppo-entCoef0.002-eventsOn` dan `ppo-entCoef0.002-pinaltyStreak-eventsOn`), tampilkan expander **"Contoh Rollout 1 Episode (`demo_episode.txt`)"** berisi isi file dalam `st.code(..., language="text")` dan ringkasan baris `AKHIR:` di atasnya.
   - Pertahankan expander `Panduan 3 Tier Menu & Cara Agen RL Menyeimbangkan Budget` (`build_agent_legend_html()`).

#### 4.2 Penanganan Edge Case & Kompatibilitas Test di `benchmark_view.py`
1. **Kompatibilitas dengan patch `benchmark_view.load_benchmark_results` pada `tests/test_app_e2e.py:131-137`:**
   - Di awal `render_benchmark_view()`, panggil `load_all_experiments_benchmark()` **dan** pertahankan dukungan ketika `load_benchmark_results()` di-patch/di-mock mengembalikan `None` atau payload kosong `{}` saat unit test berjalan:
     - Pisahkan helper murni `_resolve_benchmark_payloads()`: jika `load_benchmark_results()` di-mock mengembalikan `None` atau dict kosong `{}` (bukan hasil dari disk), atau jika folder `models/*/` tidak punya satu pun `results.json`, tampilkan kartu empty state yang ramah dengan perintah CLI `python train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --out models/ppo-eventsOff`.
     - Lebih spesifik lagi: buat `load_all_experiments_benchmark()` tetap memeriksa `load_benchmark_results()` sebagai fallback bila tidak ada folder eksperimen, **atau** tambahkan parameter/hook di `benchmark_view.py` yang memeriksa apakah `load_benchmark_results` sedang di-patch (atau pakai `load_benchmark_results` untuk blok tunggal dan cek `not all_exps` sebelum merender) sehingga test `test_benchmark_missing_and_empty_json_edge_cases` tetap teruji dengan jujur tanpa memaksa produksi membaca file root lama.
     - Cara paling bersih: di `benchmark_view.py`, definisikan wrapper `_get_benchmark_bundle()` yang memanggil `load_all_experiments_benchmark()`, sementara untuk skenario fallback tunggal / test mock tetap menghormati `load_benchmark_results()`; lalu pada Fase 5, perbarui `test_benchmark_missing_and_empty_json_edge_cases` agar menguji `load_all_experiments_benchmark` dan `load_benchmark_results` secara eksplisit.
2. **Penanganan field opsional pada `results.json`:**
   - `deep-ppo-eventsOff/results.json` tidak memiliki `args.ent_coef`; gunakan `args.get("ent_coef")` dengan fallback `"0.01 (default)"` untuk `ppo` dan `"-"` untuk `mc`.
   - Jika `rl_std` kosong atau `n_eval` `None`, gunakan fallback `0.0` dan `300`.
3. **Aturan visual & anti-pattern:**
   - Jangan gunakan `use_container_width`; gunakan `width="stretch"`.
   - Gunakan `tabular-nums` pada angka metrik dan sel tabel.
   - Jangan gunakan warna merah `#E5484D` untuk baseline/eksperimen yang performanya lebih rendah; gunakan `#1F9EA8` (`teal`), `#F5A524` (`warning` amber), dan `#1DB954` / `#1B5E3A` (`primary` / `forest`).

#### 4.3 Kriteria Selesai Fase 4
- Tab 3 menampilkan 13 eksperimen dari `models/*/results.json` secara lengkap, dengan filter `Events Off` / `Events On` dan pilihan eksperimen detail yang langsung memperbarui grafik, tabel baseline, rincian per seed, dan `demo_episode.txt`.
- Ekspor CSV tabel lintas eksperimen menghasilkan file valid dengan 13 baris (saat filter `Semua`).
- Mock payload kosong/rusak tidak memicu exception Streamlit.

---

### Fase 5: Pengujian, Audit Latensi, dan Sinkronisasi Dokumentasi

**Tujuan:** Memastikan seluruh skenario unit test, E2E `AppTest`, guardrail UI, dan latensi lulus di `.venv`, serta memastikan konfigurasi `test_app_e2e.py` selaras dengan struktur tabel baru Tab 3.

#### 5.1 Perbarui dan tambah unit test di `tests/test_backend_adapters.py`
1. `test_uses_root_env_with_streak_penalty`: pastikan `create_simulation()` memakai `env.py` dari root (uji 3x berturut-turut `manual_action=0` menghasilkan `streak_darurat == 3` dan penalti `-0.05` tercermin pada reward langkah ke-3).
2. `test_experiment_discovery_and_best_seed_resolution`: pastikan `discover_experiments()` menemukan 13 folder eksperimen di `models/`, mengekstrak `best_seed` yang sesuai, dan memuat baik PPO `[64]` maupun MC `.npy` tanpa Notice fallback.
3. `test_ppo_ensemble_majority_voting`: jalankan `step_once` dengan `policy_type="ppo"` dan `seed_choice="ensemble"` untuk memastikan majority voting 3 seed berjalan lancar tanpa error.
4. `test_all_experiments_benchmark_and_demo_loader`: pastikan `load_all_experiments_benchmark()` mengembalikan 13 ringkasan valid, dan `load_demo_episode_text("ppo-entCoef0.002-pinaltyStreak-eventsOn")` mengembalikan teks rollout valid, sedangkan nama path tidak sah (`"../secret"`) mengembalikan `None`.

#### 5.2 Perbarui `tests/test_app_e2e.py`
1. **Sesuaikan indeks & hitungan `at.dataframe`:**
   - Dengan tambahan 1 tabel `st.dataframe` ringkasan lintas eksperimen di Tab 3, perbarui ekspektasi `len(at.dataframe)` pada `test_initial_render_and_empty_states` (dari `3` menjadi `4`), `test_full_month_step_and_reset_flows` (dari `5` menjadi `6`), dan `test_events_icons_and_interactive_indicators_render_cleanly` (dari `5` menjadi `6`), serta pastikan indeks `at.dataframe[1]` (log analitik) dan `at.dataframe[-1]` (katalog) tetap tepat.
2. **Tambah test interaksi baru:**
   - Test pemilihan eksperimen di sidebar (`sb_experiment_id`) dan seed (`sb_seed_choice`, termasuk `"ensemble"`).
   - Test filter skenario Tab 3 (`Events Off`, `Events On`, dan eksperimen yang memuat `demo_episode.txt`).
   - Test edge case `load_all_experiments_benchmark` kosong/None selain `load_benchmark_results`.
3. **Evaluasi kegagalan latensi di `tests/test_app_e2e.py:89` (`1.445s` vs `< 0.5s`):**
   - Uji ulang waktu eksekusi `run_full_month(sim_state)` menggunakan model baru `[64]` (`46 KB`) setelah warm-up cache model.
   - Jika inferensi 90 langkah dengan model `[64]` masih sesekali melewati `0.5s` karena overhead CPU PyTorch pada mesin laptop/Windows saat test suite penuh berjalan, lakukan warm-up `load_ppo_model` sebelum timer dimulai dan tetapkan ambang yang realistis (mis. `< 1.0s` untuk rollout PPO 90 langkah dan `< 2.5s` untuk render `AppTest` penuh) sambil mencatat hasil pengukuran aktualnya.

#### 5.3 Audit `tests/test_ui_styles.py` dan uji manual Streamlit
1. Jalankan:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
   Pastikan seluruh test (`24+` test cases) berstatus **OK (0 failures, 0 errors)**.
2. Jalankan uji smoke tanpa file *untracked* `src/env.py` dan `src/train.py` (atau simulasikan di environment bersih) untuk membuktikan `streamlit run src/app.py` berjalan tanpa galat pada checkout murni `origin/main`.
3. Buka `.\.venv\Scripts\streamlit.exe run src/app.py` di browser dan verifikasi 4 alur demo video:
   - Tab 1 (`Live Simulator`): Mode `MaskablePPO` (default `ppo-pinaltyStreak-eventsOff` dan switch ke `ppo-entCoef0.002-pinaltyStreak-eventsOn` + `Enable Random Events`), mode `MonteCarlo`, mode `Manual Play`.
   - Tab 2 (`Analitik & Log Bulanan`): grafik pengeluaran, kalender mini 30 hari, ekspor CSV.
   - Tab 3 (`Benchmark RL vs Baseline`): rekap 13 eksperimen, filter `Events Off` / `Events On`, grafik komparasi vs `Rule Pace-Gizi`, rincian per seed, dan expander `demo_episode.txt`.
   - Tab 4 (`Katalog Menu`): filter 331 menu + pasangan nasi putih.
4. Perbarui catatan perubahan pada `md/plan-fe-streamlit.md` (bagian sinkronisasi backend) dan `LOG.md`.

---

### Fase 6: Finalisasi Frontend, Kesiapan Deploy Cloud, dan Kebersihan Repo (Track A: Khusus Bagian Frontend + Backend Adapter)

**Tujuan:** Menuntaskan utang teknis pada sisi aplikasi Streamlit (`src/ui/`, `src/backend/`, konfigurasi deploy, dan dokumentasi aplikasi) agar repositori bersih saat di-commit/push maupun di-deploy ke Streamlit Community Cloud, di luar tugas pelatihan/evaluasi RL milik George.

#### 6.1 Hapus duplikasi fungsi di `src/ui/analytics_view.py`
- Menghapus blok definisi ganda pertama `_dominant_day_tier` dan `_render_monthly_tier_calendar` pada baris 77 sampai 161 (identik dengan blok kedua pada baris 214 sampai 298).

#### 6.2 Siapkan `requirements.txt` untuk deploy Streamlit Community Cloud
- Menambahkan `--extra-index-url https://download.pytorch.org/whl/cpu` di baris pertama `requirements.txt` agar instalasi otomatis memakai wheel `torch` CPU yang ringan tanpa mengunduh biner CUDA besar, sambil tetap kompatibel dengan setup `uv` lokal.

#### 6.3 Sinkronisasi dokumentasi aplikasi di `README.md` dan `LOG.md`
- Memperbarui pohon direktori dan panduan penggunaan di `README.md` agar sesuai struktur aktual (`env.py` dan `train_baseline.py` di root, `src/backend/_env_compat.py`, 13 folder eksperimen `models/*/`, pemilih eksperimen & ensemble di sidebar, Tab 3 lintas eksperimen, serta perintah pengujian `unittest`).
- Mencatat penyelesaian Fase 6 di `LOG.md`.

#### 6.4 Pembersihan file *untracked* sisa lokal
- Menghapus salinan lokal *untracked* yang sudah digantikan oleh `origin/main` dan `src/backend/_env_compat.py`:
  - `src/env.py` dan `src/train.py`
  - `models/ppo_seed0.zip`, `models/ppo_seed1.zip`, `models/ppo_seed2.zip`, dan `models/results.json`
- Tetap mempertahankan `ML_Project_Todo.md` dan `md/plan-fe-sync-benchmark.md`.

#### 6.5 Kriteria Selesai Fase 6
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` lulus seluruh `30/30` test tanpa file *untracked* lama tersebut.
- `git status` bersih dari sisa file *untracked* usang dan siap di-commit/push ke branch `andryano`.

---

## 5. Daftar Berkas yang Terlibat

| Berkas | Aksi | Fase |
| :--- | :--- | :---: |
| `src/backend/_env_compat.py` | Tambah jembatan impor yang memprioritaskan root `env.py` & `train_baseline.py` | Fase 1 |
| `src/backend/inference.py` | Prioritaskan impor `env` & `train_baseline`, tambah `EXPERIMENT_PRESETS`, `discover_experiments()`, `resolve_model_artifact()`, dukungan `"best"` & `"ensemble"` | Fase 1 & 2 |
| `src/backend/simulator.py` | Prioritaskan `env` & `train_baseline`, definisikan `RAW_PATTERN` lokal, tambah field eksperimen pada `SimulationConfig`/`SimulationState`, tambah `load_all_experiments_benchmark()` & `load_demo_episode_text()` | Fase 1 & 2 |
| `src/backend/__init__.py` | Ekspor simbol registri eksperimen dan loader benchmark/demo baru | Fase 2 |
| `src/ui/sidebar.py` | Tambah pemilih varian eksperimen & seed model, perbarui `_config_signature()` & info model aktif | Fase 3 |
| `src/ui/simulator_view.py` | Tampilkan info eksperimen/seed aktif dan notice kesesuaian status `enable_events` | Fase 3 |
| `src/ui/benchmark_view.py` | Tambah komparasi lintas 13 eksperimen, filter skenario/algo, unduh CSV rekap, penanda seed terbaik, & penampil `demo_episode.txt` | Fase 4 |
| `tests/test_backend_adapters.py` | Tambah test root `env.py` penalty streak, discovery 13 eksperimen, MC loader, ensemble voting, & demo loader | Fase 5 |
| `tests/test_app_e2e.py` | Perbarui ekspektasi jumlah `at.dataframe`, tambah test kontrol eksperimen & Tab 3 baru, verifikasi ulang latensi dengan model `[64]` | Fase 5 |
| `src/ui/analytics_view.py` | Hapus definisi ganda `_dominant_day_tier` & `_render_monthly_tier_calendar` | Fase 6 |
| `requirements.txt` | Tambah `--extra-index-url https://download.pytorch.org/whl/cpu` untuk deploy cloud | Fase 6 |
| `README.md`, `LOG.md`, & `md/plan-fe-streamlit.md` | Sinkronisasi struktur aktual, panduan aplikasi, dan catatan perubahan | Fase 5 & 6 |
