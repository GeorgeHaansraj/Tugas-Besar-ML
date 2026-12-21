"""Backend adapter layer bridging Streamlit UI with SurviveAkhirBulanEnv and RL models."""  # Mendokumentasikan paket backend sebagai jembatan antara UI Streamlit dan model RL.
from __future__ import annotations  # Mengaktifkan evaluasi anotasi tipe secara tertunda di modul ini.

from .inference import (  # Mengimpor konstanta dan fungsi inferensi dari modul inference.
    DEFAULT_EXPERIMENT_MAP,  # Mengimpor peta eksperimen bawaan berdasarkan algoritma dan status event.
    DEFAULT_MODEL_CANDIDATES,  # Mengimpor daftar jalur kandidat default untuk model PPO.
    DEFAULT_QTABLE_CANDIDATES,  # Mengimpor daftar jalur kandidat default untuk Q-table Monte-Carlo.
    EXPERIMENT_PRESETS,  # Mengimpor kamus konfigurasi preset eksperimen RL yang dikenali.
    POLICY_LABELS,  # Mengimpor label tampilan berbahasa Indonesia untuk setiap jenis policy.
    discover_experiments,  # Mengimpor fungsi pemindai direktori eksperimen di folder models.
    get_policy_availability,  # Mengimpor fungsi pemeriksa kesiapan paket dan artefak tiap policy.
    load_mc_qtable,  # Mengimpor pemuat Q-table Monte-Carlo yang di-cache oleh Streamlit.
    load_ppo_model,  # Mengimpor pemuat model MaskablePPO yang di-cache oleh Streamlit.
    predict_action,  # Mengimpor fungsi prediksi aksi tier makan secara terpadu.
    predict_action_with_meta,  # Mengimpor fungsi prediksi aksi beserta metadata policy efektif dan alasan fallback.
    resolve_model_artifact,  # Mengimpor fungsi pencari berkas checkpoint PPO atau Q-table terbaik.
    rule_pace_gizi,  # Mengimpor fungsi strategi heuristik berbasis skor gizi dan pace anggaran.
)
from .simulator import (  # Mengimpor kelas state dan fungsi pengelola simulasi dari modul simulator.
    SimulationConfig,  # Mengimpor dataclass konfigurasi parameter simulasi dari sidebar.
    SimulationState,  # Mengimpor dataclass penyimpan state episode simulasi yang sedang berjalan.
    build_end_summary,  # Mengimpor fungsi penyusun ringkasan metrik dan status kelulusan bulanan.
    create_simulation,  # Mengimpor fungsi pembuat dan penginisialisasi episode simulasi baru.
    daily_dataframe,  # Mengimpor fungsi agregasi riwayat langkah simulasi menjadi ringkasan harian.
    get_today_slots,  # Mengimpor fungsi pengambil daftar slot makan untuk hari aktif saat ini.
    history_dataframe,  # Mengimpor fungsi pengonversi daftar riwayat langkah menjadi DataFrame terstruktur.
    load_all_experiments_benchmark,  # Mengimpor fungsi pemuat ringkasan hasil benchmark seluruh eksperimen.
    load_benchmark_results,  # Mengimpor fungsi pemuat satu berkas results.json untuk tab benchmark.
    load_catalog_df,  # Mengimpor fungsi pemuat katalog menu bersih dari berkas CSV.
    load_demo_episode_text,  # Mengimpor fungsi pembaca berkas teks demo_episode.txt secara aman.
    run_full_month,  # Mengimpor fungsi penjalan simulasi otomatis sampai episode berakhir.
    slot_label,  # Mengimpor fungsi pemeta indeks slot makan menjadi label Pagi, Siang, atau Malam.
    step_day,  # Mengimpor fungsi penjalan simulasi hingga seluruh sisa slot hari ini selesai.
    step_once,  # Mengimpor fungsi pemaju simulasi sebanyak satu langkah makan.
)

__all__ = [  # Mendefinisikan daftar simbol publik yang diekspor oleh paket src.backend.
    "DEFAULT_EXPERIMENT_MAP",  # Mengekspor peta eksperimen bawaan.
    "DEFAULT_MODEL_CANDIDATES",  # Mengekspor kandidat jalur model PPO bawaan.
    "DEFAULT_QTABLE_CANDIDATES",  # Mengekspor kandidat jalur Q-table bawaan.
    "EXPERIMENT_PRESETS",  # Mengekspor kamus preset eksperimen.
    "POLICY_LABELS",  # Mengekspor label nama policy untuk antarmuka pengguna.
    "SimulationConfig",  # Mengekspor kelas konfigurasi simulasi.
    "SimulationState",  # Mengekspor kelas state simulasi.
    "build_end_summary",  # Mengekspor fungsi penyusun ringkasan akhir simulasi.
    "create_simulation",  # Mengekspor fungsi pembuat instance simulasi baru.
    "daily_dataframe",  # Mengekspor fungsi pembentuk DataFrame agregat harian.
    "discover_experiments",  # Mengekspor fungsi penemu folder eksperimen model.
    "get_policy_availability",  # Mengekspor fungsi pemeriksa ketersediaan setiap strategi.
    "get_today_slots",  # Mengekspor fungsi pengambil slot makan hari ini.
    "history_dataframe",  # Mengekspor fungsi pembentuk DataFrame riwayat langkah.
    "load_all_experiments_benchmark",  # Mengekspor fungsi pemuat benchmark lintas eksperimen.
    "load_benchmark_results",  # Mengekspor fungsi pemuat berkas results.json tunggal.
    "load_catalog_df",  # Mengekspor fungsi pemuat DataFrame katalog menu.
    "load_demo_episode_text",  # Mengekspor fungsi pembaca teks contoh rollout episode.
    "load_mc_qtable",  # Mengekspor fungsi pemuat array Q-table Monte-Carlo.
    "load_ppo_model",  # Mengekspor fungsi pemuat bobot MaskablePPO.
    "predict_action",  # Mengekspor fungsi prediksi aksi sederhana.
    "predict_action_with_meta",  # Mengekspor fungsi prediksi aksi lengkap dengan metadata fallback.
    "resolve_model_artifact",  # Mengekspor fungsi resolusi path artefak model.
    "rule_pace_gizi",  # Mengekspor fungsi heuristik Rule Pace-Gizi.
    "run_full_month",  # Mengekspor fungsi penjalan simulasi satu bulan penuh.
    "slot_label",  # Mengekspor fungsi konversi indeks slot ke nama waktu makan.
    "step_day",  # Mengekspor fungsi penjalan simulasi satu hari penuh.
    "step_once",  # Mengekspor fungsi penjalan simulasi satu langkah makan.
]
