"""
Episode state manager, step runner, and summary/history/benchmark builders for Streamlit UI.

All simulation physics (budget updates, menu sampling, health delta, action masks,
random events, termination) are delegated strictly to SurviveAkhirBulanEnv.
"""  # Mendokumentasikan modul pengelola state episode, penjalan langkah, dan pembangun ringkasan UI.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import json  # Mengimpor modul json untuk membaca berkas hasil evaluasi benchmark.
from dataclasses import dataclass, field  # Mengimpor dekorator dataclass dan helper field untuk struktur data konfigurasi dan state.
from pathlib import Path  # Mengimpor kelas Path untuk manipulasi path berkas katalog dan model.
from typing import Optional  # Mengimpor tipe Optional untuk atribut yang boleh bernilai None.

import numpy as np  # Mengimpor NumPy untuk menampung array vektor observasi environment.
import pandas as pd  # Mengimpor pandas untuk menyusun DataFrame log langkah, agregat harian, dan katalog.
import streamlit as st  # Mengimpor Streamlit untuk dekorator caching pembacaan data.

try:  # Memulai blok impor dari namespace src.backend saat dijalankan dari root.
    from src.backend._env_compat import EVAL_SEED0, REPO_ROOT, EnvConfig, SurviveAkhirBulanEnv  # Mengimpor komponen environment dari jembatan kompatibilitas.
    from src.backend.inference import (  # Mengimpor fungsi dan konstanta inferensi dari modul inference.
        MODELS_DIR,  # Mengimpor direktori utama penyimpanan folder eksperimen model.
        discover_experiments,  # Mengimpor fungsi pemindai direktori eksperimen di models/.
        get_policy_availability,  # Mengimpor fungsi pemeriksa kesiapan paket dan artefak policy.
        predict_action_with_meta,  # Mengimpor fungsi prediksi aksi lengkap dengan metadata fallback.
    )
except ImportError:  # Menangani impor relatif ketika modul dijalankan dari dalam direktori src.
    from backend._env_compat import EVAL_SEED0, REPO_ROOT, EnvConfig, SurviveAkhirBulanEnv  # Mengimpor komponen environment melalui namespace backend.
    from backend.inference import (  # Mengimpor fungsi dan konstanta inferensi melalui namespace backend.
        MODELS_DIR,  # Mengimpor direktori utama penyimpanan folder eksperimen model.
        discover_experiments,  # Mengimpor fungsi pemindai direktori eksperimen di models/.
        get_policy_availability,  # Mengimpor fungsi pemeriksa kesiapan paket dan artefak policy.
        predict_action_with_meta,  # Mengimpor fungsi prediksi aksi lengkap dengan metadata fallback.
    )

DEFAULT_CATALOG_PATH = REPO_ROOT / "data" / "menu_catalog_clean.csv"  # Menetapkan path default menuju berkas CSV katalog menu bersih.
DEFAULT_RESULTS_PATH = REPO_ROOT / "models" / "results.json"  # Menetapkan path cadangan menuju berkas JSON hasil benchmark di root models.

HISTORY_COLUMNS = [  # Mendefinisikan urutan baku 30 kolom pada tabel riwayat langkah simulasi.
    "step",  # Mencatat nomor urut langkah makan sejak awal episode.
    "day",  # Mencatat nomor hari simulasi dari 1 sampai n_days.
    "slot",  # Mencatat indeks slot waktu makan pada hari tersebut.
    "slot_label",  # Mencatat label waktu makan seperti Pagi, Siang, atau Malam.
    "policy_used",  # Mencatat kode strategi efektif yang mengeksekusi langkah ini.
    "tier_requested",  # Mencatat kode tier yang diminta oleh agen atau pengguna.
    "tier_used",  # Mencatat kode tier aktual yang berhasil dibeli atau None jika puasa.
    "tier_name",  # Mencatat nama kategori tier makanan atau Puasa.
    "downgraded",  # Menandai apakah pilihan tier diturunkan otomatis karena keterbatasan saldo.
    "skipped",  # Menandai apakah waktu makan dilewati sebagai puasa karena saldo tidak cukup.
    "menu_id",  # Mencatat ID menu terpilih dari katalog.
    "name",  # Mencatat nama makanan yang dikonsumsi atau keterangan puasa.
    "calories",  # Mencatat jumlah energi makanan dalam satuan kilokalori.
    "proteins",  # Mencatat kandungan protein makanan dalam gram.
    "fat",  # Mencatat kandungan lemak makanan dalam gram.
    "carbohydrate",  # Mencatat kandungan karbohidrat makanan dalam gram.
    "paired_with_rice",  # Menandai apakah menu otomatis dipasangkan dengan nasi putih.
    "nutrition_score",  # Mencatat skor kualitas gizi menu terpilih.
    "price",  # Mencatat harga menu yang dibayarkan dalam Rupiah.
    "health_delta",  # Mencatat perubahan skor gizi akibat langkah makan ini.
    "reward",  # Mencatat nilai reward Reinforcement Learning yang diterima pada langkah ini.
    "saldo_before",  # Mencatat sisa saldo sesaat sebelum transaksi makan terjadi.
    "saldo",  # Mencatat sisa saldo setelah transaksi dan event harian diperhitungkan.
    "gizi_before",  # Mencatat skor gizi sesaat sebelum langkah makan ini dijalankan.
    "gizi",  # Mencatat skor gizi setelah perubahan diterapkan.
    "streak_darurat",  # Mencatat jumlah pemakaian Mode Darurat berturut-turut saat ini.
    "pace",  # Mencatat rasio budget pacing dari vektor observasi sesudah langkah.
    "event_kiriman",  # Mencatat nominal uang kiriman tambahan jika event kiriman terjadi.
    "event_pengeluaran",  # Mencatat nominal pengeluaran mendadak jika event pengeluaran terjadi.
    "end_reason",  # Mencatat alasan berhentinya episode atau None jika simulasi masih berjalan.
]


@dataclass  # Mendeklarasikan kelas konfigurasi simulasi sebagai dataclass Python.
class SimulationConfig:  # Mendefinisikan struktur parameter konfigurasi simulasi yang dikirim dari sidebar.
    """User-configurable parameters from the Streamlit sidebar."""

    policy_type: str = "ppo"  # Menetapkan strategi pengambil keputusan bawaan ke agen PPO.
    budget_awal: float = 1_300_000.0  # Menetapkan uang saku bulanan awal bawaan sebesar Rp1.300.000.
    target_gizi_min: float = 70.0  # Menetapkan ambang target skor gizi minimum akhir bulan sebesar 70.
    meals_per_day: int = 3  # Menetapkan frekuensi makan harian bawaan sebanyak 3 kali sehari.
    gizi_awal: float = 70.0  # Menetapkan skor gizi awal simulasi sebesar 70.
    gizi_aman: float = 50.0  # Menetapkan batas aman skor gizi sebesar 50 sebelum zona waspada.
    enable_events: bool = False  # Menetapkan status awal event acak tengah bulan sebagai nonaktif.
    seed: int = EVAL_SEED0  # Menetapkan random seed awal episode menggunakan EVAL_SEED0.
    n_days: int = 30  # Menetapkan durasi simulasi satu bulan penuh selama 30 hari.
    experiment_id: str = "auto"  # Menetapkan pemilihan folder eksperimen secara otomatis sesuai status event.
    seed_choice: str = "best"  # Menetapkan pemilihan seed model ke seed dengan performa terbaik.
    catalog_path: Optional[str] = None  # Menyediakan opsi penimpaan path berkas katalog menu.
    model_path: Optional[str] = None  # Menyediakan opsi penimpaan path berkas model PPO.
    qtable_path: Optional[str] = None  # Menyediakan opsi penimpaan path berkas Q-table Monte-Carlo.


@dataclass  # Mendeklarasikan kelas state episode simulasi sebagai dataclass Python.
class SimulationState:  # Mendefinisikan wadah state mutable yang disimpan di dalam session_state Streamlit.
    """Mutable episode container stored inside st.session_state."""

    config: SimulationConfig  # Menyimpan konfigurasi simulasi yang digunakan untuk membuat episode ini.
    env: SurviveAkhirBulanEnv  # Menyimpan instance environment Gymnasium aktif.
    obs: np.ndarray  # Menyimpan vektor observasi terbaru dari environment.
    done: bool = False  # Menandai apakah episode simulasi telah selesai atau dihentikan.
    history: list[dict] = field(default_factory=list)  # Menyimpan daftar catatan seluruh langkah makan yang telah dijalani.
    last_info: dict = field(default_factory=dict)  # Menyimpan kamus metadata info terbaru dari environment.
    total_reward: float = 0.0  # Menyimpan akumulasi total reward RL sepanjang episode berjalan.
    effective_policy: str = "ppo"  # Mencatat kode policy efektif yang terakhir digunakan saat inferensi.
    fallback_notice: Optional[str] = None  # Menyimpan pesan pemberitahuan jika terjadi fallback model atau paket.
    model_compatibility_note: Optional[str] = None  # Menyimpan catatan kompatibilitas saat model RL dijalankan pada pola makan 2x sehari.
    resolved_experiment: Optional[str] = None  # Mencatat ID eksperimen model yang berhasil dipilih untuk episode ini.
    resolved_model_label: Optional[str] = None  # Mencatat label tampilan model yang sedang aktif dipakai.
    trained_events: Optional[bool] = None  # Mencatat apakah model yang dimuat dilatih dengan event acak aktif.


def slot_label(slot: int, meals_per_day: int) -> str:  # Mendefinisikan fungsi pemeta nomor slot makan menjadi label bahasa Indonesia.
    """Map 1-based meal slot index to human-readable Indonesian meal label."""
    if meals_per_day == 2:  # Memeriksa apakah pola makan yang dipakai adalah 2 kali sehari.
        return {1: "Pagi", 2: "Malam"}.get(slot, f"Makan {slot}")  # Memetakan slot 1 ke Pagi dan slot 2 ke Malam.
    if meals_per_day == 3:  # Memeriksa apakah pola makan yang dipakai adalah 3 kali sehari.
        return {1: "Pagi", 2: "Siang", 3: "Malam"}.get(slot, f"Makan {slot}")  # Memetakan slot 1, 2, dan 3 ke Pagi, Siang, dan Malam.
    return f"Makan {slot}"  # Mengembalikan label generik jika jumlah makan harian di luar 2 atau 3.


def create_simulation(config: SimulationConfig) -> SimulationState:  # Mendefinisikan fungsi pembuat dan penginisialisasi episode simulasi baru.
    """Initialize a fresh SurviveAkhirBulanEnv episode matching sidebar config."""
    if config.meals_per_day not in (2, 3):  # Memvalidasi agar pola makan harian hanya bernilai 2 atau 3.
        raise ValueError(f"meals_per_day harus 2 atau 3, diterima: {config.meals_per_day}")  # Melempar galat jika jumlah makan harian tidak valid.

    catalog_path = config.catalog_path or str(DEFAULT_CATALOG_PATH)  # Memilih path katalog dari konfigurasi atau memakai path default.
    env_cfg = EnvConfig(  # Menyusun objek konfigurasi environment sesuai parameter pengguna.
        catalog_path=catalog_path,  # Menetapkan lokasi berkas CSV katalog menu.
        n_days=config.n_days,  # Menetapkan lama hari simulasi.
        meals_per_day=config.meals_per_day,  # Menetapkan jumlah slot makan per hari.
        gizi_awal=float(config.gizi_awal),  # Menetapkan skor gizi awal episode.
        gizi_aman=float(config.gizi_aman),  # Menetapkan batas aman skor gizi.
        enable_events=config.enable_events,  # Mengaktifkan atau menonaktifkan event acak tengah bulan.
    )
    env = SurviveAkhirBulanEnv(env_cfg)  # Menginstansiasi environment simulasi baru berdasarkan env_cfg.
    obs, info = env.reset(  # Mengatur ulang environment ke kondisi hari pertama dan mengambil observasi awal.
        seed=int(config.seed),  # Menetapkan random seed episode agar hasil dapat direproduksi.
        options={  # Mengirim opsi penimpaan modal awal dan gizi awal saat reset.
            "budget": float(config.budget_awal),  # Mengatur saldo awal sesuai nilai slider uang saku.
            "gizi_awal": float(config.gizi_awal),  # Mengatur skor gizi awal sesuai nilai slider pengguna.
        },
    )

    fallback_notice: Optional[str] = None  # Menginisialisasi pesan fallback dalam keadaan kosong.
    effective_policy = config.policy_type  # Mengatur policy efektif awal sesuai pilihan pengguna.
    availability = get_policy_availability(  # Memeriksa ketersediaan artefak model dan dependensi untuk policy terpilih.
        model_path=config.model_path,  # Meneruskan path eksplisit model PPO jika ada.
        qtable_path=config.qtable_path,  # Meneruskan path eksplisit Q-table jika ada.
        experiment_id=config.experiment_id if config.policy_type == "ppo" else "auto",  # Meneruskan ID eksperimen jika policy adalah PPO.
        mc_experiment_id=config.experiment_id if config.policy_type == "mc" else "auto",  # Meneruskan ID eksperimen jika policy adalah Monte-Carlo.
        seed_choice=config.seed_choice,  # Meneruskan mode seed pilihan pengguna.
        enable_events=config.enable_events,  # Meneruskan status event acak simulasi.
    )

    resolved_experiment: Optional[str] = None  # Menyiapkan penampung ID eksperimen yang berhasil diresolusi.
    resolved_model_label: Optional[str] = None  # Menyiapkan penampung label tampilan model yang aktif.
    trained_events: Optional[bool] = None  # Menyiapkan penampung status event saat pelatihan model.

    if config.policy_type in ("ppo", "mc"):  # Memeriksa apakah strategi yang dipilih membutuhkan artefak model RL.
        pol_meta = availability[config.policy_type]  # Mengambil metadata ketersediaan untuk jenis model RL yang dipilih.
        if not pol_meta["available"]:  # Memeriksa apakah model RL yang diminta belum siap digunakan.
            reason = pol_meta["reason"]  # Mengambil pesan alasan ketidaktersediaan model tersebut.
            if config.policy_type == "ppo" and availability["mc"]["available"]:  # Memeriksa apakah Monte-Carlo tersedia sebagai fallback untuk PPO.
                effective_policy = "mc"  # Mengalihkan policy efektif ke Monte-Carlo Tabular.
                fallback_notice = f"{reason} Menggunakan fallback Monte-Carlo Tabular."  # Menyusun notifikasi perpindahan fallback ke Monte-Carlo.
                resolved_experiment = availability["mc"].get("experiment_id")  # Mencatat ID eksperimen model fallback Monte-Carlo.
                resolved_model_label = availability["mc"].get("label")  # Mencatat label model fallback Monte-Carlo.
                trained_events = availability["mc"].get("trained_events")  # Mencatat status event pelatihan model fallback Monte-Carlo.
            else:  # Menangani kondisi ketika model RL fallback juga tidak tersedia.
                effective_policy = "rule"  # Mengalihkan policy efektif ke heuristik Rule Pace-Gizi.
                fallback_notice = f"{reason} Menggunakan fallback Rule Pace-Gizi."  # Menyusun notifikasi perpindahan fallback ke Rule Pace-Gizi.
                resolved_model_label = "Rule Pace-Gizi (Fallback)"  # Mencatat label tampilan untuk fallback heuristik.
        else:  # Menangani kondisi ketika model RL yang dipilih tersedia dan siap.
            resolved_experiment = pol_meta.get("experiment_id")  # Mencatat ID eksperimen model yang aktif.
            resolved_model_label = pol_meta.get("label")  # Mencatat label model RL yang aktif.
            trained_events = pol_meta.get("trained_events")  # Mencatat status event pelatihan model yang aktif.

    compatibility_note: Optional[str] = None  # Menginisialisasi catatan kompatibilitas pola makan dalam keadaan kosong.
    if config.policy_type in ("ppo", "mc") and config.meals_per_day == 2:  # Memeriksa apakah agen RL dijalankan pada mode 2 kali makan per hari.
        compatibility_note = (  # Menyusun catatan penyesuaian karena model RL dilatih pada skenario 3x makan per hari.
            "Model RL terlatih pada skenario standar 3x makan/hari (90 langkah). "
            "Dalam mode 2x makan/hari (60 langkah), simulasi tetap berjalan di EnvConfig(meals_per_day=2) "
            "dengan penyesuaian aksi otomatis."
        )

    return SimulationState(  # Mengembalikan objek SimulationState awal yang siap dijalankan.
        config=config,  # Menyimpan salinan konfigurasi simulasi.
        env=env,  # Menyimpan instance environment yang sudah di-reset.
        obs=obs,  # Menyimpan vektor observasi awal.
        done=False,  # Menandai episode baru belum berakhir.
        history=[],  # Menyiapkan daftar riwayat langkah kosong.
        last_info=info,  # Menyimpan metadata info awal dari env.reset().
        total_reward=0.0,  # Mengatur akumulasi reward awal ke nol.
        effective_policy=effective_policy,  # Menyimpan kode policy efektif hasil pengecekan ketersediaan.
        fallback_notice=fallback_notice,  # Menyertakan pesan fallback jika ada pengalihan strategi.
        model_compatibility_note=compatibility_note,  # Menyertakan catatan kompatibilitas pola 2x jika relevan.
        resolved_experiment=resolved_experiment,  # Menyimpan ID eksperimen model yang terpilih.
        resolved_model_label=resolved_model_label,  # Menyimpan label tampilan model aktif.
        trained_events=trained_events,  # Menyimpan informasi status event pelatihan model aktif.
    )


def step_once(state: SimulationState, manual_action: Optional[int] = None) -> SimulationState:  # Mendefinisikan fungsi pemaju simulasi sebanyak satu slot makan.
    """Advance the simulation by 1 meal step (idempotent once terminated)."""
    if state.done:  # Memeriksa apakah episode sudah berakhir agar pemanggilan ulang bersifat idempoten.
        return state  # Mengembalikan state apa adanya tanpa melangkah lagi.

    cfg = state.config  # Mengambil referensi konfigurasi simulasi aktif.
    if manual_action is not None:  # Memeriksa apakah aksi diberikan langsung oleh pengguna pada mode manual.
        action = int(manual_action)  # Mengonversi aksi manual menjadi bilangan bulat.
        if action not in (0, 1, 2):  # Memvalidasi agar aksi manual berada dalam himpunan {0, 1, 2}.
            raise ValueError(f"Aksi manual harus 0, 1, atau 2, diterima: {action}")  # Melempar galat jika indeks tier manual tidak valid.
        eff_policy = "manual"  # Mencatat policy efektif langkah ini sebagai manual.
        fallback_reason = None  # Mengosongkan alasan fallback karena pilihan dibuat manual.
    elif cfg.policy_type == "manual":  # Memeriksa apakah mode manual dipanggil tanpa menyertakan pilihan aksi.
        raise ValueError("Mode Manual Play memerlukan pilihan tier (0, 1, atau 2).")  # Melempar galat karena langkah otomatis tidak berlaku di mode manual.
    else:  # Menangani pengambilan keputusan otomatis oleh agen RL, heuristik, atau baseline.
        action, eff_policy, fallback_reason = predict_action_with_meta(  # Memprediksi aksi tier beserta policy efektif dan alasan fallback jika ada.
            policy_type=cfg.policy_type,  # Meneruskan jenis strategi pilihan pengguna.
            env=state.env,  # Meneruskan instance environment aktif.
            obs=state.obs,  # Meneruskan vektor observasi langkah saat ini.
            model_path=cfg.model_path,  # Meneruskan path model PPO eksplisit jika ada.
            qtable_path=cfg.qtable_path,  # Meneruskan path Q-table eksplisit jika ada.
            experiment_id=cfg.experiment_id,  # Meneruskan ID eksperimen terpilih.
            seed_choice=cfg.seed_choice,  # Meneruskan mode seed terpilih.
            enable_events=cfg.enable_events,  # Meneruskan status event acak simulasi.
        )

    saldo_before = float(state.env.saldo)  # Mencatat saldo sebelum environment mengeksekusi langkah makan.
    gizi_before = float(state.env.gizi)  # Mencatat skor gizi sebelum environment mengeksekusi langkah makan.

    next_obs, reward, terminated, truncated, info = state.env.step(action)  # Menjalankan satu langkah simulasi di dalam SurviveAkhirBulanEnv.

    skipped = bool(info["skipped"])  # Mengambil status apakah langkah makan dilewati sebagai puasa.
    tier_req = info.get("tier_requested")  # Mengambil kode tier awal yang diminta ke environment.
    tier_used = info.get("tier_used")  # Mengambil kode tier aktual yang berhasil dibeli.
    downgraded = bool(  # Menentukan apakah terjadi penurunan tier otomatis akibat saldo tidak cukup.
        not skipped
        and tier_used is not None
        and tier_req is not None
        and int(tier_used) < int(tier_req)  # Membandingkan tier terpakai lebih rendah dari tier yang diminta.
    )
    event = info.get("event") or {}  # Mengambil kamus detail event acak yang terjadi pada langkah ini.

    row = {  # Menyusun satu baris kamus catatan riwayat untuk langkah makan ini.
        "step": int(state.env.t),  # Menyimpan nomor langkah saat ini dari environment.
        "day": int(info["day"]),  # Menyimpan nomor hari dari info environment.
        "slot": int(info["slot"]),  # Menyimpan indeks slot makan hari ini.
        "slot_label": slot_label(int(info["slot"]), cfg.meals_per_day),  # Mengubah indeks slot menjadi label Pagi, Siang, atau Malam.
        "policy_used": eff_policy,  # Menyimpan policy efektif yang dipakai pada langkah ini.
        "tier_requested": int(tier_req) if tier_req is not None else action,  # Menyimpan tier yang diminta sebelum penyesuaian.
        "tier_used": int(tier_used) if tier_used is not None else None,  # Menyimpan tier aktual yang dikonsumsi atau None jika puasa.
        "tier_name": "Puasa" if skipped else str(info.get("tier_name") or ""),  # Menyimpan nama tier atau teks 'Puasa'.
        "downgraded": downgraded,  # Menyimpan status apakah langkah mengalami downgrade tier.
        "skipped": skipped,  # Menyimpan status apakah langkah dilewati sebagai puasa.
        "menu_id": info.get("menu_id"),  # Menyimpan ID menu dari katalog atau None jika puasa.
        "name": "Puasa (Saldo tidak cukup)" if skipped else str(info.get("name") or ""),  # Menyimpan nama menu atau keterangan puasa.
        "calories": 0.0 if skipped else float(info["calories"]),  # Menyimpan kalori menu atau 0 saat puasa.
        "proteins": 0.0 if skipped else float(info["proteins"]),  # Menyimpan gram protein menu atau 0 saat puasa.
        "fat": 0.0 if skipped else float(info["fat"]),  # Menyimpan gram lemak menu atau 0 saat puasa.
        "carbohydrate": 0.0 if skipped else float(info["carbohydrate"]),  # Menyimpan gram karbohidrat menu atau 0 saat puasa.
        "paired_with_rice": False if skipped else bool(info["paired_with_rice"]),  # Menyimpan status apakah menu dipasangkan dengan nasi putih.
        "nutrition_score": 0.0 if skipped else float(info["nutrition_score"]),  # Menyimpan skor gizi menu atau 0 saat puasa.
        "price": float(info["price"]),  # Menyimpan biaya yang dikeluarkan pada langkah ini.
        "health_delta": float(info["health_delta"]),  # Menyimpan perubahan skor gizi pada langkah ini.
        "reward": float(reward),  # Menyimpan reward RL yang diterima pada langkah ini.
        "saldo_before": saldo_before,  # Menyimpan saldo sebelum transaksi makan.
        "saldo": float(info["saldo"]),  # Menyimpan sisa saldo terbaru sesudah langkah selesai.
        "gizi_before": gizi_before,  # Menyimpan skor gizi sebelum langkah dijalankan.
        "gizi": float(info["gizi"]),  # Menyimpan skor gizi terbaru sesudah langkah selesai.
        "streak_darurat": int(state.env.streak_darurat),  # Menyimpan penghitung streak Mode Darurat terkini.
        "pace": float(next_obs[4]),  # Menyimpan nilai pace anggaran dari observasi berikutnya.
        "event_kiriman": float(event.get("kiriman", 0.0)),  # Menyimpan nominal uang kiriman jika terjadi event pemasukan.
        "event_pengeluaran": float(event.get("pengeluaran", 0.0)),  # Menyimpan nominal pengeluaran mendadak jika terjadi event biaya.
        "end_reason": info.get("end_reason"),  # Menyimpan alasan berhentinya episode jika sudah selesai.
    }

    state.obs = next_obs  # Memperbarui observasi aktif dengan vektor observasi berikutnya.
    state.done = bool(terminated or truncated)  # Memperbarui status selesai berdasarkan sinyal terminated atau truncated.
    state.last_info = info  # Menyimpan kamus info langkah terakhir ke state.
    state.total_reward += float(reward)  # Menambahkan reward langkah ini ke total reward episode.
    state.effective_policy = eff_policy  # Memperbarui catatan policy efektif terakhir di state.
    if fallback_reason:  # Memeriksa apakah prediksi barusan menghasilkan pesan fallback baru.
        state.fallback_notice = fallback_reason  # Menyimpan alasan fallback terbaru agar ditampilkan di UI.
    state.history.append(row)  # Menambahkan catatan baris langkah ini ke daftar riwayat state.
    return state  # Mengembalikan objek state yang telah diperbarui.


def step_day(state: SimulationState) -> SimulationState:  # Mendefinisikan fungsi penjalan simulasi hingga sisa hari ini selesai.
    """Advance to the end of the current day (remaining meal slots for that day)."""
    if state.done:  # Memeriksa apakah simulasi sudah berakhir sebelum melangkah.
        return state  # Mengembalikan state langsung jika episode sudah selesai.
    if state.config.policy_type == "manual":  # Memastikan mode manual tidak memanggil fungsi langkah harian otomatis.
        raise ValueError("step_day hanya tersedia untuk mode otomatis (non-manual).")  # Melempar galat jika dipanggil pada mode manual.

    meals_per_day = state.config.meals_per_day  # Mengambil jumlah slot makan dalam satu hari.
    remaining_today = meals_per_day - (state.env.t % meals_per_day)  # Menghitung sisa slot makan pada hari berjalan saat ini.
    for _ in range(remaining_today):  # Mengulangi eksekusi langkah sebanyak sisa slot makan hari ini.
        if state.done:  # Memeriksa apakah episode berhenti di tengah hari karena gizi habis.
            break  # Menghentikan loop jika simulasi sudah berakhir.
        step_once(state)  # Menjalankan satu langkah makan otomatis.
    return state  # Mengembalikan state setelah seluruh slot hari ini selesai.


def run_full_month(state: SimulationState) -> SimulationState:  # Mendefinisikan fungsi penjalan simulasi penuh hingga episode berakhir.
    """Run the simulation until episode termination (30 days or gizi <= 0)."""
    if state.config.policy_type == "manual":  # Memastikan mode manual tidak menjalankan simulasi penuh otomatis.
        raise ValueError("run_full_month hanya tersedia untuk mode otomatis (non-manual).")  # Melempar galat jika dipanggil pada mode manual.

    max_guard = state.env.total_steps + 5  # Menetapkan batas pengaman iterasi agar tidak terjadi loop tak terbatas.
    steps = 0  # Menginisialisasi penghitung langkah eksekusi pada pemanggilan ini.
    while not state.done and steps < max_guard:  # Menjalankan loop selama simulasi belum selesai dan masih di bawah batas aman.
        step_once(state)  # Memajukan simulasi sebanyak satu slot makan.
        steps += 1  # Menambah penghitung iterasi langkah.
    return state  # Mengembalikan state akhir setelah simulasi selesai.


def history_dataframe(state: SimulationState) -> pd.DataFrame:  # Mendefinisikan konverter riwayat langkah menjadi DataFrame pandas.
    """Build a structured Pandas DataFrame from step history."""
    if not state.history:  # Memeriksa apakah belum ada langkah simulasi yang tercatat.
        return pd.DataFrame(columns=HISTORY_COLUMNS)  # Mengembalikan DataFrame kosong dengan skema kolom baku HISTORY_COLUMNS.
    return pd.DataFrame(state.history, columns=HISTORY_COLUMNS)  # Membentuk dan mengembalikan DataFrame dari daftar catatan riwayat.


def daily_dataframe(state: SimulationState) -> pd.DataFrame:  # Mendefinisikan fungsi agregator riwayat langkah menjadi ringkasan per hari.
    """Aggregate step history per day for daily charts and analytics."""
    df = history_dataframe(state)  # Mengambil DataFrame riwayat langkah simulasi.
    if df.empty:  # Memeriksa apakah riwayat langkah masih kosong.
        return pd.DataFrame(  # Mengembalikan DataFrame harian kosong dengan kolom agregat baku.
            columns=[
                "day",  # Kolom nomor hari.
                "total_spent",  # Kolom total pengeluaran uang harian.
                "net_health_delta",  # Kolom total perubahan skor gizi harian.
                "total_calories",  # Kolom total kalori harian.
                "total_proteins",  # Kolom total protein harian.
                "total_fat",  # Kolom total lemak harian.
                "total_carbohydrate",  # Kolom total karbohidrat harian.
                "saldo_end",  # Kolom sisa saldo di akhir hari.
                "gizi_end",  # Kolom skor gizi di akhir hari.
                "darurat_count",  # Kolom jumlah porsi Mode Darurat hari tersebut.
                "warteg_count",  # Kolom jumlah porsi Mode Warteg hari tersebut.
                "sultan_count",  # Kolom jumlah porsi Mode Sehat/Sultan hari tersebut.
                "puasa_count",  # Kolom jumlah waktu makan yang terlewat sebagai puasa.
                "event_kiriman",  # Kolom total kiriman uang tambahan hari tersebut.
                "event_pengeluaran",  # Kolom total pengeluaran mendadak hari tersebut.
            ]
        )

    rows = []  # Menyiapkan daftar penampung baris agregat untuk tiap hari.
    for day, grp in df.groupby("day", sort=True):  # Mengelompokkan riwayat langkah berdasarkan nomor hari secara terurut.
        rows.append(  # Menambahkan kamus metrik harian hasil agregasi grup ke daftar rows.
            {
                "day": int(day),  # Menyimpan nomor hari sebagai integer.
                "total_spent": float(grp["price"].sum()),  # Menjumlahkan seluruh biaya makan pada hari tersebut.
                "net_health_delta": float(grp["health_delta"].sum()),  # Menjumlahkan perubahan skor gizi bersih harian.
                "total_calories": float(grp["calories"].sum()),  # Menjumlahkan total kalori yang dikonsumsi hari itu.
                "total_proteins": float(grp["proteins"].sum()),  # Menjumlahkan total gram protein hari itu.
                "total_fat": float(grp["fat"].sum()),  # Menjumlahkan total gram lemak hari itu.
                "total_carbohydrate": float(grp["carbohydrate"].sum()),  # Menjumlahkan total gram karbohidrat hari itu.
                "saldo_end": float(grp["saldo"].iloc[-1]),  # Mengambil sisa saldo pada langkah terakhir hari itu.
                "gizi_end": float(grp["gizi"].iloc[-1]),  # Mengambil skor gizi pada langkah terakhir hari itu.
                "darurat_count": int((~grp["skipped"] & (grp["tier_used"] == 0)).sum()),  # Menghitung frekuensi konsumsi Mode Darurat tanpa puasa.
                "warteg_count": int((~grp["skipped"] & (grp["tier_used"] == 1)).sum()),  # Menghitung frekuensi konsumsi Mode Warteg tanpa puasa.
                "sultan_count": int((~grp["skipped"] & (grp["tier_used"] == 2)).sum()),  # Menghitung frekuensi konsumsi Mode Sehat/Sultan tanpa puasa.
                "puasa_count": int(grp["skipped"].sum()),  # Menghitung frekuensi waktu makan yang dilewati sebagai puasa.
                "event_kiriman": float(grp["event_kiriman"].sum()),  # Menjumlahkan nominal kiriman uang yang masuk pada hari itu.
                "event_pengeluaran": float(grp["event_pengeluaran"].sum()),  # Menjumlahkan nominal pengeluaran mendadak pada hari itu.
            }
        )
    return pd.DataFrame(rows)  # Mengembalikan DataFrame hasil agregasi harian.


def get_today_slots(state: SimulationState) -> list[dict]:  # Mendefinisikan fungsi pengambil detail slot makan pada hari yang sedang aktif.
    """Return meal slots for the current active day (or latest completed day)."""
    meals_per_day = state.config.meals_per_day  # Mengambil jumlah slot makan per hari dari konfigurasi.
    if not state.history:  # Memeriksa apakah belum ada langkah makan yang tercatat sama sekali.
        display_day = 1  # Menampilkan slot untuk hari ke-1 saat simulasi belum dimulai.
    elif state.done or (state.env.t % meals_per_day == 0):  # Memeriksa apakah simulasi selesai atau hari terakhir baru saja tuntas penuh.
        display_day = int(state.history[-1]["day"])  # Tetap menampilkan hari dari catatan langkah terakhir agar ringkasannya terlihat.
    else:  # Menangani kondisi ketika hari berjalan masih memiliki slot yang belum dieksekusi.
        display_day = state.env.t // meals_per_day + 1  # Menghitung nomor hari yang sedang aktif saat ini.

    day_rows = {int(r["slot"]): r for r in state.history if int(r["day"]) == display_day}  # Memetakan riwayat langkah pada hari terpilih berdasarkan indeks slot.
    slots = []  # Menyiapkan daftar keluaran untuk seluruh slot makan hari tersebut.
    for slot_idx in range(1, meals_per_day + 1):  # Mengiterasi seluruh indeks slot mulai dari 1 hingga meals_per_day.
        label = slot_label(slot_idx, meals_per_day)  # Mengambil label Pagi, Siang, atau Malam untuk slot saat ini.
        if slot_idx in day_rows:  # Memeriksa apakah slot ini sudah dieksekusi dan ada di riwayat.
            slots.append({"day": display_day, "slot": slot_idx, "slot_label": label, "pending": False, **day_rows[slot_idx]})  # Menambahkan data menu aktual slot yang sudah selesai.
        else:  # Menangani slot makan yang belum dijalankan pada hari aktif.
            slots.append(  # Menambahkan placeholder slot berstatus menunggu ke daftar keluaran.
                {
                    "day": display_day,  # Menyertakan nomor hari tampilan.
                    "slot": slot_idx,  # Menyertakan nomor slot makan.
                    "slot_label": label,  # Menyertakan label waktu makan.
                    "pending": True,  # Menandai slot belum dieksekusi.
                    "name": "Menunggu waktu makan",  # Memberi nama placeholder slot kosong.
                    "tier_name": "Belum dipilih",  # Memberi keterangan tier belum dipilih.
                    "tier_used": None,  # Mengosongkan kode tier terpakai.
                    "skipped": False,  # Menandai slot belum berstatus puasa.
                    "price": 0.0,  # Mengisi nilai harga awal ke nol.
                    "calories": 0.0,  # Mengisi nilai kalori awal ke nol.
                    "proteins": 0.0,  # Mengisi nilai protein awal ke nol.
                    "fat": 0.0,  # Mengisi nilai lemak awal ke nol.
                    "carbohydrate": 0.0,  # Mengisi nilai karbohidrat awal ke nol.
                    "health_delta": 0.0,  # Mengisi perubahan gizi awal ke nol.
                }
            )
    return slots  # Mengembalikan daftar slot makan untuk hari tampilan saat ini.


def build_end_summary(state: SimulationState) -> dict:  # Mendefinisikan fungsi penyusun ringkasan metrik dan status kelulusan episode.
    """Compute end-of-month (or current progress) summary metrics and graduation status."""
    df = history_dataframe(state)  # Mengambil DataFrame riwayat langkah saat ini.
    end_reason = state.last_info.get("end_reason") if state.done else None  # Mengambil alasan akhir episode jika simulasi sudah selesai.
    gizi_akhir = float(state.env.gizi)  # Mengambil skor gizi terkini dari environment.
    target = float(state.config.target_gizi_min)  # Mengambil ambang target skor gizi minimum dari konfigurasi.

    if end_reason == "sakit" or gizi_akhir <= 0.0:  # Memeriksa apakah episode berakhir karena skor gizi habis.
        graduation_status = "sakit"  # Menetapkan status kelulusan sebagai 'sakit'.
        status_label = "Perlu Perhatian: Skor Kesehatan Habis (Sakit)"  # Menetapkan judul status peringatan sakit.
        status_tone = "error"  # Memilih nada warna error untuk kartu ringkasan.
        recommendation = (  # Menyusun saran perbaikan strategi saat simulasi berakhir sakit.
            "Saldo habis atau porsi darurat beruntun menurunkan skor gizi sampai 0. "
            "Coba naikkan modal awal, gunakan pola makan 2x sehari saat dana ketat, atau pilih Mode Warteg lebih awal."
        )
    elif state.done and gizi_akhir >= target:  # Memeriksa apakah episode selesai dengan skor gizi memenuhi target.
        graduation_status = "lulus"  # Menetapkan status kelulusan sebagai 'lulus'.
        status_label = "Lulus: Survive Akhir Bulan & Target Kesehatan Tercapai"  # Menetapkan judul status kelulusan sukses.
        status_tone = "success"  # Memilih nada warna success untuk kartu ringkasan.
        recommendation = (  # Menyusun ringkasan pencapaian skor gizi dan sisa saldo akhir.
            f"Strategi makan berhasil menjaga skor kesehatan di {gizi_akhir:.0f}/100 "
            f"(target {target:.0f}) dengan sisa saldo Rp{state.env.saldo:,.0f}."
        )
    elif state.done:  # Memeriksa apakah episode bertahan 30 hari namun skor gizi di bawah target.
        graduation_status = "bertahan_bawah_target"  # Menetapkan status kelulusan bertahan di bawah target.
        status_label = "Bertahan 30 Hari (Skor Kesehatan di Bawah Target)"  # Menetapkan judul status bertahan dengan catatan.
        status_tone = "warning"  # Memilih nada warna warning untuk kartu ringkasan.
        recommendation = (  # Menyusun saran peningkatan asupan gizi saat pace surplus.
            f"Berhasil bertahan sampai hari ke-30, namun skor gizi ({gizi_akhir:.0f}) masih di bawah target ({target:.0f}). "
            "Sisipkan lebih banyak porsi Mode Warteg atau Mode Sehat saat pace anggaran surplus."
        )
    else:  # Menangani kondisi ketika simulasi masih berlangsung dan belum selesai.
        graduation_status = "berjalan"  # Menetapkan status progres masih berjalan.
        status_label = "Simulasi Sedang Berjalan"  # Menetapkan judul status simulasi aktif.
        status_tone = "info"  # Memilih nada warna info untuk status berjalan.
        recommendation = "Lanjutkan simulasi hingga akhir bulan untuk melihat status kelulusan."  # Memberi arahan agar pengguna melanjutkan simulasi.

    if df.empty:  # Memeriksa apakah belum ada catatan langkah sama sekali.
        darurat_days = warteg_days = sultan_days = puasa_days = 0  # Mengatur seluruh hitungan hari per tier ke nol.
        total_kiriman = total_pengeluaran = 0.0  # Mengatur total nominal event ke nol.
        days_completed = 0  # Mengatur jumlah hari selesai ke nol.
    else:  # Menghitung statistik jumlah hari unik dan total event dari riwayat langkah.
        darurat_days = int(df.loc[(~df["skipped"]) & (df["tier_used"] == 0), "day"].nunique())  # Menghitung jumlah hari unik yang memakai Mode Darurat.
        warteg_days = int(df.loc[(~df["skipped"]) & (df["tier_used"] == 1), "day"].nunique())  # Menghitung jumlah hari unik yang memakai Mode Warteg.
        sultan_days = int(df.loc[(~df["skipped"]) & (df["tier_used"] == 2), "day"].nunique())  # Menghitung jumlah hari unik yang memakai Mode Sehat/Sultan.
        puasa_days = int(df.loc[df["skipped"], "day"].nunique())  # Menghitung jumlah hari unik yang mengalami puasa.
        total_kiriman = float(df["event_kiriman"].sum())  # Menjumlahkan seluruh nominal uang kiriman sepanjang episode.
        total_pengeluaran = float(df["event_pengeluaran"].sum())  # Menjumlahkan seluruh nominal pengeluaran mendadak sepanjang episode.
        days_completed = int(df["day"].max())  # Mengambil nomor hari tertinggi yang telah dicapai.

    env_summary = state.env.episode_summary()  # Mengambil ringkasan metrik agregat langsung dari environment.
    return {  # Mengembalikan kamus lengkap ringkasan status, keuangan, tier, dan nutrisi.
        "done": state.done,  # Menyertakan status apakah episode telah selesai.
        "end_reason": end_reason,  # Menyertakan alasan berakhirnya episode.
        "graduation_status": graduation_status,  # Menyertakan kode status kelulusan.
        "status_label": status_label,  # Menyertakan label judul status untuk UI.
        "status_tone": status_tone,  # Menyertakan kategori warna badge status.
        "recommendation": recommendation,  # Menyertakan teks rekomendasi atau rangkuman hasil.
        "days_completed": days_completed,  # Menyertakan jumlah hari yang telah disimulasikan.
        "steps_completed": int(state.env.t),  # Menyertakan jumlah langkah makan yang telah selesai.
        "total_steps": int(state.env.total_steps),  # Menyertakan total langkah maksimal dalam satu bulan.
        "budget_awal": float(env_summary["budget_awal"]),  # Menyertakan nominal anggaran awal episode.
        "total_spent": float(env_summary["total_spent"]),  # Menyertakan total pengeluaran makan sejauh ini.
        "sisa_uang": float(env_summary["sisa_uang"]),  # Menyertakan sisa saldo uang saat ini.
        "gizi_akhir": gizi_akhir,  # Menyertakan skor gizi terkini.
        "target_gizi_min": target,  # Menyertakan target skor gizi minimum.
        "n_skip": int(env_summary["n_skip"]),  # Menyertakan jumlah total kejadian puasa.
        "tier_counts": {  # Menyusun kamus jumlah porsi untuk tiap tier dan puasa.
            "darurat": int(state.env.tier_counts[0]),  # Menyertakan total porsi Mode Darurat.
            "warteg": int(state.env.tier_counts[1]),  # Menyertakan total porsi Mode Warteg.
            "sultan": int(state.env.tier_counts[2]),  # Menyertakan total porsi Mode Sehat/Sultan.
            "puasa": int(state.env.n_skip),  # Menyertakan total kejadian puasa.
        },
        "tier_days": {  # Menyusun kamus jumlah hari unik munculnya tiap tier dan puasa.
            "darurat": darurat_days,  # Menyertakan jumlah hari unik Mode Darurat.
            "warteg": warteg_days,  # Menyertakan jumlah hari unik Mode Warteg.
            "sultan": sultan_days,  # Menyertakan jumlah hari unik Mode Sehat/Sultan.
            "puasa": puasa_days,  # Menyertakan jumlah hari unik terjadinya puasa.
        },
        "avg_calories": float(env_summary["avg_calories"]),  # Menyertakan rata-rata kalori per porsi terkonsumsi.
        "avg_proteins": float(env_summary["avg_proteins"]),  # Menyertakan rata-rata protein per porsi terkonsumsi.
        "avg_fat": float(env_summary["avg_fat"]),  # Menyertakan rata-rata lemak per porsi terkonsumsi.
        "avg_carbohydrate": float(env_summary["avg_carbohydrate"]),  # Menyertakan rata-rata karbohidrat per porsi terkonsumsi.
        "total_reward": float(state.total_reward),  # Menyertakan total reward RL terakumulasi.
        "total_kiriman": total_kiriman,  # Menyertakan total pemasukan dari event kiriman.
        "total_pengeluaran_mendadak": total_pengeluaran,  # Menyertakan total beban dari event pengeluaran mendadak.
    }


@st.cache_data(show_spinner=False)  # Meng-cache hasil pembacaan CSV katalog menu di memori Streamlit.
def load_catalog_df(catalog_path: str | None = None) -> pd.DataFrame:  # Mendefinisikan fungsi pemuat DataFrame katalog menu untuk tab eksplorasi katalog.
    """Load cleaned menu catalog CSV for catalog explorer view; return empty DataFrame if unreadable."""
    path = Path(catalog_path) if catalog_path else DEFAULT_CATALOG_PATH  # Memilih path katalog kustom atau default.
    if not path.exists():  # Memeriksa apakah berkas CSV katalog tersedia di disk.
        return pd.DataFrame()  # Mengembalikan DataFrame kosong jika berkas tidak ditemukan.
    try:  # Memulai blok pembacaan berkas CSV katalog menu.
        df = pd.read_csv(path)  # Membaca berkas CSV menjadi DataFrame pandas.
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):  # Menangkap galat pembacaan berkas, CSV kosong, atau format rusak.
        return pd.DataFrame()  # Mengembalikan DataFrame kosong secara aman jika gagal membaca.
    return df.reset_index(drop=True)  # Mengembalikan DataFrame katalog dengan indeks yang di-reset rapi.


@st.cache_data(show_spinner=False)  # Meng-cache hasil pembacaan berkas JSON benchmark tunggal.
def load_benchmark_results(results_path: str | None = None) -> Optional[dict]:  # Mendefinisikan fungsi pemuat satu berkas results.json untuk tampilan benchmark.
    """Load a single results.json (explicit path, root default, or first valid experiment)."""
    if results_path is not None:  # Memeriksa apakah pemanggil memberikan path eksplisit berkas results.json.
        path = Path(results_path)  # Mengonversi path eksplisit menjadi objek Path.
        if not path.exists():  # Memeriksa apakah berkas pada path eksplisit tersebut ada.
            return None  # Mengembalikan None jika berkas tidak ditemukan.
        try:  # Memulai blok pembacaan dan parsing berkas JSON eksplisit.
            return json.loads(path.read_text(encoding="utf-8"))  # Membaca dan mengembalikan kamus isi berkas JSON.
        except (OSError, json.JSONDecodeError):  # Menangkap galat pembacaan berkas atau format JSON rusak.
            return None  # Mengembalikan None jika berkas gagal dibaca.

    for exp_id in ("ppo-pinaltyStreak-eventsOff", "ppo-eventsOff", "ppo-entCoef0.002-pinaltyStreak-eventsOn"):  # Menelusuri urutan folder eksperimen prioritas utama.
        candidate = MODELS_DIR / exp_id / "results.json"  # Menyusun path kandidat results.json pada folder eksperimen tersebut.
        if candidate.is_file():  # Memeriksa apakah berkas results.json kandidat tersedia.
            try:  # Memulai blok pembacaan berkas JSON kandidat prioritas.
                return json.loads(candidate.read_text(encoding="utf-8"))  # Membaca dan mengembalikan isi results.json kandidat pertama yang valid.
            except (OSError, json.JSONDecodeError):  # Mengabaikan kandidat yang rusak agar lanjut ke kandidat berikutnya.
                pass  # Melanjutkan pencarian ke eksperimen kandidat selanjutnya.

    if DEFAULT_RESULTS_PATH.is_file():  # Memeriksa keberadaan results.json cadangan di root folder models/.
        try:  # Memulai blok pembacaan berkas results.json cadangan.
            return json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))  # Membaca dan mengembalikan isi results.json cadangan.
        except (OSError, json.JSONDecodeError):  # Menangkap galat pembacaan atau parsing JSON cadangan.
            return None  # Mengembalikan None jika berkas cadangan juga rusak.

    for exp in discover_experiments():  # Menelusuri seluruh folder eksperimen lain yang ditemukan di models/.
        if exp["results"] is not None:  # Memeriksa apakah eksperimen memiliki kamus results yang valid.
            return exp["results"]  # Mengembalikan hasil evaluasi dari eksperimen valid pertama.
    return None  # Mengembalikan None jika tidak ada satu pun berkas results.json yang ditemukan.


@st.cache_data(show_spinner=False)  # Meng-cache ringkasan benchmark seluruh eksperimen di Streamlit.
def load_all_experiments_benchmark(models_dir: str | None = None) -> dict:  # Mendefinisikan fungsi pemuat dan pengagregasi seluruh results.json di models/.
    """Load and summarize all tracked experiment results.json folders under models/."""
    exps = [e for e in discover_experiments(models_dir) if e["results"] is not None]  # Mengumpulkan semua eksperimen yang memiliki data results.json valid.
    summary_rows: list[dict] = []  # Menyiapkan daftar baris ringkasan tabel perbandingan lintas eksperimen.
    by_id: dict[str, dict] = {}  # Menyiapkan kamus pengindeksan metadata eksperimen berdasarkan exp_id.

    for exp in exps:  # Melakukan iterasi pada setiap eksperimen yang memiliki hasil evaluasi.
        rl = exp["rl_mean"]  # Mengambil metrik rata-rata agen RL dari eksperimen tersebut.
        rl_std = exp["rl_std"]  # Mengambil nilai standar deviasi metrik agen RL.
        rule = exp["rule_pace_gizi"]  # Mengambil metrik baseline Rule Pace-Gizi pada skenario yang sama.
        args = exp["args"]  # Mengambil argumen pelatihan dari results.json.
        algo_code = exp["algo"]  # Mengambil kode algoritma eksperimen ('ppo' atau 'mc').
        algo_group = (  # Menentukan kelompok tampilan algoritma dan arsitektur model.
            "Monte-Carlo Tabular"
            if algo_code == "mc"
            else ("Deep PPO [64, 64]" if exp["net_arch"] == "[64, 64]" else "MaskablePPO [64]")  # Membedakan kelompok Deep PPO dan MaskablePPO standar.
        )
        rl_ret = float(rl.get("return", 0.0))  # Mengambil nilai return rata-rata agen RL.
        rule_ret = float(rule.get("return", 0.0))  # Mengambil nilai return rata-rata Rule Pace-Gizi.
        ent_val = exp["ent_coef"]  # Mengambil nilai koefisien entropi dari metadata eksperimen.
        ent_str = "-" if algo_code == "mc" else f"{float(ent_val):g}"  # Memformat ent_coef menjadi string ringkas atau tanda strip untuk Monte-Carlo.

        row = {  # Menyusun satu baris ringkasan metrik eksperimen untuk tampilan komparasi.
            "exp_id": exp["exp_id"],  # Menyimpan ID unik eksperimen.
            "label": exp["label"],  # Menyimpan label tampilan eksperimen.
            "algo": algo_code,  # Menyimpan kode algoritma.
            "algo_group": algo_group,  # Menyimpan nama kelompok arsitektur/algoritma.
            "net_arch": exp["net_arch"],  # Menyimpan keterangan arsitektur jaringan atau tabular.
            "enable_events": bool(exp["events"]),  # Menyimpan status apakah event acak aktif pada eksperimen ini.
            "penalty_streak": bool(exp["penalty_streak"]),  # Menyimpan status apakah penalti streak aktif pada eksperimen ini.
            "ent_coef": ent_str,  # Menyimpan string nilai koefisien entropi.
            "steps_or_episodes": int(args.get("episodes") if algo_code == "mc" else (args.get("timesteps") or 600_000)),  # Menyimpan jumlah episode atau timesteps pelatihan.
            "n_eval": int(args.get("n_eval") or 300),  # Menyimpan jumlah episode evaluasi offline.
            "seeds": int(args.get("seeds") or len(exp["rl_per_seed"]) or 1),  # Menyimpan jumlah seed yang dievaluasi.
            "survive": float(rl.get("survive", 0.0)) * 100.0,  # Mengonversi rasio survival rate RL menjadi persentase.
            "return": rl_ret,  # Menyimpan rata-rata return agen RL.
            "return_std": float(rl_std.get("return", 0.0)),  # Menyimpan standar deviasi return antar seed.
            "gizi_akhir": float(rl.get("gizi_akhir", 0.0)),  # Menyimpan rata-rata skor gizi akhir bulan.
            "sisa_uang": float(rl.get("sisa_uang", 0.0)),  # Menyimpan rata-rata sisa uang akhir bulan.
            "puasa": float(rl.get("puasa", 0.0)),  # Menyimpan rata-rata frekuensi puasa per episode.
            "pakai_t0": float(rl.get("pakai_t0", 0.0)) * 100.0,  # Mengonversi proporsi pemakaian Tier 0 menjadi persentase.
            "pakai_t1": float(rl.get("pakai_t1", 0.0)) * 100.0,  # Mengonversi proporsi pemakaian Tier 1 menjadi persentase.
            "pakai_t2": float(rl.get("pakai_t2", 0.0)) * 100.0,  # Mengonversi proporsi pemakaian Tier 2 menjadi persentase.
            "rule_return": rule_ret,  # Menyimpan nilai return pembanding Rule Pace-Gizi.
            "delta_vs_rule": rl_ret - rule_ret,  # Menghitung selisih performa return RL dibandingkan Rule Pace-Gizi.
            "best_seed": int(exp["best_seed"]),  # Menyimpan indeks seed terbaik pada eksperimen ini.
            "has_demo": bool(exp["has_demo"]),  # Menyimpan penanda ketersediaan berkas demo_episode.txt.
        }
        summary_rows.append(row)  # Menambahkan baris ringkasan eksperimen ke daftar summary_rows.
        by_id[exp["exp_id"]] = exp  # Mendaftarkan metadata lengkap eksperimen ke indeks by_id.

    return {"experiments": exps, "by_id": by_id, "summary_rows": summary_rows}  # Mengembalikan bundel daftar eksperimen, indeks per ID, dan baris ringkasan.


@st.cache_data(show_spinner=False)  # Meng-cache pembacaan teks demo rollout episode.
def load_demo_episode_text(exp_id: str, models_dir: str | None = None) -> Optional[str]:  # Mendefinisikan fungsi pembaca berkas demo_episode.txt dengan validasi keamanan path.
    """Safely read demo_episode.txt for an allowlisted discovered experiment folder."""
    if not exp_id or any(sep in exp_id for sep in ("/", "\\", "..")):  # Menolak exp_id kosong atau yang mengandung karakter traversal direktori.
        return None  # Mengembalikan None jika exp_id tidak lolos validasi awal.
    root = (Path(models_dir) if models_dir is not None else MODELS_DIR).resolve()  # Menentukan path absolut direktori root models.
    valid_ids = {e["exp_id"] for e in discover_experiments(root)}  # Mengumpulkan himpunan ID eksperimen sah yang terdeteksi di dalam root.
    if exp_id not in valid_ids:  # Memastikan exp_id termasuk ke dalam daftar eksperimen yang terverifikasi.
        return None  # Mengembalikan None jika exp_id tidak ada dalam allowlist eksperimen.

    target = (root / exp_id / "demo_episode.txt").resolve()  # Menyusun dan menormalisasi path absolut menuju berkas demo_episode.txt.
    if target.parent.parent != root or not target.is_file():  # Memastikan berkas target tetap berada tepat di bawah root dan benar-benar ada.
        return None  # Mengembalikan None jika validasi direktori induk gagal atau berkas tidak ada.
    try:  # Memulai blok pembacaan teks demo_episode.txt.
        return target.read_text(encoding="utf-8")  # Membaca dan mengembalikan isi teks demo rollout dalam encoding UTF-8.
    except OSError:  # Menangkap galat sistem berkas saat membaca demo_episode.txt.
        return None  # Mengembalikan None jika berkas gagal dibaca.
