"""
Sidebar configuration controls and st.session_state episode synchronization.
"""  # Mendokumentasikan modul kontrol konfigurasi sidebar dan sinkronisasi state episode Streamlit.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import streamlit as st  # Mengimpor Streamlit untuk merender komponen input di panel sidebar.

try:  # Memulai blok impor dari namespace src.backend dan src.ui saat dijalankan dari root.
    from src.backend import (  # Mengimpor konstanta, kelas state, dan fungsi backend yang dibutuhkan sidebar.
        POLICY_LABELS,  # Mengimpor label tampilan berbahasa Indonesia untuk opsi strategi.
        SimulationConfig,  # Mengimpor dataclass penyimpan parameter konfigurasi simulasi.
        SimulationState,  # Mengimpor dataclass penyimpan state episode berjalan.
        create_simulation,  # Mengimpor fungsi pembuat episode simulasi baru.
        discover_experiments,  # Mengimpor fungsi pemindai folder eksperimen model di models/.
    )
    from src.backend._env_compat import EVAL_SEED0  # Mengimpor nilai random seed evaluasi bawaan.
    from src.ui.styles import fmt_idr  # Mengimpor fungsi pemformat nominal Rupiah untuk teks keterangan anggaran.
except ImportError:  # Menangani impor relatif ketika modul dijalankan dari dalam direktori src.
    from backend import (  # Mengimpor simbol backend melalui namespace backend.
        POLICY_LABELS,  # Mengimpor label tampilan opsi strategi.
        SimulationConfig,  # Mengimpor dataclass konfigurasi simulasi.
        SimulationState,  # Mengimpor dataclass state simulasi.
        create_simulation,  # Mengimpor fungsi pembuat simulasi baru.
        discover_experiments,  # Mengimpor fungsi pemindai eksperimen model.
    )
    from backend._env_compat import EVAL_SEED0  # Mengimpor seed evaluasi bawaan melalui namespace backend.
    from ui.styles import fmt_idr  # Mengimpor fungsi pemformat Rupiah melalui namespace ui.

STATE_KEY = "survive_sim_state"  # Menetapkan kunci tetap di st.session_state untuk menyimpan objek SimulationState aktif.

_MEAL_MODE_OPTIONS = {  # Memetakan label pilihan pola makan harian ke jumlah makan per hari (3 atau 2).
    "3x sehari (Pagi, Siang, Malam: 90 langkah)": 3,  # Memetakan opsi pola makan 3 kali sehari menjadi nilai integer 3.
    "2x sehari (Pagi & Malam: 60 langkah)": 2,  # Memetakan opsi pola makan 2 kali sehari menjadi nilai integer 2.
}

_SEED_LABELS = {  # Memetakan kode pilihan mode seed ke label ramah pengguna di dropdown sidebar.
    "best": "Seed Terbaik (Otomatis)",  # Menjelaskan mode pemilihan seed dengan return tertinggi secara otomatis.
    "ensemble": "Ensemble Majority Voting (3 Seed)",  # Menjelaskan mode penggabungan 3 seed PPO melalui voting mayoritas.
    "0": "Seed 0",  # Memberikan label untuk model seed ke-0.
    "1": "Seed 1",  # Memberikan label untuk model seed ke-1.
    "2": "Seed 2",  # Memberikan label untuk model seed ke-2.
}


def _config_signature(cfg: SimulationConfig) -> tuple:  # Mendefinisikan helper pembuat tuple tanda tangan konfigurasi untuk mendeteksi perubahan input.
    return (  # Mengembalikan tuple seluruh field penting SimulationConfig agar mudah dibandingkan.
        cfg.policy_type,  # Menyertakan jenis strategi atau agen yang dipilih.
        cfg.experiment_id,  # Menyertakan ID varian eksperimen model yang dipilih.
        str(cfg.seed_choice),  # Menyertakan mode pemilihan seed model sebagai string.
        float(cfg.budget_awal),  # Menyertakan modal uang saku awal dalam float.
        float(cfg.target_gizi_min),  # Menyertakan target skor gizi minimum akhir bulan.
        int(cfg.meals_per_day),  # Menyertakan jumlah frekuensi makan per hari.
        float(cfg.gizi_awal),  # Menyertakan nilai skor gizi awal simulasi.
        bool(cfg.enable_events),  # Menyertakan status aktif/tidaknya event acak tengah bulan.
        int(cfg.seed),  # Menyertakan nilai random seed environment.
    )


def render_sidebar() -> SimulationState:  # Mendefinisikan fungsi perender panel sidebar dan pengembali state simulasi tersinkronisasi.
    """Render simulation inputs in the sidebar and keep st.session_state synced."""
    all_exps = discover_experiments()  # Memuat daftar metadata seluruh eksperimen model yang tersedia di disk.

    with st.sidebar:  # Membuka konteks container sidebar Streamlit.
        st.markdown("### Pengaturan Simulasi")  # Menampilkan judul bagian pengaturan di sidebar.
        st.caption("Atur uang saku bulanan, target kesehatan, dan pola makan sebelum memulai simulasi.")  # Menampilkan teks petunjuk singkat di bawah judul sidebar.

        policy_keys = list(POLICY_LABELS.keys())  # Mengambil daftar kunci seluruh strategi yang tersedia di POLICY_LABELS.
        policy_type = st.selectbox(  # Merender dropdown pemilihan strategi atau agen pengambil keputusan.
            "Strategi / Agen Pengambil Keputusan",  # Menetapkan label dropdown strategi.
            options=policy_keys,  # Mengisi pilihan dropdown dengan daftar kunci strategi.
            index=0,  # Menetapkan pilihan awal ke strategi pertama ('ppo').
            format_func=lambda k: POLICY_LABELS[k],  # Menampilkan nama lengkap strategi sesuai kamus POLICY_LABELS.
            key="sb_policy_type",  # Menetapkan kunci session_state widget dropdown strategi.
        )

        experiment_id = "auto"  # Menetapkan nilai bawaan ID eksperimen ke mode otomatis.
        seed_choice = "best"  # Menetapkan nilai bawaan mode seed ke seed terbaik.
        if policy_type in ("ppo", "mc"):  # Menampilkan kontrol pemilihan varian eksperimen dan seed hanya saat agen RL dipilih.
            matching = [e for e in all_exps if e["algo"] == policy_type and e["seed_files"]]  # Menyaring eksperimen yang cocok dengan algoritma terpilih dan memiliki berkas bobot.
            exp_labels: dict[str, str] = {"auto": "Otomatis (Terbaik sesuai Event)"}  # Memulai kamus label pilihan eksperimen dengan opsi Otomatis.
            for exp in matching:  # Mengiterasi setiap eksperimen yang cocok untuk menyusun label statistiknya.
                rl = exp.get("rl_mean") or {}  # Mengambil ringkasan metrik rata-rata evaluasi RL eksperimen tersebut.
                surv_pct = float(rl.get("survive", 0.0)) * 100.0  # Mengonversi rasio survival rate menjadi persentase.
                ret_val = float(rl.get("return", 0.0))  # Mengambil nilai return evaluasi rata-rata eksperimen tersebut.
                exp_labels[exp["exp_id"]] = f"{exp['label']} (Survive {surv_pct:.1f}% • Ret {ret_val:.2f})"  # Menyusun label pilihan lengkap dengan metrik survival dan return.

            exp_keys = list(exp_labels.keys())  # Mengambil daftar ID eksperimen yang valid untuk dropdown.
            if st.session_state.get("sb_experiment_id") not in exp_keys:  # Memastikan nilai tersimpan di session_state tetap valid saat ganti algoritma.
                st.session_state["sb_experiment_id"] = "auto"  # Mengembalikan pilihan varian eksperimen ke 'auto' jika opsi lama tidak cocok.

            experiment_id = st.selectbox(  # Merender dropdown pemilihan varian model eksperimen.
                "Varian Model Eksperimen",  # Menetapkan label dropdown varian model.
                options=exp_keys,  # Mengisi opsi dengan daftar ID eksperimen yang tersedia.
                format_func=lambda k: exp_labels[k],  # Memformat tampilan opsi menggunakan label informatif.
                key="sb_experiment_id",  # Menetapkan kunci widget session_state untuk varian eksperimen.
                help="Pilih hasil eksperimen tertentu dari folder models/ atau biarkan Otomatis menyesuaikan status Event.",  # Menampilkan tooltip penjelasan opsi varian eksperimen.
            )

            seed_options = ["best", "ensemble", "0", "1", "2"] if policy_type == "ppo" else ["best", "0", "1", "2"]  # Menentukan opsi mode seed dengan menyertakan ensemble khusus untuk PPO.
            if st.session_state.get("sb_seed_choice") not in seed_options:  # Memeriksa validitas mode seed yang tersimpan saat beralih antara PPO dan Monte-Carlo.
                st.session_state["sb_seed_choice"] = "best"  # Mengatur ulang mode seed ke 'best' jika pilihan sebelumnya tidak berlaku.

            seed_choice = st.selectbox(  # Merender dropdown pemilihan mode seed model RL.
                "Mode Seed Model",  # Menetapkan label dropdown mode seed.
                options=seed_options,  # Mengisi daftar opsi mode seed yang diizinkan.
                format_func=lambda k: _SEED_LABELS.get(k, f"Seed {k}"),  # Memformat kode seed menjadi label yang mudah dibaca.
                key="sb_seed_choice",  # Menetapkan kunci widget session_state untuk mode seed.
                help="Seed Terbaik memilih seed dengan return evaluasi tertinggi; Ensemble menggabungkan 3 seed via majority voting.",  # Memberikan tooltip penjelasan perbedaan seed terbaik dan ensemble.
            )

        st.markdown("#### Parameter Utama (MVP)")  # Menampilkan subjudul kelompok parameter utama simulasi.

        budget_awal = st.slider(  # Merender slider pengatur total uang saku bulanan awal.
            "Total Uang Saku Bulanan (Rp)",  # Menetapkan label slider uang saku bulanan.
            min_value=500_000,  # Menetapkan batas minimum uang saku sebesar Rp500.000.
            max_value=2_500_000,  # Menetapkan batas maksimum uang saku sebesar Rp2.500.000.
            value=1_300_000,  # Menetapkan nilai awal slider sebesar Rp1.300.000.
            step=50_000,  # Menetapkan kelipatan geser slider sebesar Rp50.000.
            key="sb_budget_awal",  # Menetapkan kunci widget session_state untuk uang saku awal.
        )
        st.caption(f"Anggaran awal: **{fmt_idr(budget_awal)}** (~{fmt_idr(budget_awal / 30)}/hari)")  # Menampilkan konversi anggaran awal beserta rata-rata harian selama 30 hari.

        target_gizi_min = st.slider(  # Merender slider pengatur target skor kesehatan minimum akhir bulan.
            "Target Kesehatan Minimum",  # Menetapkan label slider target kesehatan.
            min_value=50,  # Menetapkan nilai minimum target skor kesehatan ke 50.
            max_value=90,  # Menetapkan nilai maksimum target skor kesehatan ke 90.
            value=70,  # Menetapkan nilai bawaan target skor kesehatan ke 70.
            step=5,  # Menetapkan langkah kelipatan 5 poin pada slider.
            key="sb_target_gizi_min",  # Menetapkan kunci widget session_state untuk target kesehatan.
            help="Ambang kelulusan skor kesehatan di akhir bulan (juga tampil sebagai garis target grafik).",  # Menampilkan tooltip fungsi target kesehatan minimum.
        )

        meal_label = st.radio(  # Merender pilihan tombol radio untuk pola frekuensi makan harian.
            "Pola Makan Harian",  # Menetapkan label pilihan pola makan.
            options=list(_MEAL_MODE_OPTIONS.keys()),  # Mengisi opsi dengan dua label pola makan (3x dan 2x sehari).
            index=0,  # Memilih pola 3x sehari sebagai pilihan awal.
            key="sb_meal_mode",  # Menetapkan kunci widget session_state untuk pola makan.
        )
        meals_per_day = _MEAL_MODE_OPTIONS[meal_label]  # Mengonversi label radio terpilih menjadi nilai integer 3 atau 2.

        gizi_awal = st.slider(  # Merender slider pengatur skor gizi awal di hari pertama.
            "Skor Gizi Awal",  # Menetapkan label slider skor gizi awal.
            min_value=30,  # Menetapkan batas bawah skor gizi awal ke 30.
            max_value=100,  # Menetapkan batas atas skor gizi awal ke 100.
            value=70,  # Menetapkan nilai bawaan skor gizi awal ke 70.
            step=5,  # Menetapkan kelipatan geser 5 poin.
            key="sb_gizi_awal",  # Menetapkan kunci widget session_state untuk skor gizi awal.
        )

        with st.expander("Pengaturan Lanjutan (Pendukung)", expanded=False):  # Membuka bagian lipat untuk parameter pendukung seperti seed dan event acak.
            seed = int(  # Mengonversi nilai input angka seed menjadi bilangan bulat Python.
                st.number_input(  # Merender input numerik untuk menentukan random seed simulasi.
                    "Random Seed",  # Menetapkan label input random seed.
                    min_value=0,  # Menetapkan batas minimum random seed ke 0.
                    max_value=999_999,  # Menetapkan batas maksimum random seed ke 999.999.
                    value=EVAL_SEED0,  # Menetapkan nilai awal seed menggunakan EVAL_SEED0.
                    step=1,  # Menetapkan kenaikan langkah input sebesar 1.
                    key="sb_seed",  # Menetapkan kunci widget session_state untuk random seed.
                    help="Menjaga urutan menu acak tetap sama untuk kebutuhan demo.",  # Menjelaskan fungsi random seed untuk konsistensi demo.
                )
            )
            enable_events = st.checkbox(  # Merender kotak centang untuk mengaktifkan event acak tengah bulan.
                "Aktifkan Event Acak Tengah Bulan",  # Menetapkan label kotak centang event acak.
                value=False,  # Menetapkan status awal event acak sebagai nonaktif.
                key="sb_enable_events",  # Menetapkan kunci widget session_state untuk status event acak.
                help="Simulasi kiriman uang tambahan (hari 10-20) dan pengeluaran mendadak harian (5%).",  # Menjelaskan mekanisme event kiriman dan pengeluaran mendadak.
            )

        config = SimulationConfig(  # Menyusun objek SimulationConfig terbaru dari seluruh nilai kontrol sidebar.
            policy_type=policy_type,  # Meneruskan strategi/agen terpilih.
            budget_awal=float(budget_awal),  # Meneruskan modal uang saku awal.
            target_gizi_min=float(target_gizi_min),  # Meneruskan ambang target kesehatan minimum.
            meals_per_day=int(meals_per_day),  # Meneruskan pola makan per hari.
            gizi_awal=float(gizi_awal),  # Meneruskan skor gizi awal episode.
            enable_events=bool(enable_events),  # Meneruskan status aktif/tidaknya event acak.
            seed=seed,  # Meneruskan nilai random seed.
            experiment_id=experiment_id,  # Meneruskan ID varian eksperimen RL terpilih.
            seed_choice=str(seed_choice),  # Meneruskan mode seed model RL terpilih.
        )

        reset_clicked = st.button(  # Merender tombol untuk memulai ulang episode simulasi secara manual.
            "Reset / Mulai Episode Baru",  # Menetapkan teks tombol reset di sidebar.
            width="stretch",  # Mengatur lebar tombol mengikuti lebar penuh sidebar.
            key="sb_reset_sim",  # Menetapkan kunci widget tombol reset sidebar.
        )

        existing: SimulationState | None = st.session_state.get(STATE_KEY)  # Mengambil instance SimulationState yang tersimpan di session_state jika ada.
        if (  # Memeriksa kondisi apakah episode simulasi perlu dibuat ulang.
            existing is None
            or reset_clicked
            or _config_signature(existing.config) != _config_signature(config)  # Membandingkan tanda tangan konfigurasi lama dan baru.
        ):
            existing = create_simulation(config)  # Membuat episode simulasi baru dengan konfigurasi terkini.
            st.session_state[STATE_KEY] = existing  # Menyimpan state episode baru ke dalam session_state Streamlit.

        if existing.fallback_notice:  # Memeriksa apakah inisialisasi state memicu pesan pengalihan fallback.
            st.info(existing.fallback_notice)  # Menampilkan kotak informasi fallback di sidebar.

        st.markdown("---")  # Menampilkan garis pemisah horizontal di bagian bawah sidebar.
        st.caption("Katalog: `data/menu_catalog_clean.csv` (331 menu)")  # Menampilkan keterangan sumber berkas katalog menu.
        if existing.resolved_model_label:  # Memeriksa apakah model RL atau fallback memiliki label aktif.
            st.caption(f"Model aktif: `{existing.resolved_model_label}`")  # Menampilkan nama model aktif yang sedang digunakan episode.

    return st.session_state[STATE_KEY]  # Mengembalikan objek SimulationState aktif dari session_state.
