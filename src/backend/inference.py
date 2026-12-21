"""
Cached model loaders, experiment registry, and unified predict_action() adapter
for Streamlit UI.

Supports MaskablePPO ([64] and legacy [64, 64], single seed or 3-seed majority
voting ensemble), Tabular Monte-Carlo Q-tables, rule_pace_gizi heuristic,
static tier baselines (always_0/1/2), and safe graceful fallback if weights or
heavy dependencies are missing.
"""  # Mendokumentasikan modul inferensi, pemuat model ter-cache, dan registri eksperimen.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import json  # Mengimpor modul json untuk membaca berkas hasil evaluasi results.json.
from pathlib import Path  # Mengimpor kelas Path untuk operasi path berkas dan folder model.
from typing import Optional  # Mengimpor tipe Optional untuk nilai yang boleh None.

import numpy as np  # Mengimpor NumPy untuk operasi array observasi, Q-table, dan voting.
import streamlit as st  # Mengimpor Streamlit untuk dekorator caching data dan resource.

try:  # Memulai blok impor dari paket src.backend saat dijalankan dari root.
    from src.backend._env_compat import (  # Mengimpor dependensi environment dari jembatan kompatibilitas.
        REPO_ROOT,  # Mengimpor path absolut direktori root repositori.
        Discretizer,  # Mengimpor diskretizer observasi untuk indeks state Q-table.
        SurviveAkhirBulanEnv,  # Mengimpor kelas environment simulasi makan.
        safe_action_masks,  # Mengimpor fungsi pengambil mask aksi valid untuk PPO.
        valid_actions,  # Mengimpor fungsi pengambil indeks tier yang terjangkau saldo.
    )
except ImportError:  # Menangani impor relatif ketika aplikasi dijalankan dari dalam direktori src.
    from backend._env_compat import (  # Mengimpor dependensi environment melalui namespace backend.
        REPO_ROOT,  # Mengimpor path absolut direktori root repositori.
        Discretizer,  # Mengimpor diskretizer observasi untuk indeks state Q-table.
        SurviveAkhirBulanEnv,  # Mengimpor kelas environment simulasi makan.
        safe_action_masks,  # Mengimpor fungsi pengambil mask aksi valid untuk PPO.
        valid_actions,  # Mengimpor fungsi pengambil indeks tier yang terjangkau saldo.
    )

MODELS_DIR = REPO_ROOT / "models"  # Menentukan direktori utama penyimpanan bobot model dan hasil eksperimen.

DEFAULT_MODEL_CANDIDATES = (  # Mendefinisikan urutan berkas model PPO cadangan di root folder models.
    MODELS_DIR / "ppo_anak_kos.zip",  # Menambahkan jalur kandidat bobot PPO bernama ppo_anak_kos.zip.
    MODELS_DIR / "ppo_seed0.zip",  # Menambahkan jalur kandidat bobot PPO seed 0.
    MODELS_DIR / "ppo_seed1.zip",  # Menambahkan jalur kandidat bobot PPO seed 1.
    MODELS_DIR / "ppo_seed2.zip",  # Menambahkan jalur kandidat bobot PPO seed 2.
)

DEFAULT_QTABLE_CANDIDATES = (  # Mendefinisikan urutan berkas Q-table Monte-Carlo cadangan di root folder models.
    MODELS_DIR / "qtable_mc_seed0.npy",  # Menambahkan jalur kandidat Q-table seed 0.
    MODELS_DIR / "qtable_mc_seed1.npy",  # Menambahkan jalur kandidat Q-table seed 1.
    MODELS_DIR / "qtable_mc_seed2.npy",  # Menambahkan jalur kandidat Q-table seed 2.
)

EXPERIMENT_PRESETS: dict[str, dict] = {  # Mendefinisikan metadata bawaan untuk seluruh folder eksperimen resmi.
    "ppo-pinaltyStreak-eventsOff": {  # Memulai entri preset PPO dengan streak penalty dan events mati.
        "label": "PPO [64] • Streak Penalty • Events Off",  # Menetapkan label ringkas untuk tampilan UI.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64]",  # Mencatat arsitektur jaringan saraf satu hidden layer 64 unit.
        "events": False,  # Menandai bahwa model dilatih tanpa event acak.
        "penalty_streak": True,  # Menandai bahwa penalti streak darurat aktif saat pelatihan.
        "ent_coef": 0.01,  # Mencatat koefisien entropi eksplorasi PPO sebesar 0.01.
        "recommended": True,  # Menandai varian ini sebagai model yang direkomendasikan.
    },
    "ppo-eventsOff": {  # Memulai entri preset PPO standar dengan events mati.
        "label": "PPO [64] • Events Off",  # Menetapkan label tampilan varian PPO Events Off.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64]",  # Mencatat arsitektur jaringan [64].
        "events": False,  # Menandai pelatihan tanpa event acak.
        "penalty_streak": False,  # Menandai penalti streak tidak diaktifkan.
        "ent_coef": 0.01,  # Mencatat nilai ent_coef sebesar 0.01.
        "recommended": True,  # Menandai varian ini sebagai model yang direkomendasikan.
    },
    "ppo-entCoef0.002-pinaltyStreak-eventsOff": {  # Memulai entri preset PPO ent_coef 0.002 dengan streak penalty dan events mati.
        "label": "PPO [64] • Streak Penalty • Events Off (ent=0.002)",  # Menetapkan label tampilan dengan keterangan nilai entropi.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64]",  # Mencatat arsitektur jaringan [64].
        "events": False,  # Menandai pelatihan tanpa event acak.
        "penalty_streak": True,  # Menandai penalti streak aktif selama pelatihan.
        "ent_coef": 0.002,  # Mencatat nilai ent_coef sebesar 0.002.
        "recommended": False,  # Menandai varian ini bukan pilihan utama bawaan.
    },
    "ppo-entCoef0.002-eventsOff": {  # Memulai entri preset PPO ent_coef 0.002 tanpa streak penalty dan events mati.
        "label": "PPO [64] • Events Off (ent=0.002)",  # Menetapkan label tampilan untuk varian ini.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64]",  # Mencatat arsitektur jaringan [64].
        "events": False,  # Menandai pelatihan tanpa event acak.
        "penalty_streak": False,  # Menandai penalti streak tidak aktif.
        "ent_coef": 0.002,  # Mencatat nilai ent_coef sebesar 0.002.
        "recommended": False,  # Menandai varian ini bukan pilihan utama bawaan.
    },
    "deep-ppo-eventsOff": {  # Memulai entri preset Deep PPO dua layer [64, 64] versi lama.
        "label": "Deep PPO [64, 64] • Events Off (Legacy)",  # Menetapkan label tampilan varian Deep PPO lama.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64, 64]",  # Mencatat arsitektur jaringan dua layer [64, 64].
        "events": False,  # Menandai pelatihan tanpa event acak.
        "penalty_streak": False,  # Menandai penalti streak tidak aktif.
        "ent_coef": 0.01,  # Mencatat nilai ent_coef sebesar 0.01.
        "recommended": False,  # Menandai varian legacy ini tidak direkomendasikan sebagai default.
    },
    "ppo-entCoef0.002-pinaltyStreak-eventsOn": {  # Memulai entri preset PPO ent_coef 0.002 dengan streak penalty dan events aktif.
        "label": "PPO [64] • Streak Penalty • Events On (ent=0.002)",  # Menetapkan label tampilan varian PPO untuk skenario event aktif.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64]",  # Mencatat arsitektur jaringan [64].
        "events": True,  # Menandai model dilatih dengan event acak aktif.
        "penalty_streak": True,  # Menandai penalti streak aktif selama pelatihan.
        "ent_coef": 0.002,  # Mencatat nilai ent_coef sebesar 0.002.
        "recommended": True,  # Menandai varian ini sebagai model rekomendasi untuk skenario Events On.
    },
    "ppo-eventsOn": {  # Memulai entri preset PPO standar dengan events aktif.
        "label": "PPO [64] • Events On",  # Menetapkan label tampilan varian PPO Events On.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64]",  # Mencatat arsitektur jaringan [64].
        "events": True,  # Menandai model dilatih dengan event acak aktif.
        "penalty_streak": False,  # Menandai penalti streak tidak aktif.
        "ent_coef": 0.01,  # Mencatat nilai ent_coef sebesar 0.01.
        "recommended": True,  # Menandai varian ini sebagai salah satu opsi rekomendasi.
    },
    "ppo-pinaltyStreak-eventsOn": {  # Memulai entri preset PPO dengan streak penalty dan events aktif.
        "label": "PPO [64] • Streak Penalty • Events On",  # Menetapkan label tampilan varian PPO ini.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64]",  # Mencatat arsitektur jaringan [64].
        "events": True,  # Menandai model dilatih dengan event acak aktif.
        "penalty_streak": True,  # Menandai penalti streak aktif.
        "ent_coef": 0.01,  # Mencatat nilai ent_coef sebesar 0.01.
        "recommended": False,  # Menandai varian ini bukan pilihan utama untuk Events On.
    },
    "ppo-entCoef0.002-eventsOn": {  # Memulai entri preset PPO ent_coef 0.002 tanpa streak penalty dan events aktif.
        "label": "PPO [64] • Events On (ent=0.002)",  # Menetapkan label tampilan varian PPO ini.
        "algo": "ppo",  # Menandai jenis algoritma sebagai PPO.
        "net_arch": "[64]",  # Mencatat arsitektur jaringan [64].
        "events": True,  # Menandai model dilatih dengan event acak aktif.
        "penalty_streak": False,  # Menandai penalti streak tidak aktif.
        "ent_coef": 0.002,  # Mencatat nilai ent_coef sebesar 0.002.
        "recommended": False,  # Menandai varian ini bukan pilihan utama bawaan.
    },
    "mc-eventsOff": {  # Memulai entri preset Monte-Carlo tabular dengan events mati.
        "label": "Monte-Carlo Tabular • Events Off",  # Menetapkan label tampilan untuk agen Monte-Carlo Events Off.
        "algo": "mc",  # Menandai jenis algoritma sebagai Monte-Carlo.
        "net_arch": "Tabular (520 state)",  # Mencatat representasi tabel Q berukuran 520 state diskret.
        "events": False,  # Menandai pelatihan tanpa event acak.
        "penalty_streak": False,  # Menandai penalti streak tidak aktif.
        "ent_coef": None,  # Mengosongkan ent_coef karena tidak berlaku pada metode tabular.
        "recommended": True,  # Menandai varian ini sebagai rekomendasi Monte-Carlo Events Off.
    },
    "mc-pinaltyStreak-eventsOff": {  # Memulai entri preset Monte-Carlo tabular dengan streak penalty dan events mati.
        "label": "Monte-Carlo Tabular • Streak Penalty • Events Off",  # Menetapkan label tampilan varian Monte-Carlo ini.
        "algo": "mc",  # Menandai jenis algoritma sebagai Monte-Carlo.
        "net_arch": "Tabular (520 state)",  # Mencatat ukuran ruang state tabular sebanyak 520 state.
        "events": False,  # Menandai pelatihan tanpa event acak.
        "penalty_streak": True,  # Menandai penalti streak aktif.
        "ent_coef": None,  # Mengosongkan ent_coef karena metode tabular tidak memakainya.
        "recommended": False,  # Menandai varian ini sebagai opsi sekunder.
    },
    "mc-eventsOn": {  # Memulai entri preset Monte-Carlo tabular dengan events aktif.
        "label": "Monte-Carlo Tabular • Events On",  # Menetapkan label tampilan untuk agen Monte-Carlo Events On.
        "algo": "mc",  # Menandai jenis algoritma sebagai Monte-Carlo.
        "net_arch": "Tabular (520 state)",  # Mencatat ukuran ruang state tabular sebanyak 520 state.
        "events": True,  # Menandai pelatihan dengan event acak aktif.
        "penalty_streak": False,  # Menandai penalti streak tidak aktif.
        "ent_coef": None,  # Mengosongkan ent_coef karena metode tabular tidak memakainya.
        "recommended": True,  # Menandai varian ini sebagai rekomendasi Monte-Carlo Events On.
    },
    "mc-pinaltyStreak-eventsOn": {  # Memulai entri preset Monte-Carlo tabular dengan streak penalty dan events aktif.
        "label": "Monte-Carlo Tabular • Streak Penalty • Events On",  # Menetapkan label tampilan varian Monte-Carlo ini.
        "algo": "mc",  # Menandai jenis algoritma sebagai Monte-Carlo.
        "net_arch": "Tabular (520 state)",  # Mencatat ukuran ruang state tabular sebanyak 520 state.
        "events": True,  # Menandai pelatihan dengan event acak aktif.
        "penalty_streak": True,  # Menandai penalti streak aktif.
        "ent_coef": None,  # Mengosongkan ent_coef karena metode tabular tidak memakainya.
        "recommended": False,  # Menandai varian ini sebagai opsi sekunder.
    },
}

DEFAULT_EXPERIMENT_MAP: dict[tuple[str, bool], tuple[str, ...]] = {  # Memetakan pasangan (algoritma, status event) ke urutan prioritas eksperimen otomatis.
    ("ppo", False): (  # Menetapkan urutan prioritas eksperimen PPO saat event acak mati.
        "ppo-pinaltyStreak-eventsOff",  # Menjadikan varian PPO streak penalty sebagai prioritas pertama.
        "ppo-eventsOff",  # Menjadikan varian PPO standar sebagai prioritas kedua.
        "ppo-entCoef0.002-pinaltyStreak-eventsOff",  # Menjadikan varian PPO ent_coef 0.002 sebagai cadangan ketiga.
    ),
    ("ppo", True): (  # Menetapkan urutan prioritas eksperimen PPO saat event acak aktif.
        "ppo-entCoef0.002-pinaltyStreak-eventsOn",  # Menjadikan varian PPO ent_coef 0.002 streak penalty sebagai prioritas pertama.
        "ppo-eventsOn",  # Menjadikan varian PPO Events On standar sebagai prioritas kedua.
        "ppo-pinaltyStreak-eventsOn",  # Menjadikan varian PPO streak penalty Events On sebagai cadangan ketiga.
    ),
    ("mc", False): (  # Menetapkan urutan prioritas eksperimen Monte-Carlo saat event acak mati.
        "mc-eventsOff",  # Menjadikan Monte-Carlo Events Off sebagai prioritas pertama.
        "mc-pinaltyStreak-eventsOff",  # Menjadikan Monte-Carlo streak penalty Events Off sebagai cadangan kedua.
    ),
    ("mc", True): (  # Menetapkan urutan prioritas eksperimen Monte-Carlo saat event acak aktif.
        "mc-eventsOn",  # Menjadikan Monte-Carlo Events On sebagai prioritas pertama.
        "mc-pinaltyStreak-eventsOn",  # Menjadikan Monte-Carlo streak penalty Events On sebagai cadangan kedua.
    ),
}

POLICY_LABELS = {  # Memetakan kode internal policy ke nama ramah pengguna di antarmuka Streamlit.
    "ppo": "MaskablePPO (Agen RL Utama)",  # Menetapkan label tampilan untuk agen utama MaskablePPO.
    "mc": "Monte-Carlo Tabular (Agen RL)",  # Menetapkan label tampilan untuk agen tabular Monte-Carlo.
    "rule": "Rule Pace-Gizi (Heuristik)",  # Menetapkan label tampilan untuk strategi heuristik Rule Pace-Gizi.
    "always_0": "Always Mode Darurat (Tier 0)",  # Menetapkan label tampilan untuk baseline selalu pilih Tier 0.
    "always_1": "Always Mode Warteg (Tier 1)",  # Menetapkan label tampilan untuk baseline selalu pilih Tier 1.
    "always_2": "Always Mode Sehat / Sultan (Tier 2)",  # Menetapkan label tampilan untuk baseline selalu pilih Tier 2.
    "manual": "Manual Play (Pilihan Pengguna)",  # Menetapkan label tampilan untuk mode permainan manual pengguna.
}

_DISCRETIZER = Discretizer()  # Membuat satu instance Discretizer bersama untuk memetakan observasi ke indeks Q-table.


def _safe_load_json(path: Path) -> Optional[dict]:  # Mendefinisikan helper pembaca JSON yang aman dari error berkas atau format.
    if not path.is_file():  # Memeriksa apakah target path benar-benar berupa berkas yang ada.
        return None  # Mengembalikan None jika berkas JSON tidak ditemukan.
    try:  # Memulai blok pembacaan dan parsing teks JSON.
        data = json.loads(path.read_text(encoding="utf-8"))  # Membaca berkas UTF-8 lalu menguraikannya menjadi objek Python.
        return data if isinstance(data, dict) else None  # Mengembalikan data hanya jika berbentuk kamus JSON.
    except (OSError, json.JSONDecodeError):  # Menangkap kegagalan I/O atau sintaks JSON yang tidak valid.
        return None  # Mengembalikan None secara aman agar aplikasi tidak crash.


def _infer_experiment_meta(exp_dir: Path, results: Optional[dict]) -> dict:  # Mendefinisikan helper penentu metadata eksperimen dari preset atau nama folder.
    preset = EXPERIMENT_PRESETS.get(exp_dir.name)  # Mencari nama folder eksperimen di kamus preset resmi.
    args = (results or {}).get("args") or {}  # Mengambil bagian argumen pelatihan dari results.json jika tersedia.
    name_lower = exp_dir.name.lower()  # Mengubah nama folder ke huruf kecil untuk pencocokan heuristik.

    if preset is not None:  # Memeriksa apakah eksperimen terdaftar di EXPERIMENT_PRESETS.
        return dict(preset)  # Mengembalikan salinan metadata preset agar tidak mengubah kamus global.

    algo = str(args.get("algo") or ("mc" if name_lower.startswith("mc-") else "ppo"))  # Menentukan algoritma dari argumen JSON atau awalan nama folder.
    events = bool(args.get("enable_events")) if "enable_events" in args else ("eventson" in name_lower)  # Menentukan status event dari argumen atau pola nama folder.
    penalty = "pinaltystreak" in name_lower or "penaltystreak" in name_lower  # Mendeteksi apakah eksperimen memakai penalti streak dari nama folder.
    if algo == "mc":  # Memeriksa apakah algoritma eksperimen adalah Monte-Carlo.
        net_arch = "Tabular (520 state)"  # Menetapkan deskripsi arsitektur tabular untuk Monte-Carlo.
        ent_coef = None  # Mengosongkan koefisien entropi untuk algoritma non-PPO.
    elif "deep" in name_lower:  # Memeriksa apakah nama folder menandakan arsitektur Deep PPO.
        net_arch = "[64, 64]"  # Menetapkan arsitektur dua hidden layer [64, 64].
        ent_coef = args.get("ent_coef", 0.01)  # Mengambil nilai ent_coef dari argumen atau memakai default 0.01.
    else:  # Menangani varian PPO standar lainnya.
        net_arch = "[64]"  # Menetapkan arsitektur standar satu hidden layer [64].
        ent_coef = args.get("ent_coef", 0.01)  # Mengambil nilai ent_coef dari argumen atau memakai default 0.01.

    return {  # Mengembalikan kamus metadata eksperimen hasil inferensi.
        "label": exp_dir.name,  # Memakai nama folder sebagai label eksperimen kustom.
        "algo": algo,  # Menyertakan kode algoritma yang terdeteksi.
        "net_arch": net_arch,  # Menyertakan deskripsi arsitektur model.
        "events": events,  # Menyertakan status aktif/nonaktif event acak.
        "penalty_streak": penalty,  # Menyertakan status aktif/nonaktif penalti streak.
        "ent_coef": ent_coef,  # Menyertakan nilai koefisien entropi.
        "recommended": False,  # Menandai eksperimen non-preset sebagai tidak direkomendasikan secara default.
    }


def _extract_seed_files(exp_dir: Path, algo: str) -> dict[int, Path]:  # Mendefinisikan helper pencari berkas bobot per seed di satu folder eksperimen.
    prefix = "qtable_mc_seed" if algo == "mc" else "ppo_seed"  # Menentukan awalan nama berkas bobot sesuai jenis algoritma.
    suffix = ".npy" if algo == "mc" else ".zip"  # Menentukan ekstensi berkas bobot sesuai jenis algoritma.
    seeds: dict[int, Path] = {}  # Menyiapkan kamus penampung pasangan nomor seed dan path berkasnya.
    for idx in range(10):  # Memeriksa kemungkinan nomor seed dari 0 sampai 9.
        candidate = exp_dir / f"{prefix}{idx}{suffix}"  # Menyusun path kandidat berkas bobot untuk seed ke-idx.
        if candidate.is_file():  # Memeriksa apakah berkas kandidat benar-benar ada di disk.
            seeds[idx] = candidate  # Menyimpan path berkas valid ke kamus seed.
    return seeds  # Mengembalikan kamus berkas bobot yang ditemukan.


@st.cache_data(show_spinner=False)  # Meng-cache hasil pemindaian direktori eksperimen agar tidak berulang tiap rerun UI.
def _discover_experiments_cached(root_str: str) -> list[dict]:  # Mendefinisikan fungsi ter-cache untuk memindai folder eksperimen model.
    root = Path(root_str)  # Mengonversi string direktori root model menjadi objek Path.
    if not root.exists() or not root.is_dir():  # Memastikan folder models ada dan benar-benar direktori.
        return []  # Mengembalikan daftar kosong jika direktori models tidak ditemukan.

    preset_order = list(EXPERIMENT_PRESETS.keys())  # Mengambil urutan baku nama preset untuk pengurutan daftar eksperimen.
    subdirs = [d for d in root.iterdir() if d.is_dir()]  # Mengumpulkan seluruh subdirektori di dalam folder models.
    subdirs.sort(  # Mengurutkan subdirektori berdasarkan urutan preset lalu alfabetis.
        key=lambda d: (preset_order.index(d.name) if d.name in preset_order else 999, d.name.lower())  # Memberi prioritas indeks preset dan nama huruf kecil sebagai kunci urut.
    )

    discovered: list[dict] = []  # Menyiapkan daftar hasil metadata eksperimen yang ditemukan.
    for exp_dir in subdirs:  # Melakukan iterasi pada setiap subdirektori eksperimen.
        results = _safe_load_json(exp_dir / "results.json")  # Membaca berkas results.json di dalam folder eksperimen jika ada.
        meta = _infer_experiment_meta(exp_dir, results)  # Menentukan metadata eksperimen dari preset atau hasil JSON.
        algo = meta["algo"]  # Mengambil jenis algoritma eksperimen saat ini.
        seed_files = _extract_seed_files(exp_dir, algo)  # Mencari berkas bobot per seed yang tersedia di folder ini.
        if not seed_files and results is None:  # Memeriksa apakah folder tidak memiliki bobot maupun results.json.
            continue  # Melewati folder kosong atau folder yang belum berisi artefak eksperimen.

        per_seed = (results or {}).get("rl_per_seed") or []  # Mengambil daftar metrik evaluasi per seed dari results.json.
        best_seed = 0  # Menetapkan nilai awal seed terbaik ke indeks 0.
        if per_seed:  # Memeriksa apakah data evaluasi per seed tersedia di JSON.
            valid_indices = [i for i in range(len(per_seed)) if not seed_files or i in seed_files]  # Menyaring indeks seed yang benar-benar memiliki file bobot jika ada.
            if valid_indices:  # Memastikan terdapat minimal satu indeks seed yang valid.
                best_seed = max(valid_indices, key=lambda i: float(per_seed[i].get("return", float("-inf"))))  # Memilih seed dengan nilai return evaluasi tertinggi.
        elif seed_files:  # Menangani kondisi ketika results.json tidak ada namun berkas bobot tersedia.
            best_seed = min(seed_files.keys())  # Memilih nomor seed terkecil yang tersedia di folder.

        demo_file = exp_dir / "demo_episode.txt"  # Menyusun path kandidat berkas contoh rollout episode.
        args = (results or {}).get("args") or {}  # Mengambil kamus argumen pelatihan dari results.json.
        discovered.append(  # Menambahkan entri metadata lengkap eksperimen ke daftar hasil.
            {
                "exp_id": exp_dir.name,  # Menyimpan nama folder sebagai ID unik eksperimen.
                "dir": exp_dir,  # Menyimpan objek Path direktori eksperimen.
                "label": meta["label"],  # Menyimpan label tampilan eksperimen.
                "algo": algo,  # Menyimpan kode algoritma eksperimen.
                "net_arch": meta["net_arch"],  # Menyimpan informasi arsitektur model.
                "events": bool(meta["events"]),  # Menyimpan status apakah model dilatih dengan event acak.
                "penalty_streak": bool(meta["penalty_streak"]),  # Menyimpan status apakah penalti streak aktif saat pelatihan.
                "ent_coef": meta["ent_coef"],  # Menyimpan koefisien entropi PPO atau None untuk Monte-Carlo.
                "recommended": bool(meta["recommended"]),  # Menyimpan penanda rekomendasi eksperimen.
                "seed_files": seed_files,  # Menyimpan kamus nomor seed menuju path berkas bobotnya.
                "seeds_available": sorted(seed_files.keys()),  # Menyimpan daftar terurut nomor seed yang tersedia.
                "best_seed": int(best_seed),  # Menyimpan nomor seed terbaik berdasarkan return evaluasi.
                "has_demo": demo_file.is_file(),  # Menandai keberadaan berkas demo_episode.txt.
                "demo_path": demo_file if demo_file.is_file() else None,  # Menyimpan path berkas demo jika tersedia.
                "results_path": (exp_dir / "results.json") if results is not None else None,  # Menyimpan path results.json jika valid.
                "results": results,  # Menyimpan isi kamus results.json.
                "args": args,  # Menyimpan argumen pelatihan dari results.json.
                "rl_mean": (results or {}).get("rl_mean") or {},  # Menyimpan rata-rata metrik evaluasi agen RL.
                "rl_std": (results or {}).get("rl_std") or {},  # Menyimpan standar deviasi metrik evaluasi agen RL.
                "rl_per_seed": per_seed,  # Menyimpan daftar metrik evaluasi tiap seed.
                "rule_pace_gizi": ((results or {}).get("baseline") or {}).get("rule_pace_gizi") or {},  # Menyimpan metrik pembanding Rule Pace-Gizi.
            }
        )
    return discovered  # Mengembalikan daftar seluruh eksperimen valid yang ditemukan.


def discover_experiments(models_dir: str | Path | None = None) -> list[dict]:  # Mendefinisikan fungsi publik untuk memindai folder eksperimen model.
    """Scan models/*/ experiment directories and return normalized metadata (cached)."""
    root = (Path(models_dir) if models_dir is not None else MODELS_DIR).resolve()  # Menentukan path absolut direktori models target.
    return _discover_experiments_cached(str(root))  # Memanggil pemindai ter-cache dengan argumen string path absolut.


def resolve_existing_path(  # Mendefinisikan helper pencari file yang benar-benar ada dari path eksplisit atau daftar kandidat.
    explicit_path: str | Path | None,  # Menerima path eksplisit opsional dari pengguna atau konfigurasi.
    candidates: tuple[Path, ...],  # Menerima tuple berisi path kandidat bawaan.
) -> Optional[Path]:
    """Return an existing file path from an explicit override, or the first valid default."""
    if explicit_path is not None:  # Memeriksa apakah path eksplisit diberikan.
        p = Path(explicit_path)  # Mengonversi path eksplisit menjadi objek Path.
        if not p.is_absolute():  # Memeriksa apakah path eksplisit bersifat relatif.
            p = REPO_ROOT / p  # Menggabungkan path relatif dengan root repositori.
        return p if p.exists() else None  # Mengembalikan path jika berkas ditemukan, atau None jika tidak ada.
    for candidate in candidates:  # Menelusuri daftar kandidat bawaan secara berurutan.
        if candidate.exists():  # Memeriksa apakah berkas kandidat ada di disk.
            return candidate  # Mengembalikan kandidat pertama yang ditemukan.
    return None  # Mengembalikan None jika tidak ada kandidat yang valid.


def _check_ppo_packages() -> tuple[bool, Optional[str]]:  # Mendefinisikan helper pemeriksa ketersediaan library sb3_contrib dan torch.
    try:  # Memulai blok impor paket dependensi MaskablePPO.
        import sb3_contrib  # noqa: F401  # Memverifikasi bahwa paket sb3_contrib dapat diimpor.
        import torch  # noqa: F401  # Memverifikasi bahwa paket PyTorch dapat diimpor.
        return True, None  # Mengembalikan status siap tanpa pesan galat.
    except Exception as exc:  # pragma: no cover - defensive runtime check  # Menangkap kegagalan impor paket atau pustaka biner.
        return False, str(exc)  # Mengembalikan status belum siap beserta pesan galatnya.


def resolve_model_artifact(  # Mendefinisikan fungsi resolusi artefak checkpoint PPO atau Q-table Monte-Carlo.
    policy_type: str,  # Menentukan jenis policy RL ('ppo' atau 'mc').
    experiment_id: str = "auto",  # Menentukan ID folder eksperimen atau 'auto' untuk pemilihan otomatis.
    seed_choice: str | int = "best",  # Menentukan pilihan seed ('best', 'ensemble', atau nomor seed).
    enable_events: bool = False,  # Menentukan status event acak aktif untuk pemilihan otomatis eksperimen.
    explicit_path: str | Path | None = None,  # Menerima jalur berkas model eksplisit jika menimpa pencarian folder.
    models_dir: str | Path | None = None,  # Menerima direktori models kustom untuk keperluan pengujian.
) -> dict:
    """Resolve checkpoint/Q-table path(s) for PPO or Monte-Carlo from experiments or explicit path."""
    if policy_type not in ("ppo", "mc"):  # Memvalidasi agar policy_type hanya bernilai 'ppo' atau 'mc'.
        raise ValueError(f"resolve_model_artifact hanya mendukung 'ppo' atau 'mc', diterima: {policy_type}")  # Melempar galat jika policy_type di luar tipe RL.

    if explicit_path is not None:  # Memeriksa apakah pemanggil memberikan jalur berkas model secara langsung.
        resolved = resolve_existing_path(explicit_path, ())  # Memvalidasi keberadaan berkas pada jalur eksplisit tersebut.
        if resolved is None:  # Menangani kondisi ketika berkas eksplisit tidak ditemukan.
            return {  # Mengembalikan status tidak tersedia beserta alasan kegagalan.
                "available": False,  # Menandai artefak model tidak tersedia.
                "paths": [],  # Mengosongkan daftar path model.
                "primary_path": None,  # Mengosongkan path utama model.
                "experiment_id": None,  # Mengosongkan ID eksperimen.
                "seed_used": None,  # Mengosongkan informasi seed yang dipakai.
                "best_seed": 0,  # Mengatur best_seed bawaan ke 0.
                "net_arch": None,  # Mengosongkan keterangan arsitektur.
                "trained_events": None,  # Mengosongkan status event pelatihan.
                "is_ensemble": False,  # Menandai bukan mode ensemble.
                "label": None,  # Mengosongkan label model.
                "reason": f"Berkas model eksplisit tidak ditemukan: {explicit_path}",  # Menyertakan pesan error path tidak ditemukan.
            }
        return {  # Mengembalikan metadata artefak dari jalur eksplisit yang valid.
            "available": True,  # Menandai artefak model siap digunakan.
            "paths": [resolved],  # Menyimpan path berkas tunggal ke daftar paths.
            "primary_path": resolved,  # Menetapkan berkas tersebut sebagai path utama.
            "experiment_id": "custom",  # Memberi label eksperimen sebagai 'custom'.
            "seed_used": resolved.stem,  # Memakai nama berkas tanpa ekstensi sebagai penanda seed.
            "best_seed": 0,  # Mengatur best_seed bawaan ke 0.
            "net_arch": "Custom" if policy_type == "ppo" else "Tabular (520 state)",  # Menetapkan label arsitektur sesuai jenis policy.
            "trained_events": None,  # Mengosongkan status event karena tidak diketahui dari path tunggal.
            "is_ensemble": False,  # Menandai bukan mode ensemble.
            "label": resolved.name,  # Memakai nama berkas sebagai label tampilan.
            "reason": None,  # Mengosongkan pesan galat karena berhasil.
        }

    experiments = [e for e in discover_experiments(models_dir) if e["algo"] == policy_type and e["seed_files"]]  # Menyaring eksperimen yang sesuai algoritma dan memiliki berkas bobot.
    by_id = {e["exp_id"]: e for e in experiments}  # Mengindeks daftar eksperimen berdasarkan exp_id.

    selected_exp: Optional[dict] = None  # Menyiapkan variabel penampung eksperimen yang dipilih.
    if experiment_id and experiment_id != "auto":  # Memeriksa apakah pengguna memilih ID eksperimen spesifik.
        selected_exp = by_id.get(experiment_id)  # Mencari eksperimen terpilih di indeks by_id.
        if selected_exp is None:  # Menangani kondisi ketika ID eksperimen tidak ditemukan atau belum punya bobot.
            return {  # Mengembalikan kamus status tidak tersedia untuk eksperimen spesifik.
                "available": False,  # Menandai artefak tidak tersedia.
                "paths": [],  # Mengosongkan daftar path.
                "primary_path": None,  # Mengosongkan path utama.
                "experiment_id": experiment_id,  # Menyimpan ID eksperimen yang diminta.
                "seed_used": None,  # Mengosongkan informasi seed.
                "best_seed": 0,  # Mengatur best_seed ke 0.
                "net_arch": None,  # Mengosongkan keterangan arsitektur.
                "trained_events": None,  # Mengosongkan status event pelatihan.
                "is_ensemble": False,  # Menandai bukan ensemble.
                "label": None,  # Mengosongkan label model.
                "reason": f"Eksperimen '{experiment_id}' tidak ditemukan atau belum memiliki bobot {policy_type}.",  # Menjelaskan alasan eksperimen tidak dapat dimuat.
            }
    else:  # Menangani mode pemilihan otomatis ('auto').
        for cand_id in DEFAULT_EXPERIMENT_MAP.get((policy_type, bool(enable_events)), ()):  # Menelusuri daftar prioritas eksperimen sesuai algoritma dan status event.
            if cand_id in by_id:  # Memeriksa apakah eksperimen kandidat tersedia dan punya bobot.
                selected_exp = by_id[cand_id]  # Memilih eksperimen prioritas pertama yang ditemukan.
                break  # Menghentikan pencarian setelah menemukan kandidat terbaik.
        if selected_exp is None and experiments:  # Memeriksa apakah belum ada yang cocok sementara daftar eksperimen tidak kosong.
            selected_exp = experiments[0]  # Menggunakan eksperimen valid pertama sebagai cadangan.

    if selected_exp is None:  # Menangani kondisi ketika tidak ada folder eksperimen valid di bawah models/.
        fallback_candidates = DEFAULT_MODEL_CANDIDATES if policy_type == "ppo" else DEFAULT_QTABLE_CANDIDATES  # Memilih daftar kandidat file warisan di root folder models.
        legacy_path = resolve_existing_path(None, fallback_candidates)  # Mencari file bobot cadangan di root folder models.
        if legacy_path is None:  # Menangani kondisi ketika tidak ada berkas bobot sama sekali.
            msg = (  # Menyusun pesan alasan tidak ditemukannya berkas bobot sesuai algoritma.
                "Berkas model PPO (models/*/ppo_seed*.zip atau models/ppo_seed0.zip) belum ditemukan."  # Menjelaskan berkas PPO belum ditemukan.
                if policy_type == "ppo"
                else "Berkas Q-table Monte-Carlo (models/*/qtable_mc_seed*.npy) belum ditemukan."  # Menjelaskan berkas Q-table belum ditemukan.
            )
            return {  # Mengembalikan status artefak tidak tersedia.
                "available": False,  # Menandai model tidak tersedia.
                "paths": [],  # Mengosongkan daftar path.
                "primary_path": None,  # Mengosongkan path utama.
                "experiment_id": None,  # Mengosongkan ID eksperimen.
                "seed_used": None,  # Mengosongkan informasi seed.
                "best_seed": 0,  # Mengatur best_seed ke 0.
                "net_arch": None,  # Mengosongkan arsitektur model.
                "trained_events": None,  # Mengosongkan status event pelatihan.
                "is_ensemble": False,  # Menandai bukan ensemble.
                "label": None,  # Mengosongkan label tampilan.
                "reason": msg,  # Menyertakan pesan alasan kegagalan pencarian.
            }
        return {  # Mengembalikan metadata untuk file bobot legacy di root folder models.
            "available": True,  # Menandai artefak legacy tersedia.
            "paths": [legacy_path],  # Menyimpan path berkas legacy ke daftar paths.
            "primary_path": legacy_path,  # Menetapkan berkas legacy sebagai path utama.
            "experiment_id": "root-legacy",  # Memberi identitas eksperimen sebagai root-legacy.
            "seed_used": legacy_path.stem,  # Menggunakan nama dasar file sebagai penanda seed.
            "best_seed": 0,  # Mengatur best_seed ke 0.
            "net_arch": "Legacy" if policy_type == "ppo" else "Tabular (520 state)",  # Menetapkan label arsitektur legacy sesuai algoritma.
            "trained_events": None,  # Mengosongkan status event pelatihan.
            "is_ensemble": False,  # Menandai bukan ensemble.
            "label": legacy_path.name,  # Menggunakan nama file sebagai label tampilan.
            "reason": None,  # Mengosongkan pesan galat.
        }

    seed_files: dict[int, Path] = selected_exp["seed_files"]  # Mengambil peta file seed dari eksperimen terpilih.
    best_seed = int(selected_exp["best_seed"])  # Mengambil indeks seed terbaik milik eksperimen tersebut.
    if best_seed not in seed_files:  # Memastikan nomor best_seed benar-benar ada di berkas seed yang tersedia.
        best_seed = min(seed_files.keys())  # Mengganti best_seed ke nomor seed terkecil yang tersedia jika perlu.

    choice_norm = str(seed_choice).strip().lower()  # Menormalkan input pilihan seed menjadi huruf kecil tanpa spasi tepi.
    if choice_norm == "ensemble" and policy_type == "ppo" and len(seed_files) >= 2:  # Memeriksa syarat mode ensemble PPO dengan minimal 2 seed.
        ordered_seeds = sorted(seed_files.keys())  # Mengurutkan nomor seed yang akan dilibatkan dalam voting.
        return {  # Mengembalikan metadata lengkap untuk mode ensemble PPO.
            "available": True,  # Menandai artefak ensemble siap digunakan.
            "paths": [seed_files[s] for s in ordered_seeds],  # Menyusun daftar seluruh path bobot seed terurut.
            "primary_path": seed_files[best_seed],  # Menetapkan seed terbaik sebagai path utama dan pemecah seri.
            "experiment_id": selected_exp["exp_id"],  # Menyertakan ID eksperimen terpilih.
            "seed_used": "ensemble",  # Menandai mode seed sebagai ensemble.
            "seed_list": ordered_seeds,  # Menyertakan daftar nomor seed peserta ensemble.
            "best_seed": best_seed,  # Menyertakan nomor seed terbaik untuk tie-break voting.
            "net_arch": selected_exp["net_arch"],  # Menyertakan arsitektur model.
            "trained_events": selected_exp["events"],  # Menyertakan status event saat model dilatih.
            "is_ensemble": True,  # Menandai mode inferensi sebagai ensemble.
            "label": f"{selected_exp['exp_id']} • Ensemble ({len(ordered_seeds)} Seed)",  # Menyusun label tampilan untuk mode ensemble.
            "reason": None,  # Mengosongkan pesan galat.
        }

    if choice_norm in ("best", "ensemble", ""):  # Memeriksa apakah pilihan seed mengarah ke seed terbaik.
        target_seed = best_seed  # Menetapkan target seed ke seed terbaik eksperimen.
    else:  # Menangani input nomor seed spesifik seperti '0', '1', atau '2'.
        try:  # Memulai konversi input pilihan seed menjadi bilangan bulat.
            target_seed = int(choice_norm)  # Mengonversi teks pilihan seed menjadi integer.
        except ValueError:  # Menangani input string yang bukan angka valid.
            target_seed = best_seed  # Mengembalikan pilihan ke seed terbaik jika input tidak valid.

    if target_seed not in seed_files:  # Memastikan seed target tersedia di berkas eksperimen.
        target_seed = best_seed  # Mengalihkan ke seed terbaik jika nomor seed yang diminta tidak ada.

    chosen_path = seed_files[target_seed]  # Mengambil path berkas bobot sesuai nomor seed terpilih.
    return {  # Mengembalikan metadata lengkap artefak single-seed terpilih.
        "available": True,  # Menandai artefak model siap digunakan.
        "paths": [chosen_path],  # Menyimpan path tunggal dalam daftar paths.
        "primary_path": chosen_path,  # Menetapkan berkas terpilih sebagai path utama.
        "experiment_id": selected_exp["exp_id"],  # Menyertakan ID eksperimen terpilih.
        "seed_used": target_seed,  # Menyertakan nomor seed yang dipakai.
        "seed_list": [target_seed],  # Menyertakan daftar satu elemen berisi seed terpilih.
        "best_seed": best_seed,  # Menyertakan indeks seed terbaik eksperimen.
        "net_arch": selected_exp["net_arch"],  # Menyertakan informasi arsitektur model.
        "trained_events": selected_exp["events"],  # Menyertakan status event pelatihan model.
        "is_ensemble": False,  # Menandai inferensi berjalan dengan satu seed saja.
        "label": f"{selected_exp['exp_id']} • Seed {target_seed} ({selected_exp['net_arch']})",  # Menyusun label tampilan model aktif.
        "reason": None,  # Mengosongkan pesan galat.
    }


@st.cache_resource(show_spinner=False)  # Meng-cache objek model PPO per proses server agar tidak dimuat ulang tiap rerun.
def load_ppo_model(model_path: str):  # Mendefinisikan pemuat model MaskablePPO dari file zip.
    """Load and cache MaskablePPO checkpoint on CPU once per Streamlit server process."""
    from sb3_contrib import MaskablePPO  # Mengimpor MaskablePPO secara malas agar UI tetap jalan meski paket tidak ada.

    return MaskablePPO.load(model_path, device="cpu")  # Memuat checkpoint MaskablePPO di perangkat CPU dan mengembalikannya.


@st.cache_resource(show_spinner=False)  # Meng-cache array Q-table per proses server Streamlit.
def load_mc_qtable(qtable_path: str) -> np.ndarray:  # Mendefinisikan pemuat tabel nilai Q Monte-Carlo dari berkas .npy.
    """Load and cache a tabular Monte-Carlo Q-table array."""
    return np.load(qtable_path)  # Membaca dan mengembalikan array Q-table NumPy dari disk.


def rule_pace_gizi(obs: np.ndarray) -> int:  # Mendefinisikan fungsi baseline heuristik Rule Pace-Gizi.
    """Heuristic baseline matching root env.py and train_baseline.py."""
    gizi = float(obs[1]) * 100.0  # Mengubah fitur observasi gizi ternormalisasi ke skala 0 sampai 100.
    pace = float(obs[4])  # Mengambil rasio pace anggaran dari indeks keempat vektor observasi.
    if gizi < 55.0:  # Memeriksa apakah skor gizi sedang di bawah ambang 55.
        return 1 if pace < 0.9 else 2  # Memilih Tier 1 jika pace ketat atau Tier 2 jika pace cukup leluasa.
    return 0 if pace < 0.8 else 1  # Memilih Tier 0 saat pace di bawah 0.8 atau Tier 1 saat anggaran memadai.


def get_policy_availability(  # Mendefinisikan fungsi pemeriksa status ketersediaan seluruh strategi dan model.
    model_path: str | Path | None = None,  # Menerima path eksplisit opsional untuk model PPO.
    qtable_path: str | Path | None = None,  # Menerima path eksplisit opsional untuk Q-table Monte-Carlo.
    experiment_id: str = "auto",  # Menerima ID eksperimen PPO yang dipilih.
    mc_experiment_id: str = "auto",  # Menerima ID eksperimen Monte-Carlo yang dipilih.
    seed_choice: str | int = "best",  # Menerima mode seed yang dipilih pengguna.
    enable_events: bool = False,  # Menerima status aktif/tidaknya event acak pada simulasi.
) -> dict[str, dict]:
    """Inspect whether RL model artifacts and packages are ready for inference."""
    ppo_exp = experiment_id if str(experiment_id).startswith(("ppo-", "deep-ppo-")) else "auto"  # Memastikan ID eksperimen PPO valid atau kembali ke 'auto'.
    mc_exp = (  # Menentukan ID eksperimen Monte-Carlo yang akan diinspeksi.
        mc_experiment_id  # Memakai mc_experiment_id jika sudah ditentukan secara eksplisit.
        if mc_experiment_id != "auto"
        else (experiment_id if str(experiment_id).startswith("mc-") else "auto")  # Menggunakan experiment_id jika berawalan 'mc-', selain itu 'auto'.
    )

    ppo_art = resolve_model_artifact(  # Menyelesaikan metadata artefak untuk agen MaskablePPO.
        "ppo",  # Menentukan tipe policy 'ppo'.
        experiment_id=ppo_exp,  # Meneruskan ID eksperimen PPO target.
        seed_choice=seed_choice,  # Meneruskan pilihan seed dari pengguna.
        enable_events=enable_events,  # Meneruskan status event acak simulasi.
        explicit_path=model_path,  # Meneruskan path eksplisit PPO jika ada.
    )
    mc_art = resolve_model_artifact(  # Menyelesaikan metadata artefak untuk agen Monte-Carlo.
        "mc",  # Menentukan tipe policy 'mc'.
        experiment_id=mc_exp,  # Meneruskan ID eksperimen Monte-Carlo target.
        seed_choice=seed_choice if str(seed_choice) != "ensemble" else "best",  # Mengubah 'ensemble' ke 'best' karena Monte-Carlo tidak memakai ensemble PPO.
        enable_events=enable_events,  # Meneruskan status event acak simulasi.
        explicit_path=qtable_path,  # Meneruskan path eksplisit Q-table jika ada.
    )

    ppo_pkg_ok, ppo_pkg_error = _check_ppo_packages()  # Memeriksa apakah sb3_contrib dan torch tersedia di environment Python.
    ppo_ready = bool(ppo_art["available"] and ppo_pkg_ok)  # Menentukan kesiapan penuh PPO dari ketersediaan berkas dan paket.
    ppo_reason = None if ppo_ready else (ppo_pkg_error or ppo_art["reason"])  # Mengambil alasan ketidaktersediaan jika PPO belum siap.

    return {  # Mengembalikan kamus status ketersediaan untuk seluruh 7 opsi strategi.
        "ppo": {  # Menyusun informasi ketersediaan untuk MaskablePPO.
            "available": ppo_ready,  # Menyertakan status kesiapan PPO.
            "path": str(ppo_art["primary_path"]) if ppo_art["primary_path"] else None,  # Menyertakan string path utama PPO atau None.
            "experiment_id": ppo_art["experiment_id"],  # Menyertakan ID eksperimen PPO yang teresolusi.
            "seed_used": ppo_art["seed_used"],  # Menyertakan informasi seed PPO yang dipilih.
            "net_arch": ppo_art["net_arch"],  # Menyertakan arsitektur jaringan PPO.
            "trained_events": ppo_art["trained_events"],  # Menyertakan status event pelatihan PPO.
            "label": ppo_art["label"],  # Menyertakan label ringkas model PPO.
            "reason": ppo_reason,  # Menyertakan alasan kegagalan jika tidak tersedia.
        },
        "mc": {  # Menyusun informasi ketersediaan untuk Monte-Carlo Tabular.
            "available": bool(mc_art["available"]),  # Menyertakan status kesiapan Q-table Monte-Carlo.
            "path": str(mc_art["primary_path"]) if mc_art["primary_path"] else None,  # Menyertakan string path utama Q-table atau None.
            "experiment_id": mc_art["experiment_id"],  # Menyertakan ID eksperimen Monte-Carlo yang teresolusi.
            "seed_used": mc_art["seed_used"],  # Menyertakan seed Q-table yang dipilih.
            "net_arch": mc_art["net_arch"],  # Menyertakan keterangan ruang state tabular.
            "trained_events": mc_art["trained_events"],  # Menyertakan status event pelatihan Q-table.
            "label": mc_art["label"],  # Menyertakan label ringkas model Monte-Carlo.
            "reason": mc_art["reason"],  # Menyertakan alasan jika Q-table tidak tersedia.
        },
        "rule": {"available": True, "path": None, "reason": None},  # Menandai strategi heuristik selalu tersedia tanpa berkas eksternal.
        "always_0": {"available": True, "path": None, "reason": None},  # Menandai baseline Tier 0 selalu tersedia.
        "always_1": {"available": True, "path": None, "reason": None},  # Menandai baseline Tier 1 selalu tersedia.
        "always_2": {"available": True, "path": None, "reason": None},  # Menandai baseline Tier 2 selalu tersedia.
        "manual": {"available": True, "path": None, "reason": None},  # Menandai mode Manual Play selalu tersedia.
    }


def _predict_ppo_artifact(artifact: dict, env: SurviveAkhirBulanEnv, obs: np.ndarray) -> int:  # Mendefinisikan helper inferensi PPO untuk single-seed maupun ensemble.
    mask = safe_action_masks(env)  # Mengambil boolean action mask tier yang dapat dibeli sesuai saldo saat ini.
    paths: list[Path] = artifact["paths"]  # Mengambil daftar path checkpoint PPO yang akan dipakai.
    if artifact.get("is_ensemble") and len(paths) >= 2:  # Memeriksa apakah mode ensemble aktif dengan minimal dua model.
        votes = []  # Menyiapkan daftar penampung aksi pilihan masing-masing seed.
        for path in paths:  # Melakukan iterasi pada setiap checkpoint seed di ensemble.
            model = load_ppo_model(str(path))  # Memuat model MaskablePPO dari cache resource.
            act, _ = model.predict(obs, action_masks=mask, deterministic=True)  # Memprediksi aksi deterministik menggunakan action mask.
            votes.append(int(np.asarray(act).item()))  # Mengonversi output array menjadi integer lalu menyimpannya ke votes.
        counts = np.bincount(votes, minlength=3)  # Menghitung jumlah suara untuk masing-masing tier 0, 1, dan 2.
        max_votes = int(counts.max())  # Mencari jumlah suara tertinggi di antara ketiga tier.
        if int((counts == max_votes).sum()) == 1:  # Memeriksa apakah ada satu pemenang suara mayoritas tanpa seri.
            return int(counts.argmax())  # Mengembalikan indeks tier peraih suara terbanyak.
        seed_list = artifact.get("seed_list") or list(range(len(paths)))  # Mengambil daftar urutan seed untuk menentukan posisi tie-break.
        best_seed = artifact.get("best_seed", seed_list[0])  # Mengambil seed terbaik sebagai penentu jika terjadi hasil seri.
        tie_idx = seed_list.index(best_seed) if best_seed in seed_list else 0  # Mencari indeks posisi seed terbaik di dalam daftar votes.
        return votes[tie_idx]  # Mengembalikan suara milik seed terbaik saat terjadi seri.

    model = load_ppo_model(str(artifact["primary_path"]))  # Memuat model PPO tunggal dari path utama.
    action, _ = model.predict(obs, action_masks=mask, deterministic=True)  # Menjalankan prediksi deterministik dengan action mask.
    return int(np.asarray(action).item())  # Mengonversi aksi keluaran model menjadi integer Python.


def _predict_mc_qtable(qtable_path: Path, env: SurviveAkhirBulanEnv, obs: np.ndarray) -> int:  # Mendefinisikan helper inferensi dari array Q-table Monte-Carlo.
    q_table = load_mc_qtable(str(qtable_path))  # Memuat array Q-table dari cache resource.
    ok = valid_actions(env)  # Mengambil daftar indeks aksi tier yang terjangkau saldo saat ini.
    state_idx = _DISCRETIZER(obs)  # Mendiskretisasi vektor observasi kontinu menjadi indeks state Q-table.
    return int(ok[np.argmax(q_table[state_idx, ok])])  # Memilih aksi valid dengan nilai Q terbesar pada state tersebut.


def predict_action_with_meta(  # Mendefinisikan fungsi prediksi aksi utama beserta metadata policy efektif dan pesan fallback.
    policy_type: str,  # Menerima kode strategi yang diminta ('ppo', 'mc', 'rule', atau 'always_*').
    env: SurviveAkhirBulanEnv,  # Menerima instance environment untuk pembacaan action mask dan valid_actions.
    obs: np.ndarray,  # Menerima vektor observasi langkah saat ini.
    model_path: str | Path | None = None,  # Menerima path model PPO eksplisit opsional.
    qtable_path: str | Path | None = None,  # Menerima path Q-table eksplisit opsional.
    experiment_id: str = "auto",  # Menerima ID eksperimen target atau 'auto'.
    seed_choice: str | int = "best",  # Menerima mode seed pilihan pengguna.
    enable_events: bool = False,  # Menerima status aktif/tidaknya event acak.
) -> tuple[int, str, Optional[str]]:
    """
    Predict discrete meal tier action in {0, 1, 2}, returning
    (action, effective_policy_type, fallback_reason).
    """
    if policy_type == "always_0":  # Memeriksa apakah strategi meminta selalu Tier 0.
        return 0, "always_0", None  # Mengembalikan aksi 0 tanpa fallback.
    if policy_type == "always_1":  # Memeriksa apakah strategi meminta selalu Tier 1.
        return 1, "always_1", None  # Mengembalikan aksi 1 tanpa fallback.
    if policy_type == "always_2":  # Memeriksa apakah strategi meminta selalu Tier 2.
        return 2, "always_2", None  # Mengembalikan aksi 2 tanpa fallback.
    if policy_type == "rule":  # Memeriksa apakah strategi menggunakan heuristik Rule Pace-Gizi.
        return rule_pace_gizi(obs), "rule", None  # Menghitung aksi heuristik dan mengembalikannya tanpa fallback.

    if policy_type == "ppo":  # Memeriksa apakah strategi yang diminta adalah MaskablePPO.
        ppo_art = resolve_model_artifact(  # Mencari artefak model PPO sesuai konfigurasi.
            "ppo",  # Menentukan tipe policy 'ppo'.
            experiment_id=experiment_id,  # Meneruskan ID eksperimen terpilih.
            seed_choice=seed_choice,  # Meneruskan pilihan seed atau ensemble.
            enable_events=enable_events,  # Meneruskan status event simulasi.
            explicit_path=model_path,  # Meneruskan path eksplisit jika ada.
        )
        if ppo_art["available"] and ppo_art["primary_path"] is not None:  # Memeriksa apakah berkas model PPO tersedia.
            try:  # Memulai blok prediksi MaskablePPO.
                return _predict_ppo_artifact(ppo_art, env, obs), "ppo", None  # Mengembalikan hasil prediksi PPO tanpa pesan fallback.
            except Exception as exc:  # Menangkap galat saat memuat atau menjalankan prediksi PPO.
                reason = f"Gagal memuat MaskablePPO ({exc}); beralih sementara."  # Menyusun pesan alasan perpindahan sementara dari PPO.
        else:  # Menangani kondisi ketika berkas model PPO belum ditemukan.
            reason = str(ppo_art["reason"] or "Bobot MaskablePPO belum ditemukan; beralih sementara.")  # Menyusun pesan alasan fallback karena berkas PPO tidak ada.

        mc_art = resolve_model_artifact(  # Mencari Q-table Monte-Carlo sebagai fallback tingkat pertama untuk PPO.
            "mc",  # Menentukan tipe policy cadangan 'mc'.
            experiment_id="auto",  # Memilih eksperimen Monte-Carlo secara otomatis.
            seed_choice="best",  # Menggunakan seed terbaik pada model cadangan.
            enable_events=enable_events,  # Menyesuaikan pilihan eksperimen dengan status event simulasi.
            explicit_path=qtable_path,  # Meneruskan path Q-table eksplisit jika ada.
        )
        if mc_art["available"] and mc_art["primary_path"] is not None:  # Memeriksa apakah Q-table cadangan tersedia.
            try:  # Memulai blok inferensi cadangan menggunakan Monte-Carlo.
                action = _predict_mc_qtable(mc_art["primary_path"], env, obs)  # Memprediksi aksi menggunakan Q-table Monte-Carlo.
                return action, "mc", f"{reason} Menggunakan MonteCarlo ({mc_art['label']})."  # Mengembalikan aksi Monte-Carlo beserta keterangan fallback.
            except Exception:  # Mengabaikan galat pemuatan Q-table agar lanjut ke fallback Rule Pace-Gizi.
                pass  # Melanjutkan eksekusi ke fallback heuristik terakhir.

        return rule_pace_gizi(obs), "rule", f"{reason} Menggunakan Rule Pace-Gizi."  # Mengembalikan aksi Rule Pace-Gizi sebagai fallback terakhir.

    if policy_type == "mc":  # Memeriksa apakah strategi yang diminta adalah Monte-Carlo Tabular.
        mc_art = resolve_model_artifact(  # Mencari artefak Q-table Monte-Carlo sesuai konfigurasi.
            "mc",  # Menentukan tipe policy 'mc'.
            experiment_id=experiment_id,  # Meneruskan ID eksperimen terpilih.
            seed_choice=seed_choice,  # Meneruskan pilihan seed.
            enable_events=enable_events,  # Meneruskan status event simulasi.
            explicit_path=qtable_path,  # Meneruskan path eksplisit Q-table jika ada.
        )
        if mc_art["available"] and mc_art["primary_path"] is not None:  # Memeriksa apakah berkas Q-table tersedia.
            try:  # Memulai blok prediksi dari Q-table Monte-Carlo.
                return _predict_mc_qtable(mc_art["primary_path"], env, obs), "mc", None  # Mengembalikan aksi Q-table tanpa pesan fallback.
            except Exception as exc:  # Menangkap galat saat membaca atau memprediksi dengan Q-table.
                return (  # Mengembalikan aksi Rule Pace-Gizi sebagai fallback saat Q-table gagal dimuat.
                    rule_pace_gizi(obs),  # Menghitung aksi menggunakan heuristik Rule Pace-Gizi.
                    "rule",  # Menandai policy efektif sebagai 'rule'.
                    f"Gagal memuat Q-table Monte-Carlo ({exc}); menggunakan Rule Pace-Gizi.",  # Menyertakan alasan kegagalan pemuatan Q-table.
                )
        return (  # Mengembalikan aksi Rule Pace-Gizi ketika Q-table belum tersedia di disk.
            rule_pace_gizi(obs),  # Menghitung aksi menggunakan heuristik Rule Pace-Gizi.
            "rule",  # Menandai policy efektif sebagai 'rule'.
            str(mc_art["reason"] or "Berkas Q-table Monte-Carlo belum tersedia; menggunakan Rule Pace-Gizi."),  # Menyertakan alasan berkas Q-table tidak ditemukan.
        )

    raise ValueError(f"Policy type tidak dikenal untuk inferensi otomatis: {policy_type}")  # Melempar galat jika policy_type tidak dikenali.


def predict_action(  # Mendefinisikan pembungkus prediksi aksi yang hanya mengembalikan integer tier makan.
    policy_type: str,  # Menerima kode strategi yang akan digunakan.
    env: SurviveAkhirBulanEnv,  # Menerima instance environment aktif.
    obs: np.ndarray,  # Menerima vektor observasi langkah saat ini.
    model_path: str | Path | None = None,  # Menerima path model PPO eksplisit opsional.
    qtable_path: str | Path | None = None,  # Menerima path Q-table eksplisit opsional.
    experiment_id: str = "auto",  # Menerima ID eksperimen atau 'auto'.
    seed_choice: str | int = "best",  # Menerima pilihan seed model.
    enable_events: bool = False,  # Menerima status aktif/tidaknya event acak.
) -> int:
    """Unified policy-agnostic prediction signature for Streamlit views and tests."""
    action, _, _ = predict_action_with_meta(  # Memanggil predict_action_with_meta dan mengabaikan metadata tambahannya.
        policy_type=policy_type,  # Meneruskan kode strategi.
        env=env,  # Meneruskan instance environment.
        obs=obs,  # Meneruskan vektor observasi.
        model_path=model_path,  # Meneruskan path model PPO eksplisit.
        qtable_path=qtable_path,  # Meneruskan path Q-table eksplisit.
        experiment_id=experiment_id,  # Meneruskan ID eksperimen.
        seed_choice=seed_choice,  # Meneruskan pilihan seed.
        enable_events=enable_events,  # Meneruskan status event acak.
    )
    return action  # Mengembalikan indeks aksi tier makan (0, 1, atau 2).
