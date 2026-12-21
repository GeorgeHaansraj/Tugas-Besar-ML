"""
Shared import compatibility bridge preferring root env.py and train_baseline.py
(origin/main canonical modules) with fallback to src.env / src.train.
"""  # Mendokumentasikan modul jembatan kompatibilitas impor untuk env dan train_baseline.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

from pathlib import Path  # Mengimpor kelas Path untuk manipulasi jalur direktori secara portabel.
import sys  # Mengimpor modul sys untuk membaca dan memodifikasi daftar sys.path.

REPO_ROOT = Path(__file__).resolve().parents[2]  # Menentukan path absolut root repositori dari posisi dua tingkat di atas file ini.


def ensure_repo_root_on_path() -> Path:  # Mendefinisikan fungsi untuk memastikan direktori root ada di sys.path.
    """Ensure the repository root is on sys.path so root env/train_baseline resolve cleanly."""
    root_str = str(REPO_ROOT)  # Mengonversi objek Path root repositori menjadi string.
    if root_str not in sys.path:  # Memeriksa apakah path root repositori belum terdaftar di sys.path.
        sys.path.insert(0, root_str)  # Menyisipkan path root ke indeks awal sys.path agar modul utama diprioritaskan.
    return REPO_ROOT  # Mengembalikan objek Path direktori root repositori.


ensure_repo_root_on_path()  # Menjalankan penyisipan root repositori segera saat modul diimpor.

try:  # Memulai blok impor environment utama dari root repositori.
    from env import TIER_NAMES, EnvConfig, SurviveAkhirBulanEnv  # Mengimpor kelas environment dan konfigurasi dari env.py di root.
except ImportError:  # Menangani kondisi ketika modul env di root tidak dapat diimpor langsung.
    from src.env import TIER_NAMES, EnvConfig, SurviveAkhirBulanEnv  # Melakukan impor cadangan dari paket src.env.

try:  # Memulai blok impor utilitas pelatihan dari train_baseline.py di root.
    from train_baseline import EVAL_SEED0, Discretizer, safe_action_masks, valid_actions  # Mengimpor konstanta seed, diskretizer, dan fungsi masking dari root.
except ImportError:  # Menangani kondisi ketika modul train_baseline di root gagal diimpor.
    from src.train import EVAL_SEED0, Discretizer, safe_action_masks, valid_actions  # Melakukan impor cadangan dari paket src.train.

__all__ = [  # Mendefinisikan daftar simbol publik yang diekspor modul jembatan ini.
    "REPO_ROOT",  # Mengekspor path absolut root repositori.
    "Discretizer",  # Mengekspor kelas diskretizer observasi untuk Monte-Carlo.
    "EVAL_SEED0",  # Mengekspor nilai seed evaluasi awal standar.
    "EnvConfig",  # Mengekspor dataclass konfigurasi environment simulasi.
    "SurviveAkhirBulanEnv",  # Mengekspor kelas environment Gymnasium utama.
    "TIER_NAMES",  # Mengekspor pemetaan nama tier menu makanan.
    "ensure_repo_root_on_path",  # Mengekspor fungsi penambah root ke sys.path.
    "safe_action_masks",  # Mengekspor helper pengambil action mask yang aman.
    "valid_actions",  # Mengekspor helper pengambil daftar aksi tier yang terjangkau.
]
