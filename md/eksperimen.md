==================================================================================================
Hasil run train baseline

Spesifikasi Hardware:
NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)
AMD Radeon(TM) Graphics (496 MB)
AMD Ryzen 7 4800H with Radeon Graphics (2.90 GHz)

Menggunakan requirements.txt
==================================================================================================

❯ python train_baseline.py
Katalog: data/menu_catalog_clean.csv (331 menu) | algo=ppo | events=off | exclude_raw=False

== Training ppo seed 0 ==
   hasil eval seed 0: survive=100% return=14.0 gizi=81.5 sisa=Rp3,437

== Training ppo seed 1 ==
   hasil eval seed 1: survive=100% return=14.8 gizi=82.4 sisa=Rp4,717

== Training ppo seed 2 ==
   hasil eval seed 2: survive=100% return=14.5 gizi=80.5 sisa=Rp8,797

Evaluasi: 300 episode, seed 10000+ | RL = rata-rata±std dari 3 seed | waktu training 631s
policy                  return      survive   gizi akhir      sisa uang    puasa   tier 0/1/2
random                   -22.9           8%          2.5          2,563      9.7   30%/29%/29%
always_0                 -26.0           0%          0.0      1,171,640      0.0   100%/0%/0%
always_1                 -24.7           2%          0.2          2,503     10.0   0%/87%/0%
always_2                 -25.1           0%          0.0          2,453     10.0   1%/1%/81%
rule_pace_gizi            14.9         100%         81.8          2,330      0.4   42%/57%/0%
MaskablePPO           14.4±0.3      100%±0%     81.5±0.8    5,650±2,286  0.0±0.0   43%/56%/0%

Tersimpan di: D:\belajar\Proyek ML\Tugas Besar ML\results


==================================================================================================
Argumen CLI siap pakai dari program baseline
==================================================================================================

❯ python train_baseline.py --help
usage: train_baseline.py [-h] [--algo {ppo,mc}] [--catalog CATALOG] [--timesteps TIMESTEPS] [--episodes EPISODES] [--seeds SEEDS]
                         [--n-eval N_EVAL] [--exclude-raw] [--enable-events] [--demo] [--out OUT]

options:
  -h, --help            show this help message and exit
  --algo {ppo,mc}
  --catalog CATALOG     path menu_catalog_clean.csv
  --timesteps TIMESTEPS
                        khusus ppo
  --episodes EPISODES   khusus mc
  --seeds SEEDS         jumlah seed training independen
  --n-eval N_EVAL       episode evaluasi per model
  --exclude-raw         buang bahan mentah/minyak dari katalog
  --enable-events       aktifkan kiriman uang & pengeluaran mendadak
  --demo                simpan 1 episode contoh dari model seed pertama
  --out OUT


==================================================================================================
Analisis Celah Pengembangan
==================================================================================================

1. RL Masih Kalah Tipis dari Heuristic (14.4±0.3 vs 14.9):

Secara return dan gizi akhir, MaskablePPO (14.4 | gizi 81.5) masih sedikit di bawah rule_pace_gizi (14.9 | gizi 81.8), meski unggul di nol puasa (0.0 vs 0.4) dan cadangan kas (Rp 5.650 vs Rp 2.330). Jika dibawa ke laporan/presentasi akhir tanpa perbaikan, dosen/penguji akan langsung mempertanyakan mengapa RL kalah dari aturan manual sederhana.

2. Penimbunan Uang (Cash Hoarding) di Seed 2:

Terjadi varians sisa uang yang cukup besar antar-seed (Rp 3.437, Rp 4.717, hingga Rp 8.797). Pada Seed 2, agen menyisakan Rp 8.797 yang sebenarnya cukup untuk menaikkan 2–3 porsi Tier 0 menjadi Tier 1 agar gizi akhir naik dari 80.5 ke >82.0.

3. Tier 2 (Mode Sultan/Sehat) Tidak Pernah Dipakai (0%):

Baik rule_pace_gizi maupun MaskablePPO memiliki rasio Tier 2 sebesar 0%. Artinya, rasio perolehan gizi per Rupiah pada Tier 2 kalah jauh dibanding Tier 1, atau anggaran awal memang tidak memberi ruang untuk membeli Tier 2 tanpa mengorbankan hari berikutnya.

==================================================================================================
Eksperimen
==================================================================================================

1. events=off (lingkungan statis/deterministik) -> events=

Di lingkungan statis, aturan manual (rule_pace_gizi) sulit dikalahkan. Aktifkan events=on (kejadian acak seperti kebutuhan mendadak/sakit/kiriman telat) untuk menguji apakah PPO mampu belajar dynamic buffer yang gagal ditangani aturan statis.

2. exclude_raw=False (331 menu) -> exclude_raw=True

Filter yang sudah ada di baseline untuk membuang item bahan mentah di katalog. Aktifkan flag ini agar ruang aksi lebih bersih dan realistis.

3. Reward Shaping & Konversi Kas Akhir

Bobot sisa uang berpotensi membuat agen terlalu pelit di akhir episode. Kurangi insentif/bobot penumpukan sisa uang di akhir bulan (atau perbesar bobot terminal gizi akhir) agar agen mengubah sisa Rp 5.000–Rp 8.000 menjadi peningkatan kualitas makan (Tier 0 -> Tier 1/2).

4. Perbandingan Algoritma (algo) & Hyperparameter

MaskablePPO (waktu training ~631s untuk 3 seed). Mencoba opsi algo lain di train_baseline.py (algo {ppo,mc}) serta uji penambahan total_timesteps atau penurunan ent_coef di akhir training agar kebijakan tidak berhenti di sub-optimal (return: 14.4±0.3).