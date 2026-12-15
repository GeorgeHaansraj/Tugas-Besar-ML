==================================================================================================
Hasil run train MaskedPPO ([64],[64])

Spesifikasi Hardware:
NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)
AMD Radeon(TM) Graphics (496 MB)
AMD Ryzen 7 4800H with Radeon Graphics (2.90 GHz)
Menggunakan requirements.txt

❯ python train_baseline.py
Katalog: data/menu_catalog_clean.csv (331 menu) | algo=ppo | events=off

== Training ppo seed 0 ==
hasil eval seed 0: survive=100% return=14.0 gizi=81.5 sisa=Rp3,437

== Training ppo seed 1 ==
hasil eval seed 1: survive=100% return=14.8 gizi=82.4 sisa=Rp4,717

== Training ppo seed 2 ==
hasil eval seed 2: survive=100% return=14.5 gizi=80.5 sisa=Rp8,797

Evaluasi: 300 episode, seed 10000+ | RL = rata-rata±std dari 3 seed | waktu training 631s
policy return survive gizi akhir sisa uang puasa tier 0/1/2
random -22.9 8% 2.5 2,563 9.7 30%/29%/29%
always_0 -26.0 0% 0.0 1,171,640 0.0 100%/0%/0%
always_1 -24.7 2% 0.2 2,503 10.0 0%/87%/0%
always_2 -25.1 0% 0.0 2,453 10.0 1%/1%/81%
rule_pace_gizi 14.9 100% 81.8 2,330 0.4 42%/57%/0%
MaskablePPO 14.4±0.3 100%±0% 81.5±0.8 5,650±2,286 0.0±0.0 43%/56%/0%

Tersimpan di: D:\belajar\Proyek ML\Tugas Besar ML\models\deep-ppo-eventsOff

==================================================================================================
Argumen CLI siap pakai dari program baseline
==================================================================================================

❯ python train_baseline.py --help
usage: train_baseline.py [-h] [--algo {ppo,mc}] [--catalog CATALOG] [--timesteps TIMESTEPS] [--episodes EPISODES] [--seeds SEEDS]
[--n-eval N_EVAL] [--exclude-raw] [--enable-events] [--demo] [--out OUT]

options:
-h, --help show this help message and exit
--algo {ppo,mc}
--catalog CATALOG path menu_catalog_clean.csv
--timesteps TIMESTEPS
khusus ppo
--episodes EPISODES khusus mc
--seeds SEEDS jumlah seed training independen
--n-eval N_EVAL episode evaluasi per model
--exclude-raw buang bahan mentah/minyak dari katalog
--enable-events aktifkan kiriman uang & pengeluaran mendadak
--demo simpan 1 episode contoh dari model seed pertama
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

1. Membandingkan algoritma: MaskablePPO [64] vs Tabular MC vs rule_pace_gizi.
   MaskablePPO (waktu training ~631s untuk 3 seed). Mencoba opsi algo lain di train_baseline.py (algo {ppo,mc}) serta uji penambahan total_timesteps atau penurunan ent_coef di akhir training agar kebijakan tidak berhenti di sub-optimal (return: 14.4±0.3).

❯ python train_baseline.py --algo mc --episodes 30000 --seeds 3 --out models/results/mc-eventsOff

❯ python train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --out models/results/ppo-eventsOff

2. Uji kombinasi: events=off (lingkungan statis/deterministik) dan events=on pada masing-masing algoritma.
   Menguji adaptasi terhadap kiriman uang & pengeluaran mendadak (membuka peluang Tier 2).
   Di lingkungan statis, aturan manual (rule_pace_gizi) sulit dikalahkan. Aktifkan events=on (kejadian acak seperti kebutuhan mendadak/sakit/kiriman telat) untuk menguji apakah PPO mampu belajar dynamic buffer yang gagal ditangani aturan statis.
   Penyebab Tier 2 (Sultan) Terpakai 0%:
   Rata-rata anggaran awal adalah Rp 1.400.000 untuk 90 kali makan (Rp 15.555/makan), sedangkan rata-rata harga Tier 1 (Warteg) saja sudah Rp 19.917/makan. Artinya, secara matematis anggaran memang tidak cukup untuk membeli Tier 2 tanpa mengorbankan hari lain—kecuali saat events=on (mendapat uang kiriman tambahan) atau anggaran awal mendekati batas atas Rp 1.600.000.

❯ python train_baseline.py --algo mc --episodes 30000 --seeds 3 --enable-events --out models/results/mc-eventsOn

❯ python train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --enable-events --out models/results/ppo-eventsOn

3. Uji kombinasi: ent_coef=0.002 dan penalti streak_darurat pada masing-masing algoritma
   Mengatasi sub-optimal convergence agar skor RL melampaui rule_pace_gizi dan pola makan merata.
   Bobot sisa uang berpotensi membuat agen terlalu pelit di akhir episode. Kurangi insentif/bobot penumpukan sisa uang di akhir bulan (atau perbesar bobot terminal gizi akhir) agar agen mengubah sisa Rp 5.000–Rp 8.000 menjadi peningkatan kualitas makan (Tier 0 -> Tier 1/2).
   Fitur streak_darurat Belum Dimanfaatkan di Reward:
   Pada env.py, fitur ke-7 pada observation (obs[6]) menghitung streak_darurat (makan Mode Darurat berturut-turut), tetapi variabel tersebut sama sekali tidak dipakai dalam perhitungan reward di step(). Menambahkan penalti kecil jika streak_darurat >= 3 dapat mendorong agen menyelingi Mode Darurat dengan Mode Warteg secara lebih merata.

Saat ini obs[6] melacak jumlah makan Mode Darurat berturut-turut (self.streak_darurat), tetapi belum memengaruhi reward. Pada bagian # 3) reward per-step di env.py, tambahkan penalti ringan jika agen makan Mode Darurat >= 3 kali beruntun:

code:
if not skipped and tier_used == 0 and self.streak_darurat >= 2: # step ke-3 dst berturut-turut
....reward -= 0.05

❯ python train_baseline.py --algo mc --episodes 30000 --seeds 3 --out models/results/mc-pinaltyStreak-eventsOff

❯ python train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --out models/results/ppo-pinaltyStreak-eventsOff

❯ python train_baseline.py --algo mc --episodes 30000 --seeds 3 --enable-events --out models/results/mc-pinaltyStreak-eventsOn

❯ python train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --enable-events --out models/results/ppo-pinaltyStreak-eventsOn

❯ python train_baseline.py --algo ppo --timesteps 800000 --seeds 3 --ent-coef 0.002 --out models/results/ppo-entCoef0.002-eventsOff

❯ python train_baseline.py --algo ppo --timesteps 800000 --seeds 3 --ent-coef 0.002 --enable-events --demo --out models/results/ppo-entCoef0.002-eventsOn

4. Multi-Seed Ensemble: Majority Voting 3 seed (seed0 + seed1 + seed2)
   Menekan varians sisa uang antar-seed dan menghasilkan kebijakan final yang paling stabil.

Buat skrip evaluasi ringan eval_ensemble.py yang memuat ketiga model MaskablePPO.load(...) dari folder results/exp3_tuned_events/ (dan exp3_tuned_static/).

Pada setiap langkah obs, ambil prediksi aksi dari ketiga model dengan action_masks=safe_action_masks(env), lalu ambil keputusan dengan Majority Voting (jika ketiga model memilih aksi berbeda [0, 1, 2], gunakan aksi dari model dengan return validasi tertinggi sebagai tie-breaker).

Evaluasi kebijakan voting ini menggunakan fungsi run_eval(eval_env, ensemble_policy, n_episodes=300) pada EVAL_SEED0 = 10_000 agar metriknya 100% setara dengan tabel evaluasi sebelumnya.

==================================================================================================
Seleksi Model Final & Integrasi ke Aplikasi
==================================================================================================

Setelah seluruh tabel evaluasi terkumpul dan dicatat ke dalam laporan analisis:

1. Tentukan Model Utama (Default): Pilih model atau ensemble voting terbaik dari Eksperimen 3/4, lalu salin bobot .zip-nya ke folder models/ di repositori utama (misalnya models/ppo_best_seed0.zip s.d. seed2.zip beserta models/qtable_mc_best.npy).
2. Sinkronisasi Backend (src/backend/): Hubungkan pemuatan model tersebut ke src/backend/inference.py dan pastikan vektor observasi 10 dimensi serta action_masks() di src/backend/simulator.py identik dengan env.py yang sudah diperbarui.
3. Mode Switch Policy di UI (src/ui/): Jadikan Agen RL Terbaik (MaskablePPO [64]) sebagai mode bawaan di halaman simulator, sambil menyediakan dropdown pilihan pembanding (Tabular Monte-Carlo dan Aturan Manual rule_pace_gizi) di simulator_view.py serta grafik rekap results.json di benchmark_view.py.
