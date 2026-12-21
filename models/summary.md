# Analisis Hasil 13 Eksperimen Reinforcement Learning

**Proyek:** Survive Akhir Bulan — Simulator Strategi Makan & Optimasi Anggaran Anak Kos

---

## 1. Analisis Temuan Utama

* **PPO jauh mengungguli Tabular Monte-Carlo (MC) di semua skenario.**\
  Di `events = OFF`, seluruh varian PPO mencatat *return* `14.42–14.71` (*survive* `99.8%–100.0%`, `puasa` `0.02–0.22`, `std` `±0.04–0.32`), sedangkan MC hanya `8.87–12.79` (*survive* `85.3%–94.8%`, `puasa` `0.56–1.52`, `std` `±1.35–2.70`).\
  Di `events = ON`, PPO kembali unggul jauh (`17.06–17.16`, *survive* `99.6%–99.7%`, gizi `93.6–94.0`) dibanding MC (`14.35–14.66`, *survive* `95.4%–96.7%`, gizi `84.4–87.7`). Salah satu pemicu utama ketertinggalan MC terlihat dari proporsi **Tier 2** yang tinggi (`10%–12%` di OFF dan `17%` di ON), sehingga dana lebih cepat habis dan memicu lebih banyak puasa, sementara PPO menahan Tier 2 di `0%` (maksimal `1%` pada `ppo-eventsOn`).

* **Trade-off arsitektur Shallow PPO `[64]` vs. Deep PPO `[64,64]`.**\
  Pada `events = OFF` (tanpa penalti), `ppo-eventsOff ([64])` unggul pada *return* (`14.70±0.20` vs. `14.42±0.32`) dan lebih stabil. Namun **`deep-ppo-eventsOff`** justru unggul pada indikator efisiensi hidup: menjadi satu-satunya model dengan **`Survive 100.0%`**, `Puasa` terendah (`0.02`), `Gizi Akhir` tertinggi di OFF (`81.5`), dan sisa kas paling ramping (`Rp5.650` vs. `Rp65.749`), karena memakai lebih banyak porsi Tier 1 (`56%` vs. `50%`). Perlu dicatat bahwa `deep-ppo` belum diuji pada konfigurasi `+ PenaltyStreak` maupun `events = ON`.

* **Dampak `+ PenaltyStreak` harus dibaca relatif terhadap `rule_pace_gizi`.**\
  Penambahan penalti menurunkan skor acuan heuristik (`14.87 → 14.76` di OFF dan `17.40 → 17.20` di ON). Jika diukur dari **selisih (*gap*) terhadap heuristiknya masing-masing**, `+ PenaltyStreak` secara konsisten memperbaiki performa dan stabilitas seluruh varian PPO:

  * `ppo-eventsOff`: *gap* menyempit `-0.17 → -0.05` (`std` `0.20 → 0.11`, *survive* `99.8% → 99.9%`).
  * `ppo-entCoef0.002-eventsOff`: *gap* `-0.33 → -0.22` (`std` `0.16 → 0.04`, gizi `79.6 → 80.3`).
  * `ppo-eventsOn`: *gap* `-0.24 → -0.14` (`std` `0.14 → 0.06`, meski *return* absolut turun `17.16 → 17.06`).
  * `ppo-entCoef0.002-eventsOn`: *gap* `-0.28 → -0.06` (*return* absolut justru naik tipis `17.12 → 17.14`, *survive* `99.6% → 99.7%`).
  * Sebaliknya, pada **MC**, penalti membuat hasil anjlok parah di `events = OFF` (`12.79 → 8.87`, *survive* `94.8% → 85.3%`, `puasa` `0.56 → 1.52`) karena diskretisasi tabularnya tidak membaca fitur `streak_darurat`. Di `events = ON`, MC justru membaik (`14.35±1.28 → 14.66±0.55`, *survive* `95.4% → 96.7%`, gizi `84.4 → 87.7`) seiring berkurangnya pemakaian Tier 0 (`49% → 45%`).

* **Efek penurunan `ent_coef` (`0.01 → 0.002`).**\
  Di `events = OFF`, `ent_coef = 0.002` efektif menekan `std` (hingga **`±0.04`**) dan memangkas `puasa` lebih dari setengahnya (`0.21 → 0.08` dan `0.22 → 0.10`), meski menurunkan *mean return* sekitar `0.16–0.17` poin. Di `events = ON`, efeknya terbalik saat dipadukan dengan penalti: `ent_coef = 0.002` mencapai *return* lebih tinggi (`17.14` vs. `17.06`) dengan sisa kas lebih besar (`Rp201.381` vs. `Rp185.274`).

* **Pengaruh `events = ON` (uang kiriman & pengeluaran mendadak).**\
  Seluruh metrik PPO melonjak tajam dari OFF ke ON: *return* naik `+2.35` sampai `+2.60` poin, `Gizi Akhir` naik ke `93.6–94.0`, sisa kas meningkat \~3× lipat (`Rp185.274–Rp204.171`), dan proporsi Tier 1 naik dari `50%–51%` ke `56%–60%`. Namun *survive* turun tipis (`99.8%–99.9% → 99.6%–99.7%`) dan `puasa` naik tipis (`0.08–0.22 → 0.21–0.25`) akibat guncangan pengeluaran mendadak pada sebagian episode.

---

## 2. Model Terbaik per Skenario

| Skenario & Kriteria | Model Terbaik | Metrik Utama | Gap vs. `rule_pace_gizi` |
| :--- | :--- | :--- | :---: |
| **`events = OFF` — Return Terbaik** | `ppo-pinaltyStreak-eventsOff ([64], 600k)` | `14.71±0.11`, Survive `99.9%`, Gizi `80.1` | **`-0.05`** (vs. `14.76`) |
| **`events = OFF` — Survive & Gizi Terbaik** | `deep-ppo-eventsOff ([64,64], 600k)` | Survive **`100.0%`**, Gizi **`81.5`**, Puasa **`0.02`** | `-0.45` (vs. `14.87`) |
| **`events = OFF` — Paling Stabil** | `ppo-entCoef0.002-pinaltyStreak-eventsOff` | `14.54±0.04`, Survive `99.9%`, Puasa `0.10` | `-0.22` (vs. `14.76`) |
| **`events = ON` — Return Absolut Tertinggi** | `ppo-eventsOn ([64], 600k, ent=0.01)` | `17.16±0.14`, Survive `99.7%`, Gizi **`94.0`** | `-0.24` (vs. `17.40`) |
| **`events = ON` — Gap Terbaik (+Penalti)** | `ppo-entCoef0.002-pinaltyStreak-eventsOn` | `17.14±0.12`, Survive `99.7%`, Gizi `93.9` | **`-0.06`** (vs. `17.20`) |
| **`events = ON` — Paling Stabil** | `ppo-pinaltyStreak-eventsOn ([64], 600k)` | `17.06±0.06`, Survive `99.7%`, Gizi `93.6` | `-0.14` (vs. `17.20`) |

---

## 3. Kesimpulan Singkat

Secara keseluruhan, **MaskablePPO dengan arsitektur kompak `[64]` dan penalti `streak_darurat`** adalah pendekatan paling unggul dan stabil (`survive` `99.7%–99.9%`, selisih hanya `0.05–0.06` dari aturan heuristik `rule_pace_gizi`), jauh melampaui Tabular Monte-Carlo yang tidak stabil dan terlalu boros di Tier 2. Model terbaik untuk **`events = OFF`** adalah `ppo-pinaltyStreak-eventsOff` (`14.71±0.11`, atau `deep-ppo-eventsOff` jika prioritas utamanya `100%` *survive* dan gizi tertinggi), sedangkan untuk **`events = ON`** adalah `ppo-entCoef0.002-pinaltyStreak-eventsOn` (`17.14±0.12`). Meski *mean return* PPO masih terpaut tipis di bawah `rule_pace_gizi` (terutama karena kecenderungan menyimpan sisa kas lebih besar, `Rp61rb–Rp204rb`), PPO terbukti unggul dalam stabilitas dan ketahanan hidup di kedua skenario.