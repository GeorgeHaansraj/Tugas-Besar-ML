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
1. **Simulate a 30-day student meal plan (60 or 90 meal steps: 2x or 3x per day)** using trained RL agents (`MaskablePPO` or tabular `MonteCarlo`), a heuristic baseline (`rule_pace_gizi`), or **Manual Play Mode**.
2. **Inspect real-time meal recommendations** sampled from `data/menu_catalog_clean.csv` across 3 discrete tiers (`0: Mode Darurat`, `1: Mode Warteg`, `2: Mode Sehat / Sultan`), complete with estimated price (IDR), calories, protein, and `health_delta`.
3. **Visualize financial & nutritional trajectories** (`saldo` vs `skor_gizi`) across the month, including random events (*kiriman uang* & *pengeluaran mendadak*) and tier affordability masking (`action_masks()`).
4. **Compare RL vs Baseline performance** from `results.json` and explore the cleaned Indonesian student menu catalog.

---

## 2. Daftar fitur frontend: MVP dan fitur pendukung

Berdasarkan `ML_Project_Todo.md`, target penyelesaian proyek berada pada **14 Desember 2026 (H-2)** dan tenggat pengumpulan laporan PDF serta video YouTube pada **16 Desember 2026**. Ruang lingkup antarmuka Streamlit (`src/app.py`) dibagi menjadi dua lapis prioritas agar simulasi inti dapat berjalan lebih dulu sebelum pengembangan pelengkap.

### 2.1 Fitur utama (MVP)

Fitur berikut wajib tersedia agar tujuan utama Bagian D (Andryano, Frontend Developer) pada `ML_Project_Todo.md` terpenuhi dan layak didemonstrasikan:

1. **Panel input parameter awal pengguna**
   - **Total Uang Saku Bulanan (`Rp`):** slider atau input angka `Rp 500.000` sampai `Rp 2.500.000` (mencakup rentang pelatihan `Rp 600.000` sampai `Rp 2.000.000` pada `ML_Project_Todo.md`).
   - **Target Kesehatan Minimum:** input ambang batas skor kesehatan akhir bulan yang harus dicapai pengguna (bawaan `70`, dapat disesuaikan dari `50` sampai `90`).
   - **Pola Makan (`2x` atau `3x` sehari):** pemilih frekuensi makan harian (`2x sehari` = Pagi & Malam / 60 langkah per bulan; `3x sehari` = Pagi, Siang, Malam / 90 langkah per bulan).
   - **Pemilih Agen & Tombol Simulasi:** pilihan model terlatih utama (`MaskablePPO` dari `models/ppo_anak_kos.zip` atau `models/ppo_seed0.zip`, dengan *fallback* `MonteCarlo` atau heuristik `rule_pace_gizi`) serta tombol untuk menjalankan simulasi 30 hari secara *real-time* dan mereset simulasi.

2. **Simulasi 30 hari *real-time* dan status kondisi berjalan**
   - Menjalankan episode 30 hari (`60` atau `90` langkah sesuai pola makan) melalui `SurviveAkhirBulanEnv` berdasarkan input pengguna.
   - Menampilkan metrik kondisi berjalan: hari ke-`X` dari `30`, waktu makan aktif, sisa saldo (`Rp`), dan skor kesehatan/gizi (`0` sampai `100`).
   - Menampilkan peringatan visual saat kondisi khusus terjadi: turun tier otomatis karena saldo menipis (`tier_used < tier_requested`), terpaksa puasa (`skipped == True`), atau `streak_mode_darurat >= 3`.

3. **Grafik tren saldo uang vs skor kesehatan (Hari ke-1 sampai Hari ke-30)**
   - Grafik garis interaktif (*dual-axis* atau dua panel tersinkron) yang memperlihatkan penurunan saldo uang harian (`Rp`) dibandingkan fluktuasi skor kesehatan (`0` sampai `100`) dari Hari ke-1 sampai Hari ke-30.
   - Menyertakan garis referensi horizontal untuk **Target Kesehatan Minimum** dan batas waspada `gizi_aman` (`50`).

4. **Tabel log harian dan rekomendasi menu spesifik**
   - Tabel riwayat harian yang memetakan setiap langkah makan ke menu nyata dari `data/menu_catalog_clean.csv`.
   - Kolom wajib per baris: Hari, Waktu Makan (`Pagi` / `Siang` / `Malam`), Tier (`Mode Darurat` / `Mode Warteg` / `Mode Sehat / Sultan` / `Puasa`), Nama Menu, Harga (`Rp`), Kalori (`kkal`), Protein (`g`), Dampak Kesehatan (`health_delta`), Sisa Saldo, dan Skor Kesehatan.

5. **Ringkasan otomatis di akhir simulasi**
   - Tampil otomatis saat simulasi mencapai Hari ke-30 atau berhenti lebih awal (`gizi <= 0`):
     - **Status Kelulusan Akhir Bulan:** `Lulus` (bertahan 30 hari dan skor kesehatan akhir memenuhi Target Kesehatan Minimum), `Bertahan (Di Bawah Target Kesehatan)` (bertahan 30 hari tetapi skor akhir di bawah target), atau `Gagal / Sakit` (`skor_gizi <= 0` sebelum Hari ke-30).
     - **Total Pengeluaran Bulanan (`Rp`)** dan **Sisa Uang Akhir (`Rp`)**.
     - **Rekap Komposisi Makan:** jumlah porsi atau hari pada `Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`, dan `Puasa`.

### 2.2 Fitur pendukung

Fitur berikut tidak menahan fungsionalitas simulator inti, tetapi dibutuhkan untuk analisis evaluasi pada laporan PDF, video demo, dan pengalaman eksplorasi pengguna:

1. **Kontrol bertahap dan mode main manual (*Manual Play*)**
   - Kontrol langkah pada mode AI (`+1 Makan`, `+1 Hari`, dan `Simulasi Penuh 30 Hari`) untuk memudahkan penjelasan alur pengambilan keputusan agen saat presentasi video.
   - Mode bermain manual agar pengguna dapat memilih sendiri tier makan per slot (`Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`) dengan status tombol yang otomatis terkunci atau diberi peringatan lewat `env.action_masks()` ketika saldo tidak cukup.

2. **Dashboard perbandingan RL melawan *baseline* (`models/results.json`)**
   - Halaman atau tab khusus untuk menampilkan tabel dan grafik batang perbandingan agen RL (`MaskablePPO`, `MonteCarlo`) melawan strategi statis dari `ML_Project_Todo.md` dan `train_baseline.py` (`random`, `always_0`, `always_1`, `always_2`, `rule_pace_gizi`).
   - Metrik perbandingan: `Survival Rate (%)`, rata-rata skor kesehatan akhir, rata-rata sisa uang akhir bulan (`Rp`), rata-rata *return*, rata-rata frekuensi puasa, dan proporsi pemakaian tier (`T0/T1/T2`).
   - Pesan panduan menjalankan skrip pelatihan jika berkas `models/results.json` belum tersedia.

3. **Penjelajah katalog menu (`data/menu_catalog_clean.csv`)**
   - Pencarian nama menu, filter `tier_id`, slider rentang harga (`Rp`), filter minimal protein (`g`), serta ringkasan statistik rata-rata kalori, protein, dan harga per tier untuk menunjukkan validitas katalog data gizi.

4. **Simulasi *event* acak dan pengaturan eksperimen lanjutan**
   - Opsi `Enable Random Events` (`enable_events`: kiriman uang tengah bulan pada hari ke-10 sampai ke-20 dan peluang pengeluaran mendadak 5% per hari).
   - Input `Random Seed` agar hasil demo pada video atau pengujian komparatif dapat diulang secara deterministik.
   - Opsi filter bahan mentah (`exclude_name_pattern`) sebagai pengaman kompatibilitas dataset.

5. **Analitik lanjutan, ekspor CSV, dan tata letak *Fresh Nutri-Bento* (gaya Yazio)**
   - Grafik distribusi penggunaan tier, grafik pengeluaran harian vs perubahan gizi harian, indikator *Budget Pacing Ratio* (`pace` terhadap rata-rata harga Warteg), serta tombol **Unduh Log Simulasi (CSV)** untuk bahan lampiran laporan.
   - Penerapan sistem desain **Fresh Nutri-Bento (Yazio-Inspired Calm Wellness)** melalui `.streamlit/config.toml` dan `src/ui/styles.py`, ringkasan status bulan, kartu slot makan harian, *progress ring* skor gizi, serta bilah makronutrisi (`Carbs`, `Protein`, `Fat`).

### 2.3 Catatan sinkronisasi `ML_Project_Todo.md` dengan kode backend

Beberapa detail pada draf `ML_Project_Todo.md` sedikit berbeda dari implementasi `origin/Ezra` (`env.py`, `train_baseline.py`) dan `origin/sandi` (`menu_catalog_clean.csv` v4). Frontend menangani perbedaan tersebut sebagai berikut:

| Aspek | Di `ML_Project_Todo.md` | Di kode `origin/Ezra` & `origin/sandi` | Penanganan di frontend |
| :--- | :--- | :--- | :--- |
| **Berkas model RL** | `models/ppo_anak_kos.zip` | `models/ppo_seed0.zip` dan `models/qtable_mc_seed0.npy` | `inference.py` memeriksa `ppo_anak_kos.zip` lebih dulu lalu `ppo_seed0.zip`, dengan *fallback* ke Q-table MC atau heuristik. |
| **Pola makan harian** | Pilihan `2x` atau `3x` sehari | `EnvConfig.meals_per_day = 3` (model `ppo_seed0.zip` dilatih pada `3x/hari`) | UI meneruskan `2` atau `3` ke `EnvConfig(meals_per_day=...)`, menyesuaikan label slot harian, dan memberi catatan saat model `3x` dipakai di mode `2x`. |
| **Target kesehatan** | Input `Target Kesehatan Minimum` (kelulusan `>= 70`) | `EnvConfig.gizi_aman = 50.0` (ambang penalti per langkah) | `Target Kesehatan Minimum` dipakai sebagai garis target grafik dan penentu status kelulusan akhir, terpisah dari `gizi_aman` bila model dilatih pada ambang `50`. |
| **Rentang budget awal** | `Rp 600.000` sampai `Rp 2.000.000` | `budget_range = (1_100_000, 1_500_000)` | Slider UI mencakup `Rp 500.000` sampai `Rp 2.500.000` lewat `options={"budget": ...}`. |
| **Kolom katalog menu** | Mencantumkan `satiety_score` | 12 kolom (`paired_with_rice`, tanpa `satiety_score`) | UI menampilkan `calories`, `proteins`, `fat`, `carbohydrate`, `nutrition_score`, `estimated_price_idr`, `health_delta`, dan `paired_with_rice`. |
| **Sinkronisasi lanjutan (`6f4e852`)** | `src/env.py` & root `models/` | Root `env.py` (`streak_darurat >= 2`), `train_baseline.py` (`net_arch=[64]`, hapus `RAW_PATTERN`), dan 13 folder `models/*/` | Dilaksanakan sesuai [md/plan-fe-sync-benchmark.md](plan-fe-sync-benchmark.md) lewat `_env_compat.py`, registri eksperimen, dan Tab 3 multi-eksperimen. |

---

## 3. Design System & Visual Style (Fusi `assets/` & Yazio-Inspired Calm Wellness)

### Nama Gaya Frontend
**Fresh Nutri-Bento (Yazio-Inspired Clean Light Minimalism + Bento Tracker)**

Sistem desain ini memadukan tiga referensi visual pada `assets/` dengan prinsip **Yazio-Inspired Food & Health Tracker**, lalu disesuaikan penuh untuk antarmuka web **Streamlit** pada struktur direktori proyek yang sama:

1. **Arah & Kepribadian Produk (Adaptasi *Survive Akhir Bulan*):**
   - **Segar, ramah, dan suportif:** Permukaan terang bersih seperti dapur pagi hari, bernuansa hijau segar, sudut membulat lembut, serta pesan status yang membangun.
   - **Tidak menghakimi (*non-judgmental*):** Ketika saldo menipis atau agen memilih `Mode Darurat`, antarmuka menampilkan pesan penyesuaian yang tenang (misal *"Mode hemat aktif agar saldo cukup sampai akhir bulan"*), bukan kalimat menyalahkan atau warna merah panik.
   - **Hierarki tenang & minim gangguan visual:** Maksimal 3 tingkat visual per tampilan (metrik utama, judul bagian, teks pendukung), ruang kosong lega (`max-width: 1120px` terpusat), tanpa *gradient* berlebihan atau *shadow* bertumpuk.
2. **Pemetaan Sumber Visual:**
   - **`referensi-design-1.png` (*Sintesa*):** Hero header bernuansa *deep forest green* (`#1B5E3A`), kartu putih bersudut membulat, dan filter *pill chips*.
   - **`referensi-design-2.png` (*AKTIVATE.*):** Tata letak *Light Bento Dashboard*, sidebar kiri dengan tombol navigasi aktif hijau, grid KPI 2x2 / 4-kolom, dan grafik batang berujung membulat (*rounded bars*).
   - **`referensi-design-3.png` (*Nutrition Tracker*) + Yazio Style:** Kartu slot makan harian (`Pagi / Siang / Malam`), *circular progress ring* berujung membulat untuk `Skor Gizi`, serta bilah dan tag makronutrisi berkode warna tetap (`Carbs`, `Protein`, `Fat`).

> **Batasan Ruang Lingkup Streamlit:** Seluruh komponen visual berikut **hanya** diterapkan untuk fitur **MVP** dan **Fitur Pendukung** pada Bagian 2 (tanpa tambahan fitur luar cakupan seperti pemindai *barcode*, pelacak air/serat, target berat badan, gestur *swipe mobile*, atau *bottom sheet* pop-up).

---

### Color Palette (Token CSS untuk `src/ui/styles.py`)

#### A. Brand, Kanvas & Permukaan (*Light-First*, dengan Opsi Token *Dark*)
| Token CSS | Light (Utama) | Dark (Opsional) | Kegunaan di Streamlit UI |
| :--- | :--- | :--- | :--- |
| `--color-primary` | `#1DB954` | `#34D06B` | Tombol aksi utama (*pill*), tab aktif, *progress ring* saat mencapai target |
| `--color-primary-hover` | `#17A349` | `#2BBF60` | Status *hover* / tekan tombol utama |
| `--color-primary-soft` | `#E8F8EE` | `#12301F` | Latar *chip* terpilih, latar kartu status sehat |
| `--color-primary-text` | `#12873E` | `#34D06B` | Teks hijau ukuran kecil di atas latar putih/hijau muda (menjaga kontras WCAG AA) |
| `--color-forest` | `#1B5E3A` | `#14472C` | Hero banner status bulan (`design-1`) dan badge `Tier 2` |
| `--color-secondary` | `#FF7A45` | `#FF8A5C` | Penanda *event* acak (*kiriman / pengeluaran mendadak*), aksen sekunder |
| `--color-secondary-soft` | `#FFF1EA` | `#3A2118` | Latar *pill* aksen sekunder |
| `--color-teal` | `#1F9EA8` | `#38BDF8` | Seri grafik garis `Sisa Saldo (Rp)` agar terpisah dari warna gizi |
| `--color-bg` | `#F7F8F6` | `#0F1412` | Latar belakang kanvas aplikasi (pengganti putih murni `#FFFFFF`) |
| `--color-surface` | `#FFFFFF` | `#18201C` | Permukaan kartu (*card*), container grafik Plotly, tabel |
| `--color-surface-alt` | `#F0F2EF` | `#212B26` | Track *progress bar*, kontrol segmen, tombol nonaktif (`action_masks == False`) |
| `--color-border` | `#E4E7E3` | `#2C3832` | Garis pemisah halus, border input, border kartu pada mode gelap |
| `--color-text` | `#1B2420` | `#F2F5F3` | Teks utama dan angka KPI (pengganti hitam murni `#000000`) |
| `--color-text-muted` | `#66726B` | `#9AA7A0` | Label metrik, satuan, caption slot, garis target grafik |
| `--color-text-on-primary` | `#FFFFFF` | `#0B1A11` | Teks di atas tombol/badge `--color-primary` |

#### B. Aksen Makronutrisi (Khusus Makna Data Gizi, Dilarang untuk Dekorasi)
| Token CSS | Hex | Kegunaan di Streamlit UI |
| :--- | :--- | :--- |
| `--macro-carbs` | `#FFB020` | Bilah/tag `Carbohydrate` (`g`) pada kartu menu & ringkasan harian |
| `--macro-protein` | `#4C8DFF` | Bilah/tag `Protein` (`g`) pada kartu menu & ringkasan harian |
| `--macro-fat` | `#FF6B6B` | Bilah/tag `Fat` (`g`, coral lembut) pada kartu menu & ringkasan harian |

#### C. Warna Status & Tier RL (Non-Punitive Amber untuk Penghematan/Kekurangan)
| Status / Tier RL | Warna Utama | Latar Lembut (*Soft Bg*) | Makna di Aplikasi |
| :--- | :--- | :--- | :--- |
| **Tier 0: Mode Darurat** | `#F5A524` | `#FFF4DC` | Hemat tinggi, `health_delta` negatif (`-5` s.d. `-3`) memakai amber lembut |
| **Tier 1: Mode Warteg** | `#1DB954` (`#12873E` teks) | `#E8F8EE` | Seimbang dan terjangkau, `health_delta` positif (`+1` s.d. `+5`) |
| **Tier 2: Mode Sehat / Sultan** | `#1B5E3A` | `#E8F8EE` | Tinggi protein (`>= 20g`) dan skor gizi tinggi (`+5` s.d. `+8`) |
| **Waspada Gizi (`< Target` / `< 50`)** | `#F5A524` | `#FFF4DC` | Skor gizi di bawah target atau `gizi_aman` (amber suportif, bukan merah) |
| **Info / Penyesuaian Sistem** | `#3B82F6` | `#E8F0FE` | Informasi turun tier otomatis, tips *pace* anggaran, dan catatan mode `2x/3x` |
| **Kritis / Error (`Sakit` / Puasa / Gagal Berkas)** | `#E5484D` | `#FDECEC` | Khusus status terminal `gizi <= 0 (Sakit)`, terpaksa puasa (`skipped=True`), atau galat berkas hilang |

---

### Tipografi, Spasi, Sudut Membulat & Bayangan

- **Font Family:** `Plus Jakarta Sans` (dimuat via CSS pada `src/ui/styles.py`, *fallback* `Inter`, `system-ui`, `-apple-system`, `Segoe UI`, `sans-serif`).
- **Tabulasi Angka:** Wajib `font-variant-numeric: tabular-nums;` pada seluruh nominal `Rp`, `kkal`, `g`, `skor_gizi`, dan kolom numerik tabel agar angka tetap sejajar saat langkah simulasi berubah.
- **Skala Tipografi (Maksimal 2 ketebalan huruf per kartu):**
  - `Display` (`40px / 48px`, `800`, `-0.01em`): Angka utama pada *progress ring* atau saldo akhir.
  - `H1` (`28px / 36px`, `700`, `-0.01em`), `H2` (`22px / 30px`, `700`), `H3` (`18px / 26px`, `600`).
  - `Body L` (`16px / 24px`, `400`), `Body M` (`14px / 20px`, `400`, panjang baris penjelasan maksimal 60 sampai 70 karakter), `Label` (`14px / 20px`, `600`), `Caption` (`12px / 16px`, `500`).
- **Ritme Spasi (`base unit 4px`, preferensi `8px`) & Grid Desktop Streamlit:**
  - Skala token: `4px`, `8px`, `12px`, `16px` (*compact card padding*), `20px` (*default card padding*), `24px` (jarak antarkartu), `32px` (jarak antarseksi), `48px`.
  - Lebar konten utama Streamlit dibatasi `max-width: 1120px` terpusat via CSS `.block-container` agar ruang putih tetap rapi pada layar lebar; tinggi minimum tombol dan kontrol interaktif `40px` sampai `44px`.
- **Sudut Membulat (*Border Radius*):**
  - `radius-sm: 8px` (chip makronutrisi, tag kecil)
  - `radius-md: 12px` (kolom input, baris item menu)
  - `radius-lg: 20px` (kartu Bento KPI, kartu slot makan, container grafik)
  - `radius-xl: 28px` (hero card & banner ringkasan akhir bulan)
  - `radius-full: 9999px` (tombol utama *pill*, badge tier, *progress ring caps*)
- **Bayangan (*Elevation*, pilih bayangan lembut ATAU garis tepi, bukan keduanya ditumpuk):**
  - `shadow-card`: `0 1px 2px rgba(16,24,20,0.04), 0 4px 16px rgba(16,24,20,0.06)` untuk kartu bawaan pada mode terang (pada mode gelap diganti garis tepi `1px solid #2C3832`).
  - `shadow-raised`: `0 8px 24px rgba(16,24,20,0.10)` untuk efek *hover* kartu (`translateY(-2px)`).

---

### Pemetaan Komponen ke Streamlit (Hanya Fitur MVP & Pendukung)

- **Hero Status & Progress Ring Card (`Tab 1`, MVP):**
  - Banner `#1B5E3A` atau permukaan hero `radius-xl` menampilkan Hari ke-`X / 30`, slot makan aktif, sisa saldo, serta *circular progress ring* Plotly untuk `Skor Gizi` (`0` sampai `100` dengan label target dan status).
  - Di bawahnya tampil 3 bilah/tag makronutrisi tipis (`Carbs #FFB020`, `Protein #4C8DFF`, `Fat #FF6B6B`) dengan gram yang tercatat hari itu di atas track `#F0F2EF`.
- **2x2 / 4-Column Bento KPI Strip (`Tab 1`, MVP):** Kartu putih `radius-lg` dengan `shadow-card` untuk `Hari / Makan`, `Sisa Saldo (Rp)`, `Skor Gizi`, dan `Total Puasa / Streak Darurat`.
- **Daily Meal Cards (`Tab 1`, MVP menu saat ini + Pendukung kartu harian 2/3 slot):** Menampilkan nama menu dari `data/menu_catalog_clean.csv`, pill badge tier (tanpa foto eksternal karena dataset tidak memuat URL gambar aktual; gunakan ikon/emblem kategori bersih agar tidak memakai gambar stok generik), harga (`Rp`), kalori (`kkal`), dan chip makronutrisi.
- **Tombol Aksi *Pill* & Kontrol (`Tab 1`, MVP + Pendukung):**
  - *Primary pill* `#1DB954` (`Simulasikan 1 Bulan`, tinggi `44px`, `radius-full`, *hover* `#17A349`).
  - *Secondary soft pill* `#E8F8EE` dengan teks `#12873E` (`+1 Makan`, `+1 Hari`), serta *disabled state* `#F0F2EF` saat `action_masks()[t] == False` pada Mode Manual.
- **Grafik Plotly (`Tab 1` sampai `Tab 3`, MVP + Pendukung):** Latar transparan (`paper_bgcolor="rgba(0,0,0,0)"`), garis halus untuk `Saldo` (`#1F9EA8`) dan `Skor Gizi` (`#1DB954`), *horizontal gridlines* tipis saja, garis putus-putus acuan `Target Kesehatan Minimum` dan `gizi_aman = 50` (`#66726B`), serta sudut batang membulat untuk distribusi tier dan *benchmark*.
- **Empty State Suportif (`Tab 1` & `Tab 2`, MVP):** Sebelum simulasi dijalankan, tampilkan kartu kosong ramah dengan satu ajakan utama: *"Belum ada simulasi bulan ini. Atur uang saku dan pola makan di sidebar, lalu klik Simulasikan 1 Bulan."*

---

### Standar Aksesibilitas (WCAG 2.2 AA) & Anti-Patterns UI

- **Kontras & Informasi Ganda:** Rasio teks isi minimal `4.5:1` dan komponen UI `3:1`. Karena teks putih di atas `#1DB954` berisiko kurang kontras pada ukuran kecil, badge dan teks kecil hijau wajib memakai `#12873E` atau teks `#1B2420` di atas `#E8F8EE`. Status dan makronutrisi selalu disertai label teks serta satuan (`Rp`, `kkal`, `g`), tidak pernah hanya warna.
- **Alternatif Grafik & Kejelasan Angka:** Setiap grafik Plotly didampingi ringkasan angka pada strip KPI atau tabel `st.dataframe`, dan seluruh elemen interaktif mempertahankan *focus ring* `2px solid #1DB954`.
- **Daftar Anti-Pattern untuk Implementasi UI (`src/ui/*`):**
  1. Dilarang memakai latar belakang `#FFFFFF` murni untuk kanvas halaman dengan teks `#000000` murni; gunakan `#F7F8F6` dan `#1B2420`.
  2. Dilarang memakai hijau neon, *gradient* ungu-merah muda, atau efek *glassmorphism*.
  3. Dilarang memakai warna merah `#E5484D` atau bahasa yang menghakimi (*"Kamu gagal!"*, *"Boros!"*) untuk `Mode Darurat` atau gizi di bawah target; gunakan amber `#F5A524` dan kalimat suportif.
  4. Dilarang memakai ulang warna makronutrisi (`#FFB020`, `#4C8DFF`, `#FF6B6B`) sebagai hiasan tombol atau komponen non-gizi.
  5. Dilarang menumpuk border tebal, beberapa bayangan, dan *gradient* sekaligus pada satu kartu.
  6. Dilarang menambah fitur di luar daftar **MVP dan Fitur Pendukung** pada Bagian 2 (tidak ada pelacak air/serat, pemindai *barcode*, modal *upsell*, atau animasi pantul terus-menerus).
  7. Dilarang menampilkan angka mentah tanpa satuan (`Rp`, `kkal`, `g`, `/ 100`) atau tanpa `tabular-nums`.

### Konfigurasi Tema Streamlit (`.streamlit/config.toml`)
```toml
[theme]
base = "light"
primaryColor = "#1DB954"
backgroundColor = "#F7F8F6"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#1B2420"
font = "sans serif"
```

---

## 4. Tech Stack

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

## 5. Recommended Folder Tree

Aligning the existing `main` repository skeleton (`data/`, `models/`, `notebooks/`, `src/`) with `origin/Ezra` and `origin/sandi`:

```text
Tugas-Besar-ML/
├── README.md
├── LOG.md
├── requirements.txt                  # Unified deps (RL + streamlit + plotly)
│
├── .streamlit/
│   └── config.toml                   # Fresh Nutri-Bento (Yazio-inspired) light theme tokens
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
        ├── styles.py                 # Custom CSS (Yazio-inspired Fresh Nutri-Bento tokens, cards, pill buttons, tabular-nums)
        ├── sidebar.py                # Simulation config controls (budget, gizi, policy, events, seed)
        ├── simulator_view.py         # Live simulation, 3-slot daily meal cards, manual play, Bento KPIs
        ├── analytics_view.py         # Saldo & Gizi trajectory charts, tier breakdown, step log table
        ├── benchmark_view.py         # RL vs Baseline comparison from results.json
        └── catalog_view.py           # Interactive Menu Catalog explorer (search & tier filter)
```

---

## 6. Architecture & Data Flow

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

## 7. UI Layout & Feature Specification

### Sidebar (`src/ui/sidebar.py`)
- **Policy Selector:** `MaskablePPO (RL)`, `MonteCarlo (RL)`, `Rule Pace-Gizi (Heuristic)`, `Always Darurat / Warteg / Sultan`, `Manual Play (User)`.
- **Initial Parameters (MVP):**
  - `Budget Awal / Uang Saku Bulanan (Rp)`: Slider `500_000` – `2_500_000` (step `50_000`, default `1_300_000`).
  - `Target Kesehatan Minimum`: Slider `50` – `90` (step `5`, default `70`), menentukan target kelulusan akhir bulan pada ringkasan dan garis acuan grafik.
  - `Pola Makan Harian`: Radio/Select `2x sehari (Pagi & Malam: 60 step)` atau `3x sehari (Pagi, Siang, Malam: 90 step)` (default `3x sehari`).
  - `Gizi Awal`: Slider `30` – `100` (default `70`).
- **Advanced Environment Toggles (Pendukung):**
  - `Random Seed`: Number input (default `10000`, matching `EVAL_SEED0`).
  - `Enable Random Events` (`enable_events`: mid-month allowance *kiriman* & *pengeluaran mendadak*).
  - `Exclude Raw Ingredients` (`exclude_name_pattern` regex filter, if using older catalog).
- **Reset / New Simulation** button.

### Main Area (4 Tabs)
1. **Tab 1 — Live Simulator (`simulator_view.py`) [MVP + Kontrol Pendukung]**
   - **Empty State (Before First Run):** Kartu sambutan ramah dengan ajakan satu klik untuk menjalankan simulasi.
   - **Hero Progress & Top KPI Strip (`st.columns(4)`):**
     - `Hari / Makan`: e.g., `Hari 12 / 30 — Siang (Step 35/90)` (or `Step 23/60` on `2x` mode)
     - `Sisa Saldo`: `Rp xxx.xxx` (delta vs previous step, `tabular-nums`)
     - `Skor Gizi`: `xx / 100` dengan *circular progress ring* dan indikator status suportif (`>= Target` hijau `#1DB954`, `< Target` / `< 50` amber `#F5A524`, `0 Sakit` `#E5484D`)
     - `Total Puasa / Streak Darurat` (notifikasi informatif bernuansa amber/info saat `streak_darurat >= 3`, bukan kalimat menyalahkan)
   - **Controls:**
     - **MVP Primary Action**: Pill button `Simulate Full Month (Until End)` (`#1DB954`, tinggi `44px`) untuk simulasi 30 hari *real-time*.
     - **Supporting Controls (AI Step-by-Step)**: Soft pill buttons `Next Meal (+1 Step)`, `Next Day (+2 / +3 Steps)`.
     - **Supporting Controls (Manual Mode)**: 3 Action Cards/Buttons (`Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`) dengan rentang harga dan status nonaktif (`#F0F2EF`) saat `action_masks()[t] == False`.
   - **Current Meal Recommendation Card & Macro Bars:** Menampilkan `name`, `tier_name` pill badge, `estimated_price_idr`, `calories`, `health_delta`, serta 3 bilah/chip makronutrisi berkode warna tetap (`Carbs #FFB020`, `Protein #4C8DFF`, `Fat #FF6B6B`) plus notifikasi info (`#3B82F6`) bila turun tier (`tier_used < tier_requested`) atau status `#E5484D` bila terpaksa puasa (`skipped == True`).
   - **Live Dual Chart:** Running `saldo` (`#1F9EA8`) and `skor_gizi` (`#1DB954`, `0–100`) with light horizontal guides only and dashed threshold lines at `gizi_aman = 50` and `Target Kesehatan Minimum` (`#66726B`).
   - **End-of-Month Summary Card (MVP, shown when episode finishes):** Status kelulusan akhir bulan (`Lulus` / `Bertahan di Bawah Target` / `Perlu Perhatian: Sakit`), total pengeluaran (`Rp`), sisa tabungan (`Rp`), dan rekap jumlah porsi makan `Darurat` vs `Warteg` vs `Sehat` vs `Puasa`.

2. **Tab 2 — Monthly Analytics & Log (`analytics_view.py`) [MVP + Ekspor Pendukung]**
   - **End-of-Month Summary Banner:** `LULUS` / `SELAMAT` (survived 30 days & met target), `BERTAHAN (DI BAWAH TARGET)`, or `SAKIT` (`gizi <= 0`), plus total pengeluaran & sisa saldo.
   - **Full Daily Meal Log (`st.dataframe`) [MVP]:** Filterable table of every meal taken (`day`, `slot`, `tier_used`, `name`, `price`, `calories`, `proteins`, `health_delta`, `saldo`, `gizi`) + CSV download button [Pendukung].
   - **Tier Distribution Chart [Pendukung]:** Breakdown of meals eaten across `Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`, and `Puasa`.
   - **Daily Spending & Nutrition Delta Chart [Pendukung]:** Daily stacked/bar chart of food expenditure vs nutrition gain/loss.

3. **Tab 3 — RL vs Baseline Benchmark (`benchmark_view.py`) [Pendukung]**
   - Reads `models/results.json` produced by `train_baseline.py`.
   - Comparison table & grouped bar charts comparing `MaskablePPO` / `MonteCarlo` against `random`, `always_0`, `always_1`, `always_2`, and `rule_pace_gizi` across:
     - `survive` (%)
     - `return`
     - `gizi_akhir`
     - `sisa_uang` (IDR)
     - `puasa` count & tier proportions (`pakai_t0`, `pakai_t1`, `pakai_t2`).

4. **Tab 4 — Menu Catalog Explorer (`catalog_view.py`) [Pendukung]**
   - Interactive explorer for `data/menu_catalog_clean.csv`.
   - Search by menu name, filter by `tier_id`, price slider, and minimum protein.
   - Displays summary statistics per tier (count, average price, average calories, average protein).

---

## 8. Phased Implementation Roadmap (Fase-Fase Pengembangan)

### Phase 1: Repository Sync & Dependency Alignment (Prerequisites) [MVP]
- [x] Merge `origin/sandi`'s updated 331-row `menu_catalog_clean.csv` (12 columns, including `paired_with_rice`) into `data/menu_catalog_clean.csv`.
- [x] Merge `origin/Ezra`'s `env.py` and `train_baseline.py` into `src/env.py` and `src/train.py`, updating default `catalog_path` to `data/menu_catalog_clean.csv`.
- [x] Generate/commit baseline trained artifacts into `models/` (`ppo_seed0.zip`..`2` & `results.json` sudah disalin dari `origin/Ezra` dan terverifikasi via inferensi; `qtable_mc_seed0.npy` menunggu *pull* dari Ezra nanti).
- [x] Create root `requirements.txt` combining RL packages (`numpy`, `pandas`, `gymnasium`, `torch`, `stable-baselines3`, `sb3-contrib`) with frontend packages (`streamlit`, `plotly`).
- [x] Add `.streamlit/config.toml` and `src/ui/styles.py` with the fused **Fresh Nutri-Bento (Yazio-inspired)** color tokens (`#1DB954`, `#F7F8F6`, `#FFFFFF`, `#1B2420`, macro tokens), `Plus Jakarta Sans` + `tabular-nums`, `radius-lg` (`20px`) cards, and `shadow-card` (tema terang minimal untuk MVP, penyempurnaan visual pada fase akhir).

### Phase 2: Backend Adapter & State Engine (`src/backend/`) [MVP]
- [x] Implement `src/backend/inference.py` with `@st.cache_resource` loaders for `MaskablePPO` (`ppo_anak_kos.zip` / `ppo_seed0.zip`) and Monte-Carlo Q-table, reusing `Discretizer` and `safe_action_masks` logic.
- [x] Implement `src/backend/simulator.py` to initialize `SurviveAkhirBulanEnv` with user overrides (`EnvConfig(meals_per_day=...)` + `options={"budget": ..., "gizi_awal": ...}`), step 1/N/full-month steps, and record structured step history plus end-of-month summary metrics (total spending, tier counts, target health graduation status).
- [x] Verify edge cases: `saldo == 0` (forced fasting / `skipped=True`), `gizi <= 0` early termination (`"sakit"`), `meals_per_day == 2` vs `3`, and missing `ppo` weights graceful fallback.

### Phase 3: Core Streamlit App & Interactive Simulator (`src/app.py`, `src/ui/sidebar.py`, `src/ui/simulator_view.py`) [MVP]
- [x] Build `src/app.py` with wide page config, header, and tab navigation.
- [x] Build `src/ui/sidebar.py` with `Total Uang Saku Bulanan`, `Target Kesehatan Minimum`, `Pola Makan (2x / 3x)`, model selector, and `st.session_state` reset/re-init behavior.
- [x] Build `src/ui/simulator_view.py` with KPI strip, real-time 30-day simulation button, `Saldo vs Skor Gizi` Plotly chart (including target threshold line), daily meal recommendation/log table, and End-of-Month summary card.
- [x] Add supporting simulator enhancements: forest-green hero status card, 2/3-slot daily meal cards (`Pagi / Siang / Malam`), circular progress ring (`Skor Gizi`), colored macro bars (`Carbs / Protein / Fat`), step-by-step controls, and **Manual Play** (`action_masks()`). [Pendukung]

### Phase 4: Analytics, Benchmark & Catalog Views (`src/ui/analytics_view.py`, `benchmark_view.py`, `catalog_view.py`) [MVP Log + Pendukung]
- [x] Complete `analytics_view.py` with full filterable step log (`st.dataframe`) [MVP] plus tier breakdown, daily spending vs delta chart, and CSV export [Pendukung].
- [x] Implement `benchmark_view.py` consuming `models/results.json` (and handling missing `results.json` gracefully with instructions to run `train.py`). [Pendukung]
- [x] Implement `catalog_view.py` for browsing `data/menu_catalog_clean.csv` with tier pill badges. [Pendukung]

### Phase 5: Polish, Testing & Deployment Readiness [MVP -> Final]
- [x] Test local execution via `streamlit run src/app.py` on Windows `.venv` across all policies (`MaskablePPO`, `MonteCarlo`, `rule_pace_gizi`, `Manual`) and both meal modes (`2x` and `3x`).
- [x] Audit WCAG 2.2 AA contrast (`>= 4.5:1` teks, `#12873E` tombol utama & `#0F7434` untuk teks hijau kecil), `tabular-nums`, label/satuan non-warna, dan pastikan tidak ada komponen atau copy menghakimi di luar cakupan MVP + Pendukung.
- [x] Verify latency (ensure model caching works and full-month auto-simulation runs in < 1 second).
- [x] Update root `README.md` with setup & `streamlit run src/app.py` launch instructions for final project submission.
