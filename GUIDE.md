# Panduan Penggunaan Website: Survive Akhir Bulan

Panduan ini menjelaskan cara mengakses dan menggunakan seluruh fitur, pengaturan, tombol, grafik, dan filter pada website **Survive Akhir Bulan** dari awal sampai selesai.

- **Versi Online (Streamlit Cloud):** [Buka Survive Akhir Bulan](https://tugas-besar-mlgit-tad4tfstgohvfpmfwjhc6b.streamlit.app/)
- **Versi Lokal:** jalankan `streamlit run src/app.py` dari folder utama repository (rincian instalasi ada di [README.md](README.md)).

---

## 1. Memahami Konsep Dasar di Website

Website ini menyimulasikan strategi makan selama **30 hari** (`60` kali makan untuk pola `2x/hari` atau `90` kali makan untuk pola `3x/hari`) menggunakan **331 menu siap makan** yang dibagi ke dalam **3 kategori tier**:

- **Tier 0 (`Mode Darurat`):** `123` menu paling hemat (`Rp 8.000` sampai `Rp 12.000`), namun menurunkan skor gizi (`dGizi -5` sampai `-3`). Memilih Mode Darurat 3 kali berturut-turut atau lebih memicu penalti reward langkah (`-0.05`) dan peringatan menjaga keseimbangan gizi.
- **Tier 1 (`Mode Warteg`):** `133` menu porsi seimbang (`Rp 15.000` sampai `Rp 22.000`) dengan dampak gizi positif (`dGizi +1` sampai `+5`).
- **Tier 2 (`Mode Sehat / Sultan`):** `75` menu paling bergizi dan tinggi protein (`Rp 25.000` sampai `Rp 38.000`, `dGizi +5` sampai `+8`).
- **Puasa:** Terjadi otomatis ketika sisa saldo tidak cukup untuk membeli menu termurah (`dGizi -10`).

Tujuan akhir bulan adalah bertahan sampai **Hari ke-30** tanpa skor gizi menyentuh `0` (**Sakit**) serta memenuhi **Target Kesehatan Minimum** yang Anda tentukan.

---

## 2. Mengatur Simulasi di Sidebar (Panel Kiri)

Setiap kali Anda mengubah pengaturan di sidebar, simulasi otomatis di-reset ke **Hari 1** agar hasilnya sesuai dengan parameter baru.

### A. Memilih Strategi / Agen Pengambil Keputusan
Pada dropdown **Strategi / Agen Pengambil Keputusan**, Anda dapat memilih salah satu dari 7 mode (bawaan: **`MaskablePPO (Agen RL Utama)`**):
1. **`MaskablePPO (Agen RL Utama)`:** Agen utama yang menyeimbangkan saldo dan skor gizi sambil otomatis menyaring tier yang melebihi sisa uang (`action masking`). Jika berkas model PPO atau paket pendukungnya gagal dimuat, sistem otomatis beralih sementara ke `Monte-Carlo Tabular` lalu ke `Rule Pace-Gizi`.
2. **`Monte-Carlo Tabular (Agen RL)`:** Agen RL pembanding berbasis tabel keputusan (`Q-table` 520 state).
3. **`Rule Pace-Gizi (Heuristik)`:** Aturan hitung manual sebagai pembanding agen RL.
4. **`Always Mode Darurat (Tier 0)`:** Selalu memilih makanan darurat sepanjang bulan.
5. **`Always Mode Warteg (Tier 1)`:** Selalu memilih makanan warteg sepanjang bulan.
6. **`Always Mode Sehat / Sultan (Tier 2)`:** Selalu memilih makanan sultan selama saldo masih cukup.
7. **`Manual Play (Pilihan Pengguna)`:** Anda sendiri yang mengklik pilihan makan pada setiap waktu makan di Tab 1.

### B. Memilih Varian Model & Seed *(Khusus saat memilih `MaskablePPO` atau `Monte-Carlo`)*
Website memindai seluruh folder eksperimen di `models/` (tersedia **13 varian eksperimen**: **9 varian PPO** dan **4 varian Monte-Carlo**).
1. **Varian Model Eksperimen:**
   - Pilih **`Otomatis (Terbaik sesuai Event)`** *(bawaan)* agar website otomatis memakai model terbaik sesuai status *Event Acak*:
     - Saat *Event Acak* nonaktif, bawaannya memakai `ppo-pinaltyStreak-eventsOff` **Seed 2** (atau `mc-eventsOff` untuk Monte-Carlo).
     - Saat *Event Acak* aktif, bawaannya berganti ke `ppo-entCoef0.002-pinaltyStreak-eventsOn` **Seed 0** (atau `mc-eventsOn` untuk Monte-Carlo).
   - Atau pilih langsung salah satu dari 13 varian eksperimen yang tersedia (tiap opsi menampilkan ringkasan `Survive ...% • Ret ...`), seperti varian *Streak Penalty*, `ent=0.002`, atau `Deep PPO [64, 64]`.
2. **Mode Seed Model:**
   - **`Seed Terbaik (Otomatis)`** *(bawaan)*: Memakai seed dengan return evaluasi tertinggi.
   - **`Ensemble Majority Voting (3 Seed)`** *(khusus PPO)*: Menggabungkan keputusan dari 3 seed sekaligus lewat pemungutan suara mayoritas.
   - **`Seed 0` / `Seed 1` / `Seed 2`:** Memakai bobot dari seed spesifik.

### C. Mengatur Parameter Utama (MVP)
1. **Total Uang Saku Bulanan (Rp):** Geser slider dari `Rp 500.000` sampai `Rp 2.500.000` dengan kelipatan `Rp 50.000` (bawaan `Rp 1.300.000`). Di bawah slider tampil rata-rata jatah harian Anda.
2. **Target Kesehatan Minimum:** Geser slider dari `50` sampai `90` (bawaan `70`). Angka ini menjadi syarat status **Lulus** di akhir bulan sekaligus garis target pada grafik.
3. **Pola Makan Harian:**
   - **`3x sehari (Pagi, Siang, Malam: 90 langkah)`** *(bawaan)*.
   - **`2x sehari (Pagi & Malam: 60 langkah)`** *(alternatif saat uang saku ketat; saat memakai PPO atau Monte-Carlo, website menampilkan `Catatan Pola 2x` bahwa model dilatih pada skenario standar 3x sehari dan beradaptasi otomatis)*.
4. **Skor Gizi Awal:** Geser slider dari `30` sampai `100` (bawaan `70`).

### D. Pengaturan Lanjutan (Pendukung) & Tombol Reset
Klik expander **Pengaturan Lanjutan (Pendukung)** jika ingin mengatur:
1. **Random Seed (`0` sampai `999.999`, bawaan `10000`):** Menjaga urutan menu acak tetap sama. Pakai angka yang sama jika ingin membandingkan 2 strategi pada urutan menu yang persis sama.
2. **Aktifkan Event Acak Tengah Bulan:** Centang untuk menyimulasikan kejadian tak terduga: 1x **kiriman uang** di antara Hari 10 sampai 20 (`Rp 150.000` sampai `Rp 400.000`) dan peluang **pengeluaran mendadak** `5%` per hari (`Rp 20.000` sampai `Rp 80.000`).

Di bagian paling bawah sidebar tersedia tombol **`Reset / Mulai Episode Baru`** untuk mengulang simulasi dari awal kapan saja, disertai keterangan katalog (`data/menu_catalog_clean.csv (331 menu)`) dan **`Model aktif`** saat memakai agen RL.

---

## 3. Menggunakan Tab 1: `Live Simulator`

Tab ini adalah halaman utama untuk menjalankan simulasi dan memantau kondisi harian.

### A. Membaca Panel Atas & Asisten
- **Kartu Hero (Hijau Tua):** Menampilkan agen atau model aktif, pola makan, hari ke berapa, **Sisa Saldo**, serta **Budget Pacing Meter** (`Leluasa` >= `1.00x`, `Seimbang` `0.70x` sampai `0.99x`, `Hemat` < `0.70x` terhadap rata-rata harga Warteg).
- **Kartu Skor Gizi:** Menampilkan lingkaran progres `Skor Gizi / 100` beserta status (`Aman & Sesuai Target`, `Cukup (Di Bawah Target)`, `Waspada Gizi`, atau `Perlu Perhatian (Sakit)`) dan 3 bilah **Asupan makro hari ke-X** (`Karbohidrat`, `Protein`, `Lemak`).
- **Kartu Asisten AI Nori:** Menampilkan saran singkat yang menyesuaikan pace anggaran dan skor gizi saat itu.
- **Notifikasi & Strip Riwayat Event:** Muncul otomatis untuk menampilkan informasi fallback model, `Catatan Pola 2x`, `Konteks Pelatihan Model` (jika status event simulasi berbeda dari kondisi training model yang dipilih), penyesuaian tier karena saldo menipis, peringatan `Streak Darurat >= 3`, terpaksa puasa, serta strip `+Kiriman` / `-Pengeluaran` mendadak.

### B. Pilihan Tombol pada Bagian `Kontrol Simulasi`

#### Alternatif 1: Mode Agen Otomatis (`MaskablePPO`, `Monte-Carlo`, `Rule`, atau `Always ...`)
Tersedia 4 tombol:
1. **`Simulasikan 1 Bulan`:** Menjalankan seluruh sisa hari sampai Hari ke-30 (atau berhenti jika gizi menyentuh `0`) dalam sekali klik.
2. **`+1 Makan`:** Menjalankan hanya **1 slot waktu makan** berikutnya (`Pagi` &rarr; `Siang` &rarr; `Malam`). Gunakan tombol ini jika ingin mengamati pilihan menu dan perubahan saldo satu per satu.
3. **`+1 Hari`:** Menyelesaikan seluruh sisa slot makan untuk **hari yang sedang berjalan**.
4. **`Reset`:** Menghapus riwayat simulasi berjalan dan kembali ke awal Hari 1.

#### Alternatif 2: Mode `Manual Play (Pilihan Pengguna)`
Jika di sidebar Anda memilih `Manual Play`, tombol kontrol berubah menjadi pilihan tier langsung:
1. **`Mode Darurat (Rp... - Rp...)`**
2. **`Mode Warteg (Rp... - Rp...)`**
3. **`Mode Sehat / Sultan (Rp... - Rp...)`**
4. **`Reset`**

Cara bermain:
- Klik salah satu dari 3 tombol tier untuk menentukan makan pada slot berikutnya.
- Jika saldo Anda tidak cukup untuk tier tertentu, tombol tier tersebut otomatis **terkunci (abu-abu)** dengan keterangan `Saldo kurang`.
- Jika saldo habis dan tidak cukup untuk tier mana pun, muncul tombol **`Lanjutkan (Saldo Habis: Puasa)`** untuk melewati slot makan tersebut.

### C. Membaca Hasil Simulasi di Tab 1
- **4 Kartu KPI:** `Hari / Waktu Makan`, `Sisa Saldo`, `Skor Gizi`, dan `Puasa & Streak Darurat` (disertai 3 titik indikator streak hemat beruntun).
- **Menu Hari ke-X:** Kartu slot `Pagi`, `Siang` (pada mode 3x), dan `Malam` yang menampilkan nama menu, badge tier, badge `+Nasi Putih` (jika lauk atau sayur dipasangkan 150 g nasi putih), harga, `dGizi`, kalori (`kkal`), dan chip makro (`K`, `P`, `L`).
- **Ringkasan Akhir Bulan** *(muncul saat simulasi selesai)*: Menampilkan status akhir (`Lulus: Survive Akhir Bulan & Target Kesehatan Tercapai`, `Bertahan 30 Hari (Skor Kesehatan di Bawah Target)`, atau `Perlu Perhatian: Skor Kesehatan Habis (Sakit)`), total pengeluaran, sisa uang akhir, skor kesehatan akhir, dan kartu `Komposisi Porsi` (`D | W | S` dan jumlah hari per tier serta `Puasa`).
- **Grafik `Tren Saldo Uang vs Skor Kesehatan (Hari ke-1 sampai ke-30)`:** Grafik garis interaktif dari langkah 1 sampai akhir bulan beserta garis target kesehatan dan batas aman (`50`). Arahkan kursor ke garis grafik untuk melihat nama menu, saldo, dan skor gizi di tiap langkah.
- **Tabel Log Harian & Rekomendasi Menu:** Daftar seluruh makanan yang terpilih; gunakan dropdown **Filter Tier pada Log** untuk menyaring baris berdasarkan `Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`, atau `Puasa`.
- **Expander `Bagaimana Agen RL Memilih Tier Makan?`:** Penjelasan singkat 3 tier beserta rata-rata harga katalog dan 3 sinyal keputusan agen (`Budget Pacing Ratio`, `Skor Gizi vs Batas Aman`, dan `Action Masking`).

---

## 4. Menggunakan Tab 2: `Analitik & Log Bulanan`

Buka tab ini setelah menjalankan simulasi minimal 1 langkah (atau 1 bulan penuh) di Tab 1:
1. **Banner Status, Strip Riwayat Event & 4 Metrik Ringkas:** Menampilkan status analitik bulan ini, strip `Riwayat Event` (jika *Event Acak* aktif atau terjadi event), total pengeluaran, sisa uang akhir, skor kesehatan akhir, dan rata-rata kalori/protein/karbo per porsi.
2. **Grafik `Distribusi Pilihan Tier` & `Pengeluaran Harian vs Net dGizi`:** Melihat proporsi pemakaian tier dan memantau hari mana yang pengeluarannya tinggi atau mengalami penurunan gizi.
3. **Kalender Mini 30 Hari (Tier Dominan Harian):** Menampilkan kotak `H1` sampai `H30` beserta legenda kode huruf (`D` Darurat, `W` Warteg, `S` Sultan, `P` Puasa, `-` Belum disimulasikan), total perubahan gizi harian, serta label `+Rp` / `-Rp` pada hari terjadinya event acak. Arahkan kursor ke kotak hari untuk melihat detail belanja dan `Net dGizi`.
4. **Rata-rata Makronutrisi per Porsi Terkonsumsi:** Ringkasan rata-rata gram `Karbohidrat`, `Protein`, dan `Lemak`.
5. **Log Lengkap Langkah Makan & Ekspor CSV:**
   - Gunakan **`Cari nama menu pada log`**, multiselect **`Filter Tier`**, dan slider **`Rentang Hari`** untuk menyaring data.
   - Klik tombol **`Unduh Log Simulasi (CSV)`** untuk mengunduh log yang sedang tampil ke berkas `log_survive_akhir_bulan.csv`.

---

## 5. Menggunakan Tab 3: `Benchmark RL vs Baseline`

Tab ini langsung aktif tanpa perlu menjalankan simulasi di Tab 1 terlebih dahulu:
1. **Blok Rekap Lintas Eksperimen (`13 Konfigurasi Model` • `Seed Uji 10.000+`):**
   - Gunakan radio **`Filter Skenario Event`** (`Semua`, `Events Off (Statis)`, `Events On (Kiriman & Pengeluaran Acak)`) dan multiselect **`Filter Algoritma & Arsitektur`** (`MaskablePPO [64]`, `Deep PPO [64, 64]`, `Monte-Carlo Tabular`) untuk menyaring daftar eksperimen.
   - Lihat 4 metrik pemenang (`Return RL Terbaik`, `Survival Rate Tertinggi`, `Skor Gizi Akhir Terbaik`, `Selisih Terbaik vs Rule`), grafik **`Return Rata-rata Lintas Eksperimen (± Std)`**, grafik **`Survival Rate (%) & Skor Gizi Akhir`**, dan tabel rekap lengkap.
   - Grafik horizontal memakai label ringkas (misalnya `PPO • Streak • Off`, `PPO (0.002) • Streak • On`, `Deep PPO • Off`, `MC • Off`); arahkan kursor ke batang grafik untuk melihat ID eksperimen lengkap. Ketika `Filter Skenario Event` disetel ke `Events Off` atau `Events On`, grafik return juga menampilkan **garis referensi vertikal putus-putus `Rule`** sebagai pembanding.
   - Klik **`Unduh Rekap Eksperimen (CSV)`** untuk mengunduh tabel rekap menjadi berkas `rekap_eksperimen_rl.csv`.
2. **Blok Inspeksi Detail Eksperimen vs 5 Baseline:**
   - Pilih eksperimen pada dropdown **`Pilih Eksperimen Detail`** (bawaan mengarah ke `ppo-pinaltyStreak-eventsOff`).
   - Amati strip pill spesifikasi model, 4 metrik performa, dua grafik perbandingan melawan `Rule Pace-Gizi`, `Random Agent`, dan `Always Tier 0/1/2` (dengan label sumbu-X dua baris yang ringkas), serta **`Tabel Komparasi Lengkap`**.
   - Buka expander **`Rincian Evaluasi Per Seed`** untuk melihat skor masing-masing seed beserta kolom `Status` (`Terbaik`).
3. **Contoh Rollout & Panduan:**
   - Pada eksperimen yang memiliki contoh log (`ppo-entCoef0.002-eventsOn` atau `ppo-entCoef0.002-pinaltyStreak-eventsOn`), buka expander **`Contoh Rollout 1 Episode (.../demo_episode.txt)`** untuk membaca simulasi lengkap dari Hari 1 sampai Hari 30.
   - Di bagian paling bawah tab tersedia expander **`Panduan 3 Tier Menu & Cara Agen RL Menyeimbangkan Budget`**.

---

## 6. Menggunakan Tab 4: `Katalog Menu`

Tab ini berfungsi untuk menelusuri seluruh `331` menu siap makan yang dipakai oleh simulator:
1. **Ringkasan Katalog per Tier:** Menampilkan jumlah menu (`123` Mode Darurat, `133` Mode Warteg, `75` Mode Sehat / Sultan), rata-rata harga, rata-rata kalori, rata-rata protein, dan rentang `dGizi` untuk tiap tier.
2. **Cari & Filter Menu:**
   - **`Cari nama makanan`:** ketik kata kunci (misalnya `nasi`, `soto`, `telur`, `ayam`).
   - **`Filter Tier`:** pilih tier yang ingin ditampilkan.
   - **`Rentang Harga (Rp)`:** geser batas harga minimum dan maksimum (`Rp 8.000` sampai `Rp 38.000`).
   - **`Minimal Protein (g)`:** saring menu dengan kandungan protein minimal tertentu.
   - **Checkbox `Hanya tampilkan lauk/sayur yang dipasangkan dengan Nasi Putih (+150 g)`:** centang untuk melihat khusus menu lauk atau sayur yang porsinya sudah dipasangkan dengan 150 g nasi putih.
3. **Tabel Katalog:** Menampilkan kolom `ID`, `Nama Menu`, `Tier`, `+ Nasi Putih`, `Harga (Rp)`, `Kalori (kkal)`, `Protein (g)`, `Lemak (g)`, `Karbo (g)`, `Skor Gizi`, dan `dGizi` beserta jumlah menu yang lolos filter (`Menampilkan X dari 331 menu siap makan.`).

---

## 7. Contoh Skenario Pemakaian yang Bisa Dicoba

1. **Membandingkan AI vs Pilihan Sendiri:**
   - Pilih `Manual Play`, atur uang saku `Rp 1.300.000`, `Random Seed = 10000`, mainkan sampai Hari 30, lalu catat sisa saldo dan skor gizi Anda.
   - Klik `Reset`, ubah strategi ke `MaskablePPO (Agen RL Utama)`, lalu klik `Simulasikan 1 Bulan` pada parameter dan seed yang sama untuk membandingkan hasilnya.
2. **Melihat Dampak Budget Ketat:**
   - Geser `Total Uang Saku Bulanan` ke `Rp 850.000`, coba jalankan dengan `3x sehari`, lalu bandingkan jika Anda mengubah `Pola Makan Harian` menjadi `2x sehari`.
3. **Menguji Kejutan Tengah Bulan:**
   - Buka `Pengaturan Lanjutan (Pendukung)`, centang `Aktifkan Event Acak Tengah Bulan`, pilih `Mode Seed Model = Ensemble Majority Voting (3 Seed)`, lalu klik `Simulasikan 1 Bulan`. Pantau strip `Riwayat Event` di Tab 1 dan Tab 2, tanda `+Rp`/`-Rp` di Kalender Mini Tab 2, lalu cek garis referensi `Rule` pada Tab 3 dengan memilih filter `Events On (Kiriman & Pengeluaran Acak)`.
