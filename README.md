# Dokumentasi Data & Katalog Menu Anak Kos (`menu_catalog_clean.csv`)

**Disusun oleh:** Sandi (Data & Katalog Menu)  
**Untuk:** Tim Proyek ML (*"Survive Akhir Bulan"* — Reinforcement Learning)  
**Repository:** `https://github.com/GeorgeHaansraj/Tugas-Besar-ML.git`

---

## 1. Sumber & Karakteristik Dataset
- **Nama Dataset:** Indonesian Food and Drink Nutrition Dataset
- **Sumber:** Kaggle (`https://www.kaggle.com/datasets/anasfikrihanif/indonesian-food-and-drink-nutrition-dataset`)
- **Basis Data Asli:** Tabel Komposisi Pangan Indonesia (TKPI) dengan takaran makronutrisi per **100 gram** bahan pangan.
- **Keterbatasan & Kalibrasi Domain (*Domain Calibration*):** Dataset asli mencampur menu siap makan dengan bahan mentah/bumbu dapur serta belum mencantumkan harga jual maupun takaran porsi makan mahasiswa. Oleh karena itu, dilakukan pembersihan ketat (*strict filtering*), simulasi porsi nasi, serta kalibrasi skor gizi, tier aksi, dan estimasi harga harian anak kos di Indonesia.

---

## 2. Ringkasan Pembersihan Data & Simulasi Porsi (Data Cleaning)
1. **Standardisasi & Deduplikasi:** Menyeragamkan nama kolom, mengonversi nilai makronutrisi ke tipe numerik, menghapus baris dengan nilai kosong (`NaN`) atau negatif, serta menghapus duplikat nama makanan.
2. **Strict Blacklist Item Non-Menu & Non-Halal:** Menyaring keluar bahan mentah (`beras`, `tepung`, `pati`, `gula`, `daging/ikan mentah`), bumbu tunggal (`garam`, `merica`, `kecap`, `petis`, `terasi`, `kunyit`, `ketumbar`, `bawang putih`), buah-buahan tunggal, minuman manis, camilan kering (`kerupuk`, `kacang`, `permen`), serta item non-halal/ekstrem.
3. **Simulasi Porsi Makan Utama (`+ Nasi Putih` 150g):** Item berupa lauk atau sayur matang tunggal (224 menu) dipasangkan secara otomatis dengan 1 porsi nasi putih (`+195 kkal`, `+3.6g protein`, `+0.3g lemak`, `+42.9g karbohidrat`), sementara menu lengkap dan jajanan (107 menu) berdiri sendiri.
4. **Filtering Rentang Kalori Porsi:** Menyaring menu akhir pada rentang realistis sekali makan (`200 kkal` hingga `1.050 kkal`), menghasilkan **331 menu siap konsumsi** yang bersih.

---

## 3. Kamus Data (`menu_catalog_clean.csv` — 331 Baris, 12 Kolom)

| Nama Kolom | Tipe Data | Deskripsi / Satuan |
| :--- | :--- | :--- |
| `menu_id` | `string` | ID unik setiap item menu (`MNU_0001` s.d. `MNU_0331`). |
| `name` | `string` | Nama menu siap makan (dengan suffix `+ Nasi Putih` untuk lauk/sayur matang tunggal). |
| `calories` | `float` | Total kandungan energi per porsi makan (`kkal`). |
| `proteins` | `float` | Total kandungan protein per porsi makan (`g`). |
| `fat` | `float` | Total kandungan lemak per porsi makan (`g`). |
| `carbohydrate` | `float` | Total kandungan karbohidrat per porsi makan (`g`). |
| `paired_with_rice` | `bool` | `True` jika item berupa lauk/sayur yang dipasangkan dengan 1 porsi nasi putih (`224` menu); `False` jika sudah berupa menu lengkap/jajanan (`107` menu). |
| `nutrition_score` | `float` | Skor kualitas gizi terkalibrasi (skala `15.0` – `100.0`). |
| `tier_id` | `int` | Kode aksi RL: `0` (Mode Darurat), `1` (Mode Warteg), `2` (Mode Sehat/Sultan). |
| `tier_name` | `string` | Label kategori tier menu anak kos. |
| `estimated_price_idr` | `int` | Estimasi harga realistis per porsi di warung/kosan Indonesia (Rupiah, dibulatkan ke Rp 1.000). |
| `health_delta` | `int` | Dampak langsung terhadap `skor_gizi` di *environment* RL (`-5` s.d. `+8` poin per konsumsi). |

---

## 4. Ringkasan Distribusi & Kalibrasi Tier untuk *Environment* RL (`env.py`)

Untuk memudahkan **Ezra** (perancang `env.py`), **George** (pelatih RL), dan **Andryano** (pengembang UI), katalog dikelompokkan menjadi 3 ruang aksi diskrit (*Discrete Action Space* `n=3`):

| Tier ID | Nama Tier | Jumlah Menu (%) | Rentang Harga (Rata-rata) | Rata-rata Kalori | Rata-rata Protein | `health_delta` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`0`** | **Mode Darurat** | 123 (37,2%) | Rp 8.000 – Rp 12.000 (Rp 9.602) | 353,7 kkal | 4,3 g | `-5` s.d. `-3` |
| **`1`** | **Mode Warteg** | 133 (40,2%) | Rp 15.000 – Rp 22.000 (Rp 19.917) | 401,6 kkal | 15,0 g | `+1` s.d. `+5` |
| **`2`** | **Mode Sehat / Sultan** | 75 (22,7%) | Rp 25.000 – Rp 38.000 (Rp 31.040) | 444,8 kkal | 31,7 g | `+5` s.d. `+8` |

1. **Action `0` — Mode Darurat (`Rp 8.000 – Rp 12.000`):**
   - **Karakteristik:** Menu hemat pengganjal lapar (mi/bihun instan, gorengan, kue/roti, olahan umbi/karbo sederhana, atau lauk rendah protein `< 8.5g`).
   - **Efek di Environment:** Menghemat saldo secara drastis, tetapi memberikan `health_delta` negatif (`-5` hingga `-3`). Jika dipilih terus-menerus, `skor_gizi` agen akan turun di bawah batas aman (*penalty* kesehatan).

2. **Action `1` — Mode Warteg (`Rp 15.000 – Rp 22.000`):**
   - **Karakteristik:** Menu makan harian standar mahasiswa (olahan tahu, tempe, oncom, telur, sayur tumis, soto, gulai, nasi campur) dengan komposisi kalori dan protein moderat.
   - **Efek di Environment:** Menjaga keseimbangan pengeluaran harian dan memberikan `health_delta` positif ringan (`+1` hingga `+5`).

3. **Action `2` — Mode Sehat / Sultan (`Rp 25.000 – Rp 38.000`):**
   - **Karakteristik:** Menu padat gizi dan tinggi protein hewani (`>= 20g`, seperti olahan ayam, daging sapi/kambing, ikan laut/tawar, cumi, telur lengkap + nasi putih) dengan `nutrition_score >= 72`.
   - **Efek di Environment:** Memberikan `health_delta` tinggi (`+5` hingga `+8`) untuk memulihkan atau menjaga `skor_gizi` tetap prima, namun menguras saldo paling cepat.

---

## 5. Cara Menggunakan Katalog di `env.py` (Catatan untuk Ezra)
Saat `env.step(action)` dipanggil dengan `action` $\in \{0, 1, 2\}$:
- Ambil sampel acak dari baris `menu_catalog_clean.csv` yang memiliki `tier_id == action`.
- Kurangi `sisa_uang` sebesar `estimated_price_idr`.
- Perbarui `skor_gizi = np.clip(skor_gizi + health_delta, 0, 100)`.
- Gunakan nama menu (`name`) serta detail `calories`, `proteins`, dan `estimated_price_idr` untuk ditampilkan di UI Streamlit milik Andryano sebagai rekomendasi menu harian nyata.
