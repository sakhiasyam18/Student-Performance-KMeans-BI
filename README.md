# Student Performance Segmentation using K-Means Clustering (CRISP-DM)

Repositori ini berisi implementasi **Data Mining (Opsi B: Segmentasi Clustering)** menggunakan algoritma **K-Means Clustering** pada dataset `StudentsPerformance.csv` dengan kerangka kerja **CRISP-DM** untuk studi kasus layanan bimbingan belajar (*EdTech*).

- **Nama:** Asyam Sakhi Maulana  
- **NIM:** 240535600363  
- **Mata Kuliah:** Business Intelligence / Data Mining (Tugas Pertemuan 11)  
- **Dosen Pengampu:** Muhammad Iqbal Akbar  

---

## Ringkasan Metodologi (CRISP-DM)

1. **Business Understanding:** Mengelompokkan siswa berdasarkan capaian akademik guna menyusun penawaran paket belajar, strategi subsidi, dan program akselerasi yang tepat sasaran.
2. **Data Preparation:** Impor 1.000 data siswa (`8` atribut; **0 *missing values***, **0 duplikat**), pengaturan tipe atribut kategorikal, inspeksi outlier metode IQR, dan standardisasi tiga fitur numerik (`math score`, `reading score`, `writing score`) menggunakan `StandardScaler`.
3. **Model Construction:** Evaluasi algoritma `KMeans(init='k-means++', n_init=10, random_state=42)` pada rentang `K = 2..8`, diikuti pelatihan model optimal pada **`K = 3`**.
4. **Model Evaluation:** Pengujian metrik validasi internal (*Inertia/WCSS*, *Silhouette Score*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*) serta proyeksi visualisasi **PCA 2D** (menangkap **98,5%** varians total).
5. **Business Interpretation:** Tabulasi silang segmen kluster dengan partisipasi `test preparation course` dan kategori `lunch` untuk merumuskan *actionable insights*.

---

## Evaluasi Jumlah Kluster Optimal (`K = 3`)

| Jumlah Kluster (`K`) | Inertia (WCSS) | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Calinski-Harabasz Index (↑) |
| :---: | :---: | :---: | :---: | :---: |
| 2 | 1253.86 | 0.4741 | 0.7415 | 1389.83 |
| **3 (Terpilih)** | **788.37** | **0.4060** | **0.7923** | **1398.46 (Puncak)** |
| 4 | 604.92 | 0.3530 | 0.8735 | 1314.51 |
| 5 | 492.95 | 0.3336 | 0.9251 | 1265.09 |
| 6 | 432.72 | 0.2962 | 1.0014 | 1179.48 |
| 7 | 383.14 | 0.3048 | 0.9643 | 1130.40 |
| 8 | 340.83 | 0.2991 | 0.9709 | 1105.65 |

![Evaluasi K Optimal](outputs_p11/02_evaluasi_k_optimal.png)

---

## Profil Segmen & Rekomendasi Bisnis (*Actionable Insights*)

![Visualisasi Kluster K=3](outputs_p11/03_visualisasi_kluster.png)

| Segmen Kluster | Jumlah (%) | Rata-rata Skor (Math / Reading / Writing) | Temuan Kunci | Rekomendasi Bisnis |
| :--- | :---: | :---: | :--- | :--- |
| **Kluster 0: Performa Rendah** | 249 (24,9%) | **49,08** (48,10 / 50,67 / 48,49) | **79,5%** belum ikut *test prep*; **55,8%** `free/reduced lunch` | Program *Fundamental Remedial Bootcamp* dengan skema subsidi/cicilan mikro. |
| **Kluster 1: Performa Menengah** | 443 (44,3%) | **67,21** (65,34 / 68,46 / 67,82) | Segmen pasar terbesar; **65,2%** belum selesai *test prep* | Kampanye *upselling* paket *Test Prep & Try-Out Intensif*. |
| **Kluster 2: Performa Tinggi** | 308 (30,8%) | **83,69** (81,71 / 85,15 / 84,21) | **49,7%** selesai *test prep*; **76,9%** `standard lunch` | Kelas premium (*Akselerasi / Olimpiade / PTN*) & program *referral*. |

![Profil Demografi Bisnis](outputs_p11/04_profil_demografi_bisnis.png)

---

## Struktur Repositori

- `kmeans_students_performance.ipynb` — Jupyter Notebook lengkap (sudah dieksekusi dengan output & grafik)
- `kmeans_students_performance.py` — Skrip Python *standalone*
- `StudentsPerformance.csv` — Dataset sumber (1.000 baris × 8 atribut)
- `BI_TugasP11_240535600363_AsyamSakhiMaulana.pdf` — Laporan eksekusi model (5 halaman A4)
- `outputs_p11/` — Hasil visualisasi PNG, tabel evaluasi CSV, dan draf Word laporan

---

## Cara Menjalankan Ulang

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python kmeans_students_performance.py
```
