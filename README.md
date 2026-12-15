# Klasifikasi Motif Batik Nusantara (GLCM + HOG + SVM)

Implementasi sistem pengenalan pola (*Pattern Recognition*) berbasis Machine Learning klasik untuk mengklasifikasikan **7 motif batik Nusantara** (**Insang**, **Kawung**, **Mega Mendung**, **Parang**, **Sidoluhur**, **Truntum**, **Tumpal**) menggunakan kombinasi fitur **GLCM (Gray Level Co-occurrence Matrix)** dan **HOG (Histogram of Oriented Gradients)** serta pengklasifikasi **SVM (Support Vector Machine)** kernel RBF.

---

## Tujuan Proyek

1. Membangun alur lengkap pengenalan pola citra motif batik tanpa Deep Learning (murni fitur buatan tangan + algoritma klasik).
2. Menjamin evaluasi yang jujur dan bebas kebocoran data (*data leakage*) melalui deduplikasi identik (SHA-256) dan hampir-duplikat (dHash 8 varian) serta pembagian data sadar-kelompok (`StratifiedGroupKFold`).
3. Menghasilkan model SVM terkalibrasi (`batik_model_bundle.joblib`) yang dapat digunakan kembali untuk memprediksi motif dari satu gambar baru beserta 3 tebakan teratas.

---

## Dataset

- **Sumber:** Kaggle (`syahdanputra/batiksnap-dataset`)
- **Jumlah kelas:** 7 kelas motif batik (`Insang`, `Kawung`, `Mega Mendung`, `Parang`, `Sidoluhur`, `Truntum`, `Tumpal`)
- **Penanganan kualitas data:**
  - Penggabungan folder mentah (`batikimages/` dan `test/`), normalisasi nama kelas, serta validasi berkas citra dengan Pillow.
  - Penghapusan duplikat identik (SHA-256) dan penghapusan kelompok konflik label lintas kelas.
  - Pengelompokan hampir-duplikat berbasis 8 varian dHash 64-bit (`Hamming <= 6`) dengan komponen terhubung agar variasi rotasi/flip dari kain yang sama tidak terpecah antara data latih, validasi, dan uji.

---

## Struktur Folder

```text
Klasifikasi_Batik/
├── README.md
├── requirements.txt
├── main.py                      # Orkestrator pipeline lokal end-to-end
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py                # Konfigurasi path, parameter, dan setup lingkungan
│   ├── batik_features.py        # Praproses citra, GLCM, HOG, dan 8-varian dHash
│   ├── data_download.py         # Autentikasi Kaggle & unduh/ekstrak dataset lokal
│   ├── data_prep.py             # Inventaris, EDA, deduplikasi, dan StratifiedGroupKFold
│   ├── features_pipeline.py     # Ekstraksi fitur paralel & cache terverifikasi SHA-256
│   ├── svm_utils.py             # Pipeline StandardScaler -> PCA -> SVC & GridSearchCV
│   ├── train_svm.py             # Penyetelan hyperparameter pada latih & freeze validasi
│   ├── evaluate.py              # Refit, evaluasi tunggal uji, bootstrap CI, & simpan bundle
│   └── predict.py               # CLI inferensi satu gambar atau satu folder gambar
├── tests/
│   └── test_local_pipeline.py   # Uji mandiri pipeline lokal dengan data sintetis
├── results/
├── figures/
└── models/
```

---

## Cara Menjalankan di Lokal

```bash
pip install -r requirements.txt
```

**Siapkan dataset** dengan salah satu cara berikut:
- Letakkan `kaggle.json` di `~/.kaggle/kaggle.json` (atau di folder `Klasifikasi_Batik/`), atau atur `KAGGLE_API_TOKEN` di environment / `.env`.
- Atau unduh manual arsip `.zip` dataset Kaggle (`syahdanputra/batiksnap-dataset`) lalu taruh di `dataset_zip/` (atau ekstrak langsung ke `batik_dataset/`).

**Jalankan seluruh pipeline sekaligus:**

```bash
# Uji cepat alur lengkap (maks ~15 gambar per kelas, grid kecil)
python main.py --mode pilot

# Eksekusi penuh (seluruh dataset, grid penuh)
python main.py --mode full

# Jika dataset sudah diekstrak di batik_dataset/ tanpa perlu Kaggle
python main.py --mode full --skip-download
```

**Atau jalankan bertahap per modul:**

```bash
python -m src.data_download
python -m src.data_prep --mode full
python -m src.features_pipeline
python -m src.train_svm --mode full
python -m src.evaluate
```

**Inferensi gambar baru dari terminal:**

```bash
python -m src.predict path/ke/gambar_batik.jpg --top-k 3 --save-fig results/prediksi_contoh.png
```

**Uji mandiri lokal (tanpa perlu dataset Kaggle):**

```bash
python tests/test_local_pipeline.py
```
