# Klasifikasi Motif Batik Nusantara (GLCM + HOG + SVM)

Implementasi pengenalan pola (*Pattern Recognition*) berbasis Machine Learning klasik untuk mengklasifikasikan **7 motif batik Nusantara** (**Insang**, **Kawung**, **Mega Mendung**, **Parang**, **Sidoluhur**, **Truntum**, **Tumpal**) menggunakan kombinasi fitur **GLCM** dan **HOG** serta pengklasifikasi **SVM** kernel RBF secara lokal.

---

## Struktur Proyek

```text
Klasifikasi_Batik/
├── .gitignore
├── README.md
├── requirements.txt
├── batik_features.py              # Modul praproses citra, GLCM, HOG, & dHash
├── klasifikasi_motif_batik.ipynb  # Notebook utama lokal (Langkah 1-8 & Verifikasi Inferensi)
├── data/                          # Dataset batik lokal (otomatis unduh Kaggle atau taruh manual)
│   └── .gitkeep
├── foto_uji/                      # Taruh foto batik Anda di sini untuk diuji di sel terakhir notebook
│   └── .gitkeep
└── saved_model/                   # Artefak model tersimpan (best_model.pkl, label_encoder.pkl, feature_config.json)
    └── .gitkeep
```

---

## Cara Menjalankan di Lokal

1. **Pasang dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Siapkan dataset:**
   - Simpan kredensial Kaggle (`~/.kaggle/kaggle.json` atau variabel environment `KAGGLE_API_TOKEN`), maka Langkah 1 di notebook akan mengunduh `syahdanputra/batiksnap-dataset` otomatis ke `data/`.
   - Atau letakkan arsip `.zip` / ekstrak folder dataset langsung ke dalam folder `data/`.

3. **Jalankan notebook:**
   Buka `klasifikasi_motif_batik.ipynb` di Jupyter / VS Code Notebook lalu jalankan sel secara berurutan (**Run All**).
   - Untuk uji coba cepat, atur `EXPERIMENT_MODE = "pilot"` di Langkah 2.
   - Untuk hasil akhir, gunakan `EXPERIMENT_MODE = "full"`.

4. **Artefak tersimpan (`saved_model/`):**
   - `saved_model/best_model.pkl` — Pipeline `StandardScaler -> PCA (opsional) -> SVC (RBF)` terlatih
   - `saved_model/label_encoder.pkl` — `LabelEncoder` 7 kelas motif batik
   - `saved_model/feature_config.json` — Konfigurasi fitur & metrik uji
