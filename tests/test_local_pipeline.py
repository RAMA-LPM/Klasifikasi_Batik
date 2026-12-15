"""Pengujian mandiri end-to-end pipeline lokal menggunakan citra sintetis 7 kelas."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import batik_features as bf
from src.config import PipelineConfig, siapkan_lingkungan
from src.data_prep import jalankan_persiapan_data
from src.evaluate import jalankan_evaluasi_akhir
from src.features_pipeline import jalankan_ekstraksi_fitur
from src.predict import muat_bundle, prediksi_satu_gambar
from src.train_svm import jalankan_pelatihan_svm

KELAS_BATIK = [
    "Insang",
    "Kawung",
    "Mega Mendung",
    "Parang",
    "Sidoluhur",
    "Truntum",
    "Tumpal",
]


def _buat_citra_sintetis(rng: np.random.Generator, class_idx: int, variant_idx: int) -> Image.Image:
    """Membuat citra berpola berbeda jauh antar kelas agar dHash antar kelas tidak bertabrakan."""
    h, w = 160, 180
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    shift = variant_idx * 17.0
    if class_idx == 0:
        dasar = 128 + 90 * np.sin(0.25 * (xx + shift))
    elif class_idx == 1:
        dasar = 128 + 90 * np.sin(0.25 * (yy + shift))
    elif class_idx == 2:
        dasar = 128 + 90 * np.sin(0.22 * (xx + yy + shift))
    elif class_idx == 3:
        dasar = 128 + 90 * np.sin(0.22 * (xx - yy + shift))
    elif class_idx == 4:
        r = np.hypot(xx - (w / 2 + (variant_idx % 5) * 4), yy - h / 2)
        dasar = 128 + 90 * np.sin(0.3 * r)
    elif class_idx == 5:
        dasar = 128 + 90 * (np.sin(0.3 * (xx + shift)) * np.cos(0.3 * (yy + shift)))
    else:
        dasar = np.where(((xx // (12 + variant_idx % 4)) + (yy // 14)) % 2 == 0, 220.0, 35.0)

    dasar = dasar + rng.normal(0, 12, size=(h, w))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip(dasar, 0, 255)
    rgb[:, :, 1] = np.clip(dasar * 0.8 + class_idx * 10, 0, 255)
    rgb[:, :, 2] = np.clip(255 - dasar * 0.6, 0, 255)
    return Image.fromarray(rgb, mode="RGB")


def buat_dataset_sintetis(raw_dir: Path, n_per_class: int = 12, seed: int = 42) -> Path:
    """Menulis dataset sintetis 7 kelas lengkap dengan duplikat identik & hampir-duplikat."""
    rng = np.random.default_rng(seed)
    batikimages_dir = raw_dir / "batikimages"
    contoh_uji = None

    for c_idx, nama_kelas in enumerate(KELAS_BATIK):
        cls_dir = batikimages_dir / nama_kelas
        cls_dir.mkdir(parents=True, exist_ok=True)
        for v_idx in range(n_per_class):
            img = _buat_citra_sintetis(rng, c_idx, v_idx)
            out_path = cls_dir / f"{nama_kelas.lower().replace(' ', '_')}_{v_idx:02d}.jpg"
            img.save(out_path, format="JPEG", quality=92)
            if c_idx == 0 and v_idx == 0:
                contoh_uji = out_path
                shutil.copy2(out_path, cls_dir / "duplikat_identik.jpg")
                img.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(
                    cls_dir / "hampir_duplikat_flip.jpg", format="JPEG", quality=92
                )
    assert contoh_uji is not None
    return contoh_uji


def uji_modul_fitur() -> None:
    rng = np.random.default_rng(42)
    citra = Image.fromarray(rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8), mode="RGB")
    rgb_kecil, gray = bf.praproses_citra(citra)
    assert rgb_kecil.shape == (bf.IMAGE_SIZE, bf.IMAGE_SIZE, 3)
    assert gray.shape == (bf.IMAGE_SIZE, bf.IMAGE_SIZE) and gray.dtype == np.uint8
    assert bf.ekstrak_fitur(gray, "GLCM").shape == (30,)
    assert bf.ekstrak_fitur(gray, "HOG").shape == (1764,)
    assert bf.ekstrak_fitur(gray, "GLCM + HOG").shape == (1794,)
    dhash = bf.hitung_dhash_varian(Image.fromarray(gray, mode="L"))
    assert dhash.shape == (8,) and dhash.dtype == np.uint64
    print("[OK] Uji modul batik_features lulus.")


def uji_pipeline_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw_dir = root / "batik_dataset"
        contoh_img = buat_dataset_sintetis(raw_dir, n_per_class=12, seed=42)

        cfg = PipelineConfig(
            project_root=root,
            experiment_mode="pilot",
            pilot_max_per_class=12,
            n_bootstrap=100,
            show_plots=False,
            raw_zip_dir=root / "dataset_zip",
            raw_data_dir=raw_dir,
            features_dir=root / "features",
            models_dir=root / "models",
            results_dir=root / "results",
            figures_dir=root / "figures",
        )
        siapkan_lingkungan(cfg)

        prep_meta = jalankan_persiapan_data(cfg)
        assert prep_meta["audit_stats"]["n_sha_dup_dibuang"] >= 1

        jalankan_ekstraksi_fitur(cfg)
        jalankan_ekstraksi_fitur(cfg)

        jalankan_pelatihan_svm(cfg)
        jalankan_evaluasi_akhir(cfg)

        harus_ada = [
            cfg.results_dir / "07_inventaris_mentah.csv",
            cfg.results_dir / "09_sensitivitas_ambang_dhash.csv",
            cfg.results_dir / "09_dataset_audit_summary.csv",
            cfg.results_dir / "10_pembagian_data_per_kelas.csv",
            cfg.results_dir / "dataset_splits.json",
            cfg.results_dir / "16_konfigurasi_model.json",
            cfg.results_dir / "17_classification_report_uji.csv",
            cfg.results_dir / "prediksi_uji_model_final.csv",
            cfg.results_dir / "21_ringkasan_kesimpulan.txt",
            cfg.features_dir / "fitur_cache.npz",
            cfg.models_dir / "batik_model_bundle.joblib",
            cfg.models_dir / "model_info.json",
            cfg.models_dir / "batik_features.py",
            cfg.figures_dir / "08_eksplorasi_distribusi_mentah.png",
            cfg.figures_dir / "11_perbandingan_praproses.png",
            cfg.figures_dir / "12_heatmap_glcm.png",
            cfg.figures_dir / "13_visualisasi_hog_per_kelas.png",
            cfg.figures_dir / "18_confusion_matrix_uji.png",
        ]
        for berkas in harus_ada:
            assert berkas.exists(), f"Artefak hilang: {berkas}"

        bundle = muat_bundle(cfg.models_dir / "batik_model_bundle.joblib")
        pred = prediksi_satu_gambar(contoh_img, bundle, k=3)
        assert len(pred["tebakan"]) == 3
        print("[OK] Uji end-to-end pipeline lokal lulus sepenuhnya.")


if __name__ == "__main__":
    uji_modul_fitur()
    uji_pipeline_end_to_end()
