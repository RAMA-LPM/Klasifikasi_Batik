"""Praproses citra, ekstraksi fitur GLCM + HOG, visualisasi, dan penyimpanan cache fitur."""

from __future__ import annotations

import argparse
import json
import time
from typing import Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from skimage.feature import graycomatrix, hog as skimage_hog

from src import batik_features as bf
from src.config import PipelineConfig, siapkan_lingkungan


def _ambil_gray_dari_path(path_str: str, ukuran: int) -> np.ndarray:
    return bf.praproses_citra(path_str, ukuran=ukuran)[1]


def _simpan_atau_tampil(fig: plt.Figure, out_path, show_plots: bool) -> None:
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def jalankan_ekstraksi_fitur(cfg: PipelineConfig, paksa_hitung_ulang: bool = False) -> dict:
    """Menjalankan praproses, ekstraksi GLCM & HOG, visualisasi, dan penyimpanan fitur_cache.npz."""
    assert cfg.results_dir is not None and cfg.features_dir is not None and cfg.figures_dir is not None

    clean_csv = cfg.results_dir / "dataset_clean.csv"
    prep_meta_path = cfg.results_dir / "prep_metadata.json"
    if not clean_csv.exists() or not prep_meta_path.exists():
        raise FileNotFoundError(
            "Berkas hasil persiapan data belum ditemukan. Jalankan tahap 'prep' terlebih dahulu."
        )

    df_clean = pd.read_csv(clean_csv)
    prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))
    classes = prep_meta["classes"]
    cache_signature = prep_meta["cache_signature"]

    y = df_clean["y"].to_numpy(dtype=np.int64)
    groups = df_clean["group_id"].to_numpy(dtype=np.int64)
    latih_idx = np.flatnonzero(df_clean["split"].to_numpy() == "latih")
    val_idx = np.flatnonzero(df_clean["split"].to_numpy() == "validasi")
    uji_idx = np.flatnonzero(df_clean["split"].to_numpy() == "uji")

    cache_path = cfg.features_dir / "fitur_cache.npz"
    cache_valid = False
    cache_data = None
    if cache_path.exists() and not paksa_hitung_ulang:
        try:
            with np.load(cache_path, allow_pickle=False) as npz_tmp:
                sig_tersimpan = str(npz_tmp["signature"].item()) if "signature" in npz_tmp else ""
                if sig_tersimpan == cache_signature:
                    cache_valid = True
                    cache_data = {k: npz_tmp[k] for k in npz_tmp.files}
                    print(f"Cache fitur ditemukan dan signature COCOK ({cache_signature[:12]}...).")
                else:
                    print("Cache fitur ditemukan, namun signature berubah; fitur akan diekstrak ulang.")
        except Exception as exc:
            print(f"[PERINGATAN] Gagal membaca cache fitur ({exc}); fitur akan diekstrak ulang.")

    # 1. Praproses citra
    t0_prep = time.perf_counter()
    gray_list = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(_ambil_gray_dari_path)(p, cfg.image_size) for p in df_clean["filepath"]
    )
    X_gray = np.stack(gray_list, axis=0).astype(np.uint8)
    durasi_prep = time.perf_counter() - t0_prep

    assert X_gray.shape == (len(df_clean), cfg.image_size, cfg.image_size), (
        f"Bentuk X_gray tidak sesuai: {X_gray.shape}"
    )
    assert X_gray.dtype == np.uint8
    print(f"Praproses selesai untuk {len(X_gray)} citra dalam {durasi_prep:.2f} detik.")
    print(f"Bentuk X_gray: {X_gray.shape}, rentang intensitas: [{int(X_gray.min())}, {int(X_gray.max())}]")

    # Visualisasi perbandingan praproses 4 kelas
    kelas_sampel = classes[:4]
    fig, axes = plt.subplots(len(kelas_sampel), 3, figsize=(9, 2.7 * len(kelas_sampel)))
    for r, lbl in enumerate(kelas_sampel):
        idx_contoh = int(df_clean.index[df_clean["label"] == lbl][0])
        rgb_asli = bf.baca_citra_rgb(df_clean.loc[idx_contoh, "filepath"])
        rgb_crop = bf.crop_persegi_tengah(rgb_asli)
        gray_akhir = X_gray[idx_contoh]

        axes[r, 0].imshow(rgb_asli)
        axes[r, 0].set_title(f"{lbl} - Asli ({rgb_asli.shape[1]}x{rgb_asli.shape[0]})", fontsize=9)
        axes[r, 1].imshow(rgb_crop)
        axes[r, 1].set_title(f"Crop Persegi ({rgb_crop.shape[1]}x{rgb_crop.shape[0]})", fontsize=9)
        axes[r, 2].imshow(gray_akhir, cmap="gray")
        axes[r, 2].set_title(f"Grayscale {cfg.image_size}x{cfg.image_size}", fontsize=9)
        for c in range(3):
            axes[r, c].axis("off")

    plt.suptitle("Tahapan Praproses Citra Batik (4 Kelas)", fontsize=12, y=1.01)
    plt.tight_layout()
    _simpan_atau_tampil(fig, cfg.figures_dir / "11_perbandingan_praproses.png", cfg.show_plots)

    # 2. Visualisasi & Ekstraksi GLCM
    kelas_glcm_vis = classes[:3]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    langkah_q = max(1, 256 // cfg.glcm_levels)
    for c, lbl in enumerate(kelas_glcm_vis):
        idx_contoh = int(df_clean.index[df_clean["label"] == lbl][0])
        gray_c = X_gray[idx_contoh]
        q_c = np.clip(gray_c // langkah_q, 0, cfg.glcm_levels - 1).astype(np.uint8)
        mat_c = graycomatrix(
            q_c,
            distances=[1],
            angles=[0.0],
            levels=cfg.glcm_levels,
            symmetric=True,
            normed=True,
        )[:, :, 0, 0]

        axes[0, c].imshow(gray_c, cmap="gray")
        axes[0, c].set_title(f"{lbl} (Grayscale)", fontsize=10)
        axes[0, c].axis("off")

        im = axes[1, c].imshow(np.log1p(mat_c * 1000.0), cmap="magma", origin="lower")
        axes[1, c].set_title("GLCM log(1+1000*P) d=1, 0°", fontsize=9)
        axes[1, c].set_xlabel("Level Keabuan j")
        axes[1, c].set_ylabel("Level Keabuan i")
        fig.colorbar(im, ax=axes[1, c], fraction=0.046, pad=0.04)

    plt.suptitle("Perbandingan Matriks GLCM (32 Level, d=1, 0°) pada 3 Kelas Motif", fontsize=12, y=1.01)
    plt.tight_layout()
    _simpan_atau_tampil(fig, cfg.figures_dir / "12_heatmap_glcm.png", cfg.show_plots)

    t0_glcm = time.perf_counter()
    if cache_valid and cache_data is not None and "X_glcm" in cache_data:
        X_glcm = cache_data["X_glcm"].astype(np.float64)
        total_nan_glcm = 0
        print("X_glcm dimuat dari cache valid.")
    else:
        hasil_glcm = joblib.Parallel(n_jobs=-1)(
            joblib.delayed(bf.fitur_glcm)(g, return_nan_count=True) for g in X_gray
        )
        X_glcm = np.vstack([h[0] for h in hasil_glcm]).astype(np.float64)
        total_nan_glcm = int(sum(h[1] for h in hasil_glcm))
    durasi_glcm = time.perf_counter() - t0_glcm

    assert X_glcm.shape == (len(df_clean), 30), f"Bentuk X_glcm salah: {X_glcm.shape}"
    assert np.isfinite(X_glcm).all(), "Terdapat nilai tidak berhingga pada X_glcm!"
    print(f"Ekstraksi GLCM selesai dalam {durasi_glcm:.2f} detik | Bentuk: {X_glcm.shape} | Koreksi NaN/Inf: {total_nan_glcm}")

    nama_glcm = bf.nama_fitur_glcm()
    df_glcm_vis = pd.DataFrame(X_glcm, columns=nama_glcm)
    df_glcm_vis["label"] = df_clean["label"].values
    fitur_pilihan = ["contrast_d1_mean", "homogeneity_d1_mean", "energy_d1_mean"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col in zip(axes, fitur_pilihan):
        sns.boxplot(data=df_glcm_vis, x="label", y=col, ax=ax, hue="label", palette="Set2", legend=False)
        ax.set_title(col)
        ax.set_xlabel("Kelas Motif")
        ax.tick_params(axis="x", rotation=30)

    plt.suptitle("Sebaran 3 Fitur GLCM Pilihan per Kelas", fontsize=12, y=1.02)
    plt.tight_layout()
    _simpan_atau_tampil(fig, cfg.figures_dir / "12_boxplot_fitur_glcm.png", cfg.show_plots)

    # 3. Visualisasi & Ekstraksi HOG
    fig, axes = plt.subplots(2, len(classes), figsize=(2.4 * len(classes), 5.0))
    for c, lbl in enumerate(classes):
        idx_contoh = int(df_clean.index[df_clean["label"] == lbl][0])
        gray_c = X_gray[idx_contoh]
        _, hog_img = skimage_hog(
            gray_c,
            orientations=cfg.hog_orientations,
            pixels_per_cell=cfg.hog_pixels_per_cell,
            cells_per_block=cfg.hog_cells_per_block,
            block_norm=cfg.hog_block_norm,
            transform_sqrt=cfg.hog_transform_sqrt,
            visualize=True,
            feature_vector=True,
        )
        axes[0, c].imshow(gray_c, cmap="gray")
        axes[0, c].set_title(lbl, fontsize=9)
        axes[0, c].axis("off")

        axes[1, c].imshow(hog_img, cmap="inferno")
        axes[1, c].set_title("Visualisasi HOG", fontsize=8)
        axes[1, c].axis("off")

    plt.suptitle("Representasi HOG (Sel 16x16, Blok 2x2) untuk 7 Kelas Motif", fontsize=12, y=1.02)
    plt.tight_layout()
    _simpan_atau_tampil(fig, cfg.figures_dir / "13_visualisasi_hog_per_kelas.png", cfg.show_plots)

    t0_hog = time.perf_counter()
    if cache_valid and cache_data is not None and "X_hog" in cache_data:
        X_hog = cache_data["X_hog"].astype(np.float64)
        print("X_hog dimuat dari cache valid.")
    else:
        X_hog = np.vstack(
            joblib.Parallel(n_jobs=-1)(joblib.delayed(bf.fitur_hog)(g) for g in X_gray)
        ).astype(np.float64)
    durasi_hog = time.perf_counter() - t0_hog

    assert X_hog.shape == (len(df_clean), 1764), f"Bentuk X_hog salah: {X_hog.shape}"
    assert np.isfinite(X_hog).all(), "Terdapat nilai tidak berhingga pada X_hog!"
    print(f"Ekstraksi HOG selesai dalam {durasi_hog:.2f} detik | Bentuk: {X_hog.shape}")

    # 4. Penggabungan & penyimpanan cache fitur
    X_comb = np.hstack([X_glcm, X_hog]).astype(np.float64)
    assert X_comb.shape == (len(df_clean), 1794), f"Bentuk X_comb salah: {X_comb.shape}"
    assert np.isfinite(X_comb).all()

    if not cache_valid:
        np.savez_compressed(
            cache_path,
            X_glcm=X_glcm,
            X_hog=X_hog,
            y=y,
            groups=groups,
            classes=np.array(classes),
            latih_idx=latih_idx,
            val_idx=val_idx,
            uji_idx=uji_idx,
            signature=np.array(cache_signature),
        )
        print(f"Cache fitur disimpan ke {cache_path} ({cache_path.stat().st_size / (1024**2):.2f} MB).")
    else:
        print(f"Cache fitur terverifikasi di {cache_path} ({cache_path.stat().st_size / (1024**2):.2f} MB).")

    print(f"Fitur model ({cfg.fitur_final}): bentuk X_fitur = {X_comb.shape} (GLCM {X_glcm.shape[1]} + HOG {X_hog.shape[1]})")

    timing = {
        "11_praproses": float(durasi_prep),
        "12_glcm": float(durasi_glcm),
        "13_hog": float(durasi_hog),
    }
    with open(cfg.results_dir / "features_timing.json", "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    return timing


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Praproses & ekstraksi fitur GLCM + HOG.")
    parser.add_argument("--recompute", action="store_true", help="Paksa hitung ulang fitur meski cache valid.")
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela grafik.")
    args = parser.parse_args(argv)

    cfg = PipelineConfig(show_plots=args.show)
    siapkan_lingkungan(cfg)
    jalankan_ekstraksi_fitur(cfg, paksa_hitung_ulang=args.recompute)


if __name__ == "__main__":
    main()
