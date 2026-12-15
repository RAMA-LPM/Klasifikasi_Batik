"""Entry point utama untuk menjalankan pipeline klasifikasi motif batik secara lokal."""

from __future__ import annotations

import argparse
import json
import time
from typing import Optional

from src.config import (
    PipelineConfig,
    cetak_ringkasan_lingkungan,
    kumpulkan_versi_pustaka,
    siapkan_lingkungan,
)
from src.data_download import siapkan_dataset_lokal
from src.data_prep import jalankan_persiapan_data
from src.evaluate import jalankan_evaluasi_akhir
from src.features_pipeline import jalankan_ekstraksi_fitur
from src.train_svm import jalankan_pelatihan_svm


def cetak_daftar_artefak(cfg: PipelineConfig, catatan_waktu: dict, total_detik: float) -> None:
    """Menampilkan daftar berkas artefak yang dihasilkan beserta ringkasan waktu eksekusi."""
    print("\nDaftar berkas artefak yang dihasilkan:")
    for nama_sub, sub_path in [
        ("results", cfg.results_dir),
        ("figures", cfg.figures_dir),
        ("features", cfg.features_dir),
        ("models", cfg.models_dir),
    ]:
        assert sub_path is not None
        files_sub = sorted([p for p in sub_path.iterdir() if p.is_file() and p.name != ".gitkeep"])
        print(f"\n[{nama_sub}/] ({len(files_sub)} berkas)")
        for f_item in files_sub:
            ukuran_kb = f_item.stat().st_size / 1024.0
            print(f"  - {f_item.name:42s} ({ukuran_kb:8.1f} KB)")

    print("\nRingkasan waktu eksekusi aktual terukur:")
    for tahap, dt in catatan_waktu.items():
        print(f"  - {tahap:20s}: {dt:7.2f} detik")
    print(f"  - TOTAL TERUKUR       : {total_detik:7.2f} detik ({total_detik / 60.0:.2f} menit)")

    versi = kumpulkan_versi_pustaka()
    print("\nVersi pustaka yang digunakan:", json.dumps(versi, ensure_ascii=False))

    if cfg.results_dir is not None:
        timing_path = cfg.results_dir / "timing_summary.json"
        payload = {
            "mode": cfg.experiment_mode,
            "timings_seconds": catatan_waktu,
            "total_seconds": float(total_detik),
            "library_versions": versi,
        }
        timing_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline lokal klasifikasi motif batik (GLCM + HOG + SVM)."
    )
    parser.add_argument(
        "--stage",
        choices=["all", "download", "prep", "features", "train", "eval"],
        default="all",
        help="Tahap yang ingin dijalankan (bawaan: all).",
    )
    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="full",
        help="Mode eksperimen: 'pilot' (uji cepat) atau 'full' (hasil akhir).",
    )
    parser.add_argument("--skip-download", action="store_true", help="Lewati tahap unduh dataset.")
    parser.add_argument("--force-download", action="store_true", help="Paksa unduh & ekstrak ulang dataset.")
    parser.add_argument("--recompute-features", action="store_true", help="Hitung ulang fitur meski cache valid.")
    parser.add_argument("--show", action="store_true", help="Tampilkan grafik di jendela matplotlib.")
    args = parser.parse_args(argv)

    cfg = PipelineConfig(experiment_mode=args.mode, show_plots=args.show)
    n_cores = siapkan_lingkungan(cfg)
    cetak_ringkasan_lingkungan(cfg, n_cores)

    t_mulai = time.perf_counter()
    catatan_waktu: dict[str, float] = {}

    if args.stage in {"all", "download"} and not args.skip_download:
        catatan_waktu["05_unduh_dataset"] = siapkan_dataset_lokal(
            cfg, force_redownload=args.force_download
        )

    if args.stage in {"all", "prep"}:
        prep_meta = jalankan_persiapan_data(cfg)
        catatan_waktu["09_dedup"] = float(prep_meta["audit_stats"]["durasi_dedup"])

    if args.stage in {"all", "features"}:
        feat_time = jalankan_ekstraksi_fitur(cfg, paksa_hitung_ulang=args.recompute_features)
        catatan_waktu.update(feat_time)

    if args.stage in {"all", "train"}:
        train_info = jalankan_pelatihan_svm(cfg)
        catatan_waktu["16_latih_svm"] = float(train_info["durasi_latih_svm"])

    if args.stage in {"all", "eval"}:
        eval_info = jalankan_evaluasi_akhir(cfg)
        catatan_waktu["17_refit_final"] = float(eval_info["17_refit_final"])

    total_detik = time.perf_counter() - t_mulai
    cetak_daftar_artefak(cfg, catatan_waktu, total_detik)


if __name__ == "__main__":
    main()
