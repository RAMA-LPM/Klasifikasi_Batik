"""Penyetelan hyperparameter SVM pada data latih, pemeriksaan validasi, dan pembekuan konfigurasi."""

from __future__ import annotations

import argparse
import json
import time
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import PipelineConfig, siapkan_lingkungan
from src.svm_utils import (
    buat_pencarian_svm,
    serialisasi_params,
    tentukan_n_splits_cv,
)


def jalankan_pelatihan_svm(cfg: PipelineConfig) -> dict:
    """Menjalankan GridSearchCV pada partisi latih, mengevaluasi validasi, dan membekukan konfigurasi."""
    assert cfg.features_dir is not None and cfg.results_dir is not None

    cache_path = cfg.features_dir / "fitur_cache.npz"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cache fitur tidak ditemukan di {cache_path}. Jalankan tahap 'features' terlebih dahulu."
        )

    with np.load(cache_path, allow_pickle=False) as npz:
        X_glcm = npz["X_glcm"].astype(np.float64)
        X_hog = npz["X_hog"].astype(np.float64)
        y = npz["y"].astype(np.int64)
        groups = npz["groups"].astype(np.int64)
        latih_idx = npz["latih_idx"].astype(np.int64)
        val_idx = npz["val_idx"].astype(np.int64)

    prep_meta_path = cfg.results_dir / "prep_metadata.json"
    mode_aktif = cfg.experiment_mode
    if prep_meta_path.exists():
        prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))
        mode_aktif = prep_meta.get("experiment_mode", cfg.experiment_mode)

    X_fitur = np.hstack([X_glcm, X_hog]).astype(np.float64)

    t0_latih = time.perf_counter()
    X_latih = X_fitur[latih_idx]
    y_latih = y[latih_idx]
    groups_latih = groups[latih_idx]
    X_val = X_fitur[val_idx]
    y_val = y[val_idx]

    n_splits_cv_aktif = tentukan_n_splits_cv(y_latih, groups_latih, target_folds=cfg.cv_folds)
    gs = buat_pencarian_svm(
        X_latih.shape[1],
        n_splits_cv=n_splits_cv_aktif,
        mode=mode_aktif,
        random_state=cfg.random_state,
    )
    gs.fit(X_latih, y_latih, groups=groups_latih)

    best_idx = int(gs.best_index_)
    best_params = gs.best_params_
    cv_mean = float(gs.cv_results_["mean_test_score"][best_idx])
    cv_std = float(gs.cv_results_["std_test_score"][best_idx])
    model_latih = gs.best_estimator_

    pred_val = model_latih.predict(X_val)
    val_acc = float(accuracy_score(y_val, pred_val))
    val_prec = float(precision_score(y_val, pred_val, average="macro", zero_division=0))
    val_rec = float(recall_score(y_val, pred_val, average="macro", zero_division=0))
    val_f1 = float(f1_score(y_val, pred_val, average="macro", zero_division=0))

    selisih_cv_val = cv_mean - val_f1
    peringatan_validasi = bool(selisih_cv_val > 0.05)
    durasi_latih = time.perf_counter() - t0_latih

    print("=" * 65)
    print(f"MODEL SVM ({cfg.fitur_final}) - HASIL PENYETELAN DAN VALIDASI")
    print("=" * 65)
    print(f"Parameter terbaik : {serialisasi_params(best_params)}")
    print(f"CV Macro F1       : {cv_mean:.4f} ± {cv_std:.4f} ({n_splits_cv_aktif}-fold, data latih)")
    print(f"Validasi Macro F1 : {val_f1:.4f} (Accuracy = {val_acc:.4f}, Precision = {val_prec:.4f}, Recall = {val_rec:.4f})")
    print(f"Waktu penyetelan  : {durasi_latih:.1f} detik")
    if peringatan_validasi:
        print(
            f"[PERINGATAN] Macro F1 validasi ({val_f1:.4f}) lebih rendah {selisih_cv_val:.4f} (> 0.05) "
            f"dari rata-rata CV ({cv_mean:.4f}) - indikasi varians tinggi atau pergeseran distribusi; konfigurasi tetap dibekukan."
        )

    df_cv = pd.DataFrame(gs.cv_results_)
    df_cv["params_teks"] = [json.dumps(serialisasi_params(p), ensure_ascii=False) for p in df_cv["params"]]
    df_top = (
        df_cv.sort_values("rank_test_score")[["rank_test_score", "mean_test_score", "std_test_score", "params_teks"]]
        .head(5)
        .rename(
            columns={
                "rank_test_score": "peringkat",
                "mean_test_score": "cv_macro_f1_mean",
                "std_test_score": "cv_macro_f1_std",
            }
        )
        .reset_index(drop=True)
    )
    df_top.to_csv(cfg.results_dir / "16_konfigurasi_teratas_cv.csv", index=False)
    print("\nLima konfigurasi teratas (CV):")
    print(df_top.to_string(index=False))

    konfigurasi_model_info = {
        "fitur": cfg.fitur_final,
        "algoritma": cfg.algo_final,
        "experiment_mode": mode_aktif,
        "n_splits_cv": int(n_splits_cv_aktif),
        "best_params": serialisasi_params(best_params),
        "cv_macro_f1_mean": cv_mean,
        "cv_macro_f1_std": cv_std,
        "val_accuracy": val_acc,
        "val_precision": val_prec,
        "val_recall": val_rec,
        "val_macro_f1": val_f1,
        "peringatan_validasi": peringatan_validasi,
        "durasi_latih_svm": float(durasi_latih),
    }
    out_json = cfg.results_dir / "16_konfigurasi_model.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(konfigurasi_model_info, f, indent=2, ensure_ascii=False)
    print(f"Konfigurasi dibekukan dan disimpan ke {out_json}.")
    return konfigurasi_model_info


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Penyetelan hyperparameter SVM pada data latih.")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    args = parser.parse_args(argv)

    cfg = PipelineConfig(experiment_mode=args.mode)
    siapkan_lingkungan(cfg)
    jalankan_pelatihan_svm(cfg)


if __name__ == "__main__":
    main()
