"""Refit model final, evaluasi tunggal data uji, analisis kesalahan, simpan bundle, dan ringkasan."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src import batik_features as bf
from src.config import PipelineConfig, kumpulkan_versi_pustaka, siapkan_lingkungan
from src.predict import prediksi_satu_gambar
from src.svm_utils import bangun_pipeline_dari_params, deserialisasi_params, serialisasi_params


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrik: Callable[[np.ndarray, np.ndarray], float],
    n: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n_data = len(y_true)
    nilai = []
    for _ in range(n):
        b = rng.integers(0, n_data, n_data)
        nilai.append(metrik(y_true[b], y_pred[b]))
    return tuple(float(x) for x in np.percentile(nilai, [2.5, 97.5]))


def _simpan_atau_tampil(fig: plt.Figure, out_path: Path, show_plots: bool) -> None:
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def jalankan_evaluasi_akhir(cfg: PipelineConfig) -> dict:
    """Melatih ulang model pada latih+val, menguji sekali pada data uji, analisis kesalahan, dan simpan bundle."""
    assert (
        cfg.features_dir is not None
        and cfg.results_dir is not None
        and cfg.figures_dir is not None
        and cfg.models_dir is not None
    )

    cache_path = cfg.features_dir / "fitur_cache.npz"
    konfig_path = cfg.results_dir / "16_konfigurasi_model.json"
    clean_csv = cfg.results_dir / "dataset_clean.csv"
    prep_meta_path = cfg.results_dir / "prep_metadata.json"

    for p in (cache_path, konfig_path, clean_csv, prep_meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Berkas prasyarat tidak ditemukan: {p}")

    with np.load(cache_path, allow_pickle=False) as npz:
        X_glcm = npz["X_glcm"].astype(np.float64)
        X_hog = npz["X_hog"].astype(np.float64)
        y = npz["y"].astype(np.int64)
        latih_idx = npz["latih_idx"].astype(np.int64)
        val_idx = npz["val_idx"].astype(np.int64)
        uji_idx = npz["uji_idx"].astype(np.int64)
        classes = [str(c) for c in npz["classes"].tolist()]

    df_clean = pd.read_csv(clean_csv)
    prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))
    konfig = json.loads(konfig_path.read_text(encoding="utf-8"))
    audit_stats = prep_meta["audit_stats"]

    X_fitur = np.hstack([X_glcm, X_hog]).astype(np.float64)
    latih_val_idx = np.sort(np.concatenate([latih_idx, val_idx]))
    X_latih_val = X_fitur[latih_val_idx]
    y_latih_val = y[latih_val_idx]
    X_uji = X_fitur[uji_idx]
    y_uji = y[uji_idx]

    best_params = deserialisasi_params(konfig["best_params"], random_state=cfg.random_state)
    model_final = bangun_pipeline_dari_params(best_params, probability=True, random_state=cfg.random_state)

    t0_refit = time.perf_counter()
    model_final.fit(X_latih_val, y_latih_val)
    durasi_refit = time.perf_counter() - t0_refit

    # Evaluasi tunggal pada data uji
    assert hasattr(model_final, "predict_proba"), "Model final harus mendukung predict_proba!"
    y_uji_prob = model_final.predict_proba(X_uji)
    y_uji_pred = np.argmax(y_uji_prob, axis=1)

    uji_acc = float(accuracy_score(y_uji, y_uji_pred))
    uji_prec = float(precision_score(y_uji, y_uji_pred, average="macro", zero_division=0))
    uji_rec = float(recall_score(y_uji, y_uji_pred, average="macro", zero_division=0))
    uji_f1 = float(f1_score(y_uji, y_uji_pred, average="macro", zero_division=0))

    uji_acc_ci = bootstrap_ci(y_uji, y_uji_pred, accuracy_score, n=cfg.n_bootstrap, seed=cfg.random_state)
    uji_f1_ci = bootstrap_ci(
        y_uji,
        y_uji_pred,
        lambda yt, yp: float(f1_score(yt, yp, average="macro", zero_division=0)),
        n=cfg.n_bootstrap,
        seed=cfg.random_state,
    )

    print("=" * 65)
    print(f"HASIL EVALUASI TUNGGAL PADA DATA UJI ({cfg.fitur_final} | {cfg.algo_final})")
    print("=" * 65)
    print(f"Accuracy        : {uji_acc:.4f} (95% Bootstrap CI: [{uji_acc_ci[0]:.4f}, {uji_acc_ci[1]:.4f}])")
    print(f"Macro Precision : {uji_prec:.4f}")
    print(f"Macro Recall    : {uji_rec:.4f}")
    print(f"Macro F1-score  : {uji_f1:.4f} (95% Bootstrap CI: [{uji_f1_ci[0]:.4f}, {uji_f1_ci[1]:.4f}])")
    print("\nClassification Report per Kelas (4 desimal):")
    print(
        classification_report(
            y_uji,
            y_uji_pred,
            labels=np.arange(len(classes)),
            target_names=classes,
            digits=4,
            zero_division=0,
        )
    )

    report_dict = classification_report(
        y_uji,
        y_uji_pred,
        labels=np.arange(len(classes)),
        target_names=classes,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    df_report_uji = pd.DataFrame(report_dict).T
    df_report_uji.to_csv(cfg.results_dir / "17_classification_report_uji.csv")

    df_pred_uji = pd.DataFrame(
        {
            "idx": uji_idx,
            "relpath": df_clean.loc[uji_idx, "relpath"].values,
            "label_asli": [classes[i] for i in y_uji],
            "prediksi": [classes[i] for i in y_uji_pred],
            "skor_teratas": np.max(y_uji_prob, axis=1),
            "benar": (y_uji == y_uji_pred),
        }
    )
    df_pred_uji.to_csv(cfg.results_dir / "prediksi_uji_model_final.csv", index=False)

    # Analisis kesalahan & visualisasi
    cm = confusion_matrix(y_uji, y_uji_pred, labels=np.arange(len(classes)))
    cm_norm = np.divide(
        cm.astype(np.float64),
        cm.sum(axis=1, keepdims=True),
        out=np.zeros_like(cm, dtype=np.float64),
        where=cm.sum(axis=1, keepdims=True) != 0,
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axes[0])
    axes[0].set_title("Confusion Matrix Data Uji (Jumlah)")
    axes[0].set_xlabel("Prediksi")
    axes[0].set_ylabel("Label Asli")
    axes[0].tick_params(axis="x", rotation=30)

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        xticklabels=classes,
        yticklabels=classes,
        vmin=0,
        vmax=1,
        ax=axes[1],
    )
    axes[1].set_title("Confusion Matrix Data Uji (Ternormalisasi per Baris)")
    axes[1].set_xlabel("Prediksi")
    axes[1].set_ylabel("Label Asli")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    _simpan_atau_tampil(fig, cfg.figures_dir / "18_confusion_matrix_uji.png", cfg.show_plots)

    pasangan_salah = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pasangan_salah.append(
                    {
                        "label_asli": classes[i],
                        "prediksi": classes[j],
                        "jumlah": int(cm[i, j]),
                        "proporsi_kelas_asli": float(cm_norm[i, j]),
                    }
                )
    if pasangan_salah:
        df_salah_pair = (
            pd.DataFrame(pasangan_salah)
            .sort_values(["jumlah", "proporsi_kelas_asli"], ascending=False)
            .head(10)
            .reset_index(drop=True)
        )
    else:
        df_salah_pair = pd.DataFrame(columns=["label_asli", "prediksi", "jumlah", "proporsi_kelas_asli"])
    df_salah_pair.to_csv(cfg.results_dir / "18_pasangan_salah_tersering.csv", index=False)

    df_kelas_metrik = pd.DataFrame(
        {
            "kelas": classes,
            "precision": [float(report_dict[c]["precision"]) for c in classes],
            "recall": [float(report_dict[c]["recall"]) for c in classes],
            "support": [int(report_dict[c]["support"]) for c in classes],
        }
    )
    df_melt = df_kelas_metrik.melt(
        id_vars=["kelas", "support"],
        value_vars=["precision", "recall"],
        var_name="metrik",
        value_name="nilai",
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(data=df_melt, x="kelas", y="nilai", hue="metrik", palette=["#2b6cb0", "#ed8936"], ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Precision dan Recall per Kelas pada Data Uji")
    ax.set_xlabel("Kelas Motif")
    ax.set_ylabel("Skor")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    _simpan_atau_tampil(fig, cfg.figures_dir / "18_precision_recall_per_kelas.png", cfg.show_plots)

    salah_df = df_pred_uji[~df_pred_uji["benar"]].sort_values("skor_teratas", ascending=False).head(12)
    if len(salah_df) > 0:
        n_err = len(salah_df)
        n_cols = min(4, n_err)
        n_rows = int(np.ceil(n_err / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 2.8 * n_rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax in axes_flat:
            ax.axis("off")
        for k_err, (_, row_err) in enumerate(salah_df.iterrows()):
            ax = axes_flat[k_err]
            img_err = bf.baca_citra_rgb(df_clean.loc[int(row_err["idx"]), "filepath"])
            ax.imshow(img_err)
            ax.set_title(
                f"{row_err['label_asli']} -> {row_err['prediksi']}\n(skor={row_err['skor_teratas']:.2f})",
                fontsize=8.5,
            )
        plt.suptitle("Contoh Gambar Salah Klasifikasi pada Data Uji (Hingga 12 Sampel)", fontsize=12, y=1.02)
        plt.tight_layout()
        _simpan_atau_tampil(fig, cfg.figures_dir / "18_contoh_salah_klasifikasi.png", cfg.show_plots)

    # Penyimpanan bundle model & verifikasi muat ulang
    bundle_path = cfg.models_dir / "batik_model_bundle.joblib"
    model_info_path = cfg.models_dir / "model_info.json"
    features_copy_path = cfg.models_dir / "batik_features.py"
    src_features_path = Path(__file__).resolve().parent / "batik_features.py"

    feature_config_meta = {
        "feature_version": bf.FEATURE_VERSION,
        "image_size": cfg.image_size,
        "glcm_levels": cfg.glcm_levels,
        "glcm_distances": cfg.glcm_distances,
        "glcm_angles_deg": cfg.glcm_angles_deg,
        "glcm_properties": cfg.glcm_properties,
        "hog_orientations": cfg.hog_orientations,
        "hog_pixels_per_cell": list(cfg.hog_pixels_per_cell),
        "hog_cells_per_block": list(cfg.hog_cells_per_block),
        "hog_block_norm": cfg.hog_block_norm,
        "hog_transform_sqrt": cfg.hog_transform_sqrt,
    }
    library_versions_meta = kumpulkan_versi_pustaka()
    test_metrics_meta = {
        "accuracy": uji_acc,
        "macro_precision": uji_prec,
        "macro_recall": uji_rec,
        "macro_f1": uji_f1,
        "accuracy_ci_95": list(uji_acc_ci),
        "macro_f1_ci_95": list(uji_f1_ci),
    }

    model_bundle_payload = {
        "model": model_final,
        "class_names": classes,
        "feature_type": cfg.fitur_final,
        "algorithm": cfg.algo_final,
        "best_params": serialisasi_params(best_params),
        "feature_config": feature_config_meta,
        "FEATURE_VERSION": bf.FEATURE_VERSION,
        "test_metrics": test_metrics_meta,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_mode": konfig.get("experiment_mode", cfg.experiment_mode),
        "library_versions": library_versions_meta,
    }

    joblib.dump(model_bundle_payload, bundle_path)
    model_info_json = {k: v for k, v in model_bundle_payload.items() if k != "model"}
    with open(model_info_path, "w", encoding="utf-8") as f:
        json.dump(model_info_json, f, indent=2, ensure_ascii=False)
    shutil.copy2(src_features_path, features_copy_path)

    print(f"\nBundle tersimpan : {bundle_path} ({bundle_path.stat().st_size / (1024**2):.2f} MB)")
    print(f"Metadata JSON    : {model_info_path} ({model_info_path.stat().st_size / 1024:.2f} KB)")
    print(f"Modul fitur      : {features_copy_path}")

    # Verifikasi muat ulang bundle dari disk
    bundle_disk = joblib.load(bundle_path)
    idx_verif = int(uji_idx[0])
    path_verif = df_clean.loc[idx_verif, "filepath"]
    hasil_disk = prediksi_satu_gambar(path_verif, bundle_disk, k=3)

    _, gray_verif_mem = bf.praproses_citra(path_verif, ukuran=cfg.image_size)
    X_verif_mem = bf.ekstrak_fitur(gray_verif_mem, cfg.fitur_final).reshape(1, -1)
    prob_mem = model_final.predict_proba(X_verif_mem)[0]
    label_mem = classes[int(np.argmax(prob_mem))]

    assert hasil_disk["tebakan"][0][0] == label_mem, (
        f"Ketidakcocokan bundle vs memori: {hasil_disk['tebakan'][0][0]} != {label_mem}"
    )
    print("Verifikasi reload bundle LULUS!")
    print(f"  Gambar uji : {df_clean.loc[idx_verif, 'relpath']} (asli: {df_clean.loc[idx_verif, 'label']})")
    print(f"  Prediksi   : {hasil_disk['tebakan'][0][0]} ({hasil_disk['tebakan'][0][1]:.4f})")

    # Kesimpulan berbasis angka aktual
    row_rec_min = df_kelas_metrik.loc[df_kelas_metrik["recall"].idxmin()]
    row_rec_max = df_kelas_metrik.loc[df_kelas_metrik["recall"].idxmax()]
    exp_mode = konfig.get("experiment_mode", cfg.experiment_mode)
    cv_mean = konfig["cv_macro_f1_mean"]
    cv_std = konfig["cv_macro_f1_std"]
    val_f1 = konfig["val_macro_f1"]

    baris_kesimpulan = [
        "=" * 72,
        "KESIMPULAN IMPLEMENTASI PENGENALAN MOTIF BATIK (GLCM + HOG + SVM)",
        "=" * 72,
        "",
        "1. RINGKASAN DATASET DAN PEMBAGIAN DATA",
        (
            f"   - Dataset mentah valid : {audit_stats['n_raw']} gambar ({audit_stats['n_raw_classes']} kelas). "
            f"Duplikat SHA-256 sama label dibuang: {audit_stats['n_sha_dup_dibuang']}; "
            f"konflik SHA-256 dibuang: {audit_stats['n_sha_konflik_dibuang']}."
        ),
        (
            f"   - Konflik hampir-duplikat (dHash Hamming <= {cfg.near_dup_hamming_max}) dibuang: "
            f"{audit_stats['n_dhash_konflik_img']} gambar ({audit_stats['n_dhash_konflik_grup']} kelompok)."
        ),
        (
            f"   - Dataset bersih akhir ({exp_mode}) : {audit_stats['n_clean']} gambar dalam "
            f"{audit_stats['n_clean_groups']} kelompok "
            f"({audit_stats['jumlah_kelompok_multi_bersih']} kelompok berukuran > 1), "
            f"rasio imbalance = {audit_stats['rasio_imbalance_clean']:.2f}x."
        ),
        (
            f"   - Pembagian sadar-kelompok : Latih = {len(latih_idx)} ({len(latih_idx)/len(df_clean)*100:.1f}%), "
            f"Validasi = {len(val_idx)} ({len(val_idx)/len(df_clean)*100:.1f}%), "
            f"Uji = {len(uji_idx)} ({len(uji_idx)/len(df_clean)*100:.1f}%)."
        ),
        "",
        "2. MODEL YANG DIIMPLEMENTASIKAN",
        f"   - Fitur       : {cfg.fitur_final} ({X_fitur.shape[1]} dimensi = GLCM {X_glcm.shape[1]} + HOG {X_hog.shape[1]})",
        f"   - Klasifikator: {cfg.algo_final} (StandardScaler -> PCA opsional -> SVC kernel RBF)",
        f"   - Parameter   : {konfig['best_params']}",
        f"   - CV Macro F1 (latih) : {cv_mean:.4f} ± {cv_std:.4f} | Macro F1 validasi : {val_f1:.4f}",
        "",
        "3. HASIL EVALUASI TUNGGAL DATA UJI",
        f"   - Accuracy  : {uji_acc:.4f} (95% CI: [{uji_acc_ci[0]:.4f}, {uji_acc_ci[1]:.4f}])",
        f"   - Macro F1  : {uji_f1:.4f} (95% CI: [{uji_f1_ci[0]:.4f}, {uji_f1_ci[1]:.4f}])",
        (
            f"   - Recall terendah : {row_rec_min['kelas']} ({row_rec_min['recall']:.4f}, n={int(row_rec_min['support'])}) | "
            f"Recall tertinggi : {row_rec_max['kelas']} ({row_rec_max['recall']:.4f}, n={int(row_rec_max['support'])})"
        ),
        "",
        "4. TIGA KESALAHAN KLASIFIKASI TERSERING (DATA UJI)",
    ]
    if len(df_salah_pair) == 0:
        baris_kesimpulan.append("   - Tidak terdapat kesalahan klasifikasi pada data uji.")
    else:
        for idx_e, row_e in df_salah_pair.head(3).iterrows():
            baris_kesimpulan.append(
                f"   - #{idx_e + 1}: {row_e['label_asli']} -> {row_e['prediksi']} "
                f"({int(row_e['jumlah'])} gambar, {row_e['proporsi_kelas_asli']*100:.1f}% dari kelas asli)"
            )

    baris_kesimpulan.extend(
        [
            "",
            "5. CATATAN KETIDAKPASTIAN",
            (
                f"   - Selang kepercayaan 95% bootstrap Macro F1 selebar {uji_f1_ci[1] - uji_f1_ci[0]:.4f} "
                f"pada {len(uji_idx)} gambar uji; angka uji sebaiknya dibaca sebagai rentang, bukan titik tunggal."
            ),
        ]
    )
    if konfig.get("peringatan_validasi"):
        baris_kesimpulan.append(
            f"   - Terdeteksi penurunan Macro F1 dari CV ({cv_mean:.4f}) ke validasi ({val_f1:.4f}) > 0.05."
        )

    baris_kesimpulan.extend(
        [
            "",
            "6. KETERBATASAN SISTEM",
            f"   - Model hanya mengenal {len(classes)} kelas motif; motif di luar daftar tetap dipetakan ke salah satu kelas.",
            (
                f"   - Ukuran data uji terbatas ({len(uji_idx)} gambar total; kelas terkecil pada uji hanya "
                f"{int(df_kelas_metrik['support'].min())} gambar), sehingga metrik per kelas memiliki varians tinggi."
            ),
            (
                f"   - Pada fitur gabungan ({X_fitur.shape[1]} dimensi), fitur HOG ({X_hog.shape[1]}) mendominasi "
                f"jumlah dimensi fitur GLCM ({X_glcm.shape[1]}) tanpa pembobotan khusus."
            ),
            "   - HOG sensitif terhadap perubahan sudut rotasi dan skala pengambilan foto kain.",
            "   - Hasil evaluasi berlaku untuk karakteristik pencahayaan dan pengambilan foto pada dataset ini.",
            "",
            "7. SARAN PENGEMBANGAN",
            "   - Menambah fitur tekstur dan warna yang tahan pencahayaan (misalnya LBP atau filter Gabor) serta augmentasi data latih berbasis kelompok yang sama.",
            "   - Menambah ambang keyakinan agar sistem dapat menandai prediksi yang meragukan atau motif di luar 7 kelas.",
            "   - Di luar ruang lingkup metode klasik ini, pendekatan Deep Learning atau transfer learning dapat dicoba untuk ketahanan skala dan sudut yang lebih baik.",
            "=" * 72,
        ]
    )

    teks_kesimpulan = "\n".join(baris_kesimpulan)
    print("\n" + teks_kesimpulan)
    (cfg.results_dir / "21_ringkasan_kesimpulan.txt").write_text(teks_kesimpulan, encoding="utf-8")

    timing_eval = {
        "17_refit_final": float(durasi_refit),
        "test_metrics": test_metrics_meta,
    }
    with open(cfg.results_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(timing_eval, f, indent=2, ensure_ascii=False)
    return timing_eval


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Refit final, evaluasi tunggal data uji, dan simpan bundle model.")
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela grafik.")
    args = parser.parse_args(argv)

    cfg = PipelineConfig(show_plots=args.show)
    siapkan_lingkungan(cfg)
    jalankan_evaluasi_akhir(cfg)


if __name__ == "__main__":
    main()
