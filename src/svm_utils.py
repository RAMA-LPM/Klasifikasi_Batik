"""Utilitas pembangunan pipeline SVM, pencarian hyperparameter, dan serialisasi parameter."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def tentukan_n_splits_cv(y_sub: np.ndarray, groups_sub: np.ndarray, target_folds: int = 5) -> int:
    """Menjaga target_folds pada data penuh, menurunkan hanya jika mode pilot kekurangan grup."""
    min_grup_kelas = min(
        len(np.unique(groups_sub[y_sub == c])) for c in np.unique(y_sub)
    )
    if min_grup_kelas < target_folds:
        folds_baru = max(2, min_grup_kelas)
        print(
            f"[PERINGATAN] Kelas dengan grup paling sedikit hanya memiliki {min_grup_kelas} grup; "
            f"lipatan CV disesuaikan menjadi {folds_baru}."
        )
        return folds_baru
    return target_folds


def buat_pipeline_svm(probability: bool = False, random_state: int = 42) -> Pipeline:
    """Pipeline sistem: StandardScaler -> PCA (opsional) -> SVC kernel RBF."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", "passthrough"),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    probability=probability,
                    random_state=random_state,
                ),
            ),
        ]
    )


def buat_pencarian_svm(
    n_fitur: int,
    n_splits_cv: int = 5,
    mode: str = "full",
    random_state: int = 42,
) -> GridSearchCV:
    """GridSearchCV untuk menyetel C, gamma, dan pemakaian PCA pada SVM."""
    cv = StratifiedGroupKFold(n_splits=n_splits_cv, shuffle=True, random_state=random_state)
    pca_opsi = ["passthrough", PCA(n_components=0.95, random_state=random_state)]
    g0 = 1.0 / n_fitur
    if mode == "pilot":
        grid = {"pca": pca_opsi, "clf__C": [1, 10], "clf__gamma": [g0]}
    else:
        grid = {
            "pca": pca_opsi,
            "clf__C": [1, 10, 100, 1000],
            "clf__gamma": [g0 / 4, g0, g0 * 4],
        }
    return GridSearchCV(
        buat_pipeline_svm(probability=False, random_state=random_state),
        grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )


def serialisasi_params(params: dict) -> dict:
    """Mengubah kamus parameter sklearn menjadi bentuk teks/JSON yang aman disimpan."""
    hasil = {}
    for k, v in params.items():
        if isinstance(v, PCA):
            hasil[k] = f"PCA(n_components={v.n_components})"
        elif hasattr(v, "get_params"):
            hasil[k] = repr(v)
        elif isinstance(v, (np.floating, np.integer)):
            hasil[k] = v.item()
        else:
            hasil[k] = v
    return hasil


def deserialisasi_params(params_json: dict, random_state: int = 42) -> dict:
    """Mengubah kamus parameter hasil JSON kembali menjadi parameter sklearn siap pakai."""
    hasil = {}
    for k, v in params_json.items():
        if k == "pca" and isinstance(v, str):
            if v.startswith("PCA("):
                bagian = v[len("PCA(") : -1]
                nilai_str = bagian.split("=")[-1].strip()
                n_comp = float(nilai_str) if "." in nilai_str else int(nilai_str)
                hasil[k] = PCA(n_components=n_comp, random_state=random_state)
            else:
                hasil[k] = v
        else:
            hasil[k] = v
    return hasil


def bangun_pipeline_dari_params(
    best_params: dict,
    probability: bool = True,
    random_state: int = 42,
) -> Pipeline:
    """Membangun ulang Pipeline SVM segar (belum terlatih) sesuai parameter terbaik."""
    params_bersih = {}
    for k, v in best_params.items():
        params_bersih[k] = clone(v) if hasattr(v, "get_params") else v
    pipe = buat_pipeline_svm(probability=probability, random_state=random_state)
    pipe.set_params(**params_bersih)
    pipe.set_params(clf__probability=probability)
    return pipe
