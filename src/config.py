"""Konfigurasi terpusat dan utilitas path untuk pipeline lokal klasifikasi motif batik."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
import PIL
import seaborn as sns
import skimage
import sklearn

from src import batik_features as bf

# Akar proyek: folder Klasifikasi_Batik/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PipelineConfig:
    """Konfigurasi lengkap pipeline lokal dari unduh dataset hingga evaluasi & inferensi."""

    project_root: Path = PROJECT_ROOT
    experiment_mode: str = "full"  # "pilot" (uji cepat) atau "full" (hasil akhir)
    pilot_max_per_class: int = 15
    random_state: int = 42

    fitur_final: str = "GLCM + HOG"
    algo_final: str = "SVM"
    kaggle_dataset_slug: str = "syahdanputra/batiksnap-dataset"

    # Parameter fitur (disinkronkan dengan batik_features.py)
    image_size: int = bf.IMAGE_SIZE
    glcm_levels: int = bf.GLCM_LEVELS
    glcm_distances: list[int] = field(default_factory=lambda: list(bf.GLCM_DISTANCES))
    glcm_angles_deg: list[int] = field(default_factory=lambda: list(bf.GLCM_ANGLES_DEG))
    glcm_properties: list[str] = field(default_factory=lambda: list(bf.GLCM_PROPERTIES))
    hog_orientations: int = bf.HOG_ORIENTATIONS
    hog_pixels_per_cell: tuple[int, int] = bf.HOG_PIXELS_PER_CELL
    hog_cells_per_block: tuple[int, int] = bf.HOG_CELLS_PER_BLOCK
    hog_block_norm: str = bf.HOG_BLOCK_NORM
    hog_transform_sqrt: bool = bf.HOG_TRANSFORM_SQRT

    # Parameter deduplikasi, CV, dan bootstrap
    near_dup_hamming_max: int = 6
    cv_folds: int = 5
    n_bootstrap: int = 1000
    show_plots: bool = False

    # Override path (berguna untuk pengujian sintetis terisolasi)
    raw_zip_dir: Optional[Path] = None
    raw_data_dir: Optional[Path] = None
    features_dir: Optional[Path] = None
    models_dir: Optional[Path] = None
    results_dir: Optional[Path] = None
    figures_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.experiment_mode not in {"pilot", "full"}:
            raise ValueError(f"experiment_mode harus 'pilot' atau 'full', diterima: {self.experiment_mode}")
        self.project_root = Path(self.project_root).resolve()
        if self.raw_zip_dir is None:
            self.raw_zip_dir = self.project_root / "dataset_zip"
        if self.raw_data_dir is None:
            self.raw_data_dir = self.project_root / "batik_dataset"
        if self.features_dir is None:
            self.features_dir = self.project_root / "features"
        if self.models_dir is None:
            self.models_dir = self.project_root / "models"
        if self.results_dir is None:
            self.results_dir = self.project_root / "results"
        if self.figures_dir is None:
            self.figures_dir = self.project_root / "figures"

    def pastikan_folder(self) -> None:
        """Memastikan seluruh folder kerja yang dibutuhkan tersedia."""
        for folder in (
            self.raw_zip_dir,
            self.raw_data_dir,
            self.features_dir,
            self.models_dir,
            self.results_dir,
            self.figures_dir,
        ):
            assert folder is not None
            folder.mkdir(parents=True, exist_ok=True)


def siapkan_lingkungan(cfg: PipelineConfig) -> int:
    """Mengatur determinisme, jumlah core CPU, direktori kerja, dan backend matplotlib."""
    cfg.pastikan_folder()
    np.random.seed(cfg.random_state)
    n_cores = os.cpu_count() or 2
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(n_cores))

    if not cfg.show_plots:
        matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150
    sns.set_theme(style="whitegrid")
    return n_cores


def kumpulkan_versi_pustaka() -> Dict[str, str]:
    """Mengembalikan metadata versi pustaka yang terpasang."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scikit-image": skimage.__version__,
        "opencv": cv2.__version__,
        "Pillow": PIL.__version__,
        "joblib": joblib.__version__,
    }


def cetak_ringkasan_lingkungan(cfg: PipelineConfig, n_cores: int) -> None:
    """Mencetak ringkasan lingkungan eksekusi lokal."""
    disk_info = shutil.disk_usage(cfg.project_root)
    print("=" * 65)
    print("RINGKASAN LINGKUNGAN EKSEKUSI LOKAL")
    print("=" * 65)
    print(f"Python           : {platform.python_version()}")
    print(f"NumPy            : {np.__version__}")
    print(f"pandas           : {pd.__version__}")
    print(f"scikit-learn     : {sklearn.__version__}")
    print(f"scikit-image     : {skimage.__version__}")
    print(f"OpenCV           : {cv2.__version__}")
    print(f"Pillow           : {PIL.__version__}")
    print(f"Jumlah core CPU  : {n_cores}")
    print(f"Ruang disk bebas : {disk_info.free / (1024**3):.2f} GB (dari {disk_info.total / (1024**3):.2f} GB)")
    print(f"Mode eksperimen  : {cfg.experiment_mode}")
    print(f"Desain sistem    : {cfg.fitur_final} -> {cfg.algo_final}")
    print(f"Folder proyek    : {cfg.project_root}")
    print("=" * 65)
