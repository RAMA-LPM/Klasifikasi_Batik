"""Modul dan CLI inferensi lokal untuk memprediksi motif batik dari gambar baru."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Union

import joblib
import matplotlib
import numpy as np
from PIL import Image

from src import batik_features as bf
from src.config import PROJECT_ROOT

EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def muat_bundle(bundle_path: Union[str, Path] = PROJECT_ROOT / "models" / "batik_model_bundle.joblib") -> dict:
    """Memuat bundle model terlatih dari disk."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Bundle model tidak ditemukan di {path}. Jalankan pelatihan/evaluasi terlebih dahulu."
        )
    return joblib.load(path)


def prediksi_satu_gambar(
    sumber: Union[str, Path, Image.Image],
    bundle: dict,
    k: int = 3,
) -> dict:
    """Memprediksi top-k motif batik dari path berkas atau objek PIL.Image menggunakan bundle tersimpan."""
    if "model" not in bundle or not hasattr(bundle["model"], "predict_proba"):
        raise RuntimeError(
            "Model dalam bundle tidak memiliki metode predict_proba. "
            "Pastikan model final dilatih ulang dengan probabilitas aktif."
        )

    try:
        ukuran = int(bundle["feature_config"]["image_size"])
        _, gray = bf.praproses_citra(sumber, ukuran=ukuran)
    except Exception as exc:
        raise ValueError(
            f"Gambar tidak dapat dibaca atau format tidak didukung ({exc}). "
            "Pastikan berkas adalah foto/gambar yang valid (JPG/PNG)."
        ) from None

    X = bf.ekstrak_fitur(gray, bundle["feature_type"]).reshape(1, -1)
    prob = bundle["model"].predict_proba(X)[0]
    urutan = np.argsort(prob)[::-1][:k]
    tebakan = [(bundle["class_names"][int(i)], float(prob[int(i)])) for i in urutan]
    return {"tebakan": tebakan}


def tampilkan_atau_simpan_prediksi(
    sumber_path: Union[str, Path],
    bundle: dict,
    k: int = 3,
    save_fig: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Optional[dict]:
    """Memprediksi gambar, mencetak top-k tebakan, dan opsional menyimpan/menampilkan grafik."""
    try:
        hasil = prediksi_satu_gambar(sumber_path, bundle, k=k)
        img_rgb = bf.baca_citra_rgb(sumber_path)
    except ValueError as err_msg:
        print(f"[GALAT RAMAH] {sumber_path}: {err_msg}")
        return None

    tebakan = hasil["tebakan"]
    print(f"Berkas: {Path(sumber_path).name}")
    for rank_i, (lbl, sk) in enumerate(tebakan, start=1):
        print(f"  {rank_i}. {lbl:15s}: {sk:.4f}")
    print(
        "  Pengingat: model ini hanya mengenal 7 motif batik "
        "(Insang, Kawung, Mega Mendung, Parang, Sidoluhur, Truntum, Tumpal)."
    )
    print("-" * 60)

    if save_fig is not None or show:
        if not show:
            matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        top_lbl, top_skor = tebakan[0]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
        axes[0].imshow(img_rgb)
        axes[0].axis("off")
        axes[0].set_title(f"Prediksi: {top_lbl} ({top_skor * 100:.1f}%)", fontsize=10)

        lbls = [t[0] for t in tebakan][::-1]
        skors = [t[1] for t in tebakan][::-1]
        axes[1].barh(lbls, skors, color="#3182ce")
        axes[1].set_xlim(0, 1.0)
        axes[1].set_xlabel("Probabilitas")
        axes[1].set_title(f"{len(tebakan)} Tebakan Teratas")
        for idx_b, v in enumerate(skors):
            axes[1].text(min(v + 0.02, 0.92), idx_b, f"{v:.3f}", va="center", fontsize=9)
        plt.tight_layout()

        if save_fig is not None:
            out_p = Path(save_fig)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_p, dpi=150, bbox_inches="tight")
            print(f"Grafik prediksi disimpan ke: {out_p}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    return hasil


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Prediksi motif batik dari satu gambar atau folder.")
    parser.add_argument("target", type=Path, help="Path berkas gambar atau folder berisi gambar.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=PROJECT_ROOT / "models" / "batik_model_bundle.joblib",
        help="Path file bundle .joblib.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Jumlah tebakan teratas yang ditampilkan.")
    parser.add_argument("--save-fig", type=Path, default=None, help="Simpan grafik prediksi (khusus target 1 gambar).")
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela grafik matplotlib.")
    args = parser.parse_args(argv)

    bundle = muat_bundle(args.bundle)
    target = args.target

    if target.is_file():
        tampilkan_atau_simpan_prediksi(
            target,
            bundle,
            k=args.top_k,
            save_fig=args.save_fig,
            show=args.show,
        )
    elif target.is_dir():
        berkas_gambar = sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in EKSTENSI_GAMBAR
        )
        if not berkas_gambar:
            raise FileNotFoundError(f"Tidak ada berkas gambar ditemukan di folder {target}.")
        for img_path in berkas_gambar:
            tampilkan_atau_simpan_prediksi(img_path, bundle, k=args.top_k, show=args.show)
    else:
        raise FileNotFoundError(f"Target tidak ditemukan: {target}")


if __name__ == "__main__":
    main()
