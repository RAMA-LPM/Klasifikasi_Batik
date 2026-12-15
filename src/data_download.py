"""Modul autentikasi Kaggle, unduh, dan ekstraksi dataset batik secara lokal."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional

from src.config import PipelineConfig, siapkan_lingkungan


def _muat_dotenv_jika_ada(project_root: Path) -> None:
    """Membaca pasangan KEY=VALUE dari file .env di akar proyek (tanpa dependency tambahan)."""
    env_path = project_root / ".env"
    if not env_path.exists():
        return
    for baris in env_path.read_text(encoding="utf-8").splitlines():
        teks = baris.strip()
        if not teks or teks.startswith("#") or "=" not in teks:
            continue
        kunci, nilai = teks.split("=", 1)
        kunci = kunci.strip()
        nilai = nilai.strip().strip('"').strip("'")
        if kunci and kunci not in os.environ:
            os.environ[kunci] = nilai


def atur_autentikasi_kaggle(project_root: Path) -> str:
    """Menyiapkan autentikasi Kaggle secara aman tanpa mencetak token/kunci."""
    _muat_dotenv_jika_ada(project_root)

    if os.environ.get("KAGGLE_API_TOKEN", "").strip():
        print("Autentikasi Kaggle: menggunakan KAGGLE_API_TOKEN dari environment/.env.")
        return "env_token"

    if os.environ.get("KAGGLE_USERNAME", "").strip() and os.environ.get("KAGGLE_KEY", "").strip():
        print("Autentikasi Kaggle: menggunakan KAGGLE_USERNAME & KAGGLE_KEY dari environment/.env.")
        return "env_user_key"

    kandidat_json = [
        project_root / "kaggle.json",
        Path.home() / ".kaggle" / "kaggle.json",
    ]
    for path_json in kandidat_json:
        if path_json.exists():
            try:
                data_kred = json.loads(path_json.read_text(encoding="utf-8"))
                if data_kred.get("username") and data_kred.get("key"):
                    target_dir = Path.home() / ".kaggle"
                    target_json = target_dir / "kaggle.json"
                    if path_json.resolve() != target_json.resolve():
                        target_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(path_json, target_json)
                    try:
                        os.chmod(target_json, 0o600)
                    except OSError:
                        pass
                    print(f"Autentikasi Kaggle: menggunakan {path_json}.")
                    return "existing_kaggle_json"
            except Exception:
                pass

    if sys.stdin is not None and sys.stdin.isatty():
        token_input = getpass.getpass(
            "Masukkan KAGGLE_API_TOKEN (atau kosongkan jika ingin batal): "
        ).strip()
        if token_input:
            os.environ["KAGGLE_API_TOKEN"] = token_input
            print("Autentikasi Kaggle: KAGGLE_API_TOKEN dimasukkan lewat input tersembunyi.")
            return "getpass_token"

    raise RuntimeError(
        "Kredensial Kaggle tidak ditemukan. Letakkan kaggle.json di ~/.kaggle/kaggle.json "
        "(atau di folder proyek), atur KAGGLE_API_TOKEN / KAGGLE_USERNAME+KAGGLE_KEY di environment/.env, "
        "atau taruh file zip dataset secara manual ke folder dataset_zip/."
    )


def _temukan_perintah_kaggle() -> list[str]:
    """Menentukan cara memanggil Kaggle CLI yang tersedia di sistem."""
    exe = shutil.which("kaggle")
    if exe:
        return [exe]
    try:
        import kaggle  # noqa: F401
        return [sys.executable, "-m", "kaggle.cli"]
    except ImportError as exc:
        raise RuntimeError(
            "Paket 'kaggle' belum terpasang. Jalankan: pip install kaggle"
        ) from exc


def siapkan_dataset_lokal(cfg: PipelineConfig, force_redownload: bool = False) -> float:
    """Mengunduh (jika belum ada) dan mengekstrak dataset Kaggle ke raw_data_dir."""
    t0 = time.perf_counter()
    assert cfg.raw_data_dir is not None and cfg.raw_zip_dir is not None
    cfg.pastikan_folder()

    dataset_kosong = not any(cfg.raw_data_dir.iterdir())
    if force_redownload or dataset_kosong:
        if force_redownload and cfg.raw_data_dir.exists():
            shutil.rmtree(cfg.raw_data_dir)
            cfg.raw_data_dir.mkdir(parents=True, exist_ok=True)

        zip_files = list(cfg.raw_zip_dir.glob("*.zip"))
        if force_redownload or not zip_files:
            atur_autentikasi_kaggle(cfg.project_root)
            cmd_base = _temukan_perintah_kaggle()
            print(f"Mengunduh {cfg.kaggle_dataset_slug} ke {cfg.raw_zip_dir}...")
            subprocess.run(
                cmd_base + ["datasets", "download", "-d", cfg.kaggle_dataset_slug, "-p", str(cfg.raw_zip_dir)],
                check=True,
            )
            zip_files = list(cfg.raw_zip_dir.glob("*.zip"))
        else:
            print(f"File zip ditemukan di {cfg.raw_zip_dir}; melewati langkah unduh Kaggle.")

        if not zip_files:
            raise FileNotFoundError(f"Tidak ditemukan berkas .zip di {cfg.raw_zip_dir}.")

        for zpath in zip_files:
            print(f"Mengekstrak {zpath.name} ke {cfg.raw_data_dir}...")
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(cfg.raw_data_dir)
    else:
        print(f"Folder {cfg.raw_data_dir} sudah berisi data; unduh dan ekstraksi dilewati.")

    isi_atas = sorted([p.name for p in cfg.raw_data_dir.iterdir()])
    print(f"Isi tingkat atas {cfg.raw_data_dir}: {isi_atas}")
    return time.perf_counter() - t0


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Unduh & ekstrak dataset batik dari Kaggle.")
    parser.add_argument("--force", action="store_true", help="Paksa unduh dan ekstrak ulang dataset.")
    args = parser.parse_args(argv)

    cfg = PipelineConfig()
    siapkan_lingkungan(cfg)
    durasi = siapkan_dataset_lokal(cfg, force_redownload=args.force)
    print(f"Tahap unduh/ekstraksi selesai dalam {durasi:.2f} detik.")


if __name__ == "__main__":
    main()
