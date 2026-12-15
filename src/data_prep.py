"""Inventarisasi dataset, eksplorasi, deduplikasi SHA-256 + dHash, dan pembagian sadar-kelompok."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from typing import Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from src import batik_features as bf
from src.config import PipelineConfig, siapkan_lingkungan

EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

try:
    _popcount = np.bitwise_count  # NumPy 2.x
except AttributeError:
    _TAB = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _popcount(x: np.ndarray) -> np.ndarray:
        return _TAB[np.ascontiguousarray(x).view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def normalisasi_nama_kelas(nama_folder: str) -> str:
    teks = nama_folder.replace("_", " ").replace("-", " ").strip()
    return " ".join(teks.split()).title()


def deteksi_source_folder(rel_parts: tuple[str, ...]) -> str:
    bagian_lower = [p.lower() for p in rel_parts]
    if "batikimages" in bagian_lower:
        return "batikimages"
    if "test" in bagian_lower:
        return "test"
    return rel_parts[0] if len(rel_parts) > 1 else "root"


def _simpan_atau_tampil(fig: plt.Figure, out_path, show_plots: bool) -> None:
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def inventarisasi_dataset(cfg: PipelineConfig) -> pd.DataFrame:
    """Memindai folder dataset mentah, memvalidasi gambar, dan menyimpan 07_inventaris_mentah.csv."""
    assert cfg.raw_data_dir is not None and cfg.results_dir is not None
    catatan_valid = []
    berkas_non_gambar = []
    berkas_rusak = []

    semua_berkas = sorted([p for p in cfg.raw_data_dir.rglob("*") if p.is_file()])
    for fpath in semua_berkas:
        if fpath.name.startswith("."):
            continue
        relpath = fpath.relative_to(cfg.raw_data_dir)
        if fpath.suffix.lower() not in EKSTENSI_GAMBAR:
            berkas_non_gambar.append(str(relpath))
            continue

        label_norm = normalisasi_nama_kelas(fpath.parent.name)
        sumber_folder = deteksi_source_folder(relpath.parts)
        ukuran_byte = fpath.stat().st_size

        try:
            with Image.open(fpath) as img:
                img_t = ImageOps.exif_transpose(img)
                lebar, tinggi = img_t.size
                mode_warna = img.mode
                img_t.load()
            catatan_valid.append(
                {
                    "filepath": str(fpath),
                    "relpath": relpath.as_posix(),
                    "source_folder": sumber_folder,
                    "label": label_norm,
                    "width": int(lebar),
                    "height": int(tinggi),
                    "min_side": int(min(lebar, tinggi)),
                    "mode": mode_warna,
                    "file_size": int(ukuran_byte),
                }
            )
        except Exception as exc:
            berkas_rusak.append({"relpath": relpath.as_posix(), "error": str(exc)})

    df_raw = pd.DataFrame(catatan_valid)
    if df_raw.empty:
        raise RuntimeError(f"Tidak ditemukan berkas gambar valid di {cfg.raw_data_dir}.")

    df_raw.to_csv(cfg.results_dir / "07_inventaris_mentah.csv", index=False)

    print(f"Total berkas gambar valid : {len(df_raw)}")
    print(f"Berkas non-gambar         : {len(berkas_non_gambar)}")
    print(f"Berkas gambar rusak       : {len(berkas_rusak)}")
    if berkas_rusak:
        print("Contoh berkas rusak:", berkas_rusak[:5])

    kelas_ditemukan = sorted(df_raw["label"].unique().tolist())
    print(f"Daftar kelas ({len(kelas_ditemukan)}): {kelas_ditemukan}")
    print("\nJumlah per kelas dan asal folder:")
    print(pd.crosstab(df_raw["label"], df_raw["source_folder"], margins=True))
    print("\nDistribusi mode warna:")
    print(df_raw["mode"].value_counts().rename_axis("mode").to_frame("jumlah"))

    assert df_raw["label"].nunique() == 7, (
        f"Diharapkan tepat 7 kelas motif, namun ditemukan {df_raw['label'].nunique()}: {kelas_ditemukan}"
    )
    return df_raw


def eksplorasi_data(cfg: PipelineConfig, df_raw: pd.DataFrame) -> None:
    """Menghasilkan statistik & visualisasi EDA dataset mentah."""
    assert cfg.figures_dir is not None
    counts_raw = df_raw["label"].value_counts().sort_index()
    rasio_imbalance_raw = counts_raw.max() / counts_raw.min()

    print("\nStatistik sisi terpendek (piksel):")
    print(df_raw["min_side"].describe().round(2))
    print(
        f"Rasio ketidakseimbangan kelas (mentah): {rasio_imbalance_raw:.2f}x "
        f"(terkecil: {counts_raw.idxmin()} = {counts_raw.min()}, "
        f"terbesar: {counts_raw.idxmax()} = {counts_raw.max()})"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.barplot(
        x=counts_raw.index,
        y=counts_raw.values,
        ax=axes[0],
        hue=counts_raw.index,
        palette="viridis",
        legend=False,
    )
    axes[0].set_title("Distribusi Jumlah Gambar per Kelas (Mentah)")
    axes[0].set_xlabel("Kelas Motif")
    axes[0].set_ylabel("Jumlah Gambar")
    axes[0].tick_params(axis="x", rotation=25)
    for idx_bar, val in enumerate(counts_raw.values):
        axes[0].text(idx_bar, val + 3, str(val), ha="center", va="bottom", fontsize=9)

    axes[1].hist(df_raw["min_side"], bins=30, color="#2b6cb0", edgecolor="white")
    axes[1].set_yscale("log")
    axes[1].axvline(cfg.image_size, color="crimson", linestyle="--", label=f"Target resize ({cfg.image_size} px)")
    axes[1].set_title("Distribusi Sisi Terpendek Gambar (Skala Log)")
    axes[1].set_xlabel("Sisi Terpendek (piksel)")
    axes[1].set_ylabel("Frekuensi (log)")
    axes[1].legend()

    plt.tight_layout()
    _simpan_atau_tampil(fig, cfg.figures_dir / "08_eksplorasi_distribusi_mentah.png", cfg.show_plots)

    rng_vis = np.random.default_rng(cfg.random_state)
    kelas_urut = sorted(df_raw["label"].unique())
    fig, axes = plt.subplots(len(kelas_urut), 4, figsize=(10, 2.2 * len(kelas_urut)))
    for r, lbl in enumerate(kelas_urut):
        sub = df_raw[df_raw["label"] == lbl]
        n_ambil = min(4, len(sub))
        idx_pilih = rng_vis.choice(sub.index.to_numpy(), size=n_ambil, replace=False)
        for c in range(4):
            ax = axes[r, c]
            ax.axis("off")
            if c < n_ambil:
                baris = df_raw.loc[idx_pilih[c]]
                ax.imshow(bf.baca_citra_rgb(baris["filepath"]))
                ax.set_title(f"{lbl}\n({baris['width']}x{baris['height']})", fontsize=8)
    plt.suptitle("Contoh Acak 4 Gambar per Kelas (Variasi Skala, Sudut, dan Pencahayaan)", fontsize=12, y=1.01)
    plt.tight_layout()
    _simpan_atau_tampil(fig, cfg.figures_dir / "08_contoh_gambar_per_kelas.png", cfg.show_plots)


def hitung_sha256(path_str: str) -> str:
    h = hashlib.sha256()
    with open(path_str, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bentuk_kelompok(H: np.ndarray, ambang: int) -> np.ndarray:
    """Membentuk komponen terhubung hampir-duplikat dari array dHash (N, 8) uint64."""
    N = len(H)
    baris, kolom = [], []
    for i in range(N - 1):
        d = _popcount(H[i, 0] ^ H[i + 1 :]).min(axis=1)
        j = np.nonzero(d <= ambang)[0] + i + 1
        if len(j) > 0:
            baris.extend([i] * len(j))
            kolom.extend(j.tolist())
    graf = coo_matrix((np.ones(len(baris), dtype=np.int8), (baris, kolom)), shape=(N, N))
    _, labels_comp = connected_components(graf, directed=False)
    return labels_comp


def _ekstrak_dhash_dari_path(path_str: str) -> np.ndarray:
    rgb = bf.baca_citra_rgb(path_str)
    pil_gray = Image.fromarray(rgb, mode="RGB").convert("L")
    return bf.hitung_dhash_varian(pil_gray)


def bersihkan_dan_kelompokkan(cfg: PipelineConfig, df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Menjalankan deduplikasi SHA-256, klasterisasi dHash 8 varian, dan sampling pilot (jika aktif)."""
    assert cfg.results_dir is not None and cfg.figures_dir is not None
    t0_dedup = time.perf_counter()

    # 1. Duplikat identik (SHA-256)
    df_work = df_raw.sort_values("relpath").reset_index(drop=True).copy()
    df_work["sha256"] = [hitung_sha256(p) for p in df_work["filepath"]]

    keep_indices = []
    n_sha_dup_dibuang = 0
    n_sha_konflik_dibuang = 0
    kelompok_sha_konflik = 0

    for _, grp in df_work.groupby("sha256", sort=False):
        if grp["label"].nunique() == 1:
            keep_indices.append(grp.index[0])
            n_sha_dup_dibuang += len(grp) - 1
        else:
            kelompok_sha_konflik += 1
            n_sha_konflik_dibuang += len(grp)

    df_after_sha = df_work.loc[sorted(keep_indices)].reset_index(drop=True)
    print(
        f"\nSetelah SHA-256: {len(df_after_sha)} gambar tersisa "
        f"(duplikat sama label dibuang: {n_sha_dup_dibuang}, "
        f"konflik beda label dibuang: {n_sha_konflik_dibuang} dari {kelompok_sha_konflik} grup)."
    )

    # 2. Hitung 8 varian dHash 64-bit pada gambar tersisa
    H_dhash = np.vstack(
        joblib.Parallel(n_jobs=-1)(
            joblib.delayed(_ekstrak_dhash_dari_path)(p) for p in df_after_sha["filepath"]
        )
    )

    # 3. Analisis sensitivitas ambang dHash {0, 2, 4, 6, 8, 10}
    baris_sens = []
    for thr in [0, 2, 4, 6, 8, 10]:
        comp_thr = bentuk_kelompok(H_dhash, thr)
        ukuran_comp = pd.Series(comp_thr).value_counts()
        label_per_comp = df_after_sha.groupby(comp_thr)["label"].nunique()
        comp_konflik = label_per_comp[label_per_comp > 1].index
        baris_sens.append(
            {
                "ambang_hamming": thr,
                "total_kelompok": int(len(ukuran_comp)),
                "kelompok_ukuran_gt_1": int((ukuran_comp > 1).sum()),
                "ukuran_kelompok_terbesar": int(ukuran_comp.max()) if len(ukuran_comp) > 0 else 0,
                "kelompok_konflik_label": len(comp_konflik),
                "gambar_dalam_konflik": int(np.isin(comp_thr, comp_konflik).sum()),
            }
        )

    df_sens_dhash = pd.DataFrame(baris_sens)
    df_sens_dhash.to_csv(cfg.results_dir / "09_sensitivitas_ambang_dhash.csv", index=False)
    print("\nTabel sensitivitas ambang dHash:")
    print(df_sens_dhash.to_string(index=False))

    # 4. Pembentukan kelompok pada ambang aktif & pembuangan konflik label
    comp_id = bentuk_kelompok(H_dhash, cfg.near_dup_hamming_max)
    df_after_sha["raw_group_id"] = comp_id

    grup_terbesar_aktif = int(pd.Series(comp_id).value_counts().max())
    if grup_terbesar_aktif > 0.03 * len(df_after_sha):
        print(
            f"[PERINGATAN] Kelompok hampir-duplikat terbesar beranggotakan {grup_terbesar_aktif} gambar "
            f"({grup_terbesar_aktif / len(df_after_sha) * 100:.2f}% > 3%). Ambang Hamming={cfg.near_dup_hamming_max} "
            "mungkin agak longgar atau terjadi rantai pasangan antar motif berulang."
        )

    nunique_per_grup = df_after_sha.groupby("raw_group_id")["label"].nunique()
    grup_konflik_ids = set(nunique_per_grup[nunique_per_grup > 1].index.tolist())
    mask_konflik = df_after_sha["raw_group_id"].isin(grup_konflik_ids)
    n_dhash_konflik_grup = len(grup_konflik_ids)
    n_dhash_konflik_img = int(mask_konflik.sum())
    print(
        f"Konflik label hampir-duplikat (Hamming <= {cfg.near_dup_hamming_max}): "
        f"{n_dhash_konflik_grup} kelompok ({n_dhash_konflik_img} gambar) dibuang seluruhnya."
    )

    df_no_conflict = df_after_sha.loc[~mask_konflik].reset_index(drop=True).copy()
    H_clean_all = H_dhash[~mask_konflik.to_numpy()]

    # 5. Verifikasi visual hingga 6 pasang hampir-duplikat
    pasangan_vis = []
    pasangan_cadangan = []
    for gid, grp in df_no_conflict.groupby("raw_group_id"):
        if len(grp) < 2:
            continue
        idxs = grp.index.to_numpy()
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                jarak = int(_popcount(H_clean_all[ia, 0] ^ H_clean_all[ib]).min())
                if jarak <= cfg.near_dup_hamming_max:
                    if jarak > 0:
                        pasangan_vis.append((ia, ib, jarak, gid))
                    else:
                        pasangan_cadangan.append((ia, ib, jarak, gid))

    daftar_tampil_dup = (pasangan_vis + pasangan_cadangan)[:6]
    if daftar_tampil_dup:
        n_pair = len(daftar_tampil_dup)
        fig, axes = plt.subplots(n_pair, 2, figsize=(7, 2.5 * n_pair))
        if n_pair == 1:
            axes = np.expand_dims(axes, axis=0)
        for row_i, (ia, ib, jarak, gid) in enumerate(daftar_tampil_dup):
            for col_j, idx_img in enumerate([ia, ib]):
                ax = axes[row_i, col_j]
                row_df = df_no_conflict.loc[idx_img]
                ax.imshow(bf.baca_citra_rgb(row_df["filepath"]))
                ax.set_title(f"{row_df['label']} | grup {gid} | d={jarak}\n{row_df['relpath']}", fontsize=7)
                ax.axis("off")
        plt.suptitle(
            f"Verifikasi Visual Pasangan Hampir-Duplikat (ambang <= {cfg.near_dup_hamming_max})",
            fontsize=11,
            y=1.01,
        )
        plt.tight_layout()
        _simpan_atau_tampil(fig, cfg.figures_dir / "09_verifikasi_hampir_duplikat.png", cfg.show_plots)
    else:
        print("Tidak ditemukan pasangan hampir-duplikat dalam kelompok bersih untuk divisualisasikan.")

    # 6. Mode pilot: sampling utuh per kelompok
    if cfg.experiment_mode == "pilot":
        rng_pilot = np.random.default_rng(cfg.random_state)
        indeks_pilot = []
        for lbl in sorted(df_no_conflict["label"].unique()):
            sub = df_no_conflict[df_no_conflict["label"] == lbl]
            grup_unik = sub["raw_group_id"].unique().copy()
            rng_pilot.shuffle(grup_unik)
            terkumpul = 0
            for gid in grup_unik:
                anggota = sub[sub["raw_group_id"] == gid].index.tolist()
                if terkumpul == 0 or (terkumpul + len(anggota) <= cfg.pilot_max_per_class):
                    indeks_pilot.extend(anggota)
                    terkumpul += len(anggota)
                if terkumpul >= cfg.pilot_max_per_class:
                    break
        df_clean = df_no_conflict.loc[sorted(indeks_pilot)].reset_index(drop=True).copy()
        print(
            f"Mode PILOT aktif: diambil {len(df_clean)} gambar "
            f"(maks ~{cfg.pilot_max_per_class} per kelas, utuh per kelompok)."
        )
    else:
        df_clean = df_no_conflict.copy()

    _, df_clean["group_id"] = np.unique(df_clean["raw_group_id"], return_inverse=True)

    # 7. Ringkasan audit dataset per kelas
    kelas_urut = sorted(df_raw["label"].unique())
    audit_rows = []
    for lbl in kelas_urut:
        audit_rows.append(
            {
                "kelas": lbl,
                "mentah": int((df_raw["label"] == lbl).sum()),
                "setelah_sha256": int((df_after_sha["label"] == lbl).sum()),
                "setelah_buang_konflik": int((df_no_conflict["label"] == lbl).sum()),
                "bersih_akhir": int((df_clean["label"] == lbl).sum()),
                "jumlah_kelompok_bersih": int(df_clean.loc[df_clean["label"] == lbl, "group_id"].nunique()),
            }
        )

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(cfg.results_dir / "09_dataset_audit_summary.csv", index=False)
    print("\nRingkasan audit dataset:")
    print(df_audit.to_string(index=False))

    jumlah_kelompok_multi_bersih = int((df_clean["group_id"].value_counts() > 1).sum())
    counts_clean = df_clean["label"].value_counts()
    rasio_imbalance_clean = float(counts_clean.max() / counts_clean.min())
    durasi_dedup = time.perf_counter() - t0_dedup

    print(
        f"Total gambar bersih: {len(df_clean)} dalam {df_clean['group_id'].nunique()} kelompok "
        f"({jumlah_kelompok_multi_bersih} kelompok berukuran > 1)."
    )
    print(f"Rasio ketidakseimbangan kelas (bersih): {rasio_imbalance_clean:.2f}x")

    audit_stats = {
        "n_raw": int(len(df_raw)),
        "n_raw_classes": int(df_raw["label"].nunique()),
        "n_sha_dup_dibuang": int(n_sha_dup_dibuang),
        "n_sha_konflik_dibuang": int(n_sha_konflik_dibuang),
        "n_dhash_konflik_grup": int(n_dhash_konflik_grup),
        "n_dhash_konflik_img": int(n_dhash_konflik_img),
        "n_clean": int(len(df_clean)),
        "n_clean_groups": int(df_clean["group_id"].nunique()),
        "jumlah_kelompok_multi_bersih": jumlah_kelompok_multi_bersih,
        "rasio_imbalance_clean": rasio_imbalance_clean,
        "durasi_dedup": float(durasi_dedup),
    }
    return df_clean, audit_stats


def bagi_tiga(y: np.ndarray, groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Membagi indeks menjadi latih (~71%), validasi (~14%), dan uji (~14%) secara sadar-kelompok."""
    idx = np.arange(len(y))
    a, uji = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(idx, y, groups))
    b, c = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(a, y[a], groups[a]))
    return np.sort(a[b]), np.sort(a[c]), np.sort(uji)


def hitung_cache_signature(
    cfg: PipelineConfig,
    df_clean: pd.DataFrame,
    groups: np.ndarray,
    latih_idx: np.ndarray,
    val_idx: np.ndarray,
    uji_idx: np.ndarray,
) -> str:
    """Menghasilkan tanda tangan SHA-256 unik untuk memvalidasi cache fitur."""
    sig_obj = {
        "feature_version": bf.FEATURE_VERSION,
        "experiment_mode": cfg.experiment_mode,
        "random_state": cfg.random_state,
        "near_dup_hamming_max": cfg.near_dup_hamming_max,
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
        "paths": df_clean["relpath"].tolist(),
        "labels": df_clean["label"].tolist(),
        "groups": groups.tolist(),
        "latih_idx": latih_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "uji_idx": uji_idx.tolist(),
    }
    return hashlib.sha256(json.dumps(sig_obj, sort_keys=True).encode("utf-8")).hexdigest()


def bagi_data_sadar_kelompok(
    cfg: PipelineConfig,
    df_clean: pd.DataFrame,
    audit_stats: dict,
) -> dict:
    """Melakukan pembagian latih/validasi/uji sadar-kelompok dan menyimpan metadata persiapan."""
    assert cfg.results_dir is not None
    le = LabelEncoder()
    y = le.fit_transform(df_clean["label"].to_numpy())
    classes = list(le.classes_)
    groups = df_clean["group_id"].to_numpy()

    latih_idx, val_idx, uji_idx = bagi_tiga(y, groups, cfg.random_state)

    set_g_latih = set(groups[latih_idx].tolist())
    set_g_val = set(groups[val_idx].tolist())
    set_g_uji = set(groups[uji_idx].tolist())

    assert set_g_latih.isdisjoint(set_g_val), "Kebocoran kelompok antara latih dan validasi!"
    assert set_g_latih.isdisjoint(set_g_uji), "Kebocoran kelompok antara latih dan uji!"
    assert set_g_val.isdisjoint(set_g_uji), "Kebocoran kelompok antara validasi dan uji!"
    assert len(latih_idx) + len(val_idx) + len(uji_idx) == len(df_clean)

    total_clean = len(df_clean)
    print("\nUkuran partisi aktual (StratifiedGroupKFold 7 -> 6, sekitar 71/14/14):")
    for nama_p, p_idx in [("Latih", latih_idx), ("Validasi", val_idx), ("Uji", uji_idx)]:
        print(
            f"  {nama_p:10s}: {len(p_idx):4d} gambar ({len(p_idx) / total_clean * 100:.2f}%), "
            f"{len(set(groups[p_idx].tolist())):4d} kelompok"
        )

    split_series = np.empty(total_clean, dtype=object)
    split_series[latih_idx] = "latih"
    split_series[val_idx] = "validasi"
    split_series[uji_idx] = "uji"

    df_clean = df_clean.copy()
    df_clean["split"] = split_series
    df_clean["y"] = y

    tabel_split = pd.crosstab(df_clean["label"], df_clean["split"]).reindex(
        columns=["latih", "validasi", "uji"], fill_value=0
    )
    tabel_split["total"] = tabel_split.sum(axis=1)
    tabel_split.to_csv(cfg.results_dir / "10_pembagian_data_per_kelas.csv")
    print("\nDistribusi kelas per partisi:")
    print(tabel_split)

    for partisi_col in ["latih", "validasi", "uji"]:
        kelas_sedikit = tabel_split.index[tabel_split[partisi_col] < 5].tolist()
        if kelas_sedikit:
            print(f"[PERINGATAN] Partisi '{partisi_col}' memiliki < 5 sampel pada kelas: {kelas_sedikit}")

    def _entri_split(indices: np.ndarray) -> list[dict]:
        return [
            {
                "idx": int(i),
                "relpath": df_clean.loc[i, "relpath"],
                "label": df_clean.loc[i, "label"],
                "group_id": int(df_clean.loc[i, "group_id"]),
            }
            for i in indices
        ]

    splits_payload = {
        "experiment_mode": cfg.experiment_mode,
        "random_state": cfg.random_state,
        "classes": classes,
        "counts": {
            "latih": int(len(latih_idx)),
            "validasi": int(len(val_idx)),
            "uji": int(len(uji_idx)),
        },
        "latih": _entri_split(latih_idx),
        "validasi": _entri_split(val_idx),
        "uji": _entri_split(uji_idx),
    }
    with open(cfg.results_dir / "dataset_splits.json", "w", encoding="utf-8") as f:
        json.dump(splits_payload, f, indent=2, ensure_ascii=False)

    df_clean.to_csv(cfg.results_dir / "dataset_clean.csv", index=False)

    cache_signature = hitung_cache_signature(cfg, df_clean, groups, latih_idx, val_idx, uji_idx)
    prep_meta = {
        "experiment_mode": cfg.experiment_mode,
        "random_state": cfg.random_state,
        "classes": classes,
        "counts": splits_payload["counts"],
        "cache_signature": cache_signature,
        "audit_stats": audit_stats,
    }
    with open(cfg.results_dir / "prep_metadata.json", "w", encoding="utf-8") as f:
        json.dump(prep_meta, f, indent=2, ensure_ascii=False)

    return prep_meta


def jalankan_persiapan_data(cfg: PipelineConfig) -> dict:
    """Menjalankan inventarisasi, EDA, deduplikasi, dan pembagian data secara berurutan."""
    df_raw = inventarisasi_dataset(cfg)
    eksplorasi_data(cfg, df_raw)
    df_clean, audit_stats = bersihkan_dan_kelompokkan(cfg, df_raw)
    return bagi_data_sadar_kelompok(cfg, df_clean, audit_stats)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Inventarisasi, deduplikasi, dan pembagian dataset batik.")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela grafik selain menyimpan PNG.")
    args = parser.parse_args(argv)

    cfg = PipelineConfig(experiment_mode=args.mode, show_plots=args.show)
    siapkan_lingkungan(cfg)
    jalankan_persiapan_data(cfg)


if __name__ == "__main__":
    main()
