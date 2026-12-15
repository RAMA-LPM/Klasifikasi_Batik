"""Modul praproses dan ekstraksi fitur bersama untuk klasifikasi motif batik."""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps
from skimage.feature import graycomatrix, graycoprops, hog

FEATURE_VERSION = "1.0"

IMAGE_SIZE = 128
GLCM_LEVELS = 32
GLCM_DISTANCES = [1, 2, 4]
GLCM_ANGLES_DEG = [0, 45, 90, 135]
GLCM_PROPERTIES = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
HOG_TRANSFORM_SQRT = True


def baca_citra_rgb(sumber):
    """Membaca path berkas atau objek PIL.Image dengan EXIF transpose dan konversi aman ke RGB uint8."""
    if isinstance(sumber, (str, Path)):
        with Image.open(sumber) as img:
            img_trans = ImageOps.exif_transpose(img)
            if img_trans.mode == "P" and "transparency" in img_trans.info:
                img_rgba = img_trans.convert("RGBA")
                latar = Image.new("RGBA", img_rgba.size, (255, 255, 255, 255))
                img_rgb = Image.alpha_composite(latar, img_rgba).convert("RGB")
            elif img_trans.mode in ("RGBA", "LA"):
                img_rgba = img_trans.convert("RGBA")
                latar = Image.new("RGBA", img_rgba.size, (255, 255, 255, 255))
                img_rgb = Image.alpha_composite(latar, img_rgba).convert("RGB")
            else:
                img_rgb = img_trans.convert("RGB")
            arr = np.asarray(img_rgb, dtype=np.uint8)
    elif isinstance(sumber, Image.Image):
        img_trans = ImageOps.exif_transpose(sumber)
        if img_trans.mode in ("RGBA", "LA") or (img_trans.mode == "P" and "transparency" in img_trans.info):
            img_rgba = img_trans.convert("RGBA")
            latar = Image.new("RGBA", img_rgba.size, (255, 255, 255, 255))
            img_rgb = Image.alpha_composite(latar, img_rgba).convert("RGB")
        else:
            img_rgb = img_trans.convert("RGB")
        arr = np.asarray(img_rgb, dtype=np.uint8)
    else:
        raise TypeError(f"Sumber citra harus berupa path atau PIL.Image, diterima: {type(sumber)}")

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Bentuk citra RGB tidak valid: {arr.shape}")
    return arr


def crop_persegi_tengah(rgb):
    """Memotong citra secara persegi tepat di bagian tengah."""
    tinggi, lebar = rgb.shape[:2]
    sisi = min(tinggi, lebar)
    y0 = (tinggi - sisi) // 2
    x0 = (lebar - sisi) // 2
    return rgb[y0 : y0 + sisi, x0 : x0 + sisi]


def praproses_citra(sumber, ukuran=IMAGE_SIZE):
    """Membaca citra, melakukan crop persegi tengah, resize ke ukuran target, dan konversi ke grayscale uint8."""
    rgb = baca_citra_rgb(sumber)
    persegi = crop_persegi_tengah(rgb)
    sisi_awal = persegi.shape[0]
    if sisi_awal == ukuran:
        rgb_kecil = persegi.copy()
    elif sisi_awal > ukuran:
        rgb_kecil = cv2.resize(persegi, (ukuran, ukuran), interpolation=cv2.INTER_AREA)
    else:
        rgb_kecil = cv2.resize(persegi, (ukuran, ukuran), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rgb_kecil, cv2.COLOR_RGB2GRAY)
    return rgb_kecil, gray


def nama_fitur_glcm(distances=GLCM_DISTANCES, properties=GLCM_PROPERTIES):
    """Mengembalikan daftar nama fitur GLCM dengan urutan persis seperti vektor fitur_glcm."""
    nama = []
    for prop in properties:
        for dist in distances:
            nama.append(f"{prop}_d{dist}_mean")
            nama.append(f"{prop}_d{dist}_std")
    return nama


def fitur_glcm(
    gray,
    levels=GLCM_LEVELS,
    distances=GLCM_DISTANCES,
    angles_deg=GLCM_ANGLES_DEG,
    properties=GLCM_PROPERTIES,
    return_nan_count=False,
):
    """Mengekstraksi 30 fitur statistik GLCM (rata-rata dan simpangan baku lintas sudut)."""
    langkah = max(1, 256 // levels)
    q = np.clip(gray // langkah, 0, levels - 1).astype(np.uint8)
    angles_rad = np.deg2rad(angles_deg)
    mat = graycomatrix(
        q,
        distances=distances,
        angles=angles_rad,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    nilai_fitur = []
    for prop in properties:
        hasil_prop = graycoprops(mat, prop)  # bentuk: (len(distances), len(angles))
        for d_idx in range(len(distances)):
            baris = hasil_prop[d_idx, :]
            nilai_fitur.append(float(np.mean(baris)))
            nilai_fitur.append(float(np.std(baris)))

    vec = np.asarray(nilai_fitur, dtype=np.float64)
    tidak_berhingga = ~np.isfinite(vec)
    jml_koreksi = int(np.sum(tidak_berhingga))
    if jml_koreksi > 0:
        vec[tidak_berhingga] = 0.0

    if return_nan_count:
        return vec, jml_koreksi
    return vec


def fitur_hog(
    gray,
    orientations=HOG_ORIENTATIONS,
    pixels_per_cell=HOG_PIXELS_PER_CELL,
    cells_per_block=HOG_CELLS_PER_BLOCK,
    block_norm=HOG_BLOCK_NORM,
    transform_sqrt=HOG_TRANSFORM_SQRT,
    enforce_default_dim=True,
):
    """Mengekstraksi vektor fitur HOG (1.764 dimensi pada konfigurasi bawaan)."""
    vec = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        transform_sqrt=transform_sqrt,
        feature_vector=True,
    ).astype(np.float64)

    is_default = (
        gray.shape == (IMAGE_SIZE, IMAGE_SIZE)
        and orientations == HOG_ORIENTATIONS
        and tuple(pixels_per_cell) == tuple(HOG_PIXELS_PER_CELL)
        and tuple(cells_per_block) == tuple(HOG_CELLS_PER_BLOCK)
    )
    if enforce_default_dim and is_default:
        assert len(vec) == 1764, f"Dimensi HOG bawaan harus 1764, diperoleh {len(vec)}"

    tidak_berhingga = ~np.isfinite(vec)
    if np.any(tidak_berhingga):
        vec[tidak_berhingga] = 0.0
    return vec


def ekstrak_fitur(gray, jenis="GLCM + HOG"):
    """Mengekstraksi fitur: 'GLCM', 'HOG', atau 'GLCM + HOG' (sistem ini memakai 'GLCM + HOG')."""
    if jenis == "GLCM":
        return fitur_glcm(gray)
    if jenis == "HOG":
        return fitur_hog(gray)
    if jenis == "GLCM + HOG":
        g = fitur_glcm(gray)
        h = fitur_hog(gray)
        return np.concatenate([g, h]).astype(np.float64)
    raise ValueError(f"Jenis fitur tidak dikenal: {jenis}")


def fitur_dari_path(path, jenis="GLCM + HOG", ukuran=IMAGE_SIZE):
    """Menjalankan praproses dan ekstraksi fitur lengkap dari sebuah path berkas."""
    _, gray = praproses_citra(path, ukuran=ukuran)
    return ekstrak_fitur(gray, jenis=jenis)


def hitung_dhash_varian(pil_gray):
    """Menghitung 8 nilai dHash 64-bit (4 rotasi x 2 flip) untuk deteksi hampir-duplikat."""
    if pil_gray.mode != "L":
        pil_gray = pil_gray.convert("L")
    hasil = []
    for k in range(4):
        rot = pil_gray.rotate(90 * k, expand=True)
        for flip in (False, True):
            cur = rot.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else rot
            kecil = np.asarray(cur.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
            bit = (kecil[:, 1:] > kecil[:, :-1]).flatten()  # 64 bit
            hasil.append(np.packbits(bit).view(np.uint64)[0])
    return np.array(hasil, dtype=np.uint64)
