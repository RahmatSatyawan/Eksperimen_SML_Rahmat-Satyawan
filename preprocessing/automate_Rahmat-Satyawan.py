"""
automate_Rahmat-Satyawan.py
======================
Skrip otomatisasi preprocessing dataset Flowers Recognition.
Mengkonversi langkah-langkah dari notebook eksperimen menjadi fungsi yang
dapat dijalankan secara otomatis untuk menghasilkan data siap latih.

Cara penggunaan:
    python automate_Rahmat-Satyawan.py --src <path_ke_flowers> --dest flowers_preprocessing

Output:
    flowers_preprocessing/
        train/   (5 subfolder kelas)
        validation/
        test/
        metadata.json
"""

import os
import shutil
import random
import json
import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image

# ── Konfigurasi Logging ───────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# ── Konstanta Default ─────────────────────────────────────────────────────────
IMG_HEIGHT   = 200
IMG_WIDTH    = 200
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
SEED         = 42
VALID_EXTS   = ('.jpg', '.jpeg', '.png', '.bmp')


# ─────────────────────────────────────────────────────────────────────────────
def validate_dataset(src_dir: str) -> list[str]:
    """
    Validasi struktur direktori dataset.
    Returns daftar nama kelas yang ditemukan.
    """
    src_path = Path(src_dir)
    if not src_path.exists():
        raise FileNotFoundError(f"Direktori tidak ditemukan: {src_dir}")

    class_names = [
        d for d in sorted(os.listdir(src_dir))
        if os.path.isdir(os.path.join(src_dir, d))
    ]

    if len(class_names) == 0:
        raise ValueError(f"Tidak ada subfolder kelas di: {src_dir}")

    logger.info(f"Dataset valid. Kelas ditemukan ({len(class_names)}): {class_names}")
    return class_names


def split_dataset(src_dir: str, dest_dir: str,
                  train_ratio: float = TRAIN_RATIO,
                  val_ratio: float   = VAL_RATIO,
                  test_ratio: float  = TEST_RATIO,
                  seed: int          = SEED) -> dict:
    """
    Membagi dataset ke dalam split train/validation/test.

    Args:
        src_dir    : Direktori sumber berisi subfolder per kelas.
        dest_dir   : Direktori tujuan untuk menyimpan hasil split.
        train_ratio: Proporsi data train (default 0.70).
        val_ratio  : Proporsi data validasi (default 0.15).
        test_ratio : Proporsi data test (default 0.15).
        seed       : Random seed untuk reproducibility.

    Returns:
        dict berisi statistik jumlah gambar per split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "train_ratio + val_ratio + test_ratio harus = 1.0"

    random.seed(seed)
    dest_path = Path(dest_dir)

    # Bersihkan direktori tujuan jika sudah ada
    if dest_path.exists():
        shutil.rmtree(dest_dir)
        logger.info(f"Direktori lama dihapus: {dest_dir}")

    for split in ['train', 'validation', 'test']:
        os.makedirs(dest_path / split, exist_ok=True)

    stats = {'train': 0, 'validation': 0, 'test': 0}

    for cls in sorted(os.listdir(src_dir)):
        cls_src = os.path.join(src_dir, cls)
        if not os.path.isdir(cls_src):
            continue

        images = [
            f for f in os.listdir(cls_src)
            if f.lower().endswith(VALID_EXTS)
        ]
        if not images:
            logger.warning(f"Kelas '{cls}' tidak memiliki gambar yang valid. Dilewati.")
            continue

        random.shuffle(images)
        n        = len(images)
        n_train  = int(n * train_ratio)
        n_val    = int(n * val_ratio)

        splits = {
            'train'     : images[:n_train],
            'validation': images[n_train:n_train + n_val],
            'test'      : images[n_train + n_val:]
        }

        for split_name, split_files in splits.items():
            split_cls_dir = dest_path / split_name / cls
            os.makedirs(split_cls_dir, exist_ok=True)
            for f in split_files:
                shutil.copy2(os.path.join(cls_src, f), split_cls_dir / f)
            stats[split_name] += len(split_files)
            logger.debug(f"  [{split_name}] {cls}: {len(split_files)} gambar disalin.")

    logger.info("Split selesai:")
    for split_name, count in stats.items():
        logger.info(f"  {split_name:12s}: {count} gambar")

    return stats


def save_metadata(dest_dir: str, class_names: list, stats: dict,
                  img_height: int = IMG_HEIGHT, img_width: int = IMG_WIDTH,
                  train_ratio: float = TRAIN_RATIO, val_ratio: float = VAL_RATIO,
                  test_ratio: float  = TEST_RATIO) -> str:
    """
    Simpan metadata preprocessing ke file JSON.

    Returns:
        Path ke file metadata.json yang disimpan.
    """
    # Buat class_indices (nama -> indeks)
    class_indices = {cls: idx for idx, cls in enumerate(sorted(class_names))}

    metadata = {
        'class_names'  : class_names,
        'class_indices': class_indices,
        'num_classes'  : len(class_names),
        'img_height'   : img_height,
        'img_width'    : img_width,
        'split_ratio'  : {
            'train'     : train_ratio,
            'validation': val_ratio,
            'test'      : test_ratio
        },
        'samples': stats
    }

    metadata_path = os.path.join(dest_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Metadata disimpan: {metadata_path}")
    return metadata_path


def preprocess(src_dir: str, dest_dir: str,
               train_ratio: float = TRAIN_RATIO,
               val_ratio: float   = VAL_RATIO,
               test_ratio: float  = TEST_RATIO,
               seed: int          = SEED,
               img_height: int    = IMG_HEIGHT,
               img_width: int     = IMG_WIDTH) -> dict:
    """
    Fungsi utama preprocessing end-to-end.

    Tahapan:
      1. Validasi dataset
      2. Split dataset (train/val/test)
      3. Simpan metadata JSON

    Args:
        src_dir    : Direktori sumber (folder berisi subfolder per kelas).
        dest_dir   : Direktori tujuan untuk data yang sudah diproses.
        train_ratio: Proporsi split train.
        val_ratio  : Proporsi split validasi.
        test_ratio : Proporsi split test.
        seed       : Random seed.
        img_height : Tinggi target gambar (disimpan di metadata).
        img_width  : Lebar target gambar (disimpan di metadata).

    Returns:
        dict berisi path dataset dan metadata.
    """
    logger.info("=" * 55)
    logger.info(" Memulai Preprocessing Otomatis Dataset Flowers")
    logger.info("=" * 55)
    logger.info(f"Sumber        : {src_dir}")
    logger.info(f"Tujuan        : {dest_dir}")
    logger.info(f"Split ratio   : train={train_ratio}, val={val_ratio}, test={test_ratio}")
    logger.info(f"Target ukuran : {img_height}x{img_width}")

    # 1. Validasi
    class_names = validate_dataset(src_dir)

    # 2. Split
    stats = split_dataset(
        src_dir    = src_dir,
        dest_dir   = dest_dir,
        train_ratio= train_ratio,
        val_ratio  = val_ratio,
        test_ratio = test_ratio,
        seed       = seed
    )

    # 3. Metadata
    metadata_path = save_metadata(
        dest_dir    = dest_dir,
        class_names = class_names,
        stats       = stats,
        img_height  = img_height,
        img_width   = img_width,
        train_ratio = train_ratio,
        val_ratio   = val_ratio,
        test_ratio  = test_ratio
    )

    logger.info("=" * 55)
    logger.info(" Preprocessing selesai!")
    logger.info(f" Data siap latih tersimpan di: {dest_dir}")
    logger.info("=" * 55)

    return {
        'dest_dir'     : dest_dir,
        'class_names'  : class_names,
        'stats'        : stats,
        'metadata_path': metadata_path
    }


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Automate preprocessing dataset Flowers Recognition"
    )
    parser.add_argument(
        "--src",
        type=str,
        required=True,
        help="Path ke direktori sumber (subfolder per kelas bunga)"
    )
    parser.add_argument(
        "--dest",
        type=str,
        default="flowers_preprocessing",
        help="Path ke direktori tujuan (default: flowers_preprocessing)"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=TRAIN_RATIO,
        help=f"Proporsi data train (default: {TRAIN_RATIO})"
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=VAL_RATIO,
        help=f"Proporsi data validasi (default: {VAL_RATIO})"
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=TEST_RATIO,
        help=f"Proporsi data test (default: {TEST_RATIO})"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed (default: {SEED})"
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=IMG_HEIGHT,
        help=f"Ukuran gambar (height=width, default: {IMG_HEIGHT})"
    )

    args = parser.parse_args()

    result = preprocess(
        src_dir     = args.src,
        dest_dir    = args.dest,
        train_ratio = args.train_ratio,
        val_ratio   = args.val_ratio,
        test_ratio  = args.test_ratio,
        seed        = args.seed,
        img_height  = args.img_size,
        img_width   = args.img_size
    )

    print("\nHasil preprocessing:")
    print(f"  Direktori output : {result['dest_dir']}")
    print(f"  Kelas            : {result['class_names']}")
    print(f"  Sampel train     : {result['stats']['train']}")
    print(f"  Sampel val       : {result['stats']['validation']}")
    print(f"  Sampel test      : {result['stats']['test']}")
