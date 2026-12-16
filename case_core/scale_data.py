"""固定的 OpenEarthMap 规模实验。清单顺序也是随机采样顺序。"""

import hashlib
import json
from pathlib import Path

from .fasterseg import TEST_DIR, TEST_TILES
from .oem_data import DATA_DIR, MULTICITY_TRAIN, MULTICITY_VALIDATION, PARIS_TEST_TILES, tile_files
from .spacenet import SAMPLES, sample_files

SIZES = (50, 200, 1000)
ROOT = DATA_DIR.parent / "oem-scale"
DATA = ROOT / "data"
MANIFEST = json.loads(Path(__file__).with_name("oem_scale.json").read_text(encoding="utf-8"))


def training(size):
    if size not in SIZES:
        raise ValueError(f"不支持的训练规模 {size}")
    tiles = tuple(MANIFEST[f"training_{size}"])
    if (
        len(set(tiles)) != size
        or tiles != tuple(MANIFEST["training_1000"][:size])
        or tiles[:50] != MULTICITY_TRAIN
        or tuple(MANIFEST["validation"]) != MULTICITY_VALIDATION
        or set(tiles).intersection(MULTICITY_VALIDATION + TEST_TILES + PARIS_TEST_TILES)
        or any(t.rsplit("_", 1)[0] in {"houston", "palu", "shanghai"} for t in tiles)
    ):
        raise ValueError("训练清单顺序或独立划分不正确")
    return tiles


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pairs(size, root=DATA):
    for name in training(size) + MULTICITY_VALIDATION:
        yield from zip(tile_files(root, name), MANIFEST["sha256_image_then_label"][name], strict=True)


def external():
    for name in TEST_TILES:
        yield from zip(tile_files(TEST_DIR, name), MANIFEST["test_sha256"][name], strict=True)
    for name, hashes in SAMPLES.items():
        yield from zip(sample_files(name), hashes, strict=True)


def verify(files):
    for path, expected in files:
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"{path} 缺失或 SHA-256 不符，请重新准备数据")
