from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / ".local" / "oem"
# 使用巴黎子集附带的 train.txt 和 val.txt，固定样本以便跨设备复现。
TRAIN_TILES = tuple(f"paris_{index}" for index in (1, 2, 11, 12, 13, 18, 19, 20))
VALIDATION_TILES = tuple(f"paris_{index}" for index in (10, 14, 23, 32, 34, 54, 62))
PARIS_TEST_TILES = tuple(f"paris_{index}" for index in (7, 15, 17, 26, 35, 40, 56, 68))


def tile_files(root: Path, tile_id: str) -> tuple[Path, Path]:
    return root / "images" / f"{tile_id}.tif", root / "labels" / f"{tile_id}.tif"
