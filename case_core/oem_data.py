from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / ".local" / "oem"
# 使用巴黎子集附带的 train.txt 和 val.txt，固定样本以便跨设备复现。
TRAIN_TILES = tuple(f"paris_{index}" for index in (1, 2, 11, 12, 13, 18, 19, 20))
VALIDATION_TILES = tuple(f"paris_{index}" for index in (10, 14, 23, 32, 34, 54, 62))
PARIS_TEST_TILES = tuple(f"paris_{index}" for index in (7, 15, 17, 26, 35, 40, 56, 68))


def tile_files(root: Path, tile_id: str) -> tuple[Path, Path]:
    return root / "images" / f"{tile_id}.tif", root / "labels" / f"{tile_id}.tif"

# OpenEarthMap v1 (Zenodo 7223446). Each additional city contributes six train
# tiles and one validation tile. Never include either external test city.
CITY_NAMES = {
    "paris": "巴黎", "austin": "奥斯汀", "tokyo": "东京", "vienna": "维也纳",
    "melbourne": "墨尔本", "accra": "阿克拉", "rio": "里约热内卢", "aachen": "亚琛",
}
EXTRA_TILES = {
    "austin": ((8, 20, 48, 41, 45, 24), 46),
    "tokyo": ((5, 30, 58, 29, 17, 37), 27),
    "vienna": ((45, 1, 15, 46, 8, 56), 44),
    "melbourne": ((15, 53, 36, 47, 34, 44), 7),
    "accra": ((33, 9, 32, 52, 53, 66), 56),
    "rio": ((32, 21, 28, 25, 10, 5), 2),
    "aachen": ((13, 67, 12, 63, 27, 16), 39),
}
MULTICITY_TRAIN = TRAIN_TILES + tuple(
    f"{city}_{index}" for city, (indices, _) in EXTRA_TILES.items() for index in indices
)
EXTRA_VALIDATION = tuple(f"{city}_{index}" for city, (_, index) in EXTRA_TILES.items())
MULTICITY_VALIDATION = VALIDATION_TILES + EXTRA_VALIDATION
