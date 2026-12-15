"""Create or verify the local Paris random-forest checkpoint."""

from case_core.forest_checkpoint import load_or_train_forest
from case_core.oem_data import DATA_DIR, TRAIN_TILES


if __name__ == "__main__":
    checkpoint = load_or_train_forest(DATA_DIR, TRAIN_TILES)
    status = "已从磁盘加载" if checkpoint.reused else "已训练并保存"
    print(f"{status}：{checkpoint.path}")
