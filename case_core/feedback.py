"""本地人工纠错库。保留原始标签，按影像摘要核对训练快照。"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .oem_data import DATA_DIR, MULTICITY_TRAIN, MULTICITY_VALIDATION, tile_files
from .segmentation import OEM_NAMES, read_oem_image

LIBRARY = DATA_DIR.parent / "feedback"
ALLOWED = frozenset(MULTICITY_TRAIN + MULTICITY_VALIDATION)


def image_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def correction_mask(record, raster):
    from .annotation_lab import rasterize_building
    category = record["category"]
    if type(category) is not int or not 1 <= category < len(OEM_NAMES):
        raise ValueError("请选择一个有效地物类别")
    mask = (rasterize_building(record["vertices"], raster.valid.shape, category) == category) & raster.valid
    if not mask.any():
        raise ValueError("圈选区域没有覆盖有效像素")
    return mask


def save_correction(tile, vertices, category, reason, model, *, root=DATA_DIR, library=LIBRARY):
    if tile not in ALLOWED:
        raise ValueError("仅允许在训练或验证影像上保存纠错，留出与应用测试影像受保护。")
    image = tile_files(root, tile)[0]
    entry = dict(tile=tile, vertices=vertices, category=category, reason=reason, model=model,
                 image_sha256=image_digest(image), created=datetime.now(timezone.utc).isoformat(), id=uuid4().hex)
    entry["pixels"] = int(correction_mask(entry, read_oem_image(image)).sum())
    library.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=library) as temp:
        path = Path(temp) / (entry["id"] + ".json")
        path.write_text(json.dumps(entry, ensure_ascii=False, indent=2, allow_nan=False))
        path.rename(library / path.name)
    return entry


def load_corrections(library=LIBRARY):
    records = []
    for path in library.glob("*.json"):
        row = json.loads(path.read_text())
        if row["tile"] not in ALLOWED or row["id"] != path.stem:
            raise ValueError(f"纠错文件的影像或编号无效：{path.name}")
        records.append(row)
    return sorted(records, key=lambda row: row["created"])


def split_feedback(rows, training, validation):
    """原验证瓦片只用人工圈出的区域，全图从本轮评估剔除。"""
    if any(row["tile"] not in ALLOWED for row in rows):
        raise ValueError("禁止使用留出或应用测试影像训练")
    active = [row for row in rows if row["tile"] in (*training, *validation)]
    moved = tuple(t for t in validation if any(r["tile"] == t for r in active))
    remaining = tuple(t for t in validation if t not in moved)
    if not active or not remaining:
        raise ValueError("当前划分需要至少一条可用纠错和一张未用于纠错的验证图")
    return active, moved, remaining
