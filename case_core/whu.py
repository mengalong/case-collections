"""WHU-CD 官方测试区。按 23 列的发布顺序拼接四块 512 像素影像。"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window

from .oem_data import DATA_DIR
from .segmentation import Raster

ROOT = DATA_DIR.parent / "whu"
DATA = ROOT / "data"
INDEX = json.loads(Path(__file__).with_name("whu_index.json").read_text())
SCENES = tuple(INDEX["scenes"])
YEARS = (2012, 2016)
SIDE = 1024


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def filename(key):
    return DATA / (key + (".tfw" if key.startswith("tfw") else ".tif"))


def sources(scene):
    if scene not in SCENES:
        raise ValueError("未知的 WHU-CD 测试区")
    return [f"{year}_{scene+j}" for year in YEARS for j in (0, 1, 23, 24)] + [
        "before",
        "after",
        "change",
        "tfw12",
        "tfw16",
    ]


def verified(key):
    path = filename(key)
    _, _, size, sha = INDEX["files"][key]
    return path.is_file() and path.stat().st_size == size and digest(path) == sha


@dataclass
class Scene:
    number: int
    old: Raster
    new: Raster
    history: np.ndarray
    reference: np.ndarray
    change: np.ndarray


def load_scene(scene):
    for key in sources(scene):
        if not verified(key):
            raise ValueError(f"{filename(key).name} 缺失或 SHA-256 不符，请运行 python -m scripts.whu")
    row, col = divmod(scene, 23)
    window = Window(col * 512, row * 512, SIDE, SIDE)
    masks = {}
    with rasterio.open(filename("after")) as src:
        crs = src.crs
        grid = src.window_transform(window)
        origin = src.transform
        if crs is None or crs.to_epsg() != 2193 or not np.allclose(src.res, (0.2, 0.2)):
            raise ValueError("2016 参考网格不符合 NZTM2000 数据定义")
    for key in ("before", "after", "change"):
        with rasterio.open(filename(key)) as src:
            if (src.crs and src.crs != crs) or not src.transform.almost_equals(origin, precision=0.06):
                raise ValueError(f"{key} 标注未对齐")
            data = src.read(1, window=window)
            if data.shape != (SIDE, SIDE) or not np.isin(data, [0, 1]).all():
                raise ValueError(f"{key} 标注范围或编码异常")
            masks[key] = data.astype(bool)
    images = []
    for year in YEARS:
        tfw = np.loadtxt(filename(f"tfw{year%100}"))
        if not np.allclose(tfw, [0.2, 0, 0, -0.2, origin.c + 0.1, origin.f - 0.1], rtol=0, atol=0.06):
            raise ValueError("影像原点与标注偏移过大")
        rgb = np.empty((SIDE, SIDE, 3), np.uint8)
        for i, j in enumerate((0, 1, 23, 24)):
            y, x = divmod(i, 2)
            with Image.open(filename(f"{year}_{scene+j}")) as image:
                if image.size != (512, 512) or image.mode != "RGB":
                    raise ValueError("需要 512 × 512 的 RGB 影像")
                rgb[y * 512 : y * 512 + 512, x * 512 : x * 512 + 512] = np.asarray(image)
        # 仅选取完整内区瓦片，沿用官方配对，无重采样。
        images.append(Raster(rgb, np.ones((SIDE, SIDE), bool), grid, crs))
    return Scene(scene, *images, masks["before"], masks["after"], masks["change"])
