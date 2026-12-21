"""双期地理影像配对，使用最新影像网格对齐历史影像和建筑底图。"""
from dataclasses import dataclass

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.warp import reproject, Resampling

from .segmentation import Raster


@dataclass
class Pair:
    old: Raster
    new: Raster
    history: np.ndarray
    checks: dict


def _read(path):
    with rasterio.open(path) as src:
        if src.crs is None or src.count != 3 or any(t != "uint8" for t in src.dtypes):
            raise ValueError(f"{path.name} 需要带坐标系的三波段 8 位影像")
        return Raster(src.read().transpose(1, 2, 0), src.dataset_mask() > 0, src.transform, src.crs)


def load_pair(old_path, new_path, buildings_path):
    old, new = _read(old_path), _read(new_path)
    crs = CRS.from_user_input(new.crs)
    if not crs.is_projected or any(abs(a.unit_conversion_factor - 1) > 1e-8 for a in crs.axis_info[:2]):
        raise ValueError("最新影像请使用以米为单位的投影坐标系，以便计算面积")
    pixel_area = abs(new.transform.a * new.transform.e - new.transform.b * new.transform.d)
    if pixel_area <= 0:
        raise ValueError("影像像素网格无效")
    size = new.valid.shape
    if size[0] * size[1] > 16_777_216:
        raise ValueError("单次最多读取 1677 万像素，请先按区域切片")
    common = dict(dst_transform=new.transform, dst_crs=new.crs)
    image = np.zeros((*size, 3), dtype="uint8")
    valid = np.zeros(size, dtype="uint8")
    for band in range(3):
        reproject(old.image[:, :, band], image[:, :, band], src_transform=old.transform,
                  src_crs=old.crs, resampling=Resampling.bilinear, **common)
    reproject(old.valid.astype("uint8"), valid, src_transform=old.transform, src_crs=old.crs,
              resampling=Resampling.nearest, **common)
    with rasterio.open(buildings_path) as src:
        if src.crs is None or src.count != 1:
            raise ValueError("历史建筑底图需要带坐标系的单波段栅格")
        history = np.zeros(size, dtype="uint32")
        reproject(rasterio.band(src, 1), history, src_transform=src.transform, src_crs=src.crs,
                  resampling=Resampling.nearest, **common)
    overlap = (valid > 0) & new.valid
    if not overlap.any():
        raise ValueError("两期影像没有有效重叠区域")
    checks = dict(有效重叠像素=int(overlap.sum()), 最新有效像素=int(new.valid.sum()),
                  重叠比例=float(overlap.sum() / max(1, new.valid.sum())),
                  对齐方式="历史影像双线性重采样，底图最近邻重采样",
                  坐标系=str(new.crs), 单像素平方米=float(pixel_area), 配准说明="仅按地理坐标对齐，仍需人工核对地物边缘")
    return Pair(Raster(image, overlap, new.transform, new.crs), new, history, checks)
