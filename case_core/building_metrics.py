"""专项指标保留分子和分母，跨图累加像素后再算比例。"""

import cv2
import numpy as np


SPECIAL = {
    "road_fp": ("道路误报率", "真实道路中，被当成建筑的像素比例。道路标注不区分车辆。"),
    "developed_fp": ("开发建设空间误报率", "开发建设空间中，被当成建筑的像素比例。"),
    "blue_water": ("偏蓝建筑误判水体率", "参考建筑中明显偏蓝的像素，有多少被当成水体。颜色筛选不能覆盖全部蓝屋顶。"),
    "small_recall": ("小建筑像素召回率", "小于 50 平方米的参考建筑连通区域中，找回了多少建筑像素。相邻建筑可能连在一起。"),
}
LOWER_BETTER = {"road_fp", "developed_fp", "blue_water"}


def blue_pixels(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    return (b >= 80) & (b - r >= 30) & (b - g >= 15)


def small_buildings(actual, pixel_size):
    if not pixel_size or not np.isfinite(pixel_size[2]) or pixel_size[2] <= 0:
        return np.zeros_like(actual)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(actual.astype(np.uint8), connectivity=4)
    return actual & (stats[:, 4][ids] * pixel_size[2] < 50)


def diagnostic_counts(raster, reference, prediction):
    actual = raster.valid & (reference == 8)
    blue = actual & blue_pixels(raster.image)
    small = small_buildings(actual, raster.pixel_size())
    masks = (raster.valid & (reference == 4), raster.valid & (reference == 3), blue, small)
    return np.array([[(mask & (prediction == target)).sum(), mask.sum()]
                     for mask, target in zip(masks, (8, 8, 6, 8))], dtype=np.int64)


def diagnostic_scores(counts):
    return {**{k: float(a / b) if b else None for k, (a, b) in zip(SPECIAL, counts)},
            "special_counts": dict(zip(SPECIAL, counts.tolist()))}
