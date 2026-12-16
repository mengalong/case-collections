"""V4 的区域特征与第二阶段预测。此文件中的推理路径只读取影像。"""

from dataclasses import dataclass

import cv2
import numpy as np

from .building_metrics import blue_pixels
from .obia import describe_regions, superpixels
from .segmentation import OEM_NAMES, forest_features, model_columns


STRATEGIES = {
    "metric": "真实物理尺寸", "context": "空间上下文", "geometry": "几何形状增强",
    "targeted": "分类困难样本", "verify": "建筑二次判别",
}
BASE = "V4.0 区域基线"
ERROR_PAIRS = {(4, 8): "道路→建筑", (3, 8): "开发建设空间→建筑", (8, 6): "建筑→水体",
               (6, 8): "水体→建筑", (8, 4): "建筑→道路"}
DEFAULT_WEIGHTS = (2.5, 1.8, 2.5, 2., 1.5)
SCALES = (15, 41, 101)
PROBS = tuple(f"初判 · {name}" for name in OEM_NAMES[1:])
EXTRA = {
    "metric": ("区域面积 m²", "宽 m", "高 m", "周长 m", "地面长宽比", "5 米邻域亮度差", "15 米邻域亮度差"),
    "geometry": ("直线覆盖率", "角点响应", "偏蓝比例", "蓝色连片像素", "蓝色连片填充率",
                 *(f"{k} px · {name}" for k in SCALES for name in ("平行边强度", "正交边强度", "边缘密度"))),
    "context": (*PROBS, *(f"{k} px · {name}概率" for k in SCALES for name in OEM_NAMES[1:]),
                *(f"{k} px · {name}占比" for k in SCALES for name in ("道路", "建筑", "水体"))),
    "verify": ("候选面积 m²", "候选长宽比", "候选填充率", "候选平均建筑概率", "候选峰值建筑概率",
               "附近道路概率", "附近建筑概率"),
}


def columns(groups, size, strategies):
    names = model_columns(groups, size)
    if "verify" in strategies and "context" not in strategies:
        names += PROBS
    return names + tuple(col for key, block in EXTRA.items() if key in strategies for col in block)


def stack_needed(strategies):
    return bool({"context", "verify"} & set(strategies))


def _mean(ids, values):
    valid = ids >= 0
    index = ids[valid]
    count = np.bincount(index)
    return np.column_stack([np.bincount(index, weights=value[valid]) / count for value in values]).astype("f")


def _metric(raster, ids, gray):
    resolution = raster.pixel_size()
    if not resolution or not all(np.isfinite(v) and v > 0 for v in resolution):
        raise ValueError("物理尺寸特征需要带有效地理坐标的影像")
    dx, dy, area = resolution
    y, x = np.where(ids >= 0)
    index = ids[y, x]
    counts = np.bincount(index)
    spans = []
    for axis, step in ((x, dx), (y, dy)):
        lo, hi = np.full(len(counts), max(ids.shape)), np.zeros(len(counts))
        np.minimum.at(lo, index, axis)
        np.maximum.at(hi, index, axis)
        spans.append((hi - lo + 1) * step)
    w, h = spans
    pad = np.pad(ids, 1, constant_values=-1)
    perimeter = sum(np.bincount(index, weights=(ids != other)[y, x]) * length for other, length in (
        (pad[2:, 1:-1], dx), (pad[:-2, 1:-1], dx), (pad[1:-1, 2:], dy), (pad[1:-1, :-2], dy)))
    changes = []
    for meters in (5, 15):
        kernel = tuple(min(511, 2 * round(meters / step / 2) + 1) for step in (dx, dy))
        changes.append(gray - cv2.blur(gray, kernel))
    return np.column_stack((counts * area, w, h, perimeter, np.maximum(w, h) / np.minimum(w, h),
                            _mean(ids, changes))).astype("f")


def _geometry(raster, ids, gray):
    edges = cv2.Canny(gray.astype("uint8"), 40, 100)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 18, minLineLength=16, maxLineGap=3)
    straight = np.zeros_like(edges)
    if lines is not None:
        for x, y, u, v in lines[:, 0]:
            cv2.line(straight, (x, y), (u, v), 1, 3)
    blue = (blue_pixels(raster.image) & raster.valid).astype("uint8")
    _, components, stats, _ = cv2.connectedComponentsWithStats(blue, connectivity=8)
    area = stats[:, 4].astype("f")
    area[0] = 0
    fill = area / np.maximum(1., stats[:, 2].astype("f") * stats[:, 3])
    values = [straight, cv2.cornerMinEigenVal(gray, 5), blue, area[components], fill[components]]
    # 二倍角对平行线同向，四倍角也让垂直边同向。按梯度幅度加权。
    mag, angle = cv2.cartToPolar(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    for k in SCALES:
        kernel = (k, k)
        strength = cv2.blur(mag, kernel)
        for n in (2, 4):
            a = cv2.blur(mag * np.cos(n * angle), kernel)
            b = cv2.blur(mag * np.sin(n * angle), kernel)
            values.append(np.hypot(a, b) / (strength + 1e-5))
        values.append(strength)
    return _mean(ids, values)


@dataclass
class Regions:
    ids: np.ndarray
    base: np.ndarray
    blocks: dict
    area: float | None

    def matrix(self, strategies):
        parts = [self.base]
        if "verify" in strategies and "context" not in strategies:
            parts.append(self.blocks["probs"])
        parts.extend(self.blocks[key] for key in EXTRA if key in strategies)
        return np.column_stack(parts) if len(parts) > 1 else self.base


def extract(raster, groups, size, strategies):
    ids = superpixels(raster.image, raster.valid, size)
    base = describe_regions(ids, forest_features(raster.image, groups), size)
    gray = cv2.cvtColor(raster.image, cv2.COLOR_RGB2GRAY).astype("f")
    blocks = {}
    if "metric" in strategies:
        blocks["metric"] = _metric(raster, ids, gray)
    if "geometry" in strategies:
        blocks["geometry"] = _geometry(raster, ids, gray)
    resolution = raster.pixel_size()
    return Regions(ids, base, blocks, resolution[2] if resolution else None)


def aligned_proba(model, features):
    probabilities = np.zeros((len(features), len(OEM_NAMES)), dtype="f")
    probabilities[:, model.classes_.astype(int)] = model.predict_proba(features)
    return probabilities


def add_context(tile, probabilities, strategies):
    """可在留折训练图或未知图上调用。每个区域共享同一组初判概率。"""
    ids = tile.ids
    tile.blocks["probs"] = probabilities[:, 1:]
    valid = ids >= 0
    building = probabilities[:, 8]
    if "context" in strategies:
        # 在 1/3 尺度的概率栅格上汇总邻域，忽略无效部分。
        grid = ids[::3, ::3]
        known = (grid >= 0).astype("f")
        area = np.bincount(ids[valid])
        y, x = np.where(valid)
        cy, cx = (np.rint(np.bincount(ids[valid], weights=a) / area / 3).astype(int).clip(0, limit - 1)
                  for a, limit in zip((y, x), grid.shape))
        raw = probabilities[grid, 1:] * known[..., None]
        top = probabilities.argmax(1)[grid]
        masks = np.stack([(top == c) * known for c in (4, 8, 6)], axis=2)
        means, fractions = [], []
        for k in SCALES:
            kernel = (k // 6 * 2 + 1,) * 2
            weight = np.maximum(cv2.blur(known, kernel)[cy, cx, None], 1e-6)
            means.append(cv2.blur(raw, kernel)[cy, cx] / weight)
            fractions.append(cv2.blur(masks, kernel)[cy, cx] / weight)
        tile.blocks["context"] = np.column_stack([probabilities[:, 1:], *means, *fractions])
    if "verify" in strategies:
        if not tile.area or not np.isfinite(tile.area) or tile.area <= 0:
            raise ValueError("建筑二次判别需要有效的地面分辨率")
        # 用宽松阈值连接疑似屋顶，所有区域都参加二次判别，弱候选仍有机会被找回。
        mask = ((building[ids] >= .30) & valid).astype("uint8")
        n, connected, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        width, height, area = stats[:, 2:5].astype("f").T
        scores = building[ids] * valid
        peak = np.zeros(n, dtype="f")
        np.maximum.at(peak, connected, scores)
        avg = np.bincount(connected.ravel(), weights=scores.ravel(), minlength=n) / np.maximum(area, 1)
        shape = np.column_stack((area * tile.area, np.maximum(width, height) / np.maximum(1, np.minimum(width, height)),
                                 area / np.maximum(width * height, 1), avg, peak))
        shape[0] = 0
        region_components = np.zeros(len(building), dtype=int)
        np.maximum.at(region_components, ids[valid], connected[valid])
        near = _mean(ids, [cv2.blur(probabilities[ids, c] * valid, (51, 51)) for c in (4, 8)])
        tile.blocks["verify"] = np.column_stack((shape[region_components], near)).astype("f")


def predict_v4(model, raster):
    if not raster.valid.any():
        return np.zeros_like(raster.valid, dtype="uint8"), np.zeros_like(raster.valid, dtype="f")
    strategies = model.geoai_strategies_
    tile = extract(raster, model.geoai_groups_, model.geoai_region_size_, strategies)
    if stack_needed(strategies):
        first = aligned_proba(model.geoai_pilot_, tile.base)
        add_context(tile, first, strategies)
    features = tile.matrix(strategies)
    probs = aligned_proba(model, features)
    if "verify" in strategies:
        roof = model.geoai_verifier_.predict_proba(features)[:, 1]
        # 二分类器先定是否为建筑，非建筑仍由多类模型选择具体类别。
        probs[:, 8] = 0
        # 主分类器可能把全部票投给建筑，此时只在已学过的非建筑类别中回退。
        alternatives = model.classes_[model.classes_ != 8].astype(int)
        classes = alternatives[probs[:, alternatives].argmax(1)]
        confidence = probs.max(1) / np.maximum(probs.sum(1), 1e-8) * (1 - roof)
        classes[roof >= .5] = 8
        confidence[roof >= .5] = roof[roof >= .5]
    else:
        classes, confidence = probs.argmax(1), probs.max(1)
    valid = raster.valid
    labels, certainty = np.zeros(valid.shape, dtype="uint8"), np.zeros(valid.shape, dtype="f")
    labels[valid] = classes[tile.ids[valid]]
    certainty[valid] = confidence[tile.ids[valid]]
    return labels, certainty
