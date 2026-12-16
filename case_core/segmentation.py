from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from pyproj import Geod
from rasterio.crs import CRS
from rasterio.features import shapes
from rasterio.transform import array_bounds
from rasterio.warp import transform, transform_geom
from shapely import make_valid, orient_polygons
from shapely.affinity import affine_transform
from shapely.geometry import mapping, shape
from shapely.ops import unary_union
from sklearn.ensemble import RandomForestClassifier

from .oem_data import tile_files


OEM_NAMES = ("未标注", "裸地", "草地及灌丛", "开发建设空间", "道路", "树木", "水体", "农业用地", "建筑物")
OEM_COLORS = (
    (40, 45, 50), (128, 0, 0), (0, 255, 36), (148, 148, 148), (255, 255, 255),
    (34, 97, 38), (0, 69, 255), (75, 181, 73), (222, 31, 7),
)
OEM_BUILDING = 8
WGS84 = CRS.from_epsg(4326)
GEOD = Geod(ellps="WGS84")


@dataclass(frozen=True)
class Raster:
    image: np.ndarray
    valid: np.ndarray
    transform: Affine
    crs: CRS | None

    @property
    def bounds(self):
        return array_bounds(*self.image.shape[:2], self.transform)

    def lonlat(self, row, column):
        if self.crs is None:
            return None
        x, y = self.transform * (column + 0.5, row + 0.5)
        longitude, latitude = transform(self.crs, WGS84, [x], [y])
        return longitude[0], latitude[0]

    def pixel_size(self):
        """以影像中心像素的测地距离和面积估算分辨率。"""
        if self.crs is None:
            return None
        height, width = self.image.shape[:2]
        x, y = zip(*(self.transform * pt for pt in [
            (width // 2, height // 2), (width // 2 + 1, height // 2),
            (width // 2 + 1, height // 2 + 1), (width // 2, height // 2 + 1),
        ]))
        lon, lat = transform(self.crs, WGS84, x, y)
        across = GEOD.inv(lon[0], lat[0], lon[1], lat[1])[2]
        down = GEOD.inv(lon[0], lat[0], lon[3], lat[3])[2]
        area = abs(GEOD.polygon_area_perimeter(lon, lat)[0])
        return across, down, area


def read_oem_image(path: Path) -> Raster:
    with rasterio.open(path) as source:
        if source.count != 3 or source.dtypes != ("uint8",) * 3:
            raise ValueError(f"{path.name} 必须是三波段 8 位 RGB TIFF")
        crs = source.crs if source.transform != Affine.identity() else None
        return Raster(source.read().transpose(1, 2, 0), source.dataset_mask() != 0, source.transform, crs)


def read_oem_labels(path: Path, raster: Raster) -> np.ndarray:
    with rasterio.open(path) as source:
        if source.count != 1 or source.shape != raster.image.shape[:2]:
            raise ValueError(f"{path.name} 的标注尺寸和影像不一致")
        if raster.crs is not None and (source.crs != raster.crs or not source.transform.almost_equals(raster.transform, precision=1e-10)):
            raise ValueError(f"{path.name} 的标注和影像地理配准不一致")
        labels = source.read(1, masked=True).filled(0)
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() >= len(OEM_NAMES):
        raise ValueError(f"{path.name} 含有无效地物类别")
    return labels.astype(np.uint8)


def pixel_features(image: np.ndarray) -> np.ndarray:
    rgb = image.astype(np.float32) / 255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mean = cv2.blur(gray, (7, 7))
    spread = np.sqrt(np.maximum(cv2.blur(gray * gray, (7, 7)) - mean * mean, 0))
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return np.dstack((rgb, cv2.blur(rgb, (7, 7)), spread, cv2.magnitude(dx, dy)))


BASE_FEATURES = ("红", "绿", "蓝", "邻域红均值", "邻域绿均值", "邻域蓝均值", "灰度标准差", "Sobel 梯度")
FEATURE_GROUPS = {"multiscale": "多尺度", "color": "颜色", "texture": "纹理"}
FEATURE_COLUMNS = {
    "multiscale": tuple(f"{k}×{k} {name}" for k in (21, 51)
                        for name in ("红均值", "绿均值", "蓝均值", "灰度标准差", "平均梯度", "亮度差")),
    "color": ("色相正弦", "色相余弦", "饱和度", "明度", "Lab 亮度", "Lab 红绿", "Lab 黄蓝", "超绿指数"),
    "texture": ("局部对比度", "局部亮邻点比例", "纹理方向一致性", "平均绝对拉普拉斯响应"),
}


def feature_names(groups=()):
    if tuple(groups) != tuple(key for key in FEATURE_GROUPS if key in groups):
        raise ValueError("特征组名称或顺序有误")
    return BASE_FEATURES + tuple(name for group in groups for name in FEATURE_COLUMNS[group])


def forest_features(image, groups=()):
    """Keep the original eight columns unchanged for all existing checkpoints."""
    feature_names(groups)
    base = pixel_features(image)
    if not groups:
        return base
    rgb = np.ascontiguousarray(base[:, :, :3])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    channels = [base]
    if "multiscale" in groups:
        for k in (21, 51):
            window = (k, k)
            mean = cv2.blur(gray, window)
            std = np.sqrt(np.maximum(cv2.blur(gray * gray, window) - mean * mean, 0))
            channels.extend((cv2.blur(rgb, window), std, cv2.blur(base[:, :, 7], window), gray - mean))
    if "color" in groups:
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        angle = np.deg2rad(h)
        red, green, blue = cv2.split(rgb)
        channels.extend((s * np.sin(angle), s * np.cos(angle), s, v,
                         cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab), 2 * green - red - blue))
    if "texture" in groups:
        # Compare the centre to its eight neighbours without wrapping image edges.
        padded = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
        brighter = np.zeros_like(gray)
        contrast = np.zeros_like(gray)
        height, width = gray.shape
        for y in range(3):
            for x in range(3):
                if (y, x) != (1, 1):
                    delta = padded[y:y+height, x:x+width] - gray
                    brighter += delta > 0
                    contrast += np.abs(delta)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        xx, yy, xy = (cv2.blur(a, (9, 9)) for a in (dx * dx, dy * dy, dx * dy))
        coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-8)
        laplace = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        channels.extend((cv2.blur(contrast / 8, (9, 9)), brighter / 8, coherence, cv2.blur(laplace, (9, 9))))
    return np.dstack(channels)


def train_oem(root: Path, training_ids: tuple[str, ...]) -> RandomForestClassifier:
    rng = np.random.default_rng(42)
    features, targets = [], []
    for tile in training_ids:
        image_path, label_path = tile_files(root, tile)
        raster = read_oem_image(image_path)
        labels = read_oem_labels(label_path, raster)
        lookup = pixel_features(raster.image).reshape(-1, 8)
        for label in np.unique(labels):
            if label == 0:
                continue
            indices = np.flatnonzero(((labels == label) & raster.valid).ravel())
            if len(indices):
                sample = rng.choice(indices, min(len(indices), 600), replace=False)
                features.append(lookup[sample])
                targets.append(np.full(len(sample), label, dtype=np.uint8))
    if not targets or len(np.unique(np.concatenate(targets))) < 2:
        raise ValueError("训练瓦片至少需要两个有效地物类别")
    model = RandomForestClassifier(n_estimators=48, max_depth=15, min_samples_leaf=3, random_state=42, n_jobs=4)
    return model.fit(np.concatenate(features), np.concatenate(targets))


def model_columns(groups, region_size=0):
    if region_size:
        from .obia import REGION_COLUMNS
        return tuple(f"区域均值 · {name}" for name in feature_names(groups)) + REGION_COLUMNS
    return feature_names(groups)


def predict_oem(model, raster: Raster) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "geoai_strategies_"):
        from .forest_v4 import predict_v4
        return predict_v4(model, raster)
    size = getattr(model, "geoai_region_size_", 0)
    cube = forest_features(raster.image, getattr(model, "geoai_groups_", ()))
    if size:
        from .obia import describe_regions, superpixels
        ids = superpixels(raster.image, raster.valid, size)
        features = describe_regions(ids, cube, size)
    else:
        features = cube[raster.valid]
    del cube
    labels = np.zeros(raster.valid.shape, dtype=np.uint8)
    confidence = np.zeros(raster.valid.shape, dtype=np.float32)
    if len(features):
        probabilities = model.predict_proba(features)
        index = ids[raster.valid] if size else slice(None)
        labels[raster.valid] = model.classes_[probabilities.argmax(axis=1)][index]
        confidence[raster.valid] = probabilities.max(axis=1)[index]
    return labels, confidence


def confusion(prediction, reference, valid, class_count, ignore=None):
    observed = valid & (reference != ignore) if ignore is not None else valid
    pairs = reference[observed].astype(np.int64) * class_count + prediction[observed]
    return np.bincount(pairs, minlength=class_count**2).reshape(class_count, class_count)


def scores(matrix, building_id, ignore=None, *, reference_only=False):
    tp = matrix.diagonal()
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    union = actual + predicted - tp
    iou = np.divide(tp, union, out=np.full(len(tp), np.nan), where=union > 0)
    included = actual > 0 if reference_only else union > 0
    if ignore is not None:
        included[ignore] = False
    b = building_id

    def ratio(top, bottom):
        return float(top / bottom) if bottom else None

    return {
        "accuracy": ratio(tp.sum(), matrix.sum()),
        "miou": float(iou[included].mean()) if included.any() else None,
        "iou": iou,
        "precision": ratio(tp[b], predicted[b]),
        "recall": ratio(tp[b], actual[b]),
        "f1": ratio(2 * tp[b], predicted[b] + actual[b]),
        "pixels": matrix.sum(),
    }


def boundary_f1(predicted, reference, valid, tolerance=2):
    """匹配相距不超过 tolerance 像素的建筑内边界。"""
    neighborhood = np.ones((3, 3), dtype=np.uint8)
    safe = cv2.erode(valid.astype(np.uint8), neighborhood, iterations=tolerance + 1).astype(bool)

    def boundary(mask):
        interior = cv2.erode(mask.astype(np.uint8), neighborhood).astype(bool)
        return mask & ~interior & safe

    pred_edge, ref_edge = boundary(predicted), boundary(reference)
    if not pred_edge.any() or not ref_edge.any():
        return 0.0 if pred_edge.any() or ref_edge.any() else None

    def matched(source, target):
        distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return (distance[source] <= tolerance).mean()

    precision = matched(pred_edge, ref_edge)
    recall = matched(ref_edge, pred_edge)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def building_features(mask, minimum_pixels, tolerance, raster=None, pixel_area=None):
    """提取逐连通区轮廓。像素坐标保留给影像绘图，有 CRS 时另生成经纬度。"""
    layer = []
    for geometry, _ in shapes(mask.astype(np.uint8), mask=mask, connectivity=4):
        polygon = shape(geometry)
        pixels = round(polygon.area)
        if pixels < minimum_pixels:
            continue
        polygon = make_valid(polygon)
        if polygon.geom_type == "GeometryCollection":
            parts = [part for part in polygon.geoms if part.geom_type in ("Polygon", "MultiPolygon")]
            polygon = unary_union(parts)
        polygon = polygon.simplify(tolerance, preserve_topology=True)
        if polygon.is_empty or polygon.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        geographic = None
        area = pixels * pixel_area if pixel_area is not None else None
        perimeter = None
        if raster is not None and raster.crs is not None:
            t = raster.transform
            native = affine_transform(polygon, (t.a, t.b, t.d, t.e, t.c, t.f))
            geographic = orient_polygons(shape(transform_geom(raster.crs, WGS84, mapping(native))))
            signed_area, _ = GEOD.geometry_area_perimeter(geographic)
            area = abs(signed_area)
            perimeter = GEOD.geometry_length(geographic.boundary)
        layer.append((polygon, geographic, {
            "id": f"B-{len(layer) + 1:03d}",
            "pixels": pixels,
            "area_m2": round(area, 2) if area is not None else None,
            "perimeter_m": round(perimeter, 2) if perimeter is not None else None,
        }))
    return layer
