"""只用固定 50 张训练影像的参考标签产生自动反馈，绝不写入人工纠错库。"""

from collections import Counter
from datetime import datetime, timezone
import json

import numpy as np
from affine import Affine
from rasterio.features import shapes, rasterize
from scipy.ndimage import find_objects
from shapely.geometry import shape

from .building_metrics import small_buildings, blue_pixels
from .feedback import image_digest
from .annotation_lab import MAX_VERTICES
from .oem_data import MULTICITY_TRAIN, tile_files
from .obia import superpixels
from .segmentation import read_oem_image, read_oem_labels, predict_oem


def mine(model, config, root, ledger, progress):
    """每图每类限额，筛选参考类别纯度高、错误集中的超像素。"""
    ledger.mkdir()
    counts = Counter()
    for i, tile in enumerate(MULTICITY_TRAIN, 1):
        image_file, label_file = tile_files(root, tile)
        raster = read_oem_image(image_file)
        ref = read_oem_labels(label_file, raster)
        pred, _ = predict_oem(model, raster)
        ids = superpixels(raster.image, raster.valid, config.region_size)
        valid = ids >= 0
        sizes = np.bincount(ids[valid])
        boxes = find_objects(ids + 1, max_label=len(sizes))
        small = small_buildings((ref == 8) & valid, raster.pixel_size())
        blue = blue_pixels(raster.image)
        selected = set()
        digest = image_digest(image_file)
        targets = [
            (4, (ref == 4) & (pred == 8), "道路→建筑", 4),
            (3, (ref == 3) & (pred == 8), "开发建设空间→建筑", 3),
            (8, small & (pred != 8), "小建筑漏检", 4),
            (8, (ref == 8) & blue & (pred == 6), "偏蓝建筑→水体", 2),
        ]
        for cls, error, reason, cap in targets:
            labeled = valid & (ref == cls)
            pure = np.bincount(ids[labeled], minlength=len(sizes))
            hit = np.bincount(ids[valid & error], minlength=len(sizes))
            ordered = sorted(
                np.flatnonzero((pure >= sizes * 0.80) & (hit >= 12) & (hit >= sizes * 0.15)),
                key=lambda j: (-hit[j], j),
            )
            saved = 0
            for j in ordered:
                j = int(j)
                if j in selected or boxes[j] is None:
                    continue
                yy, xx = boxes[j]
                mask = (ids[yy, xx] == j) & (ref[yy, xx] == cls)
                geom = max(
                    (shape(g) for g, _ in shapes(mask.astype("uint8"), mask=mask, connectivity=4)),
                    key=lambda g: g.area,
                )
                if not geom.is_valid or geom.geom_type != "Polygon" or len(geom.interiors):
                    continue
                vertices = [[float(x), float(y)] for x, y in list(geom.exterior.coords)[:-1]]
                if not 3 <= len(vertices) <= MAX_VERTICES:
                    continue
                burned = rasterize([(geom, 1)], out_shape=mask.shape, transform=Affine.identity()).astype(
                    bool
                )
                if not np.all(~burned | mask) or burned.sum() * 2 < sizes[j]:
                    continue
                uid = f"oem-{tile}-{j}"
                record = dict(
                    id=uid,
                    tile=tile,
                    vertices=[[x + xx.start, y + yy.start] for x, y in vertices],
                    category=cls,
                    reason=reason,
                    model="V4.6 空间上下文＋几何增强",
                    image_sha256=digest,
                    created=datetime.now(timezone.utc).isoformat(),
                    pixels=int(burned.sum()),
                    evidence="OpenEarthMap reference label; automated, not manually annotated",
                    region=j,
                    error_pixels=int(hit[j]),
                )
                (ledger / (uid + ".json")).write_text(
                    json.dumps(record, ensure_ascii=False), encoding="utf-8"
                )
                selected.add(j)
                counts[reason] += 1
                saved += 1
                if saved >= cap:
                    break
        progress(i, len(MULTICITY_TRAIN), f"筛选训练图 · {tile} · 已找到 {sum(counts.values())} 个区域")
    if not counts:
        raise ValueError("训练集没有满足筛选条件的错误区域")
    return dict(counts)
