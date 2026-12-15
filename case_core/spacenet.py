"""Use the published SpaceNet 2 Shanghai image/footprint pairs."""

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from shapely import force_2d, make_valid, orient_polygons
from shapely.affinity import affine_transform
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from .oem_data import DATA_DIR
from .segmentation import Raster, WGS84


SHANGHAI_DIR = DATA_DIR.parent / "shanghai"
BUCKET = "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN2_buildings/train/AOI_4_Shanghai"
SAMPLES = {
    "shanghai_3344": (
        "c63ed3a1e48ca105500166f05e6c05b7d1d1bd8bb32afbef0fd0da33aed024f3",
        "a6294d6d3f69897375ef862bd471d436285431733f46300894ec3b01c8f6609f",
    ),
    "shanghai_3347": (
        "4489043f2bb16cbcf20866788227735053f2b805c3030339a0ee1c16e0740619",
        "e334ce45fc956ca1bfb417458f3607570d8f1a73b171c11ea3884057d8511eba",
    ),
    "shanghai_1001": (
        "6916456113dc1726da84909166b62d9c339f0a3608423bd5910437f10d527646",
        "57637baf82c3fd2638c3f55889f45a17a5a20115cf8644b0c7a3cf03f23a9e11",
    ),
    "shanghai_73": (
        "a3eb1a928b3edd647d3ab327857ac49ec5fd5aeec789853e749589a0feb956de",
        "4fd8facb0f1b2cfe6ff68239599d0fa98f502e6e7fdc6018ff7dff111a5c91c1",
    ),
    "shanghai_512": (
        "7db82c2452a4b7c0f684e2a8a6fbc0a21c6ce0f48af905cd04ca1805a7ad7b59",
        "88b299bac7fca781016fa4e53a466ff2b9f6dc4a0b9a102c8426090bbc26747f",
    ),
    "shanghai_1671": (
        "4dcca6a32475c5f6f9cc560ca06c74ab92f61ce9079666d456d15ff92a1d7f08",
        "57637baf82c3fd2638c3f55889f45a17a5a20115cf8644b0c7a3cf03f23a9e11",
    ),
    "shanghai_2692": (
        "f446e92c6de4a866f0632a7796d1299f1f894cbbd42bf1a2729c0556dc7d7481",
        "6d64ae5b13896d0a8f5cd4d3b7af9d5feec0eeb7dc530d1f3fb31d418d8f5419",
    ),
    "shanghai_3081": (
        "f6615f82b025349dd14510b8f093fa5a8a8e1781c8aec3b67386e15e3bb526db",
        "473bc6a8c927990d9270ec6c1df43d6793985a4afa5d3ae096921d52cbe5285e",
    ),
}


def sample_files(tile):
    return SHANGHAI_DIR / f"{tile}.tif", SHANGHAI_DIR / f"{tile}.geojson"


def read_shanghai_image(path: Path) -> Raster:
    with rasterio.open(path) as source:
        if source.count != 3 or source.crs is None:
            raise ValueError(f"{path.name} 必须是带坐标系的三波段 RGB TIFF")
        raw = source.read()
        # A zero-filled chip margin can lack an explicit GeoTIFF nodata tag.
        valid = (source.dataset_mask() != 0) & np.any(raw != 0, axis=0)
        if not valid.any():
            raise ValueError(f"{path.name} 没有可用像素")
        if raw.dtype == np.uint8:
            display = raw
        else:
            # Use the same fixed preprocessing for both existing models.
            low, high = np.percentile(raw[:, valid], (2, 98), axis=1)
            scaled = (raw - low[:, None, None]) * (255 / np.maximum(high - low, 1))[:, None, None]
            display = np.rint(scaled.clip(0, 255)).astype(np.uint8)
        display[:, ~valid] = 0
        return Raster(display.transpose(1, 2, 0), valid, source.transform, source.crs)


def _affine(geometry, affine):
    return affine_transform(geometry, (affine.a, affine.b, affine.d, affine.e, affine.c, affine.f))


def read_footprints(path: Path, raster: Raster):
    collection = json.loads(path.read_text(encoding="utf-8"))
    crs_name = (collection.get("crs") or {}).get("properties", {}).get("name", "")
    if collection.get("type") != "FeatureCollection" or crs_name not in (
        "", "urn:ogc:def:crs:OGC:1.3:CRS84", "EPSG:4326",
    ):
        raise ValueError(f"{path.name} 需要 WGS84 经纬度的 GeoJSON 建筑标注")
    height, width = raster.image.shape[:2]
    envelope = box(0, 0, width, height)
    inverse = ~raster.transform
    outlines = []
    for feature in collection["features"]:
        geometry = feature.get("geometry")
        if not geometry or geometry.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        native = force_2d(shape(transform_geom(WGS84, raster.crs, geometry)))
        pixel = make_valid(_affine(native, inverse)).intersection(envelope)
        # Retain polygonal components only. A clipped footprint can touch the chip at a line.
        if pixel.geom_type == "GeometryCollection":
            pixel = unary_union([part for part in pixel.geoms if part.geom_type in ("Polygon", "MultiPolygon")])
        if pixel.is_empty or pixel.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        geographic = orient_polygons(shape(transform_geom(raster.crs, WGS84, mapping(_affine(pixel, raster.transform)))))
        outlines.append((pixel, geographic, {"id": f"R-{len(outlines) + 1:03d}"}))
    labels = rasterize(
        [(pixel, 1) for pixel, _, _ in outlines], out_shape=(height, width), dtype="uint8",
    ) if outlines else np.zeros((height, width), dtype=np.uint8)
    return labels, outlines
