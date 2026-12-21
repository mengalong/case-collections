"""将双期数据的人工确认结果导出到最新影像网格。"""
from io import BytesIO
from types import SimpleNamespace
import json

import cv2
import numpy as np
from rasterio.io import MemoryFile
from zipfile import ZipFile, ZIP_DEFLATED

from .map_updates import KEEP, vectorize, encode
from .map_quality import assess


def package(pair, proposal, decisions):
    updated = proposal.apply(decisions)
    raster = SimpleNamespace(transform=pair.new.transform, crs=pair.new.crs)
    def attributes(i):
        return dict(id=f"B{i:06d}")
    files = {
        "updated.geojson": encode(vectorize(updated.astype("int32"), raster, attributes)),
        "quality.json": encode(assess(proposal, decisions, pair.checks["单像素平方米"])),
        "review.json": encode(dict(signature=proposal.signature, decisions=decisions)),
    }
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", width=updated.shape[1], height=updated.shape[0], count=1,
                      dtype="uint8", transform=raster.transform, crs=raster.crs, compress="deflate") as dst:
            dst.write((updated > 0).astype("uint8"), 1)
        files["updated.tif"] = mem.read()
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buf.getvalue()
