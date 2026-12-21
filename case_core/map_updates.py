"""将变化区域作为待复核的地图增量。每个版本从同一份历史快照派生。"""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.io import MemoryFile
from shapely import make_valid, orient_polygons
from shapely.geometry import mapping, shape
from shapely.ops import transform, unary_union

from .whu import ROOT
from .change_models import counts, scores

PENDING = "待复核"
KEEP = "通过"
REJECT = "驳回"
ADD = "疑似新增"
DROP = "疑似拆除"
VERSIONS = ROOT / "versions"


@dataclass(frozen=True)
class Patch:
    number: int
    kind: str
    area: float
    box: tuple
    parents: tuple

    @property
    def code(self):
        return f"C{self.number:03d}"


@dataclass
class Proposal:
    history: np.ndarray
    regions: np.ndarray
    patches: list
    signature: str

    def apply(self, decisions):
        """旧图上做非重叠区域的增删，未确认部分逐像素保留。"""
        if set(decisions) - {p.code for p in self.patches} or any(
            v not in (KEEP, REJECT, PENDING, "暂缓") for v in decisions.values()
        ):
            raise ValueError("复核记录不属于当前候选集或状态无效")
        accepted = [p.number for p in self.patches if decisions.get(p.code) == KEEP]
        result = self.history.copy()
        changed = np.isin(self.regions, accepted)
        removed = changed & (self.history > 0)
        added = changed & ~removed
        result[removed] = 0
        result[added] = int(self.history.max()) + self.regions[added]
        return result


def propose(history, mask, minimum, area, source):
    if mask.shape != history.shape or not np.isfinite(minimum) or minimum < 0 or area <= 0:
        raise ValueError("候选面积或栅格不正确")
    if history.dtype != bool or mask.dtype != bool:
        raise ValueError("需要二值建筑和变化掩膜")
    _, base = cv2.connectedComponents(history.astype("uint8"), connectivity=4)
    regions = np.zeros(base.shape, np.int32)
    patches = []
    for kind, subset in ((ADD, mask & ~history), (DROP, mask & history)):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(subset.astype("uint8"), connectivity=4)
        ids = np.zeros(n, np.int32)
        for i in range(1, n):
            x, y, w, h, pixels = map(int, stats[i])
            if pixels * area + 1e-8 < minimum:
                continue
            number = len(patches) + 1
            ids[i] = number
            parents = ()
            if kind == DROP:
                box = np.s_[y : y + h, x : x + w]
                parents = tuple(int(k) for k in np.unique(base[box][labels[box] == i]))
            patches.append(Patch(number, kind, round(pixels * area, 2), (x, y, w, h), parents))
        regions += ids[labels]
    key = hashlib.sha256(
        str((source, minimum, area, history.shape)).encode() + base.tobytes() + regions.tobytes()
    ).hexdigest()[:20]
    return Proposal(base, regions, sorted(patches, key=lambda p: -p.area), key)


def _polygons(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for member in geometry.geoms:
            yield from _polygons(member)


def vectorize(labels, raster, properties):
    """以原网格边界矢量化。被切开的旧面按原 ID 聚合为多面，保留内洞。"""
    parts = {}
    for geom, value in shapes(labels, mask=labels > 0, transform=raster.transform, connectivity=4):
        parts.setdefault(int(value), []).extend(_polygons(make_valid(shape(geom))))
    project = Transformer.from_crs(raster.crs, 4326, always_xy=True).transform
    features = []
    for value, group in sorted(parts.items()):
        polygon = unary_union(group)
        attrs = {**properties(value), "area_m2": round(polygon.area, 2)}
        geo = orient_polygons(transform(project, polygon))
        if not geo.is_valid or geo.is_empty:
            raise ValueError(f"{attrs['id']} 轮廓无效")
        features.append(dict(type="Feature", id=attrs["id"], properties=attrs, geometry=mapping(geo)))
    return dict(type="FeatureCollection", features=features)


def layers(scene, proposal, decisions, updated):
    prefix = f"WHU-{scene.number:03d}"
    last = int(proposal.history.max())

    def old_id(i):
        return f"{prefix}-B{i:04d}"

    def new_id(i):
        return f"{prefix}-N{i:04d}"

    patches = {p.number: p for p in proposal.patches}
    touched = {i for p in proposal.patches if decisions.get(p.code) == KEEP for i in p.parents}

    def history(i):
        return dict(id=old_id(i), source_year=2012)

    def current(i):
        if i <= last:
            return dict(**history(i), status="部分移除" if i in touched else "保留")
        return dict(id=new_id(i - last), source_year=2016, status="新增", change_id=patches[i - last].code)

    def change(i):
        p = patches[i]
        return dict(
            id=p.code,
            action="add" if p.kind == ADD else "remove",
            decision=decisions.get(p.code, PENDING),
            target_id=new_id(i) if p.kind == ADD else ",".join(map(old_id, p.parents)),
        )

    audit = vectorize(proposal.regions, scene.new, change)
    delta = dict(
        type="FeatureCollection",
        features=[v for v in audit["features"] if v["properties"]["decision"] == KEEP],
    )
    return {
        "history.geojson": vectorize(proposal.history, scene.old, history),
        "updated.geojson": vectorize(updated, scene.new, current),
        "changes.geojson": delta,
        "review.geojson": audit,
    }


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")


def export(scene, proposal, decisions, method, forest, minimum, metrics):
    updated = proposal.apply(decisions)
    files = {name: encode(data) for name, data in layers(scene, proposal, decisions, updated).items()}
    report = dict(
        scene=scene.number,
        base_year=2012,
        target_year=2016,
        method=method,
        forest=forest,
        signature=proposal.signature,
        minimum_m2=minimum,
        decisions=decisions,
        counts={
            k: sum(decisions.get(p.code, PENDING) == k for p in proposal.patches)
            for k in (
                (PENDING, KEEP, REJECT, "暂缓") if "暂缓" in decisions.values() else (PENDING, KEEP, REJECT)
            )
        },
        change_metrics=metrics,
        history_on_2016=scores(counts(scene.history, scene.reference)),
        updated_on_2016=scores(counts(updated > 0, scene.reference)),
    )
    from .map_quality import assess

    quality = assess(proposal, decisions)
    report["map_quality"] = quality
    files["quality.json"] = encode(quality)
    files["report.json"] = encode(report)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            width=updated.shape[1],
            height=updated.shape[0],
            count=1,
            transform=scene.new.transform,
            crs=scene.new.crs,
            dtype="uint8",
            compress="deflate",
        ) as dst:
            dst.write((updated > 0).astype("uint8"), 1)
        files["updated.tif"] = mem.read()
    return files


def archive(files):
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buffer.getvalue()


def save_version(files, root=VERSIONS):
    """只创建新快照，不覆盖历史图或已有版本。"""
    report = json.loads(files["report.json"])
    folder = root / str(int(report["scene"]))
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    destination = folder / name
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / name
        stage.mkdir()
        (stage / "report.json").write_bytes(files["report.json"])
        (stage / "map.zip").write_bytes(archive(files))
        stage.rename(destination)
    return destination


def versions(scene, root=VERSIONS):
    return sorted(
        (
            p.parent
            for p in (root / str(scene)).glob("*/report.json")
            if (p.parent / "map.zip").is_file() and not p.parent.name.startswith("tmp")
        ),
        reverse=True,
    )
