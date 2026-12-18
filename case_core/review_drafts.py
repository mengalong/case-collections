"""复核操作保留原始候选，在独立草稿上重放人工操作。"""

from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import cv2
import numpy as np
from rasterio.features import shapes, rasterize
from shapely.geometry import Polygon, shape, mapping, LineString
from shapely.ops import split, unary_union
from .map_updates import ADD, DROP, KEEP, REJECT, Patch, Proposal, encode

HOLD = "暂缓"


def read(path):
    if path.exists():
        return json.loads(path.read_bytes())
    return {"decisions": {}, "edits": {}, "events": []}


def persist(path, draft):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        file = Path(tmp) / "state"
        file.write_bytes(encode(draft))
        file.replace(path)


def geometry(mask):
    return unary_union([shape(g) for g, _ in shapes(mask.astype("uint8"), mask=mask)])


def pixels(geo, history, kind):
    if geo.is_empty or not geo.is_valid or geo.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("轮廓无效或自交，请调整顶点")
    left, top, right, bottom = geo.bounds
    h, w = history.shape
    if left < 0 or top < 0 or right > w or bottom > h:
        raise ValueError("轮廓超出影像")
    mask = rasterize([(geo, 1)], out_shape=history.shape).astype(bool)
    mask &= history == 0 if kind == ADD else history > 0
    if not mask.any():
        raise ValueError("该方向没有可更新的像素，请检查历史底图")
    return mask


def materialize(base, draft):
    edits = draft["edits"]
    if not edits:
        return base
    regions = base.regions.copy()
    parts = {p.code: p for p in base.patches}
    for code in edits:
        regions[regions == int(code[1:])] = 0
    for code, value in edits.items():
        if "merged" in value:
            parts.pop(code, None)
            continue
        kind = value["kind"]
        n = int(code[1:])
        mask = pixels(shape(value["geometry"]), base.history, kind)
        if regions[mask].any():
            raise ValueError(f"{code} 与其他候选重叠，请先合并或缩小轮廓")
        regions[mask] = n
        parts[code] = Patch(
            n,
            kind,
            round(mask.sum() * 0.04, 2),
            cv2.boundingRect(mask.astype("uint8")),
            tuple(int(k) for k in np.unique(base.history[mask]) if k),
        )
    return Proposal(base.history, regions, sorted(parts.values(), key=lambda p: -p.area), base.signature)


def update(base, draft, code, action, points=(), kind=ADD, other=None, note="", edit_geometry=None, operations=()):
    """原子校验。拆分或合并生成新候选，原始候选的几何可从 base 追溯。"""
    current = materialize(base, draft)
    existing = {q.code: q for q in current.patches}
    tags = draft["decisions"].copy()
    edits = draft["edits"].copy()
    next_id = max([0, *(q.number for q in base.patches), *(int(c[1:]) for c in edits)]) + 1

    def write(c, geo, k):
        edits[c] = dict(kind=k, geometry=mapping(geo), operation=action)
        tags[c] = KEEP

    if action == "补绘":
        code = f"C{next_id:03d}"
        write(code, Polygon(points), kind)
    else:
        p = existing[code]
        if action == "拆分":
            g = geometry(current.regions == p.number)
            pieces = list(split(g, LineString(points)).geoms)
            if len(pieces) != 2:
                raise ValueError("切线需要穿过候选，将其分为两块")
            write(code, pieces[0], p.kind)
            write(f"C{next_id:03d}", pieces[1], p.kind)
        elif action == "合并":
            q = existing[other]
            if p.kind != q.kind or p == q:
                raise ValueError("只能合并同方向的两个区域")
            write(code, geometry(np.isin(current.regions, [p.number, q.number])), p.kind)
            edits[other] = {"merged": code}
            tags.pop(other, None)
        elif action == "修正":
            write(code, Polygon(points), p.kind)
        elif action == "三图修正":
            if edit_geometry is None:
                raise ValueError("缺少预览轮廓")
            write(code, edit_geometry, p.kind)
        elif action == "规则化":
            write(code, geometry(current.regions == p.number).minimum_rotated_rectangle, p.kind)
        elif action == "撤回":
            tags.pop(code, None)
        elif action in (KEEP, REJECT, HOLD):
            tags[code] = action
        else:
            raise ValueError("未知操作")
    event = dict(
        code=code, action=action, note=note, time=datetime.now(timezone.utc).isoformat(), other=other
    )
    if action == "三图修正":
        event["operations"] = [str(op)[:80] for op in list(operations)[:24]]
    revised = dict(decisions=tags, edits=edits, events=draft["events"] + [event])
    materialize(base, revised)
    return revised
