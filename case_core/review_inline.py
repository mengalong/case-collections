"""Pixel-exact review data and validation for the synchronized review board."""

import cv2
import numpy as np
from shapely import make_valid
from shapely.ops import unary_union

from . import review_drafts as drafts
from .change_viewer import _url
from .map_updates import ADD


def enclosed(mask):
    """Zero for foreground/exterior; a distinct nonzero label for each hole."""
    _, labels = cv2.connectedComponents((~mask).astype("uint8"), connectivity=8)
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    labels[np.isin(labels, border)] = 0
    return labels


def regions(mask):
    shape = make_valid(drafts.geometry(mask))
    if shape.geom_type == "Polygon":
        return [shape]
    return [p for p in getattr(shape, "geoms", ()) if p.geom_type == "Polygon"]


def board_data(scene, base, current, patch, box, model_mask):
    original = base.regions == patch.number
    mask = current.regions == patch.number
    direction = (current.history == 0) if patch.kind == ADD else (current.history != 0)
    allowed = direction & ((current.regions == 0) | mask)
    baseline = original if original.any() else mask

    def png(array):
        return _url(array.astype("uint8") * 255, ".png")

    return dict(
        size=mask.shape[0], code=patch.code, add=patch.kind == ADD, kind=patch.kind,
        photos=[_url(cv2.cvtColor(r.image, cv2.COLOR_RGB2BGR), ".jpg") for r in (scene.old, scene.new)],
        old=png(scene.history), current=png(mask), allowed=png(allowed),
        original=png(baseline), model=png(model_mask), reference=png(scene.reference), truth=png(scene.change),
        directionalTruth=png(scene.change & direction), manual=not original.any(),
        rings=[
            [list(p.exterior.coords)[:-1], *(list(h.coords)[:-1] for h in p.interiors)]
            for p in regions(mask)
        ],
        box=[box[1].start, box[0].start, box[1].stop, box[0].stop],
    )


def revised_geometry(current, patch, runs):
    """Validate compact client span edits against canonical pixel grid and direction."""
    initial = current.regions == patch.number
    mask = initial.copy()
    if not isinstance(runs, list) or not runs or len(runs) > 100_000:
        raise ValueError("没有可提交的修改，或修改范围过大")
    height, width = mask.shape
    previous = (-1, 0)
    for run in runs:
        if not isinstance(run, list) or len(run) != 4 or any(type(v) is not int for v in run):
            raise ValueError("修改像素格式不正确")
        row, start, end, value = run
        if not (0 <= row < height and 0 <= start < end <= width and value in (0, 1)):
            raise ValueError("修改超出影像范围")
        if (row, start) < previous:
            raise ValueError("修改像素重复或顺序不正确")
        previous = (row, end)
        mask[row, start:end] = value
    if not mask.any() or np.array_equal(mask, initial):
        raise ValueError("请保留至少一个候选像素并确认有修改")
    if np.any(mask & ((current.regions != 0) & ~initial)):
        raise ValueError("修改与其他候选重叠，请先合并或缩小范围")
    result = unary_union(regions(mask))
    if not np.array_equal(drafts.pixels(result, current.history, patch.kind), mask):
        raise ValueError("修改不符合历史底图方向，或无法准确还原修改像素")
    return result
