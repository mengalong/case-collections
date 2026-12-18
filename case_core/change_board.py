"""将相同像素网格上的原图和二值层交给本地画布联动浏览。"""

from pathlib import Path
import json
import cv2
import numpy as np
from .change_viewer import _url


def _render(scene, layers, **options):
    data = {
        "photos": [_url(cv2.cvtColor(r.image, cv2.COLOR_RGB2BGR), ".png") for r in (scene.old, scene.new)],
        "layers": [_url(a.astype(np.uint8) * 255, ".png") for a in layers],
        **options,
    }
    template = Path(__file__).with_name("change_board.html").read_text()
    return template.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c"))


def review_board(scene, patch, regions, box):
    """全图作底，初始视野与编辑裁片对齐。复核不传入新期参考答案。"""
    from .map_updates import ADD

    rows, cols = box
    return _render(
        scene,
        [scene.history, regions == patch.number],
        review=dict(
            code=patch.code,
            kind=patch.kind,
            add=patch.kind == ADD,
            x=cols.start,
            y=rows.start,
            span=rows.stop - rows.start,
        ),
    )


def board(scene, masks, metrics):
    errors = []
    for name, pred in masks.items():
        for label, mask in [("误报", pred & ~scene.change), ("漏检", scene.change & ~pred)]:
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=4)
            for x, y, w, h, n in sorted(stats[1:].tolist(), key=lambda row: -row[4])[:3]:
                errors.append([f"{name} {label} {n*.04:.1f}㎡", x + w / 2, y + h / 2, max(w, h)])
    return _render(
        scene,
        [scene.history, scene.reference, scene.change, *masks.values()],
        models=list(masks),
        scores=[metrics[k]["f1"] for k in masks],
        errors=errors,
    )
