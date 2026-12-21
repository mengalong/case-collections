"""地图更新的像素面积核算和候选轮廓检查。"""
import cv2
import numpy as np


def assess(proposal, decisions, pixel_area=0.04, small_area=12):
    updated = proposal.apply(decisions) > 0
    history = proposal.history > 0
    added = int(np.count_nonzero(updated & ~history))
    removed = int(np.count_nonzero(history & ~updated))
    balance = int(updated.sum()) - int(history.sum()) - added + removed
    rows = []
    height, width = history.shape
    for patch in proposal.patches:
        x, y, w, h = patch.box
        mask = (proposal.regions[y:y+h, x:x+w] == patch.number).astype("uint8")
        pixels = int(mask.sum())
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = int(sum(int(v[3] >= 0) for v in hierarchy[0])) if hierarchy is not None else 0
        edge = x == 0 or y == 0 or x+w == width or y+h == height
        flags = []
        if pixels * pixel_area < small_area:
            flags.append("面积较小")
        if holes:
            flags.append("含内部空洞")
        if edge:
            flags.append("接触样区边缘")
        if pixels / max(w*h, 1) < 0.35:
            flags.append("轮廓较曲折")
        rows.append(dict(编号=patch.code, 类型=patch.kind, 状态=decisions.get(patch.code, "待复核"),
                         面积平方米=round(pixels*pixel_area, 2), 孔洞数=holes, 提醒="、".join(flags)))
    return dict(面积核算一致=balance == 0, 面积差像素=balance,
                新增平方米=round(added*pixel_area, 2), 移除平方米=round(removed*pixel_area, 2),
                更新前平方米=round(int(history.sum())*pixel_area, 2),
                更新后平方米=round(int(updated.sum())*pixel_area, 2),
                待处理区域=sum(r["状态"] not in ("通过", "驳回") for r in rows),
                候选检查=rows)
