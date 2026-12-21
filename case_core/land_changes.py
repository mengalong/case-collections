"""双期地表覆盖分类的转换统计与候选区域。"""
from dataclasses import dataclass

import cv2
import numpy as np

from .segmentation import OEM_NAMES


@dataclass
class Transition:
    code: str
    before: int
    after: int
    pixels: int
    box: tuple


def transitions(before, after, valid, pixel_area, minimum=12):
    if before.shape != after.shape or before.shape != valid.shape or pixel_area <= 0:
        raise ValueError("影像网格或像素面积不正确")
    n = len(OEM_NAMES)
    valid = valid & (before > 0) & (after > 0) & (before < n) & (after < n)
    counts = np.bincount((before[valid].astype(int) * n + after[valid]).astype(int),
                         minlength=n*n).reshape(n, n)
    labels = np.zeros(before.shape, dtype=np.int32)
    candidates = []
    for a, b in zip(*np.nonzero(counts)):
        if a == b:
            continue
        mask = (valid & (before == a) & (after == b)).astype("uint8")
        count, regions, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for i in range(1, count):
            x,y,w,h,area = map(int, stats[i])
            if area * pixel_area < minimum:
                continue
            number = len(candidates) + 1
            view = labels[y:y+h, x:x+w]
            view[regions[y:y+h, x:x+w] == i] = number
            candidates.append(Transition(f"L{number:04d}", int(a), int(b), area, (x,y,w,h)))
    return counts, labels, candidates
