"""Segment RGB only. Reference labels enter solely through training_targets."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.segmentation import slic


REGION_COLUMNS = (
    "区域像素数", "矩形填充率", "长宽比", "紧凑度", "红标准差", "绿标准差", "蓝标准差",
    "边缘对比", "区域内梯度", "局部暗部差", "局部亮部差", "相邻亮度范围", "相邻植被范围",
)


def superpixels(image, valid, size):
    """Return dense zero-based IDs with -1 reserved for missing imagery."""
    if not valid.any():
        return np.full(valid.shape, -1, dtype=np.int32)
    count = max(1, round(valid.size / size ** 2))
    rgb = image.copy()
    rgb[~valid] = 0
    segments = slic(rgb, n_segments=count, compactness=8, sigma=0.8, max_num_iter=6,
                    start_label=0, enforce_connectivity=True, channel_axis=-1)
    ids = np.full(valid.shape, -1, dtype=np.int32)
    ids[valid] = np.unique(segments[valid], return_inverse=True)[1]
    return ids


def training_targets(ids, labels, classes):
    """Reject weakly labelled and mixed superpixels rather than invent a class."""
    count = int(ids.max()) + 1
    selected = (ids >= 0) & (labels != 0)
    pairs = ids[selected].astype(np.int64) * classes + labels[selected]
    votes = np.bincount(pairs, minlength=count * classes).reshape(count, classes)
    targets = votes.argmax(axis=1).astype(np.uint8)
    sizes = np.bincount(ids[ids >= 0], minlength=count)
    targets[votes.max(axis=1) < sizes * 0.65] = 0
    return targets


def describe_regions(ids, features, size):
    """One feature vector per object. The index is reused to paint predictions."""
    valid = ids >= 0
    if not valid.any():
        return np.empty((0, features.shape[2] + len(REGION_COLUMNS)), dtype=np.float32)
    index = ids[valid]
    area = np.bincount(index).astype(np.float64)

    def mean(channel):
        return np.bincount(index, weights=channel[valid]) / area

    # Bounding box and four-connected perimeter of each irregular object.
    y, x = np.nonzero(valid)
    spans = []
    for axis in (x, y):
        low = np.full(len(area), max(ids.shape), dtype=np.int32)
        high = np.zeros_like(low)
        np.minimum.at(low, index, axis)
        np.maximum.at(high, index, axis)
        spans.append(high - low + 1)
    w, h = spans
    padded = np.pad(ids, 1, constant_values=-1)
    edges = sum((ids != view).astype(np.uint8) for view in (
        padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]))
    perimeter = np.bincount(index, weights=edges[valid])
    averages = [mean(channel) for channel in np.moveaxis(features, -1, 0)]
    extra = [area, area / (w * h), np.maximum(w, h) / np.minimum(w, h),
             4 * np.pi * area / np.square(perimeter)]
    for channel, avg in zip(np.moveaxis(features[:, :, :3], -1, 0), averages):
        extra.append(np.sqrt(np.maximum(mean(channel ** 2) - avg ** 2, 0)))
    gradient = features[:, :, 7]
    for mask in (edges > 0, edges == 0):
        extra.append(mean(gradient * mask) / np.maximum(mean(mask), 1e-8))
    # A bright roof often has a shadow nearby. Describe this without assuming north.
    gray = cv2.cvtColor(features[:, :, :3], cv2.COLOR_RGB2GRAY)
    window = (2 * size + 1, 2 * size + 1)
    smooth = cv2.blur(gray, (5, 5))
    kernel = np.ones(window, dtype=np.uint8)
    extra.extend((mean(gray - cv2.erode(smooth, kernel)), mean(cv2.dilate(smooth, kernel) - gray)))
    for channel in (gray, 2 * features[:, :, 1] - features[:, :, 0] - features[:, :, 2]):
        local = cv2.blur(channel, (size, size))
        extra.append(mean(cv2.dilate(local, kernel) - cv2.erode(local, kernel)))
    return np.column_stack(averages + extra).astype(np.float32)
