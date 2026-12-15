from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


CLASS_NAMES = ("背景", "建筑物", "道路", "水体", "植被", "裸地")
CLASS_COLORS = {
    "背景": (210, 220, 216),
    "建筑物": (196, 92, 70),
    "道路": (104, 110, 117),
    "水体": (46, 132, 173),
    "植被": (75, 145, 89),
    "裸地": (204, 165, 92),
}


@dataclass(frozen=True)
class Scene:
    image: np.ndarray
    labels: np.ndarray
    resolution_m: float


def build_scene(size: int = 256) -> Scene:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:] = CLASS_COLORS["背景"]
    labels = np.zeros((size, size), dtype=np.uint8)
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)

    def polygon(points: list[tuple[int, int]], label: int, name: str) -> None:
        draw.polygon(points, fill=CLASS_COLORS[name])
        labels_mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(labels_mask).polygon(points, fill=label)
        labels[:] = np.where(np.asarray(labels_mask) > 0, label, labels)

    polygon([(0, 180), (256, 150), (256, 190), (0, 220)], 2, "道路")
    polygon([(28, 0), (65, 0), (150, 256), (112, 256)], 2, "道路")
    polygon([(174, 28), (250, 12), (256, 78), (188, 92)], 3, "水体")
    polygon([(8, 35), (72, 18), (102, 72), (42, 100)], 4, "植被")
    polygon([(190, 178), (256, 160), (256, 256), (185, 256)], 5, "裸地")

    buildings = [
        [(72, 108), (108, 104), (110, 139), (74, 143)],
        [(124, 86), (169, 84), (172, 126), (126, 130)],
        [(176, 110), (220, 106), (224, 143), (178, 147)],
        [(78, 158), (111, 154), (115, 185), (82, 188)],
        [(133, 151), (167, 148), (170, 177), (136, 181)],
    ]
    for shape in buildings:
        polygon(shape, 1, "建筑物")

    image = np.asarray(canvas)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 4, image.shape)
    image = np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)
    return Scene(image=image, labels=labels, resolution_m=0.5)

