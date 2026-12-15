import numpy as np
import pytest

from case_core.annotation_lab import rasterize_building


def test_polygon_uses_pixel_centers_and_preserves_image_dimensions():
    labels = rasterize_building([[1.1, 0.6], [3.4, 0.6], [3.4, 2.8], [1.1, 2.8]], (4, 5))
    expected = np.zeros((4, 5), dtype=np.uint8)
    expected[1:3, 1:3] = 8
    np.testing.assert_array_equal(labels, expected)


def test_triangle_leaves_part_of_its_bounding_box_unlabeled():
    labels = rasterize_building([[0, 0], [3, 0], [0, 4]], (5, 5))
    assert labels[0, 0] == 8
    assert labels[2, 2] == 0


@pytest.mark.parametrize("vertices", [
    [[0, 0], [3, 3], [0, 3], [3, 0]],
    [[0, 0], [6, 0], [0, 3]],
    [[0, 0], [float("nan"), 1], [1, 3]],
])
def test_rejects_crossing_or_invalid_polygon_coordinates(vertices):
    with pytest.raises(ValueError):
        rasterize_building(vertices, (5, 5))
