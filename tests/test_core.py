import numpy as np

from case_core.case_registry import invoke_case
from case_core.image_ops import edge_mask, rgb_to_gray
from case_core.sample_scene import build_scene


def test_scene_is_reproducible():
    first = build_scene()
    second = build_scene()
    assert np.array_equal(first.image, second.image)
    assert np.array_equal(first.labels, second.labels)


def test_rgb_to_gray_and_edges():
    image = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    gray = rgb_to_gray(image)
    assert gray.tolist() == [[76, 150]]
    assert edge_mask(np.pad(gray, ((1, 1), (1, 1)), mode="edge"), 1).any()


def test_case_invocation_contract():
    result = invoke_case("geoai", "pixel-inspection", {"row": 1, "column": 2})
    assert result["case_id"] == "geoai"
    assert result["payload"]["column"] == 2
