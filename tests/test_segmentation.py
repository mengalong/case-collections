import numpy as np
from rasterio.crs import CRS
from rasterio.transform import from_origin

from case_core.oem_data import TRAIN_TILES, VALIDATION_TILES
from case_core.segmentation import Raster, boundary_f1, building_features, confusion, scores


def test_oem_accuracy_excludes_unlabeled_and_invalid_pixels():
    assert set(TRAIN_TILES).isdisjoint(VALIDATION_TILES)
    prediction = np.array([[8, 8, 8], [2, 8, 2]])
    reference = np.array([[8, 2, 0], [8, 2, 2]])
    valid = np.array([[True, True, True], [True, False, True]])
    matrix = confusion(prediction, reference, valid, 9, ignore=0)
    result = scores(matrix, building_id=8, ignore=0)
    assert result["pixels"] == 4
    assert result["accuracy"] == 0.5
    assert result["iou"][8] == 1 / 3
    assert result["f1"] == 0.5


def test_comparison_miou_uses_same_reference_classes_for_both_models():
    reference = np.array([[2, 2, 8, 8]])
    prediction = np.array([[2, 1, 8, 7]])
    matrix = confusion(prediction, reference, np.ones_like(reference, dtype=bool), 9, ignore=0)
    assert scores(matrix, 8, ignore=0, reference_only=True)["miou"] == 0.5
    assert scores(matrix, 8, ignore=0)["miou"] == 0.25


def test_footprint_follows_mask_and_exports_real_coordinates():
    mask = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
    raster = Raster(np.zeros((3, 3, 3), dtype=np.uint8), np.ones((3, 3), dtype=bool),
                    from_origin(2.3, 48.8, 0.00001, 0.00001), CRS.from_epsg(4326))
    [(pixel, geographic, properties)] = building_features(mask, minimum_pixels=2, tolerance=0, raster=raster)
    assert pixel.area == properties["pixels"] == 3
    assert pixel.envelope.area == 4
    assert geographic.is_valid
    assert np.allclose(geographic.bounds, [2.3, 48.79998, 2.30002, 48.8])
    assert properties["area_m2"] > 0
    assert properties["perimeter_m"] > 0


def test_boundary_f1_uses_distance_tolerance():
    reference = np.zeros((20, 20), dtype=bool)
    reference[5:13, 5:13] = True
    valid = np.ones_like(reference)
    assert boundary_f1(np.roll(reference, 1, axis=1), reference, valid, tolerance=2) == 1
    assert boundary_f1(np.zeros_like(reference), reference, valid) == 0
