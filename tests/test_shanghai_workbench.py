import json

import numpy as np
from affine import Affine
from shapely.geometry import box, shape

from case_core.geoai_metrics import OEM, SHANGHAI, evaluate, pixel_statistics
from case_core.geoai_review import KEEP, REJECT, feature_collection
from case_core.segmentation import WGS84, Raster
from case_core.spacenet import read_footprints


def test_shanghai_footprints_align_with_pixels_and_count_background(tmp_path):
    transform = Affine(0.001, 0, 121.5, 0, -0.001, 31.2)
    raster = Raster(np.zeros((5, 5, 3), dtype=np.uint8), np.ones((5, 5), dtype=bool), transform, WGS84)
    world = box(121.501, 31.197, 121.503, 31.199)
    geometry = {"type": "Polygon", "coordinates": [[(x, y, 0) for x, y in world.exterior.coords]]}
    source = tmp_path / "reference.geojson"
    source.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": geometry, "properties": {}}],
    }))

    reference, footprints = read_footprints(source, raster)

    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[1:3, 1:3] = 1
    np.testing.assert_array_equal(reference, expected)
    assert not footprints[0][0].has_z
    assert footprints[0][1].equals_exact(world, 1e-10, normalize=True)

    prediction = reference.copy()
    prediction[1, 1] = 0
    prediction[3, 3] = 1
    matrix, metrics = evaluate(prediction, reference, raster.valid, SHANGHAI, reference_only=True)

    np.testing.assert_array_equal(matrix, [[20, 1], [1, 3]])
    assert metrics["pixels"] == 25
    assert metrics["iou"][SHANGHAI.building] == 3 / 5


def test_reviewed_export_uses_only_kept_geographic_features():
    pixel = box(0, 0, 2, 2)
    world = box(121.5, 31.1, 121.501, 31.101)
    features = [(pixel, world, {"id": name, "source": "FasterSeg"}) for name in ("B-001", "B-002", "B-003")]

    result = feature_collection(features, True, {"B-001": KEEP, "B-002": REJECT}, approved_only=True)

    (kept,) = result["features"]
    assert kept["properties"] == {"id": "B-001", "source": "FasterSeg", "review_status": KEEP}
    assert shape(kept["geometry"]).equals(world)
    assert "review_status" not in features[0][2]


def test_model_comparison_keeps_all_predicted_classes_and_one_reference_column():
    reference = np.array([[8, 8, 4], [4, 0, 0]], dtype=np.uint8)
    valid = np.array([[True, True, True], [True, True, False]])
    predictions = {
        "随机森林": np.array([[8, 4, 4], [4, 6, 8]], dtype=np.uint8),
        "FasterSeg": np.array([[8, 8, 4], [4, 4, 8]], dtype=np.uint8),
    }

    rows, results = pixel_statistics(predictions, reference, valid, OEM, 0.5, reference_only=True)

    assert rows.columns.get_level_values(0).unique().tolist() == ["参考标注", "随机森林", "FasterSeg"]
    assert rows.loc["水体", ("随机森林", "预测像素")] == 1
    assert rows.loc["水体", ("FasterSeg", "预测像素")] == 0
    assert rows.loc["水体", ("参考标注", "评估区像素")] == 0
    assert rows.loc["建筑物", ("随机森林", "估算面积（m²）")] == 0.5
    assert rows.loc["建筑物", ("FasterSeg", "占比")] == "40.00%"
    assert rows.loc["建筑物", ("随机森林", "IoU")] == "50.00%"
    assert rows.loc["建筑物", ("FasterSeg", "IoU")] == "100.00%"
    assert results["随机森林"][1]["pixels"] == results["FasterSeg"][1]["pixels"] == 4
