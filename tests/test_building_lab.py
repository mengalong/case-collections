import json

import numpy as np
import pytest
from affine import Affine

from case_core import forest_training as training
from case_core.obia import describe_regions, superpixels, training_targets
from case_core.oem_data import tile_files
from case_core.segmentation import Raster, forest_features, model_columns, predict_oem


def test_region_votes_ignore_missing_labels_and_reject_mixed_boundaries():
    ids = np.array([[-1, 0, 0, 0, 1, 1], [2, 2, 2, 2, 1, 1]])
    reference = np.array([[8, 8, 8, 0, 8, 8], [4, 0, 0, 4, 4, 4]], dtype=np.uint8)
    np.testing.assert_array_equal(training_targets(ids, reference, 9), [8, 0, 0])
    assert not training_targets(np.full_like(ids, -1), reference, 9).size


def test_group_mining_never_uses_the_held_out_tile(monkeypatch):
    seen = []

    class Pilot:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            self.trained = set(x[:, 0])

        def predict(self, x):
            assert not self.trained.intersection(x[:, 0])
            seen.extend(x[:, 0])
            return x[:, 1]

    monkeypatch.setattr(training, "RandomForestClassifier", Pilot)
    ids = np.repeat(np.arange(6), 4)
    predicted = np.tile([8, 4, 8, 4], 6)
    labels = np.tile([8, 8, 4, 4], 6)
    x = np.column_stack((ids, predicted))
    weights, info = training._mine(training.ForestConfig(), x, labels, ids, lambda _: None)
    np.testing.assert_array_equal(weights, np.tile([1, 2, 1.5, 1], 6))
    assert sorted(seen) == list(ids)
    assert info["folds"] == 4 and info["missed"] == info["false_positives"] == 6
    with pytest.raises(ValueError, match="两张"):
        training._mine(training.ForestConfig(), x, labels, ids * 0, lambda _: None)


def test_building_grid_roundtrip(tmp_path, monkeypatch):
    tiles = ("train_a", "train_b", "validation")
    for tile in tiles:
        for path in tile_files(tmp_path, tile):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tile.encode())
    reference = np.full((48, 64), 4, dtype=np.uint8)
    reference[:, 32:] = 8
    image = np.repeat((reference * 25)[..., None], 3, axis=2)
    valid = np.ones_like(reference, dtype=bool)
    valid[:4] = False
    raster = Raster(image, valid, Affine.identity(), None)
    monkeypatch.setattr(training, "read_oem_image", lambda _: raster)
    monkeypatch.setattr(training, "read_oem_labels", lambda *_: reference)
    config = training.ForestConfig(trees=3, groups=("color",), hard_mining=True, region_size=8)
    progress = []
    run = training.run_experiment(config, compare="building", objective="building_f1",
                                  training_tiles=tiles[:2], validation_tiles=tiles[2:],
                                  data_dir=tmp_path, output_dir=tmp_path / "runs",
                                  progress=lambda step, total, msg: progress.append((step, total)))
    report = json.loads((run / "report.json").read_text())
    assert progress[-1] == (len(progress), len(progress))
    rows = report["experiments"]
    assert len(rows) == 4
    assert report["winner"] == max(rows, key=lambda k: rows[k]["validation"]["building_f1"])
    ids = superpixels(image, valid, 8)
    assert (ids[~valid] == -1).all()
    for row in rows.values():
        model = training.load_experiment(run / row["model_file"])
        region = model.geoai_region_size_
        assert row["feature_count"] == len(model_columns(config.groups, region))
        assert (row["mining"] is not None) == row["config"]["hard_mining"]
        assert row["sample_unit"] == ("区域" if region else "像素")
        prediction, confidence = predict_oem(model, raster)
        assert not prediction[~valid].any() and not confidence[~valid].any()
        if region:
            for i in np.unique(ids[valid]):
                assert np.unique(prediction[ids == i]).size == 1
            invalid = Raster(image, ~np.ones_like(valid), Affine.identity(), None)
            assert not predict_oem(model, invalid)[0].any()


def test_region_features_do_not_depend_on_which_other_groups_are_selected():
    rgb = np.random.default_rng(42).integers(0, 256, (36, 44, 3), dtype=np.uint8)
    valid = np.ones(rgb.shape[:2], dtype=bool)
    ids = superpixels(rgb, valid, 10)
    all_groups = ("multiscale", "color", "texture")
    names = model_columns(all_groups, 10)
    features = describe_regions(ids, forest_features(rgb, all_groups), 10)
    assert features.shape == (ids.max() + 1, 45)
    assert np.isfinite(features).all()
    cols = [names.index(k) for k in model_columns(("texture",), 10)]
    np.testing.assert_allclose(features[:, cols], describe_regions(ids, forest_features(rgb, ("texture",)), 10))


def test_shanghai_includes_empty_tiles_and_never_changes_selection(monkeypatch, tmp_path):
    from scripts import compare_shanghai as sh

    path = tmp_path / "report.json"
    initial = '{"winner":"a"}'
    path.write_text(initial)
    known = np.array([[True, True], [True, False]])
    raster = Raster(np.zeros((2, 2, 3), dtype=np.uint8), known, Affine.identity(), None)
    labels = {"empty": np.zeros((2, 2), dtype=np.uint8), "roof": np.array([[1, 0], [1, 0]])}
    monkeypatch.setattr(sh, "SAMPLES", labels)
    monkeypatch.setattr(sh, "sample_files", lambda tile: (tile, tile))
    monkeypatch.setattr(sh, "read_shanghai_image", lambda _: raster)
    monkeypatch.setattr(sh, "read_footprints", lambda tile, _: (labels[tile], []))
    prediction = np.array([[8, 3], [4, 8]])
    monkeypatch.setattr(sh, "_models", lambda *_: [("a", object(), lambda *_: (prediction, None))])
    result = json.loads(sh.compare(tmp_path).read_text())["a"]
    assert result["tiles"]["empty"]["false_positives"] == 1
    assert result["summary"]["building_f1"] == 0.5
    assert path.read_text() == initial
