import hashlib
import json
import zlib

import numpy as np
import pytest
from affine import Affine

from case_core import forest_training as training
from case_core.fasterseg import TEST_TILES
from case_core.oem_data import MULTICITY_TRAIN, MULTICITY_VALIDATION, PARIS_TEST_TILES, tile_files
from case_core.segmentation import (FEATURE_GROUPS, Raster, feature_names, forest_features,
                                    pixel_features, predict_oem)
from scripts import oem_multicity


def test_download_selection_matches_disjoint_splits(tmp_path):
    train, val = set(MULTICITY_TRAIN), set(MULTICITY_VALIDATION)
    assert (len(train), len(val)) == (50, 14)
    assert len({name.split("_")[0] for name in train}) == 8
    assert not train & val and not (train | val) & set(TEST_TILES + PARIS_TEST_TILES)
    groups = oem_multicity.pending(tmp_path)
    assert sum(map(len, groups)) == 98
    for group in groups:
        assert group[-1][1] - group[0][0] <= 6_000_000


def test_partial_download_checks_response_and_digest(monkeypatch, tmp_path):
    payload = b"example TIFF"
    compressed = zlib.compress(payload)[2:-4]
    target = tmp_path / "images" / "example.tif"
    digest = hashlib.sha256(payload).hexdigest()
    group = [(11, 11 + len(compressed), target, len(payload), digest)]

    class Client:
        status_code = 200
        headers = {"Content-Range": f"bytes 11-{10+len(compressed)}/{oem_multicity.ARCHIVE_SIZE}"}
        content = compressed

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def get(self, *args, **kwargs):
            return self

        def raise_for_status(self):
            pass

    monkeypatch.setattr(oem_multicity, "session", Client)
    with pytest.raises(ValueError, match="ZIP"):
        oem_multicity.fetch(group)
    Client.status_code = 206
    with pytest.raises(ValueError, match="SHA-256"):
        oem_multicity.fetch([(*group[0][:-1], "bad")])
    assert not target.exists()
    assert oem_multicity.fetch(group) == 1
    assert target.read_bytes() == payload


def test_feature_grid_matches_individual_extraction():
    rgb = np.random.default_rng(42).integers(0, 256, (36, 44, 3), dtype=np.uint8)
    config = training.ForestConfig(groups=tuple(FEATURE_GROUPS))
    grid = training.experiment_candidates(config, "features")
    assert len(grid) == 8
    full = forest_features(rgb, config.groups)
    names = feature_names(config.groups)
    assert full.shape == (36, 44, 32) and np.isfinite(full).all()
    np.testing.assert_array_equal(full[:, :, :8], pixel_features(rgb))
    for candidate in grid.values():
        idx = [names.index(name) for name in feature_names(candidate.groups)]
        np.testing.assert_array_equal(forest_features(rgb, candidate.groups), full[:, :, idx])
    with pytest.raises(ValueError):
        training.ForestConfig(groups=("unknown",))


def test_grid_persists_every_model_and_excludes_controls_from_selection(monkeypatch, tmp_path):
    refs = np.tile([0, 2, 2, 4, 4, 8, 8, 8], (12, 1)).astype(np.uint8)
    image = np.full((*refs.shape, 3), 100, dtype=np.uint8)
    raster = Raster(image, np.ones_like(refs, dtype=bool), Affine.identity(), None)
    root = tmp_path / "samples"
    for tile in ("train", "val", *training.TRAIN_TILES, *TEST_TILES):
        for path in tile_files(root, tile):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tile.encode())
    monkeypatch.setattr(training, "TEST_DIR", root)
    monkeypatch.setattr(training, "read_oem_image", lambda _: raster)
    monkeypatch.setattr(training, "read_oem_labels", lambda *_: refs)
    monkeypatch.setattr(training, "load_fasterseg", lambda: object())
    monkeypatch.setattr(training, "predict_fasterseg", lambda *_: (refs, None))
    base, _ = training._fit(training.ForestConfig(trees=2), pixel_features(image).reshape(-1, 8),
                            refs.ravel(), lambda _: None)
    monkeypatch.setattr(training, "load_or_train_forest", lambda *_: type("Checkpoint", (), {"model": base}))
    steps = []
    run = training.run_experiment(
        training.ForestConfig(trees=2, groups=("color", "texture")), compare="features",
        controls=True, fasterseg=True, holdout=True, training_tiles=("train",), validation_tiles=("val",),
        data_dir=root, output_dir=tmp_path / "models", progress=lambda step, total, msg: steps.append((step, total)))
    report = json.loads((run / "report.json").read_text())
    assert steps[-1] == (len(steps), len(steps))
    assert len(report["experiments"]) == 4
    assert report["controls"]["FasterSeg"]["validation"]["miou"] == 1
    assert report["winner"] in report["experiments"]
    assert set(report["holdout"]) == {report["winner"], *report["controls"]}
    for item in report["experiments"].values():
        model = training.load_experiment(run / item["model_file"])
        assert model.n_features_in_ == len(item["feature_importance"]) == item["feature_count"]
        assert predict_oem(model, raster)[0].shape == refs.shape


@pytest.mark.parametrize("tile", [TEST_TILES[0], MULTICITY_VALIDATION[-1]])
def test_reserved_images_cannot_be_used_to_train(tile, tmp_path):
    with pytest.raises(ValueError, match="留出测试"):
        training.run_experiment(training.ForestConfig(), training_tiles=(tile,), validation_tiles=("val",),
                                data_dir=tmp_path)
