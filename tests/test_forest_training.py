import json

import numpy as np
import pytest
from affine import Affine

from case_core import forest_training
from case_core.oem_data import PARIS_TEST_TILES, tile_files
from case_core.segmentation import Raster


def test_experiment_compares_on_validation_and_saves_winner(tmp_path, monkeypatch):
    data = tmp_path / "samples"
    for tile in ("train", "validation"):
        for path in tile_files(data, tile):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tile.encode())
    labels = np.tile([0, 0, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8], (12, 1)).astype(np.uint8)
    image = np.repeat((labels * 20)[..., None], 3, axis=-1)
    raster = Raster(image, np.ones_like(labels, dtype=bool), Affine.identity(), None)
    monkeypatch.setattr(forest_training, "read_oem_image", lambda _: raster)
    monkeypatch.setattr(forest_training, "read_oem_labels", lambda *_: labels)
    progress = []

    run = forest_training.run_experiment(
        forest_training.ForestConfig(trees=4, depth=4, pixels_per_class=20), compare=True, data_dir=data,
        output_dir=tmp_path / "runs", training_tiles=("train",), validation_tiles=("validation",),
        progress=lambda step, total, message: progress.append((step, total, message)),
    )

    report = json.loads((run / "report.json").read_text())
    results = report["experiments"]
    assert len(results) == 4
    assert {item["samples"] for item in results.values()} == {40}
    assert all(item["class_counts"][0] == 0 for item in results.values())
    assert all(list(item["validation_tiles"]) == ["validation"] for item in results.values())
    assert report["winner"] == max(results, key=lambda model: results[model]["validation"]["miou"])
    assert forest_training.load_experiment(run / "forest.joblib").n_estimators == results[report["winner"]]["config"]["trees"]
    assert progress[-1][0] == progress[-1][1] == len(progress)


def test_experiment_rejects_leaked_tiles_before_running(tmp_path):
    config = forest_training.ForestConfig()
    for validation in ("train", PARIS_TEST_TILES[0]):
        with pytest.raises(ValueError, match="训练与验证需要各自独立"):
            forest_training.run_experiment(config, training_tiles=("train",), validation_tiles=(validation,),
                                           data_dir=tmp_path, output_dir=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()
