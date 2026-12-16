import json

import numpy as np
import pytest
import rasterio
from affine import Affine

from case_core.building_metrics import diagnostic_counts, diagnostic_scores
from case_core.error_analysis import error_masks
from case_core.feedback import load_corrections, save_correction, split_feedback
from case_core.forest_training import ForestConfig, experiment_candidates, load_experiment, run_experiment
from case_core.forest_v4 import BASE, STRATEGIES
from case_core.model_catalog import read_catalog
from case_core.oem_data import tile_files
from case_core.segmentation import Raster, WGS84, predict_oem, read_oem_image


def _dataset(root):
    # 真实 GeoTIFF 读写，训练、反馈、验证各使用独立文件。
    for i, tile in enumerate(("paris_1", "paris_2", "paris_10", "paris_14")):
        labels = np.full((56, 80), 4, dtype="uint8")
        labels[:, 40:] = 8
        rgb = np.stack((labels * 20 + i, labels * 10, labels * 15))
        for path, data in zip(tile_files(root, tile), (rgb, labels[None])):
            path.parent.mkdir(exist_ok=True, parents=True)
            with rasterio.open(path, "w", driver="GTiff", width=80, height=56, count=len(data),
                               dtype="uint8", crs=WGS84, transform=Affine(3e-6, 0, 2, 0, -3e-6, 48)) as dst:
                dst.write(data)


def test_v4_complete_grid_feedback_isolation_and_inference(tmp_path):
    _dataset(tmp_path)
    library = tmp_path / "feedback"
    record = save_correction("paris_10", [[0, 0], [32, 0], [32, 55], [0, 55]], 4, "停放车辆", "V3",
                             root=tmp_path, library=library)
    assert load_corrections(library) == [record]
    config = ForestConfig(trees=3, groups=("color",), region_size=8, strategies=tuple(STRATEGIES), feedback=True)
    progress = []
    run = run_experiment(config, compare="v4", training_tiles=("paris_1", "paris_2"),
                         validation_tiles=("paris_10", "paris_14"), data_dir=tmp_path,
                         output_dir=tmp_path / "runs", feedback_dir=library,
                         progress=lambda step, total, msg: progress.append((step, total)))
    assert progress[-1] == (len(progress), len(progress))
    report = json.loads((run / "report.json").read_text())
    assert report["excluded_validation"] == ["paris_10"]
    assert report["validation_tiles"] == ["paris_14"]
    assert report["feedback"] == [record]
    assert len(report["experiments"]) == 8
    versions, scopes = read_catalog([run])
    assert [v.code for v in versions.values()] == ["V1.0", *(f"V4.{i}" for i in range(8))]
    assert scopes[0].tiles == ("paris_14",)
    raster = read_oem_image(tile_files(tmp_path, "paris_14")[0])
    raster.valid[0, :] = False
    for name, result in report["experiments"].items():
        model = load_experiment(run / result["model_file"])
        assert result["feature_count"] == model.n_features_in_
        assert list(result["validation_tiles"]) == ["paris_14"]
        assert bool(result["corrected_regions"]) == name.startswith("V4.7")
        labels, probs = predict_oem(model, raster)
        assert not labels[0].any() and not probs[0].any()
        assert set(np.unique(labels[1:])).issubset({4, 8})
        assert np.isfinite(probs).all()
        assert result["validation"]["blue_water"] is None
    assert report["experiments"]["V4.7 人工反馈"]["samples"] > report["experiments"][BASE]["samples"]


def test_v4_pair_and_invalid_configuration():
    config = ForestConfig(region_size=14, strategies=("context", "geometry"))
    assert list(experiment_candidates(config, "v4-pair")) == [BASE, "V4.6 综合策略"]
    assert len(experiment_candidates(config, "v4")) == 4
    with pytest.raises(ValueError):
        ForestConfig(strategies=("unknown",))
    with pytest.raises(ValueError):
        ForestConfig(error_weights=(1.,))
    with pytest.raises(ValueError):
        experiment_candidates(config, "building")
    with pytest.raises(ValueError):
        experiment_candidates(ForestConfig(), "v4")


def test_feedback_rejects_reserved_tiles_and_mismatched_images(tmp_path):
    with pytest.raises(ValueError):
        save_correction("houston_16", [], 4, "车辆", "V4", library=tmp_path)
    with pytest.raises(ValueError):
        split_feedback([{"tile": "shanghai_73"}], ("paris_1",), ("paris_10",))
    with pytest.raises(ValueError):
        split_feedback([{"tile": "paris_10"}], ("paris_1",), ("paris_10",))
    _dataset(tmp_path)
    library = tmp_path / "feedback"
    save_correction("paris_1", [[0, 0], [35, 0], [35, 55]], 4, "车辆", "V4", root=tmp_path, library=library)
    tile_files(tmp_path, "paris_1")[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="影像已变化"):
        run_experiment(ForestConfig(region_size=14, feedback=True), compare="v4", data_dir=tmp_path,
                       training_tiles=("paris_1",), validation_tiles=("paris_10",), feedback_dir=library)


def test_diagnostics_and_error_overlay_match_and_ignore_unlabelled_pixels():
    reference = np.array([[4, 4, 8, 8], [0, 3, 3, 4]], "uint8")
    pred = np.array([[8, 4, 6, 8], [8, 8, 3, 8]], "uint8")
    valid = np.ones_like(reference, bool)
    valid[1, 3] = False
    rgb = np.zeros((*valid.shape, 3), "uint8")
    rgb[0, 2, 2] = 180
    raster = Raster(rgb, valid, Affine(3e-6, 0, 2, 0, -3e-6, 48), WGS84)
    metrics = diagnostic_scores(diagnostic_counts(raster, reference, pred))
    masks = error_masks(raster, reference, pred, 8, True)
    assert metrics["road_fp"] == metrics["developed_fp"] == metrics["small_recall"] == .5
    assert metrics["blue_water"] == 1
    assert masks["偏蓝建筑→水体"].sum() == masks["道路→建筑"].sum() == 1
    assert masks["所有错分"].sum() == 3
    assert not error_masks(raster, reference, pred, 8, True)["全部建筑误报"][1, 0]
