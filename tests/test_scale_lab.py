from dataclasses import asdict, replace
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from case_core import scale_training, v4_training
from case_core.fasterseg import TEST_TILES
from case_core.oem_data import MULTICITY_TRAIN, MULTICITY_VALIDATION
from case_core.scale_data import MANIFEST, SIZES, training, verify
from case_core.scale_experiment import CONFIG, AUTO, PAIR, execute
from case_core.scale_training import budget, prepare_disk
from case_core.scale_ui import records, REFERENCE
from scripts.audit_scale import alternate
from scripts.oem_scale import store
from scripts.scale_pack import pack_models
from test_v4 import _dataset


def test_frozen_split_and_reference():
    assert training(50) == MULTICITY_TRAIN
    assert len(set(training(1000))) == 1000
    assert len(MANIFEST["sha256_image_then_label"]) == 1014
    ref = json.loads(REFERENCE.read_text())["scale"]
    for size in SIZES:
        names = training(size)
        assert names == training(1000)[:size]
        assert not set(names).intersection(TEST_TILES + MULTICITY_VALIDATION)
        assert len({n.rsplit("_", 1)[0] for n in names}) == ref[str(size)]["regions"]
        assert ref[str(size)]["same_config"] == json.loads(json.dumps(asdict(CONFIG)))
    with pytest.raises(ValueError):
        training(999)
    with pytest.raises(ValueError):
        execute([200], feedback=True)


def test_sampling_balances_classes_preserves_order_and_handles_rare_classes():
    x, y = np.arange(8), np.array([1, 1, 1, 1, 4, 8, 8, 8])
    assert budget(x, y, None)[0] is x
    a, b = budget(x, y, 5)
    assert a.tolist() == [0, 1, 4, 5, 6]
    assert b.tolist() == [1, 1, 4, 8, 8]
    assert alternate(
        {"A": ["a", "b", "c"], "B": ["d"]}, {k: {"small": i} for i, k in enumerate("abcd")}, 4
    ) == ["c", "d", "a", "b"]


def test_bad_file_does_not_replace_data(tmp_path):
    p = tmp_path / "tile"
    p.write_bytes(b"old")
    with pytest.raises(ValueError):
        store(p, b"wrong", "0" * 64)
    assert p.read_bytes() == b"old"
    with pytest.raises(ValueError):
        verify([(p, "0" * 64)])


def test_disk_folds_and_partial_cache_equal_memory(tmp_path, monkeypatch):
    _dataset(tmp_path)
    monkeypatch.setattr(scale_training, "ROOT", tmp_path)
    names = ("paris_1", "paris_2")
    cfg = replace(CONFIG, trees=2, region_size=8, pixels_per_class=7)
    normal = v4_training.prepare(cfg, tmp_path, names, (), [], lambda _: None)[0][False]
    for _ in range(2):
        cached = prepare_disk(cfg, tmp_path, names, lambda _: None, tmp_path, None)[0][False]
        assert len(cached) == len(normal)
        for a, b in zip(normal, cached):
            np.testing.assert_array_equal(a.indices, b.indices)
            np.testing.assert_array_equal(a.labels, b.labels)
            np.testing.assert_allclose(a.tile.matrix(cfg.strategies), b.tile.matrix(cfg.strategies))
        # 第二张重新采样时，第一张必须恢复完全相同的随机数状态。
        next((tmp_path / "features").glob("*/paris_2-*.npz")).unlink()


def test_table_uses_named_candidate_not_winner_and_keeps_history_separate(tmp_path):
    p = tmp_path / "aaaaaaaaaaaa"
    p.mkdir()
    report = dict(
        benchmark="scale",
        winner="other",
        training_tiles=list(MULTICITY_TRAIN),
        experiments={PAIR: dict(validation={"building_f1": 0.1}, samples=3)},
        holdout={PAIR: {"summary": {}}},
        feedback=[],
        max_sampled_regions_per_tile=None,
    )
    (p / "report.json").write_text(json.dumps(report))
    (p / "shanghai.json").write_text(json.dumps({PAIR: {"summary": {}}}))
    (p / "forest.joblib").write_bytes(b"model")
    (p / "private.txt").write_text("skip")
    rows = records(False, [50], [p, p])
    assert len(rows) == 2 and rows[0]["run"] is None and rows[1]["run"] == p.name
    assert rows[1]["values"]["validation"]["building_f1"] == 0.1
    assert [r["label"] for r in records(True, [50], [p])] == [PAIR, AUTO]
    target = tmp_path / "models.zip"
    pack_models(target, [p])
    with ZipFile(target) as z:
        assert len(z.namelist()) == 3 and all(
            n.startswith(".local/models/experiments/") for n in z.namelist()
        )


def test_lab_scale_multiselect_and_auto_feedback(monkeypatch):
    from case_core import scale_ui

    monkeypatch.setattr(scale_ui, "list_experiments", lambda: [])
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.query_params.update(case="geoai", view="training", lab="scale")
    app.run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 3
    app.multiselect[0].set_value([200]).run()
    assert list(app.dataframe[0].value["训练版本"]) == ["200 张"]
    app.multiselect[0].set_value([]).run()
    assert not app.button and app.info
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.query_params.update(case="geoai", view="training", lab="feedback")
    app.run()
    assert not app.exception and not app.error
    assert list(app.dataframe[0].value["训练版本"]) == [PAIR, AUTO]


def test_scale_guard_rejects_mixed_settings_and_unpinned_validation(tmp_path, monkeypatch):
    from case_core import forest_training as ft

    options = dict(
        compare="v4-pair",
        objective="building_f1",
        training_tiles=training(50),
        validation_tiles=MULTICITY_VALIDATION,
        holdout=True,
        benchmark="scale",
        scratch=tmp_path,
    )
    with pytest.raises(ValueError, match="固定的模型"):
        ft.run_experiment(replace(CONFIG, depth=7), **options)
    monkeypatch.setattr(ft, "_data_manifest", lambda root, tiles: {t: ["bad", "bad"] for t in tiles})
    with pytest.raises(ValueError, match="固定训练"):
        ft.run_experiment(CONFIG, **options)


def test_registered_legacy_scores_require_unchanged_report(tmp_path):
    from case_core.scale_data import digest

    p = tmp_path / "bbbbbbbbbbbb"
    p.mkdir()
    report = p / "report.json"
    report.write_text(json.dumps({"training_tiles": list(training(200))}))
    (p / "shanghai.json").write_text("{}")
    (p / "scale-evaluation.json").write_text(json.dumps({"report_sha256": digest(report)}))
    assert len(records(False, [200], [p])) == 2
    report.write_text(report.read_text() + "\n")
    assert len(records(False, [200], [p])) == 1
