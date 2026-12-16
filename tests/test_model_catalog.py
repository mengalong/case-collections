import json

from case_core.model_catalog import read_catalog
from case_core.model_comparison import _chart, _valid


def _run(path, *, stamp="2026-12-15T12:00:00+00:00", checksum="a"):
    path.mkdir()
    for filename in ("forest.joblib", "candidate-5.joblib"):
        (path / filename).touch()
    tile = "austin_46"
    scores = {"building_f1": .62, "miou": None}
    result = {"validation": scores, "validation_tiles": {tile: scores}}
    report = {
        "winner": "OBIA", "objective": "building_f1", "created_at": stamp,
        "training_tiles": ["paris_1", "austin_8"], "validation_tiles": [tile],
        "data_sha256_image_then_label": {tile: [checksum, "label"]},
        "experiments": {
            "OBIA": {**result, "config": {"region_size": 14}, "model_file": "forest.joblib", "feature_count": 45},
            "像素基线": {**result, "config": {}, "model_file": "candidate-5.joblib"},
            "非法文件": {**result, "config": {}, "model_file": "../forest.joblib"},
            "未保存": {**result, "config": {}, "model_file": "candidate-2.joblib"},
        },
        "controls": {"FasterSeg": result, "原始随机森林 · 巴黎": result},
        "holdout": {"OBIA": {"summary": scores, "tiles": {"palu_8": scores}}},
        "holdout_sha256": {"palu_8": ["x", "y"]},
    }
    (path / "report.json").write_text(json.dumps(report))
    return report


def test_catalog_loads_candidate_by_filename_and_keeps_link(tmp_path):
    run = tmp_path / "0123456789ab"
    _run(run)
    versions, scopes = read_catalog([run], "austin_46")
    assert list(versions) == ["", run.name + "-5", run.name]
    assert versions[run.name + "-5"].code == "V3.0"
    best = versions[run.name]
    assert best.code == "V3.2" and best.features == 45 and best.winner == "建筑 F1"
    assert best.path == run / "forest.joblib" and run.name not in best.label
    assert [s.kind for s in scopes] == ["多城市验证", "跨城市留出测试", "单图"]
    assert scopes[0].scores.keys() == scopes[2].scores.keys() == {*versions, "FasterSeg"}
    assert list(scopes[1].scores) == [run.name]


def test_catalog_keeps_legacy_winner_and_separates_dataset_changes(tmp_path):
    runs = [tmp_path / name for name in ("alpha", "beta", "gamma")]
    for i, run in enumerate(runs):
        report = _run(run, stamp=f"2026-12-15T12:00:0{i}+00:00", checksum="b" if i == 2 else "a")
        result = report["experiments"]["像素基线"]
        del result["model_file"]
        result["config"]["groups"] = ["multiscale", "color", "texture"]
        report.update(experiments={"综合": result}, winner="综合")
        (run / "report.json").write_text(json.dumps(report))
        (run / "shanghai.json").write_text(json.dumps({"综合": {"summary": {"building_f1": 0},
                                                                 "tiles": {"sh_1": {}}}}))
    versions, scopes = read_catalog(runs)
    assert versions["alpha"].code == "V2.7" and versions["alpha"].path == runs[0] / "forest.joblib"
    assert versions["alpha"].label != versions["beta"].label
    assert [s.kind for s in scopes] == ["多城市验证", "多城市验证", "上海应用测试"]
    assert set(scopes[0].scores) == {"alpha", "beta", "FasterSeg", ""}
    assert set(scopes[1].scores) == {"gamma", "FasterSeg", ""}
    assert set(scopes[2].scores) == {"alpha", "beta", "gamma"}


def test_chart_preserves_zero_handles_missing_control_and_escapes_text():
    assert _valid(0) and not _valid(None) and not _valid(float("nan"))
    html = _chart({"": ("V1.0", .48), "example": ("V3.2 <test>", .62)}, "example", "building_f1")
    assert "+14.00" in html and "62.00%" in html and "is-selected" in html
    assert "&lt;test&gt;" in html and "<test>" not in html
    html = _chart({"example": ("V2.0", 0)}, "example", "precision")
    assert "0.00%" in html and "比 V1.0" not in html


def test_v46_versions_label_training_size_without_changing_scheme(tmp_path):
    runs = [tmp_path / name for name in ("000000000050", "000000000200", "000000001000")]
    for run, size in zip(runs, (50, 200, 1000)):
        report = _run(run)
        best = report["experiments"]["OBIA"]
        best["config"]["strategies"] = ["context", "geometry"]
        report.update(
            winner="V4.6 综合策略",
            training_tiles=[f"region_{i}" for i in range(size)],
            experiments={"V4.6 综合策略": best, "V4.0 区域基线": report["experiments"]["像素基线"]},
        )
        (run / "report.json").write_text(json.dumps(report, ensure_ascii=False))
    versions, scopes = read_catalog(runs)
    assert versions[""].label == "V1.0 巴黎基础模型"
    for run, size in zip(runs, (50, 200, 1000)):
        assert versions[run.name].code == "V4.6"
        assert versions[run.name].label == f"V4.6 上下文＋几何 · {size} 张训练版 ★"
        assert versions[run.name].training == size
    assert {run.name for run in runs} <= scopes[0].scores.keys()
