from dataclasses import replace
from functools import partial
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from affine import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.warp import transform_geom
from shapely.geometry import shape
from streamlit.testing.v1 import AppTest

from case_core import change_models as models, change_ui, map_updates as maps
from case_core.case_registry import get_case, list_cases
from case_core.change_viewer import viewer
from case_core.segmentation import Raster
from case_core.whu import SCENES, INDEX, Scene, sources


def sample():
    history = np.zeros((80, 80), bool)
    history[5:40, 5:40] = True
    history[50:68, 4:15] = True
    reference = history.copy()
    reference[20:32, 5:40] = False
    reference[40:65, 48:73] = True
    reference[50:68, 4:15] = False
    raster = Raster(
        np.zeros((*history.shape, 3), np.uint8),
        np.ones_like(history),
        Affine(0.2, 0, 1564408.4, 0, -0.2, 5179409.2),
        CRS.from_epsg(2193),
    )
    return Scene(92, raster, replace(raster, image=raster.image + 1), history, reference, reference ^ history)


def proposal(scene, minimum=1):
    return maps.propose(scene.history, scene.change, minimum, 0.04, (scene.number, "test"))


def test_independent_case_and_official_scene_index():
    assert get_case("building-change") in list_cases() and get_case("geoai") in list_cases()
    files = [f for s in SCENES for f in sources(s)[:8]]
    assert len(set(files)) == 48
    assert set(files + sources(92)[8:]) == set(INDEX["files"])
    for start, length, size, sha in INDEX["files"].values():
        assert 0 < start < start + length <= INDEX["length"] and size > 0 and len(sha) == 64
    with pytest.raises(ValueError):
        sources(0)


def test_paired_inference_excludes_invalid_and_rejects_misalignment(monkeypatch):
    s = sample()
    s.old.valid[11, 11] = False

    def predict(model, raster):
        return np.full_like(s.history, 8 if raster is s.old else 2, dtype=np.uint8), None

    monkeypatch.setattr(models, "predict_oem", predict)
    monkeypatch.setattr(models, "predict_fasterseg", predict)
    monkeypatch.setattr(models, "predict_bit", lambda model, a, b: np.full(s.history.shape, 0.5))
    for name in models.METHODS:
        assert np.array_equal(models.infer(name, None, s.old, s.new), s.old.valid)
        with pytest.raises(ValueError, match="对齐"):
            models.infer(name, None, s.old, replace(s.new, transform=Affine.identity()))


def test_scores_and_negative_scene():
    assert models.scores([3, 1, 2])["f1"] == pytest.approx(6 / 9)
    assert models.scores([0, 5, 0])["recall"] is None
    assert models.scores([0, 5, 0])["f1"] == 0
    assert models.scores([0, 0, 0])["iou"] is None


def test_detection_chart_uses_one_percent_scale_and_keeps_undefined_recall():
    spec = change_ui.metrics_chart({"模型甲": models.scores([0, 5, 0])}).to_dict()
    assert spec["height"] >= 320
    bars, labels = spec["layer"]
    for layer in (bars, labels):
        assert layer["encoding"]["x"]["axis"]["values"] == [0, .25, .5, .75, 1]
    assert bars["encoding"]["tooltip"][-1]["format"] == ".2%"
    assert len(spec["datasets"]) == 1
    data = next(iter(spec["datasets"].values()))
    assert next(row for row in data if row["指标"] == "召回率")["得分"] is None
    assert "—" in labels["transform"][1]["calculate"]


def test_non_destructive_reviews_and_area_filter():
    s = sample()
    p = proposal(s)
    assert len(p.patches) == 3 and len(proposal(s, 12).patches) == 2
    assert p.signature != proposal(s, 12).signature
    accepted, removed, rejected = p.patches
    result = p.apply({accepted.code: maps.KEEP, removed.code: maps.KEEP, rejected.code: maps.REJECT})
    assert result[55, 9] > 0 and result[25, 22] == 0 and result[50, 58] > 0
    assert result[6, 6] == result[37, 6] == p.history[6, 6]
    assert np.array_equal(p.apply({}) > 0, s.history)
    assert np.array_equal(p.apply({q.code: maps.KEEP for q in p.patches}) > 0, s.reference)
    with pytest.raises(ValueError):
        p.apply({"C999": maps.KEEP})


def test_projected_raster_vector_roundtrip_versions_and_holes(tmp_path):
    s = sample()
    s.change[10:17, 14:21] = True
    p = proposal(s)
    decisions = {q.code: maps.KEEP for q in p.patches}
    files = maps.export(s, p, decisions, "BIT", "test", 1, {})
    out = p.apply(decisions) > 0
    with MemoryFile(files["updated.tif"]) as mem, mem.open() as src:
        assert src.crs == s.new.crs and src.transform == s.new.transform
        assert np.array_equal(src.read(1) > 0, out)
    updated = json.loads(files["updated.geojson"])["features"]
    shapes = [(transform_geom("EPSG:4326", s.new.crs, f["geometry"]), 1) for f in updated]
    assert all(shape(g).is_valid for g, _ in shapes)
    assert np.array_equal(rasterize(shapes, out_shape=out.shape, transform=s.new.transform) > 0, out)
    assert len(json.loads(files["changes.geojson"])["features"]) == len(p.patches)
    assert len(updated) == 2 and len({f["id"] for f in updated}) == 2
    path = maps.save_version(files, tmp_path)
    other = maps.save_version(files, tmp_path)
    assert set(maps.versions(92, tmp_path)) == {path, other} and not maps.versions(146, tmp_path)
    with ZipFile(path / "map.zip") as z:
        assert z.testzip() is None and set(z.namelist()) == set(files)
    html = viewer(s, out)
    assert "https://" not in html and "data:image/jpeg" in html


def test_empty_changes_and_unreviewed_export():
    s = sample()
    p = proposal(s, 9999)
    data = maps.export(s, p, {}, models.FS, "test", 9999, {})
    assert not p.patches and not json.loads(data["changes.geojson"])["features"]
    with ZipFile(BytesIO(maps.archive(data))) as z:
        assert json.loads(z.read("report.json"))["counts"][maps.KEEP] == 0


def test_workflow_approve_reject_undo_save_and_reopen(monkeypatch, tmp_path):
    s = sample()
    monkeypatch.setattr(change_ui, "ROOT", tmp_path)
    monkeypatch.setattr(change_ui, "load_scene", lambda n: s)
    monkeypatch.setattr(change_ui, "forests", lambda: {"example": SimpleNamespace(path=None, label="测试")})
    monkeypatch.setattr(change_ui, "predictions", lambda *a: {name: s.change for name in models.METHODS})
    monkeypatch.setattr(change_ui, "versions", partial(maps.versions, root=tmp_path))
    monkeypatch.setattr(change_ui, "save_version", partial(maps.save_version, root=tmp_path))
    a = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    a.query_params.update(case="building-change", view="training")
    a.run()
    assert not a.exception and not a.error and len(a.dataframe[0].value) == 3
    a.segmented_control[0].set_value("变化复核").run()
    a.selectbox(key="whu-method").set_value("BIT").run()
    a.button[0].click().run()
    a.button[1].click().run()
    a.button[2].click().run()
    a.segmented_control[0].set_value("模型对比").run()
    a.segmented_control[0].set_value("地图更新与导出").run()
    assert a.selectbox(key="whu-method").value == "BIT" and a.metric[0].value == "1 / 2"
    a.checkbox[0].check().run()
    a.button[0].click().run()
    assert not a.exception and not a.error
    (path,) = maps.versions(92, tmp_path)
    assert json.loads((path / "report.json").read_bytes())["counts"] == {
        maps.KEEP: 1,
        maps.REJECT: 0,
        maps.PENDING: 1,
    }
    a.button[1].click().run()
    assert a.metric[0].value == "1 / 2"


def test_board_contains_aligned_source_layers_and_all_models():
    from case_core.change_board import board

    scene = sample()
    masks = {key: scene.change for key in models.METHODS}
    html = board(scene, masks, {k: {"f1": None} for k in masks})
    assert html.count("data:image/png;base64,") == 8
    assert "八图联动" in html and "错分检查" in html and "__DATA__" not in html


def test_manual_geometry_split_merge_and_persistence(tmp_path):
    from case_core import review_drafts as d

    s = sample()
    base = proposal(s)
    path = tmp_path / "review.json"
    initial = d.read(path)
    p = next(q for q in base.patches if q.kind == maps.ADD)
    a = d.update(base, initial, p.code, "拆分", [(59, 30), (59, 75)])
    split = d.materialize(base, a)
    assert len(split.patches) == len(base.patches) + 1
    assert (split.apply(a["decisions"]) > 0).sum() == s.history.sum() + 625
    b = d.update(base, a, p.code, "合并", other="C004")
    d.persist(path, b)
    combined = d.materialize(base, d.read(path))
    assert np.array_equal(combined.apply(b["decisions"]), base.apply({p.code: maps.KEEP}))
    c = d.update(base, b, p.code, "修正", [(48, 40), (58, 40), (58, 50), (48, 50)])
    c = d.update(base, c, None, "补绘", [(60, 5), (70, 5), (70, 15), (60, 15)])
    assert (d.materialize(base, c).apply(c["decisions"]) > 0).sum() == s.history.sum() + 200
    with pytest.raises(ValueError):
        d.update(base, c, None, "补绘", [(60, 5), (70, 5), (70, 15), (60, 15)])
    assert np.array_equal(base.apply({}), base.history)


def test_desktop_gis_outputs(tmp_path):
    import fiona
    from case_core.deliverables import package, stats

    scene = sample()
    p = proposal(scene)
    files = maps.export(scene, p, {q.code: maps.KEEP for q in p.patches}, "BIT", "test", 1, {})
    with ZipFile(BytesIO(package(files))) as z:
        z.extractall(tmp_path)
    assert set(fiona.listlayers(tmp_path / "buildings.gpkg")) == {"history", "changes", "updated", "review"}
    for f in ["updated.shp", "buildings.gpkg"]:
        with fiona.open(tmp_path / f, **({"layer": "updated"} if f.endswith("gpkg") else {})) as src:
            assert len(src) == stats(files)[-1]["要素数"]
            assert src.crs.to_epsg() == 4326
    assert (tmp_path / "attributes.xlsx").exists() and (tmp_path / "review.csv").exists()


def test_fusion_and_feedback_do_not_label_unconfirmed(tmp_path):
    from case_core import change_feedback as lab

    masks = dict(zip(models.METHODS, [np.array(x, bool) for x in [[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]]]))
    mix = lab.fusion(masks)
    assert [int(m.sum()) for m in mix.values()] == [3, 1, 2, 2]
    with pytest.raises(ValueError):
        lab.fusion(masks, (0, 0, 0))
    s = sample()
    p = proposal(s)
    decisions = {p.patches[0].code: maps.KEEP, p.patches[1].code: maps.REJECT}
    tags = lab.labels(p, decisions)
    assert np.array_equal(tags > 0, p.regions == p.patches[0].number)
    assert (lab.labels(p, decisions, True) > 0).sum() > (tags > 0).sum()
    f = lab.collect(s.number, p, decisions, "BIT", library=tmp_path)
    assert lab.samples(tmp_path)[0]["文件"] == f.name
    with pytest.raises(ValueError):
        lab.train([f, f])


def test_feedback_excludes_whole_training_scene_and_is_repeatable(tmp_path, monkeypatch):
    from case_core import change_feedback as lab

    s = sample()
    p = proposal(s)
    f = lab.collect(92, p, {q.code: maps.KEEP for q in p.patches}, "BIT", library=tmp_path)
    monkeypatch.setattr(lab, "SCENES", (92, 146))
    monkeypatch.setattr(lab, "load_scene", lambda number: replace(s, number=number))

    def rerun():
        folder = lab.train([f], trees=8, root=tmp_path / "runs")
        return json.loads((folder / "report.json").read_bytes())

    first = rerun()
    assert first["training"] == [92] and first["validation"] == [146]
    assert set(first["scenes"]) == {"146"}
    assert first["scenes"] == rerun()["scenes"]


def test_review_board_aligns_candidate_without_disclosing_target_labels():
    import base64
    import cv2
    from case_core.change_board import review_board

    scene = sample()
    p = proposal(scene)
    for patch in p.patches:
        box = (slice(3, 73), slice(5, 75))
        html = review_board(scene, patch, p.regions, box)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        assert data["review"] == dict(
            x=5, y=3, span=70, code=patch.code, kind=patch.kind, add=patch.kind == maps.ADD
        )
        assert len(data["photos"]) == 2 and len(data["layers"]) == 2
        for url, expected in zip(data["layers"], [scene.history, p.regions == patch.number]):
            raw = base64.b64decode(url.split(",", 1)[1])
            layer = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(layer > 0, expected)
