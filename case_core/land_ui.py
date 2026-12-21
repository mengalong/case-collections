"""地表覆盖变化演示，使用已有 WHU 双期影像。"""
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st
from rasterio.io import MemoryFile
from pyproj import Transformer
from shapely.ops import transform as project
from shapely.geometry import shape, mapping
from rasterio.features import shapes

from .land_changes import transitions
from .segmentation import OEM_NAMES, OEM_COLORS, predict_oem
from .whu import SCENES, load_scene
from .forest_checkpoint import load_or_train_forest
from .oem_data import DATA_DIR, TRAIN_TILES


@st.cache_data(show_spinner=False)
def classify(number):
    scene = load_scene(number)
    model = load_or_train_forest(DATA_DIR, TRAIN_TILES)
    a, _ = predict_oem(model.model, scene.old)
    b, _ = predict_oem(model.model, scene.new)
    return a, b, scene.old.valid & scene.new.valid, model.path.name


def color(labels):
    return np.asarray(OEM_COLORS, dtype="uint8")[labels]


def export(scene, regions, candidates, decisions):
    convert = Transformer.from_crs(scene.new.crs, 4326, always_xy=True).transform
    by_id = {i: p for i, p in enumerate(candidates, 1)}
    features = []
    for geom, value in shapes(regions, mask=regions > 0, transform=scene.new.transform):
        p = by_id[int(value)]
        if decisions.get(p.code) != "通过":
            continue
        features.append(dict(type="Feature", geometry=mapping(project(convert, shape(geom))),
            properties=dict(id=p.code, before=OEM_NAMES[p.before], after=OEM_NAMES[p.after],
                            area_m2=round(p.pixels * .04, 2), status="通过")))
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr("changes.geojson", json.dumps(dict(type="FeatureCollection", features=features), ensure_ascii=False))
        z.writestr("review.json", json.dumps(decisions, ensure_ascii=False))
    return buf.getvalue()


def render_land():
    st.subheader("国土地类变化智能监测")
    st.caption("演示使用 WHU 双期影像和 OpenEarthMap 类别。类别表示影像地表覆盖，业务地类需结合调查底图核实。")
    number = st.selectbox("双期样区", SCENES, format_func=lambda n: f"WHU-{n:03} · 2012 → 2016")
    minimum = st.number_input("最小图斑面积（平方米）", min_value=1, value=12)
    if st.button("识别地类变化", type="primary"):
        with st.spinner("正在识别两期影像"):
            a,b,valid,model = classify(number)
        st.session_state["land-result"] = (number, minimum, a,b,valid,model)
        st.session_state["land-decisions"] = {}
    result = st.session_state.get("land-result")
    if not result or result[:2] != (number, minimum):
        return
    _,_,a,b,valid,model = result
    scene = load_scene(number)
    matrix, regions, candidates = transitions(a,b,valid,.04,minimum)
    st.caption("随机森林模型 " + model)
    left,right = st.columns(2)
    left.image(scene.old.image, caption="2012 · 原始影像")
    right.image(scene.new.image, caption="2016 · 原始影像")
    left,right = st.columns(2)
    left.image(color(a), caption="2012 · 地表覆盖预测")
    right.image(color(b), caption="2016 · 地表覆盖预测")
    st.caption(" · ".join(f"{i} {name}" for i,name in enumerate(OEM_NAMES) if i))
    with st.expander("地类转换面积矩阵", expanded=True):
        frame = pd.DataFrame(matrix[1:,1:] * .04, index=OEM_NAMES[1:], columns=OEM_NAMES[1:])
        st.caption("行是 2012 年类别，列是 2016 年类别，单位为平方米。对角线为类别保持不变的面积。")
        st.dataframe(frame.round(2))
    decisions = st.session_state["land-decisions"]
    st.write(f"候选 {len(candidates)} 处 · 已处理 {len(decisions)} 处")
    if candidates:
        lookup = {p.code:(i,p) for i,p in enumerate(candidates, 1)}
        code = st.selectbox("选择变化图斑", list(lookup), format_func=lambda k: f"{k} · {OEM_NAMES[lookup[k][1].before]} → {OEM_NAMES[lookup[k][1].after]}")
        i,p = lookup[code]
        x,y,w,h = p.box
        crop = scene.new.image[y:y+h,x:x+w].copy()
        mask = regions[y:y+h,x:x+w] == i
        crop[mask] = (crop[mask]*.5 + np.array([0,220,150])*.5).astype("uint8")
        st.image(crop, caption=f"{code} · {p.pixels*.04:,.2f} m² · {decisions.get(code, '待复核')}")
        c,d,e = st.columns(3)
        if c.button("通过"):
            decisions[code] = "通过"
        if d.button("驳回"):
            decisions[code] = "驳回"
        if e.button("撤回"):
            decisions.pop(code, None)
    st.download_button("下载通过的变化图斑和复核记录", export(scene,regions,candidates,decisions),
                       f"land-{number}.zip", "application/zip")
