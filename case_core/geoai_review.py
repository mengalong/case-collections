"""Review candidate building outlines and export operator-approved features."""

import json

import folium
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from shapely.geometry import mapping

from .annotation_lab import rasterize_building
from .segmentation import WGS84, building_features


PENDING = "待复核"
KEEP = "保留"
REJECT = "排除"


def feature_collection(features, geographic, decisions=None, *, approved_only=False):
    features_out = []
    for pixel, world, properties in features:
        properties = properties.copy()
        if decisions is not None:
            status = decisions.get(properties["id"], PENDING)
            if approved_only and status != KEEP:
                continue
            properties["review_status"] = status
        features_out.append({
            "type": "Feature", "properties": properties, "geometry": mapping(world if geographic else pixel),
        })
    collection = {"type": "FeatureCollection", "features": features_out}
    if not geographic:
        collection["coordinate_space"] = "image_pixels_xy_origin_top_left"
    return collection


def draw_outlines(image, layers):
    result = Image.fromarray(image)
    draw = ImageDraw.Draw(result)
    for features, color, width in layers:
        for pixel, _, _ in features:
            polygons = pixel.geoms if pixel.geom_type == "MultiPolygon" else [pixel]
            for polygon in polygons:
                for ring in (polygon.exterior, *polygon.interiors):
                    draw.line([(vertex[0], vertex[1]) for vertex in ring.coords], fill=color, width=width)
    return result


def _map(raster, predicted, reference, decisions):
    west, south, east, north = raster.bounds
    bounds = [[south, west], [north, east]]
    map_view = folium.Map(tiles=None, control_scale=True, zoom_snap=0.25)
    folium.raster_layers.ImageOverlay(raster.image, bounds=bounds, name="原始影像").add_to(map_view)
    if predicted:
        folium.GeoJson(feature_collection(predicted, True, decisions), name="建筑候选",
                       style_function=lambda feature: {
                           "color": {KEEP: "#38bdf8", REJECT: "#94a3b8"}.get(
                               feature["properties"]["review_status"], "#ef4444"),
                           "weight": 2, "fillOpacity": 0.08,
                       }, tooltip=folium.GeoJsonTooltip(fields=["id", "review_status", "area_m2", "perimeter_m"],
                                                          aliases=["编号", "复核状态", "面积（m²）", "周长（m）"])).add_to(map_view)
    if reference:
        folium.GeoJson(feature_collection(reference, True), name="数据集参考建筑",
                       style_function=lambda _: {"color": "#4ade80", "weight": 2, "fillOpacity": 0}).add_to(map_view)
    map_view.fit_bounds(bounds)
    folium.LayerControl(collapsed=False).add_to(map_view)
    st.iframe(map_view.get_root().render(), height=520)


@st.cache_data(show_spinner=False)
def _outlines(mask, minimum, tolerance, georeference, pixel_area, _raster):
    return building_features(mask, minimum, tolerance, _raster, pixel_area)


def render_review(image, labels, reference, valid, building, *, raster, pixel_area, source,
                  review_key, model_name, manual_outline=None, reference_outlines=None):
    st.subheader("建筑轮廓复核")
    controls = st.columns(2)
    minimum = controls[0].slider("最小连通区域（像素）", 1, 500, 60)
    tolerance = controls[1].slider("轮廓简化容差（像素）", 0.0, 4.0, 0.7, 0.1)
    georeference = (tuple(raster.transform), raster.crs.to_wkt()) if raster is not None and raster.crs else None
    predicted = _outlines((labels == building) & valid, minimum, tolerance, georeference, pixel_area, raster)
    for _, _, properties in predicted:
        properties["source"] = model_name
    references = reference_outlines
    if references is None:
        references = _outlines((reference == building) & valid, 1, 0, georeference, pixel_area, raster) if reference is not None else []
    show_ref = st.checkbox("显示参考建筑轮廓", value=True) if reference is not None else False

    manual = []
    if manual_outline and st.checkbox("把手动标注加入复核候选", value=True):
        try:
            manual_mask = (rasterize_building(manual_outline, labels.shape, building) == building) & valid
        except ValueError as error:
            st.warning(f"手动标注未加入候选：{error}")
        else:
            outlines = _outlines(manual_mask, 1, 0, georeference, pixel_area, raster)
            for index, (pixel, world, properties) in enumerate(outlines, 1):
                manual.append((pixel, world, {**properties, "id": f"M-{index:03d}", "source": "手动标注"}))
    features = [*predicted, *manual]
    ids = {feature[2]["id"]: feature for feature in features}
    scope = (review_key, model_name, minimum, tolerance)
    decisions = st.session_state.setdefault("geoai-review", {}).setdefault(scope, {})
    manual_scope = st.session_state.setdefault("geoai-manual-review", {})
    if manual_scope.get(scope) != manual_outline:
        manual_scope[scope] = manual_outline
        for key in list(decisions):
            if key.startswith("M-"):
                del decisions[key]

    left, right = st.columns([1.25, 1])
    with right:
        st.metric("预测建筑连通区域", len(predicted))
        if reference is not None:
            st.caption(f"参考建筑面 {len(references)} 个。相接的建筑在预测掩膜中可能合成一个连通区域。")
        focus = st.selectbox("定位并复核建筑面", ["", *ids], format_func=lambda value: value or "选择一个候选编号")
        if focus:
            st.caption(f"{focus} · {decisions.get(focus, PENDING)}")
            for column, status in zip(st.columns(3), (KEEP, REJECT, PENDING)):
                column.button(status, key=f"review-{status}", on_click=decisions.__setitem__, args=(focus, status))
        if features:
            rows = [
                {"编号": identifier, "来源": feature[2]["source"], "复核": decisions.get(identifier, PENDING),
                 "像素数": feature[2]["pixels"], "面积（m²）": feature[2]["area_m2"], "周长（m）": feature[2]["perimeter_m"]}
                for identifier, feature in ids.items()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
    with left:
        st.image(draw_outlines(image, (
            (predicted, (255, 65, 65), 2), (references if show_ref else [], (80, 235, 133), 2),
            (manual, (56, 189, 248), 2), ([ids[focus]] if focus else [], (255, 220, 75), 3),
        )), caption="预测（红）· 参考（绿）· 手动标注（蓝）· 当前复核项（黄）")

    geographic = raster is not None and raster.crs is not None
    suffix = "geojson" if geographic else "json"
    fmt = "WGS84 GeoJSON" if geographic else "像素轮廓 JSON"
    mime = "application/geo+json" if geographic else "application/json"
    pair = st.columns(2)
    for target, approved_only in zip(pair, (False, True)):
        collection = feature_collection(features, geographic, decisions, approved_only=approved_only)
        name = "复核保留" if approved_only else "全部候选"
        count = len(collection["features"])
        target.download_button(f"下载{name} · {fmt}（{count}）", json.dumps(collection, allow_nan=False),
                               file_name=f"{source}_{'reviewed' if approved_only else 'candidates'}.{suffix}",
                               mime=mime, disabled=count == 0, on_click="ignore")
    if geographic and raster.crs == WGS84 and not (raster.transform.b or raster.transform.d):
        if st.checkbox("打开 GIS 图层地图"):
            _map(raster, features, references if show_ref else [], decisions)
