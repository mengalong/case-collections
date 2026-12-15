from __future__ import annotations

import json
from time import perf_counter

import cv2
import folium
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from rasterio.errors import RasterioError
from shapely.geometry import mapping

from .annotation_lab import render_annotation_lab
from .fasterseg import ASSETS, MODEL_DIR, TEST_DIR, TEST_TILES, load_fasterseg, predict_fasterseg
from .forest_checkpoint import load_or_train_forest
from .image_ops import rgb_to_gray, sobel_magnitude
from .oem_data import DATA_DIR, TRAIN_TILES, VALIDATION_TILES, tile_files
from .sample_scene import CLASS_COLORS, CLASS_NAMES, build_scene
from .segmentation import (
    OEM_BUILDING, OEM_COLORS, OEM_NAMES, WGS84, boundary_f1, building_features, confusion,
    predict_oem, read_oem_image, read_oem_labels, scores,
)


RF = "随机森林"
FASTERSEG = "FasterSeg"
COMPARE = "并排对照"


def _signature(paths):
    return tuple((path.stat().st_size, path.stat().st_mtime_ns) for path in paths)


@st.cache_data(show_spinner=False)
def _raster(path, signature):
    return read_oem_image(path)


@st.cache_resource(show_spinner="正在准备本地随机森林模型…")
def _oem_model(root, signature):
    return load_or_train_forest(root, TRAIN_TILES).model


@st.cache_data(show_spinner="正在从 RGB 影像推理…")
def _prediction(root, tile_id, image_signature, training_signature):
    image_path, _ = tile_files(root, tile_id)
    raster = _raster(image_path, image_signature)
    model = _oem_model(DATA_DIR, training_signature)
    start = perf_counter()
    prediction, confidence = predict_oem(model, raster)
    return prediction, confidence, perf_counter() - start


@st.cache_resource(show_spinner="正在载入官方 FasterSeg 权重…")
def _fasterseg_model(signature):
    return load_fasterseg()


@st.cache_data(show_spinner="FasterSeg 正在从 RGB 影像推理…")
def _fasterseg_prediction(root, tile_id, image_signature, model_signature):
    raster = _raster(tile_files(root, tile_id)[0], image_signature)
    model = _fasterseg_model(model_signature)
    start = perf_counter()
    prediction, confidence = predict_fasterseg(model, raster)
    return prediction, confidence, perf_counter() - start


def _sample_name(tile):
    return f"{tile} · 独立测试" if tile in TEST_TILES else tile


def render_geoai_case(case) -> None:
    st.title(case.name + "实验平台")
    tiles = {
        tile: root for root, names in ((DATA_DIR, VALIDATION_TILES), (TEST_DIR, TEST_TILES))
        for tile in names if tile_files(root, tile)[0].is_file()
    }
    source = st.selectbox("影像样本", [*tiles, "合成教学样本"], key="geoai-source", format_func=_sample_name)
    version = st.radio("实验", ["V1.0 · 技术原理", "V2.0 · 智能解译", "手动标注 · 轮廓转像素"], horizontal=True)
    manual = version.startswith("手动标注")
    try:
        if source in tiles:
            root = tiles[source]
            image_path, label_path = tile_files(root, source)
            signature = _signature((image_path,))
            raster = _raster(image_path, signature)
            independent = source in TEST_TILES
            st.caption("OpenEarthMap · 独立测试瓦片" if independent else "OpenEarthMap · 巴黎 · 验证瓦片")
            if manual:
                render_annotation_lab(raster.image, source)
                return
            if version.startswith("V1"):
                render_v1(raster.image, raster)
                return
            reference = read_oem_labels(label_path, raster) if label_path.is_file() else None
            mode = st.radio("识别模型", [RF, FASTERSEG, COMPARE], index=2 if independent else 0,
                            horizontal=True, key=f"oem-model-{independent}")
            if not independent and mode != RF:
                st.info("巴黎样本用于功能演示。FasterSeg 使用过 OpenEarthMap 验证集，模型比较请选独立测试瓦片。")
            required = {
                RF: ([path for tile in TRAIN_TILES for path in tile_files(DATA_DIR, tile)], "scripts.oem"),
                FASTERSEG: ([MODEL_DIR / name for name in ASSETS], "scripts.fasterseg"),
            }
            models = (RF, FASTERSEG) if mode == COMPARE else (mode,)
            missing = [required[name][1] for name in models if not all(path.is_file() for path in required[name][0])]
            if missing:
                for script in missing:
                    st.info(f"请先在项目目录运行 `conda run -n case python -m {script}`。")
                if reference is not None:
                    _render_original_annotations(raster, reference, label_path)
                return
            engines = {RF: _prediction, FASTERSEG: _fasterseg_prediction}
            outputs = {name: engines[name](root, source, signature, _signature(required[name][0])) for name in models}
            if mode == COMPARE:
                _render_comparison(raster, reference, outputs)
                detail = st.selectbox("查看识别详情与导出", [FASTERSEG, RF])
            else:
                detail = mode
            prediction, confidence, elapsed = outputs[detail]
            desc = f"用 {len(TRAIN_TILES)} 张巴黎训练瓦片拟合" if detail == RF else "来自 OpenEarthMap 官方预训练权重"
            st.caption(f"{detail} · {desc} · 当前瓦片 RGB 推理耗时 {elapsed:.2f} 秒")
            export_source = source if detail == RF else f"{source}_fasterseg"
            render_v2(raster.image, prediction, reference, OEM_NAMES, OEM_COLORS, OEM_BUILDING,
                      raster=raster, confidence=confidence, source=export_source, reference_path=label_path,
                      reference_only=independent or mode == COMPARE)
            return

        st.caption("合成教学样本 · 固定随机种子")
        if not tiles:
            st.info("运行 `conda run -n case python -m scripts.oem` 下载真实影像，刷新后可在上方选择巴黎验证瓦片。")
        scene = build_scene()
        if manual:
            render_annotation_lab(scene.image, source)
        elif version.startswith("V1"):
            render_v1(scene.image, resolution_m=scene.resolution_m)
        else:
            st.caption("该样本使用颜色规则做演示。真实影像实验使用已训练的随机森林。")
            render_v2(scene.image, _infer_labels(scene.image), scene.labels, CLASS_NAMES,
                      [CLASS_COLORS[name] for name in CLASS_NAMES], 1, resolution_m=scene.resolution_m)
    except (OSError, RasterioError, ValueError) as error:
        st.error(f"读取或处理实验数据失败：{error}")


def render_v1(image, raster=None, resolution_m=None):
    st.subheader("从 RGB 像素到边缘")
    gray = rgb_to_gray(image)
    height, width = gray.shape
    with st.expander("影像信息", expanded=True):
        st.write(f"{width} × {height} 像素 · R / G / B · {image.dtype}")
        if raster is not None and raster.crs is not None:
            st.write(f"坐标参考系：{raster.crs}　｜　覆盖范围：{tuple(round(v, 7) for v in raster.bounds)}")
            across, down, _ = raster.pixel_size()
            st.caption(f"中心像素估算分辨率 {across:.3f} × {down:.3f} 米")
        elif resolution_m is not None:
            st.caption(f"合成比例尺 {resolution_m} 米/像素")
    band = st.selectbox("显示波段", ["RGB", "R", "G", "B"])
    threshold = st.slider("Canny 低阈值（高阈值为两倍）", 5, 120, 35)
    raw, grayscale, gradient, edges = st.columns(4)
    raw.image(image if band == "RGB" else image[..., "RGB".index(band)], caption=band)
    grayscale.image(gray, caption="加权灰度")
    gradient.image(sobel_magnitude(gray), caption="Sobel 梯度强度")
    edges.image(cv2.Canny(gray, threshold, 2 * threshold), caption="Canny 边缘")

    st.markdown("#### 像素与卷积")
    inputs = st.columns(3)
    row = int(inputs[0].number_input("行", 0, height - 1, height // 2, key=f"pixel-row-{height}"))
    col = int(inputs[1].number_input("列", 0, width - 1, width // 2, key=f"pixel-col-{width}"))
    window = inputs[2].selectbox("邻域大小", [3, 5, 9], format_func=lambda value: f"{value} × {value}")
    red, green, blue = map(int, image[row, col])
    st.code(f"Gray = 0.299 × {red} + 0.587 × {green} + 0.114 × {blue} ≈ {gray[row, col]}", language="text")
    lonlat = raster.lonlat(row, col) if raster else None
    if lonlat:
        st.caption(f"像素中心经纬度 {lonlat[0]:.7f}°, {lonlat[1]:.7f}°")
    channel = st.selectbox("邻域数值", ["灰度", "R", "G", "B"])
    values = gray if channel == "灰度" else image[..., "RGB".index(channel)]
    radius = window // 2
    padded = np.pad(values, radius, mode="edge")
    view = padded[row:row + window, col:col + window]
    st.dataframe(pd.DataFrame(view, index=range(row - radius, row + radius + 1),
                              columns=range(col - radius, col + radius + 1)))
    gray_padded = np.pad(gray.astype(int), 1, mode="edge")
    neighborhood = gray_padded[row:row + 3, col:col + 3]
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    dx, dy = int((neighborhood * kernel).sum()), int((neighborhood * kernel.T).sum())
    st.caption(f"取中心 3×3 灰度值计算 Sobel：Gx = {dx}，Gy = {dy}，梯度强度 = {np.hypot(dx, dy):.1f}。越界邻域复制最近的边缘像素。")
    with st.expander("查看 Sobel 核与逐项乘积"):
        left, right = st.columns(2)
        for column, name, weights in ((left, "Gx", kernel), (right, "Gy", kernel.T)):
            with column:
                st.write(name)
                st.code(f"{weights}\n\n逐项乘积\n{neighborhood * weights}", language="text")


def _mark_annotation_pixel(image, row, column):
    preview = Image.fromarray(image)
    draw = ImageDraw.Draw(preview)
    draw.rectangle((column - 7, row - 7, column + 7, row + 7), outline="black", width=4)
    draw.rectangle((column - 6, row - 6, column + 6, row + 6), outline="white", width=2)
    return preview


def _render_original_annotations(raster, reference, label_path):
    height, width = reference.shape
    counts = np.bincount(reference.ravel(), minlength=len(OEM_NAMES))
    palette = np.asarray(OEM_COLORS, dtype=np.uint8)
    with st.expander("查看原始人工标注"):
        st.caption(
            f"{label_path.name} · {width} × {height} 像素 · 单波段类别栅格 · {raster.crs or '坐标系未提供'}。"
            "这里显示数据集发布的参考标签，颜色用于区分整数类别。三张图中的方框标出同一位置。"
        )
        controls = st.columns(4)
        row = int(controls[0].number_input("标注行", 0, height - 1, height // 2, key=f"annotation-row-{height}"))
        column = int(controls[1].number_input("标注列", 0, width - 1, width // 2, key=f"annotation-col-{width}"))
        category = controls[2].selectbox(
            "叠加类别", [None, *range(len(OEM_NAMES))],
            format_func=lambda value: "全部地物" if value is None else f"{value} · {OEM_NAMES[value]}",
        )
        alpha = controls[3].slider("标注叠加透明度", 0.0, 1.0, 0.55, 0.05)

        colored = palette[reference]
        include = (reference != 0) if category is None else (reference == category)
        overlay = raster.image.copy()
        overlay[include] = np.rint(raster.image[include] * (1 - alpha) + colored[include] * alpha).astype(np.uint8)
        for area, preview, caption in zip(st.columns(3), (raster.image, colored, overlay), (
            "原始航拍影像", "原始标签着色", "人工标注叠加",
        )):
            area.image(_mark_annotation_pixel(preview, row, column), caption=caption)

        value = int(reference[row, column])
        st.write(f"像素（行 {row}，列 {column}）的原始标签值为 **{value} · {OEM_NAMES[value]}**。")
        lonlat = raster.lonlat(row, column)
        if lonlat is not None:
            st.caption(f"像素中心经纬度 {lonlat[0]:.7f}°, {lonlat[1]:.7f}°")
        rows = range(max(0, row - 2), min(height, row + 3))
        columns = range(max(0, column - 2), min(width, column + 3))
        neighborhood = reference[rows.start:rows.stop, columns.start:columns.stop]
        numbers, legend = st.columns(2)
        numbers.write("周围像素的标签编号")
        numbers.dataframe(pd.DataFrame(neighborhood, index=rows, columns=columns))
        legend.write("标注类别及像素数")
        legend.dataframe(pd.DataFrame({
            "编号": range(len(OEM_NAMES)), "类别": OEM_NAMES, "标注像素": counts,
        }), hide_index=True)
        st.download_button(
            "下载原始标注 GeoTIFF", data=label_path.read_bytes(),
            file_name=f"{label_path.stem}_labels.tif", mime="image/tiff", on_click="ignore",
        )


def _feature_collection(features, geographic):
    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": properties, "geometry": mapping(world if geographic else pixel)}
            for pixel, world, properties in features
        ],
    }


def _draw_outlines(image, layers):
    result = Image.fromarray(image)
    draw = ImageDraw.Draw(result)
    for features, color in layers:
        for pixel, _, _ in features:
            polygons = pixel.geoms if pixel.geom_type == "MultiPolygon" else [pixel]
            for polygon in polygons:
                for ring in (polygon.exterior, *polygon.interiors):
                    draw.line(list(ring.coords), fill=color, width=2)
    return result


def _map(image, raster, predicted, reference):
    west, south, east, north = raster.bounds
    bounds = [[south, west], [north, east]]
    map_view = folium.Map(tiles=None, control_scale=True, zoom_snap=0.25)
    folium.raster_layers.ImageOverlay(image, bounds=bounds, name="原始影像").add_to(map_view)
    for layer, name, color in ((predicted, "预测建筑", "#ef4444"), (reference, "参考建筑", "#4ade80")):
        if layer:
            folium.GeoJson(_feature_collection(layer, True), name=name,
                           style_function=lambda _, color=color: {"color": color, "weight": 2, "fillOpacity": 0.06},
                           tooltip=folium.GeoJsonTooltip(fields=["id", "area_m2", "perimeter_m"],
                                                          aliases=["编号", "面积（m²）", "周长（m）"])).add_to(map_view)
    map_view.fit_bounds(bounds)
    folium.LayerControl(collapsed=False).add_to(map_view)
    st.iframe(map_view.get_root().render(), height=520)


def _format_score(value):
    return f"{value:.2%}" if value is not None and np.isfinite(value) else "—"


def _render_comparison(raster, reference, outputs):
    st.subheader("同一张影像的模型对照")
    palette = np.asarray(OEM_COLORS, dtype=np.uint8)
    columns = st.columns(4 if reference is not None else 3)
    columns[0].image(raster.image, caption="原始影像")
    if reference is not None:
        columns[1].image(palette[reference], caption="人工标注")
    for column, (name, (labels, _, _)) in zip(columns[-2:], outputs.items()):
        column.image(palette[labels], caption=name)
    if reference is None:
        st.caption("当前影像缺少人工标注，只能做视觉对照。")
        return

    metrics = {}
    for name, (labels, _, _) in outputs.items():
        matrix = confusion(labels, reference, raster.valid, len(OEM_NAMES), ignore=0)
        measured = scores(matrix, OEM_BUILDING, ignore=0, reference_only=True)
        metrics[name] = (
            measured["accuracy"], measured["miou"], measured["iou"][OEM_BUILDING], measured["f1"],
            boundary_f1(labels == OEM_BUILDING, reference == OEM_BUILDING, raster.valid & (reference != 0)),
        )
    rows = pd.DataFrame({
        "指标": ["像素准确率", "mIoU", "建筑 IoU", "建筑 F1", "建筑边界 F1"],
        **{name: [_format_score(value) for value in values] for name, values in metrics.items()},
        "FasterSeg − 随机森林": [
            f"{(faster - forest) * 100:+.2f} 个百分点"
            if faster is not None and forest is not None and np.isfinite(faster) and np.isfinite(forest) else "—"
            for forest, faster in zip(metrics[RF], metrics[FASTERSEG])
        ],
    })
    st.dataframe(rows, hide_index=True)
    st.caption("两种模型使用同一份人工标注。mIoU 对标注中出现的类别取平均，未标注像素不参与评估。")


def render_v2(image, labels, reference, names, colors, building_id, *, raster=None,
              confidence=None, source="synthetic", resolution_m=None, reference_path=None, reference_only=False):
    st.subheader("从地物分类到建筑物轮廓")
    valid = raster.valid if raster is not None else np.ones(labels.shape, dtype=bool)
    palette = np.asarray(colors, dtype=np.uint8)
    colored = palette[labels]
    alpha = st.slider("分类叠加透明度", 0.0, 1.0, 0.45, 0.05)
    overlay = (image * (1 - alpha) + colored * alpha).astype(np.uint8)
    original, classified, blended = st.columns(3)
    original.image(image, caption="原始影像")
    classified.image(colored, caption="地物分类")
    blended.image(np.where(valid[..., None], overlay, image), caption="分类叠加")
    st.markdown(" · ".join(f'<span style="color:rgb{tuple(rgb)}">■</span> {name}' for name, rgb in zip(names, colors)),
                unsafe_allow_html=True)

    known = valid & (reference != 0) if raster is not None and reference is not None else valid
    if reference is not None:
        comparison = st.columns(3 if confidence is not None else 2)
        comparison[0].image(palette[reference], caption="人工标注" if raster else "合成参考")
        differences = (image * 0.35).astype(np.uint8)
        incorrect = known & (labels != reference)
        differences[incorrect] = (251, 191, 36)
        differences[incorrect & (reference == building_id)] = (192, 132, 252)
        comparison[1].image(differences, caption="错分（黄）· 漏分建筑（紫）")
        if confidence is not None:
            heat = cv2.applyColorMap((confidence * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            comparison[2].image(heat[..., ::-1], caption="最高类别概率（深色低、亮色高）")
        if reference_path is not None:
            _render_original_annotations(raster, reference, reference_path)

    st.markdown("#### 建筑轮廓")
    controls = st.columns(2)
    minimum = controls[0].slider("最小连通区域（像素）", 1, 500, 60)
    tolerance = controls[1].slider("轮廓简化容差（像素）", 0.0, 4.0, 0.7, 0.1)
    size = raster.pixel_size() if raster is not None else None
    pixel_area = size[2] if size else resolution_m**2 if resolution_m else None
    predicted = building_features((labels == building_id) & valid, minimum, tolerance, raster, pixel_area)
    refs = building_features((reference == building_id) & valid, minimum, tolerance, raster, pixel_area) if reference is not None else []
    show_ref = st.checkbox("显示参考建筑轮廓", value=True) if reference is not None else False
    outlines, details = st.columns([1.2, 1])
    outlines.image(_draw_outlines(image, [(predicted, (255, 65, 65)), (refs if show_ref else [], (80, 235, 133))]),
                   caption="预测轮廓（红）· 参考轮廓（绿）")
    details.metric("预测建筑连通区域", len(predicted))
    if predicted:
        details.dataframe(pd.DataFrame([properties for _, _, properties in predicted]).rename(columns={
            "id": "编号", "pixels": "像素数", "area_m2": "面积（m²）", "perimeter_m": "周长（m）",
        }), hide_index=True)
    geographic = raster is not None and raster.crs is not None
    collection = _feature_collection(predicted, geographic)
    if not geographic:
        collection["coordinate_space"] = "image_pixels_xy_origin_top_left"
    suffix = "geojson" if geographic else "json"
    details.download_button("下载 WGS84 GeoJSON" if geographic else "下载像素轮廓 JSON",
                            json.dumps(collection, allow_nan=False), file_name=f"{source}_buildings.{suffix}",
                            mime="application/geo+json" if geographic else "application/json")
    if geographic and raster.crs == WGS84 and not (raster.transform.b or raster.transform.d):
        if st.checkbox("打开 GIS 图层地图"):
            _map(image, raster, predicted, refs if show_ref else [])

    st.markdown("#### 地物统计与像素精度")
    counts = np.bincount(labels[valid], minlength=len(names))
    rows = pd.DataFrame({"地物": names, "预测像素": counts})
    if pixel_area is not None:
        rows["估算面积（m²）"] = (counts * pixel_area).round(1)
    if counts.sum():
        rows["占比"] = [_format_score(value / counts.sum()) for value in counts]
    if reference is not None:
        ignore = 0 if raster is not None else None
        result = scores(confusion(labels, reference, valid, len(names), ignore), building_id, ignore,
                        reference_only=reference_only)
        rows["IoU"] = [_format_score(value) for value in result["iou"]]
        for column, (title, value) in zip(st.columns(7), (
            ("像素准确率", result["accuracy"]), ("mIoU", result["miou"]), ("建筑 IoU", result["iou"][building_id]),
            ("建筑 Precision", result["precision"]), ("建筑 Recall", result["recall"]), ("建筑 F1", result["f1"]),
            ("边界 F1", boundary_f1(labels == building_id, reference == building_id, known)),
        )):
            column.metric(title, _format_score(value))
        st.caption(f"当前瓦片有 {result['pixels']:,} 个像素参与评估。真实影像的未标注像素不计入。指标基于矢量化前的预测掩膜，边界 F1 的匹配距离为 2 像素。")
    st.dataframe(rows[(rows["预测像素"] > 0) | (rows.get("IoU", "—") != "—")], hide_index=True)


def _infer_labels(image):
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    red, green, blue = image.astype(float).transpose(2, 0, 1)
    labels[(red > 150) & (green < red * 0.85) & (blue < red * 0.85)] = 1
    labels[(np.abs(red - green) < 18) & (np.abs(green - blue) < 18) & (red < 145)] = 2
    labels[(blue > red * 1.18) & (blue > green * 1.08)] = 3
    labels[(green > red * 1.15) & (green > blue * 1.08)] = 4
    labels[(red > 150) & (green > 120) & (blue < 120)] = 5
    return labels
