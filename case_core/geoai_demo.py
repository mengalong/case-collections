from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from PIL import Image, ImageDraw
from rasterio.errors import RasterioError
from rasterio.windows import Window

from .annotation_lab import render_annotation_lab, saved_outline
from .error_analysis import render_errors
from .fasterseg import ASSETS, MODEL_DIR, TEST_DIR, TEST_TILES, load_fasterseg, predict_fasterseg
from .forest_checkpoint import load_or_train_forest
from .forest_training import list_experiments, load_experiment
from .geoai_metrics import OEM, SHANGHAI, SYNTHETIC, Scheme, render_pixel_stats
from .geoai_review import draw_outlines, render_review
from .image_ops import rgb_to_gray, sobel_magnitude
from .model_catalog import read_catalog
from .model_comparison import render_model_comparison, select_version
from .oem_data import DATA_DIR, EXTRA_VALIDATION, MULTICITY_TRAIN, PARIS_TEST_TILES, TRAIN_TILES, VALIDATION_TILES, tile_files
from .sample_scene import build_scene
from .segmentation import (
    OEM_BUILDING, OEM_COLORS, OEM_NAMES, predict_oem, read_oem_image, read_oem_labels,
)
from .spacenet import SAMPLES, read_footprints, read_shanghai_image, sample_files


RF = "随机森林"
FASTERSEG = "FasterSeg"
DEMO_SAMPLE = "合成教学样本"
COLOR_RULES = "颜色规则演示"


@dataclass(frozen=True)
class Dataset:
    scheme: Scheme
    tiles: tuple[str, ...]
    note: str
    files: Callable[[str], tuple[Path, Path]] | None = None
    setup_module: str = ""


DATASETS = {
    "巴黎 · OpenEarthMap": Dataset(OEM, VALIDATION_TILES, "巴黎验证集 · 多类别地物识别",
                                   partial(tile_files, DATA_DIR), "scripts.oem"),
    "多城市验证 · OpenEarthMap": Dataset(OEM, EXTRA_VALIDATION, "新增 7 城市验证集 · 每城一张，未参与随机森林训练",
                                         partial(tile_files, DATA_DIR), "scripts.oem_multicity"),
    "巴黎留出测试 · OpenEarthMap": Dataset(OEM, PARIS_TEST_TILES, "巴黎留出测试 · 公开原图 · 可查看预测和地物统计",
                                           partial(tile_files, DATA_DIR), "scripts.oem"),
    "休斯敦 · OpenEarthMap": Dataset(OEM, tuple(tile for tile in TEST_TILES if tile.startswith("houston_")),
                                     "休斯敦留出测试集 · 多类别地物识别", partial(tile_files, TEST_DIR), "scripts.fasterseg"),
    "帕卢 · OpenEarthMap": Dataset(OEM, tuple(tile for tile in TEST_TILES if tile.startswith("palu_")),
                                   "帕卢留出测试集 · 多类别地物识别", partial(tile_files, TEST_DIR), "scripts.fasterseg"),
    "上海 · SpaceNet 2": Dataset(SHANGHAI, tuple(SAMPLES), "上海应用测试 · WorldView-3 · 建筑与非建筑",
                                 sample_files, "scripts.shanghai"),
    "训练图 · 人工纠错": Dataset(OEM, MULTICITY_TRAIN, "训练图用于纠错，图上分数不代表未见影像的效果",
                                   partial(tile_files, DATA_DIR), "scripts.oem_multicity"),
    DEMO_SAMPLE: Dataset(SYNTHETIC, (DEMO_SAMPLE,), "固定随机种子 · 颜色规则演示"),
}


def _dataset_samples(dataset):
    if dataset.files is None:
        return dict.fromkeys(dataset.tiles)
    samples = {}
    for tile in dataset.tiles:
        image, label = dataset.files(tile)
        if image.is_file() and (dataset.scheme is not SHANGHAI or label.is_file()):
            samples[tile] = image, label
    return samples


def _signature(paths):
    return tuple((path.stat().st_size, path.stat().st_mtime_ns) for path in paths)


@st.cache_data(show_spinner=False)
def _raster(path, signature, shanghai=False):
    return read_shanghai_image(path) if shanghai else read_oem_image(path)


@st.cache_data(show_spinner=False)
def _reference(path, signature, image_path, image_signature, shanghai=False):
    raster = _raster(image_path, image_signature, shanghai)
    return read_footprints(path, raster) if shanghai else (read_oem_labels(path, raster), None)


@st.cache_resource(show_spinner="正在准备本地随机森林模型…")
def _oem_model(root, signature, experiment=None):
    return load_experiment(experiment) if experiment else load_or_train_forest(root, TRAIN_TILES).model


@st.cache_data(show_spinner="正在从 RGB 影像推理…")
def _prediction(image_path, image_signature, training_signature, shanghai=False, experiment=None):
    raster = _raster(image_path, image_signature, shanghai)
    model = _oem_model(DATA_DIR, training_signature, experiment)
    start = perf_counter()
    prediction, confidence = predict_oem(model, raster)
    return prediction, confidence, perf_counter() - start


@st.cache_resource(show_spinner="正在载入官方 FasterSeg 权重…")
def _fasterseg_model(signature):
    return load_fasterseg()


@st.cache_data(show_spinner="FasterSeg 正在从 RGB 影像推理…")
def _fasterseg_prediction(image_path, image_signature, model_signature, shanghai=False):
    raster = _raster(image_path, image_signature, shanghai)
    model = _fasterseg_model(model_signature)
    start = perf_counter()
    prediction, confidence = predict_fasterseg(model, raster)
    return prediction, confidence, perf_counter() - start


def _select_models(column, synthetic, experiment):
    inputs = {
        RF: [experiment] if experiment else [path for tile in TRAIN_TILES for path in tile_files(DATA_DIR, tile)],
        FASTERSEG: [MODEL_DIR / name for name in ASSETS],
    }
    setup = {
        RF: "运行 `conda run -n case python -m scripts.oem` 准备随机森林所需数据。",
        FASTERSEG: "安装 `requirements-fasterseg.txt` 中的依赖，并运行 `conda run -n case python -m scripts.fasterseg` 准备权重。",
    }
    column.html('<div class="model-label">识别模型</div>')
    selected = {}
    for cell, (name, paths) in zip(column.columns(2), inputs.items()):
        ready = all(path.is_file() for path in paths) and (name != FASTERSEG or find_spec("torch") is not None)
        checked = cell.checkbox(name, value=ready, key=f"geoai-use-model:{name}", disabled=synthetic or not ready,
                                help=setup[name] if not ready else None)
        if checked and ready and not synthetic:
            selected[name] = paths
    return selected


def _run_identification(image_path, signature, image, shanghai, selected, experiment=None):
    if image_path is None:
        return {COLOR_RULES: (_infer_labels(image), None, None)}, {}
    engines = {RF: partial(_prediction, experiment=experiment), FASTERSEG: _fasterseg_prediction}
    fingerprints = {name: _signature(paths) for name, paths in selected.items()}
    outputs = {}
    for name, fingerprint in fingerprints.items():
        labels, confidence, elapsed = engines[name](image_path, signature, fingerprint, shanghai)
        if shanghai:
            labels, confidence = (labels == OEM_BUILDING).astype(np.uint8), None
        outputs[name] = labels, confidence, elapsed
    return outputs, fingerprints


def render_geoai_case() -> None:
    available = {name: _dataset_samples(dataset) for name, dataset in DATASETS.items()}
    default = next(name for name, samples in available.items() if samples)
    runs = list_experiments()
    dataset_box, tile_box, model_box, *version_boxes = st.columns(
        [1.1, .8, 1.05, 1.15] if runs else [1, 1, 1]
    )
    name = dataset_box.selectbox("数据集", tuple(DATASETS), index=tuple(DATASETS).index(default), key="geoai-dataset")
    dataset, samples = DATASETS[name], available[name]
    if not samples:
        st.info(f"请在项目目录运行 `conda run -n case python -m {dataset.setup_module}` 准备此数据集。")
        return
    source = next(iter(samples))
    if len(samples) > 4:
        source = tile_box.selectbox("影像瓦片", tuple(samples), key=f"geoai-tile:{name}")
    elif len(samples) > 1:
        source = tile_box.radio("影像瓦片", tuple(samples), horizontal=True, key=f"geoai-tile:{name}")
    elif dataset.files is not None:
        tile_box.caption(f"影像瓦片 · `{source}`")
    versions, scopes = read_catalog(runs, source)
    version = ""
    if version_boxes and dataset.scheme is not SYNTHETIC:
        with version_boxes[0]:
            version = select_version(versions, st.query_params.get("forest", ""))
    experiment = versions[version].path
    selected = _select_models(model_box, dataset.scheme is SYNTHETIC, experiment)
    if RF in selected and source in versions[version].feedback_tiles:
        st.warning("这张影像参与了所选模型的反馈训练。当前分数只用于检查纠错，不计入验证成绩。")
    else:
        st.caption(dataset.note)
    scheme = dataset.scheme
    shanghai = scheme is SHANGHAI
    try:
        resolution = None
        image_path = label_path = raster = reference = reference_outlines = None
        signature = ()
        if samples[source] is not None:
            image_path, label_path = samples[source]
        else:
            scene = build_scene()
            image, reference, resolution = scene.image, scene.labels, scene.resolution_m
        if image_path is not None:
            signature = _signature((image_path,))
            raster = _raster(image_path, signature, shanghai)
            image = raster.image
            if label_path.is_file():
                reference, reference_outlines = _reference(
                    label_path, _signature((label_path,)), image_path, signature, shanghai,
                )
        valid = raster.valid if raster is not None else np.ones(image.shape[:2], dtype=bool)
        size = raster.pixel_size() if raster is not None else None
        pixel_area = size[2] if size else resolution**2 if resolution else None
        tabs = ["识别结果", "复核与导出", "参考与标注", "像素检查"]
        if scheme is not SYNTHETIC and runs:
            tabs.insert(1, "模型对比")
        if scheme is not SYNTHETIC:
            tabs.insert(tabs.index("复核与导出"), "错误分析与纠错")
        active = {"compare": "模型对比", "errors": "错误分析与纠错"}.get(st.query_params.get("view"))
        panels = dict(zip(tabs, st.tabs(tabs, default=active if active in tabs else "识别结果")))
        if "模型对比" in panels:
            with panels["模型对比"]:
                render_model_comparison(versions, scopes, version, shanghai)
        outputs, problem = {}, None
        try:
            outputs, fingerprints = _run_identification(image_path, signature, image, shanghai, selected, experiment)
        except (OSError, RasterioError, ValueError) as error:
            problem = str(error)
        with panels["识别结果"]:
            if problem is not None:
                st.warning(problem)
            elif not outputs:
                st.info("请勾选至少一个可用的识别模型。")
            else:
                if shanghai:
                    st.caption("OpenEarthMap 曾收录 SpaceNet 上海影像。上海用作应用测试，留出对照可选择休斯敦或帕卢。")
                if RF in outputs and experiment:
                    st.caption(f"随机森林使用 {versions[version].label}。")
                comparing = len(outputs) > 1
                if comparing:
                    _render_comparison(image, reference, outputs, scheme)
                summary = render_pixel_stats({model: result[0] for model, result in outputs.items()}, reference, valid, scheme,
                                   pixel_area, reference_only=scheme is not SYNTHETIC)
                from .llm_ui import explain, Task
                explain(Task("geoai","地物分类","分类结果解读",name,source),"地物识别",
                        {"模型":list(outputs),"精度":summary,"数据集":name,"随机森林版本":version,
                         "建筑像素":{k:int(((v[0]==scheme.building)&valid).sum()) for k,v in outputs.items()}},lambda:[image])
                if comparing:
                    detail = st.radio("用于图层详情和复核的模型", list(reversed(outputs)), horizontal=True,
                                      key=f"geoai-results:{source}")
                else:
                    detail = next(iter(outputs))
                labels, confidence, elapsed = outputs[detail]
                if elapsed is not None:
                    st.caption(f"{detail} · 当前瓦片 RGB 推理耗时 {elapsed:.2f} 秒")
                with st.expander("查看分类叠加、错分和置信度", expanded=not comparing):
                    _render_predictions(image, labels, reference, valid, scheme, confidence)
        if "错误分析与纠错" in panels:
            with panels["错误分析与纠错"]:
                render_errors(raster, reference, outputs, scheme, source, versions[version].label)
        with panels["复核与导出"]:
            if problem is not None:
                st.info("准备识别模型后，这里会出现可复核的建筑候选。")
            elif not outputs:
                st.info("勾选识别模型后，这里会出现可复核的建筑候选。")
            else:
                st.caption(f"{source} · 建筑候选模型：{detail}")
                export_source = f"{source}_fasterseg" if detail == FASTERSEG else source
                if detail == RF and experiment:
                    export_source = f"{source}_rf_{version}"
                model_signature = fingerprints.get(detail, ())
                render_review(image, labels, reference, valid, scheme.building, raster=raster,
                              pixel_area=pixel_area, source=export_source, review_key=(source, signature, model_signature),
                              model_name=detail, manual_outline=saved_outline(source), reference_outlines=reference_outlines)
        with panels["参考与标注"]:
            if shanghai and reference is not None:
                _render_shanghai_reference(raster, reference, reference_outlines, label_path)
            elif reference is not None and raster is not None:
                _render_original_annotations(raster, reference, label_path)
            render_annotation_lab(image, source, scheme.building)
        with panels["像素检查"]:
            render_v1(image, raster, resolution, source_path=image_path if shanghai else None)
    except (OSError, RasterioError, ValueError) as error:
        st.error(f"读取或处理实验数据失败：{error}")


def render_v1(image, raster=None, resolution_m=None, *, source_path=None):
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
    if source_path is not None:
        with rasterio.open(source_path) as source:
            raw_pixel = source.read(window=Window(col, row, 1, 1))[:, 0, 0].tolist()
        st.caption(f"原始 16 位 RGB {tuple(raw_pixel)}。下式与边缘图使用拉伸后的 8 位 RGB。")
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


def _render_shanghai_reference(raster, reference, outlines, label_path):
    st.subheader("SpaceNet 建筑参考标注")
    original, mask = st.columns(2)
    original.image(draw_outlines(raster.image, [(outlines, (80, 235, 133), 2)]), caption="原始建筑参考轮廓")
    mask.image(np.asarray(SHANGHAI.colors, dtype=np.uint8)[reference], caption="栅格化参考 · 0 非建筑，1 建筑")
    st.caption(f"参考建筑面共 {len(outlines)} 个。按像素中心栅格化到原图网格，用于和模型预测逐像素比较。")
    st.download_button("下载原始建筑 GeoJSON", label_path.read_bytes(), file_name=label_path.name,
                       mime="application/geo+json", on_click="ignore")


def _render_comparison(image, reference, outputs, scheme):
    st.subheader("同一张影像的模型对照")
    palette = np.asarray(scheme.colors, dtype=np.uint8)
    columns = st.columns(len(outputs) + (2 if reference is not None else 1))
    columns[0].image(image, caption="原始影像")
    if reference is not None:
        columns[1].image(palette[reference], caption="数据集参考标签")
    for column, (name, (labels, _, _)) in zip(columns[-len(outputs):], outputs.items()):
        column.image(palette[labels], caption=name)
    st.caption("随机森林使用当前选择的本地版本，FasterSeg 使用固定的预训练权重。")


def _render_predictions(image, labels, reference, valid, scheme, confidence):
    st.subheader("分类图层与误差")
    palette = np.asarray(scheme.colors, dtype=np.uint8)
    colored = palette[labels]
    alpha = st.slider("分类叠加透明度", 0.0, 1.0, 0.45, 0.05)
    overlay = (image * (1 - alpha) + colored * alpha).astype(np.uint8)
    original, classified, blended = st.columns(3)
    original.image(image, caption="原始影像")
    classified.image(colored, caption="模型分类")
    blended.image(np.where(valid[..., None], overlay, image), caption="分类叠加")
    st.markdown(" · ".join(f'<span style="color:rgb{rgb}">■</span> {name}' for name, rgb in zip(scheme.names, scheme.colors)),
                unsafe_allow_html=True)

    if reference is not None:
        known = valid & (reference != scheme.ignore) if scheme.ignore is not None else valid
        columns = st.columns(3 if confidence is not None else 2)
        columns[0].image(palette[reference], caption="参考标签")
        differences = (image * 0.35).astype(np.uint8)
        incorrect = known & (labels != reference)
        differences[incorrect] = (251, 191, 36)
        differences[incorrect & (reference == scheme.building)] = (192, 132, 252)
        columns[1].image(differences, caption="错分（黄）· 漏分建筑（紫）")
        if confidence is not None:
            heat = cv2.applyColorMap((confidence * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            columns[2].image(heat[..., ::-1], caption="最高类别概率（深色低、亮色高）")


def _infer_labels(image):
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    red, green, blue = image.astype(float).transpose(2, 0, 1)
    labels[(red > 150) & (green < red * 0.85) & (blue < red * 0.85)] = 1
    labels[(np.abs(red - green) < 18) & (np.abs(green - blue) < 18) & (red < 145)] = 2
    labels[(blue > red * 1.18) & (blue > green * 1.08)] = 3
    labels[(green > red * 1.15) & (green > blue * 1.08)] = 4
    labels[(red > 150) & (green > 120) & (blue < 120)] = 5
    return labels
