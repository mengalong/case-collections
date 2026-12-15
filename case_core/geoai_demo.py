from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from .image_ops import connected_components, edge_mask, rgb_to_gray, sobel_magnitude
from .sample_scene import CLASS_COLORS, CLASS_NAMES, build_scene


def _colorize_labels(labels: np.ndarray) -> Image.Image:
    canvas = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for index, name in enumerate(CLASS_NAMES):
        canvas[labels == index] = CLASS_COLORS[name]
    return Image.fromarray(canvas)


def _overlay(image: np.ndarray, labels: np.ndarray, alpha: float) -> Image.Image:
    colored = np.asarray(_colorize_labels(labels)).astype(float)
    base = image.astype(float)
    return Image.fromarray(np.clip(base * (1 - alpha) + colored * alpha, 0, 255).astype(np.uint8))


def _building_vectors(mask: np.ndarray, resolution_m: float, minimum_pixels: int) -> pd.DataFrame:
    rows: list[dict] = []
    for index, component in enumerate(connected_components(mask), start=1):
        if len(component) < minimum_pixels:
            continue
        ys, xs = component[:, 0], component[:, 1]
        rows.append(
            {
                "建筑物": f"B-{index:02d}",
                "像素数": len(component),
                "面积（平方米）": round(len(component) * resolution_m**2, 1),
                "外接框": f"({xs.min()}, {ys.min()})–({xs.max()}, {ys.max()})",
            }
        )
    return pd.DataFrame(rows)


def _render_building_contours(image: np.ndarray, mask: np.ndarray) -> Image.Image:
    result = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(result)
    for component in connected_components(mask):
        if len(component) < 30:
            continue
        ys, xs = component[:, 0], component[:, 1]
        box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        draw.rectangle(box, outline=(255, 235, 80), width=2)
    return result


def render_geoai_case(case) -> None:
    st.markdown(f"<span class='eyebrow'>CASE / {case.case_id.upper()}</span>", unsafe_allow_html=True)
    st.title("GeoAI 遥感智能解译实验平台")
    st.caption("通过一张可复现的遥感场景，完整观察 V1.0 技术原理与 V2.0 智能解译流程。")
    scene = build_scene()

    tab_v1, tab_v2 = st.tabs(["V1.0 · 技术原理", "V2.0 · AI 智能解译"])
    with tab_v1:
        render_v1(scene)
    with tab_v2:
        render_v2(scene)


def render_v1(scene) -> None:
    st.subheader("从 RGB 像素到边缘")
    threshold = st.slider("边缘阈值", 5, 120, 28, 1, help="提高阈值会过滤更多细小纹理。")
    gray = rgb_to_gray(scene.image)
    gradient = sobel_magnitude(gray)
    edges = edge_mask(gray, threshold)
    left, middle, right = st.columns(3)
    left.image(scene.image, caption="原始 RGB 影像", use_container_width=True)
    middle.image(gray, caption="灰度影像", use_container_width=True, clamp=True)
    right.image(edges, caption=f"Sobel 边缘 · 阈值 {threshold}", use_container_width=True, clamp=True)

    y, x = st.slider("查看像素位置", 0, scene.image.shape[0] - 1, (128, 128))
    pixel = scene.image[y, x]
    st.markdown("#### 像素检查器")
    metric_cols = st.columns(5)
    metric_cols[0].metric("行", y)
    metric_cols[1].metric("列", x)
    metric_cols[2].metric("R", int(pixel[0]))
    metric_cols[3].metric("G", int(pixel[1]))
    metric_cols[4].metric("B", int(pixel[2]))
    st.code(
        f"Gray = 0.299 × {pixel[0]} + 0.587 × {pixel[1]} + 0.114 × {pixel[2]} = {gray[y, x]}",
        language="text",
    )
    st.caption(f"当前像素梯度强度为 {gradient[y, x]}。影像分辨率为 {scene.resolution_m} 米/像素。")


def render_v2(scene) -> None:
    st.subheader("从地物分类到建筑物轮廓")
    st.info("演示模型使用可解释的颜色原型完成推理，便于观察完整数据链路。替换为真实模型时，输入输出接口保持一致。")
    alpha = st.slider("分类图叠加透明度", 0.1, 0.9, 0.45, 0.05)
    minimum_pixels = st.slider("最小建筑物面积（像素）", 20, 500, 80, 10)
    labels = _infer_labels(scene.image)
    building_mask = labels == 1
    vectors = _building_vectors(building_mask, scene.resolution_m, minimum_pixels)
    left, middle, right = st.columns(3)
    left.image(scene.image, caption="原始影像", use_container_width=True)
    middle.image(_colorize_labels(labels), caption="AI 地物分类图", use_container_width=True)
    right.image(_overlay(scene.image, labels, alpha), caption="分类结果叠加", use_container_width=True)

    st.markdown("#### 建筑物提取与矢量化")
    contour_left, contour_right = st.columns([1.2, 1])
    contour_left.image(_render_building_contours(scene.image, building_mask), caption="建筑物轮廓渲染", use_container_width=True)
    with contour_right:
        st.dataframe(vectors, use_container_width=True, hide_index=True)
        if not vectors.empty:
            st.metric("建筑物数量", len(vectors))
            st.metric("建筑物总面积", f"{vectors['面积（平方米）'].sum():,.1f} m²")

    counts = pd.Series(labels.ravel()).value_counts().sort_index()
    statistics = pd.DataFrame(
        {
            "地物类型": [CLASS_NAMES[index] for index in counts.index],
            "像素数量": counts.values,
            "面积（平方米）": [round(value * scene.resolution_m**2, 1) for value in counts.values],
            "面积占比": [f"{value / labels.size:.1%}" for value in counts.values],
        }
    )
    st.markdown("#### 地物统计")
    st.dataframe(statistics, use_container_width=True, hide_index=True)
    st.download_button(
        "下载建筑物 GeoJSON（演示）",
        data=_geojson(vectors).encode("utf-8"),
        file_name="geoai_buildings_demo.geojson",
        mime="application/geo+json",
    )


def _geojson(vectors: pd.DataFrame) -> str:
    features = []
    for _, row in vectors.iterrows():
        x1, y1 = [int(value) for value in row["外接框"].split("–")[0].strip("()").split(", ")]
        x2, y2 = [int(value) for value in row["外接框"].split("–")[1].strip("()").split(", ")]
        features.append(
            {
                "type": "Feature",
                "properties": {"id": row["建筑物"], "area_m2": row["面积（平方米）"]},
                "geometry": {"type": "Polygon", "coordinates": [[[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]]},
            }
        )
    import json

    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2)


def _infer_labels(image: np.ndarray) -> np.ndarray:
    """从影像像素做可解释的原型推理，供真实模型替换。"""
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    color = image.astype(float)
    red, green, blue = color[..., 0], color[..., 1], color[..., 2]
    labels[(red > 150) & (green < red * 0.85) & (blue < red * 0.85)] = 1
    labels[(np.abs(red - green) < 18) & (np.abs(green - blue) < 18) & (red < 145)] = 2
    labels[(blue > red * 1.18) & (blue > green * 1.08)] = 3
    labels[(green > red * 1.15) & (green > blue * 1.08)] = 4
    labels[(red > 150) & (green > 120) & (blue < 120)] = 5
    return labels
