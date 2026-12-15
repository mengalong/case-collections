"""Shared map statistics, pixel metrics and their on-screen definitions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from .sample_scene import CLASS_COLORS, CLASS_NAMES
from .segmentation import OEM_BUILDING, OEM_COLORS, OEM_NAMES, boundary_f1, confusion, scores


@dataclass(frozen=True)
class Scheme:
    names: tuple[str, ...]
    colors: tuple[tuple[int, int, int], ...]
    building: int
    ignore: int | None = None


OEM = Scheme(OEM_NAMES, OEM_COLORS, OEM_BUILDING, 0)
SHANGHAI = Scheme(("非建筑", "建筑物"), ((40, 45, 50), OEM_COLORS[OEM_BUILDING]), 1)
SYNTHETIC = Scheme(CLASS_NAMES, tuple(CLASS_COLORS[name] for name in CLASS_NAMES), 1)
BOUNDARY_TOLERANCE = 2


def percent(value):
    return f"{value:.2%}" if value is not None and np.isfinite(value) else "—"


def evaluate(labels, reference, valid, scheme, *, reference_only):
    matrix = confusion(labels, reference, valid, len(scheme.names), scheme.ignore)
    result = scores(matrix, scheme.building, scheme.ignore, reference_only=reference_only)
    known = valid & (reference != scheme.ignore) if scheme.ignore is not None else valid
    result["boundary_f1"] = boundary_f1(
        labels == scheme.building, reference == scheme.building, known, tolerance=BOUNDARY_TOLERANCE,
    )
    return matrix, result


def _render_definitions(scheme, matrix, reference_only):
    with st.expander("详细解释：这些指标怎么算、怎么读"):
        st.markdown(
            "**面积表**统计模型判成每一类的有效影像像素。占比的分母是全图有效像素数。"
            "估算面积等于预测像素数乘以影像中心处的单像素面积。导出的建筑面面积则按简化后的矢量几何计算，两者可能有差异。"
        )
        if matrix is None:
            st.caption("有参考标注的样本还会显示分类精度和建筑边界指标。")
            return
        st.markdown(
            "**精度**比较的是矢量化前的预测掩膜和参考标注，复核时过滤或保留建筑面不会改动这些分数。"
            + ("OpenEarthMap 标签 0 表示未标注，精度统计会跳过这些像素。"
               if scheme.ignore is not None else "上海的 0 表示非建筑，是参与评估的一类。"
               if scheme is SHANGHAI else "合成样本的背景也参与评估。")
            + "影像无效区域会被排除。"
        )
        if scheme is SHANGHAI:
            st.caption("上海的 mIoU 按建筑与非建筑两类计算，适合比较同一上海样本上的两种模型。")
        st.table(pd.DataFrame([
            ("像素准确率", "分类正确的像素 ÷ 参与评估的像素", "背景或大面积类别占比高时，仍要单看建筑相关指标。"),
            ("类别 IoU（含建筑 IoU）", "预测与参考交集 ÷ 两者并集", "漏分减少重叠，多分扩大并集，两者都会拉低 IoU。"),
            ("mIoU", "参与计算的各类别 IoU 的算术平均", "每个类别权重相同。" + (
                "当前口径只纳入参考标注中出现的类别。"
                if reference_only else "当前口径纳入预测或参考中出现的类别。")),
            ("建筑 Precision", "正确的建筑像素 ÷ 所有预测建筑像素", "低时表明误报建筑比较多。"),
            ("建筑 Recall", "正确的建筑像素 ÷ 所有参考建筑像素", "低时表明参考建筑漏得比较多。"),
            ("建筑 F1", "2 × Precision × Recall ÷（Precision + Recall）", "同时看漏报和误报的折中，统计单位是像素。"),
            ("边界 F1", f"在 {BOUNDARY_TOLERANCE} 像素容差内双向匹配建筑边缘，再对匹配率取调和平均",
             "衡量轮廓贴合度。有效区边缘附近的不完整边界会被排除。"),
        ], columns=["指标", "怎么算", "怎么读"]))
        b = scheme.building
        tp = int(matrix[b, b])
        fp = int(matrix[:, b].sum()) - tp
        fn = int(matrix[b, :].sum()) - tp
        union = tp + fp + fn
        example = f"本图建筑：正确重叠 {tp:,} 像素，多画 {fp:,}，漏画 {fn:,}。"
        if union:
            example += f" 建筑 IoU = {tp:,} ÷（{tp:,} + {fp:,} + {fn:,}）= {percent(tp / union)}。"
        st.info(example)
        st.caption("「—」表示分母为 0，或预测与参考都没有可评估的建筑边界。复核页面的建筑面数量按连通区域统计。")
        active = np.flatnonzero(matrix.sum(axis=0) + matrix.sum(axis=1))
        if active.size:
            names = [scheme.names[index] for index in active]
            st.write("混淆矩阵（行是参考类别，列是模型预测；单元格是像素数）")
            st.dataframe(pd.DataFrame(matrix[np.ix_(active, active)], index=names, columns=names))


def render_pixel_stats(labels, reference, valid, scheme, pixel_area, *, reference_only):
    st.subheader("地物统计与像素精度")
    counts = np.bincount(labels[valid], minlength=len(scheme.names))
    rows = pd.DataFrame({"地物": scheme.names, "预测像素": counts})
    if pixel_area is not None:
        rows["估算面积（m²）"] = (counts * pixel_area).round(1)
    if counts.sum():
        rows["占比"] = [percent(value / counts.sum()) for value in counts]
    matrix = None
    if reference is not None:
        matrix, result = evaluate(labels, reference, valid, scheme, reference_only=reference_only)
        rows["参考像素（评估区）"] = matrix.sum(axis=1)
        rows["IoU"] = [percent(value) for value in result["iou"]]
        for column, (title, value) in zip(st.columns(7), (
            ("像素准确率", result["accuracy"]), ("mIoU", result["miou"]),
            ("建筑 IoU", result["iou"][scheme.building]), ("建筑 Precision", result["precision"]),
            ("建筑 Recall", result["recall"]), ("建筑 F1", result["f1"]), ("边界 F1", result["boundary_f1"]),
        )):
            column.metric(title, percent(value))
        st.caption(f"{result['pixels']:,} 个像素参与评估。面积表按全图有效范围统计，IoU 按参考标注评估范围统计。")
    st.dataframe(rows[(rows["预测像素"] > 0) | (rows.get("参考像素（评估区）", 0) > 0)], hide_index=True)
    _render_definitions(scheme, matrix, reference_only)
