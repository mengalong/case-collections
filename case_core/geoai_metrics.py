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
ACCURACY_METRICS = (
    ("像素准确率", "accuracy"), ("mIoU", "miou"), ("建筑 IoU", "building_iou"),
    ("建筑 Precision", "precision"), ("建筑 Recall", "recall"), ("建筑 F1", "f1"), ("边界 F1", "boundary_f1"),
)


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


def _render_definitions(scheme, evaluations, reference_only, building_counts, pixels, pixel_area):
    with st.expander("详细解释：这些指标怎么算、怎么读"):
        st.markdown("**面积表怎么看？以建筑为例**")
        st.write("把图放大，每个小格子就是一个像素。「预测像素」是模型认作建筑的格子数，"
                 "「占比」是这些格子占整张图的百分比。缺少影像的空白区域不计入总数。")
        if pixels:
            for model, count in building_counts.items():
                example = f"**{model}** 把 {pixels:,} 格中的 {count:,} 格认成了建筑，占 {percent(count / pixels)}"
                if pixel_area is not None:
                    example += f"，估计占地 {count * pixel_area:,.1f} 平方米"
                st.markdown(example + "。")
        if pixel_area is not None:
            st.write(f"图中心的一个格子在地面上约占 {pixel_area:.4g} 平方米。用这个数乘以建筑占的格子数，就得到表里的估算面积。")
        if scheme is not SYNTHETIC:
            st.write("导出时，系统沿建筑边缘画出轮廓，再量轮廓围住的面积。"
                     "如果你过滤了小块区域、简化了边线，或只导出复核保留的建筑，导出的总面积就可能和表里不同。")
        st.markdown("**模型认对了多少？**")
        if not evaluations:
            st.write("这张图没有参考标注。我们能数出模型圈了多少格建筑，但缺少可以核对的答案，所以这里没有精度分数。")
            return
        st.write("把模型的答案和参考标注逐格核对。比如，标注写的是建筑，模型也认成建筑，这一格就算对。"
                 "把所有类别认对的格子加起来，除以能核对的总格数，就得到像素准确率。")
        if scheme.ignore is not None:
            _, result = next(iter(evaluations.values()))
            skipped = pixels - int(result["pixels"])
            st.write(f"这张图中有 {skipped:,} 格没有人工标注（编号 0）。估算面积时按模型的判断计入，打分时跳过。")
        if scheme is SHANGHAI:
            st.write("上海样本里，人工圈出的建筑标为 1，圈外的区域标为 0，表示非建筑。两种格子都参与打分。")
        for model, (matrix, result) in evaluations.items():
            if result["pixels"]:
                st.markdown(f"**{model}** 在 {result['pixels']:,} 个能核对的格子里认对了 {matrix.trace():,} 个，"
                            f"像素准确率为 {percent(result['accuracy'])}。")
        st.write("分数只看模型最初的判断。比如模型把停车场认成建筑，你复核时把它排除了，"
                 "导出保留的建筑时就不会包含这块停车场，但模型这次的错误仍然计入分数。")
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
        st.caption("「—」表示分母为 0，或预测与参考都没有可评估的建筑边界。复核页面的建筑面数量按连通区域统计。")
        st.caption("混淆矩阵的行是参考类别，列是模型预测，单元格是像素数。")
        for column, (model, (matrix, _)) in zip(st.columns(len(evaluations)), evaluations.items()):
            b = scheme.building
            tp = int(matrix[b, b])
            fp = int(matrix[:, b].sum()) - tp
            fn = int(matrix[b, :].sum()) - tp
            union = tp + fp + fn
            example = f"**{model}** · 正确重叠 {tp:,} 个建筑像素，多画 {fp:,}，漏画 {fn:,}。"
            if union:
                example += f" 建筑 IoU = {tp:,} ÷（{tp:,} + {fp:,} + {fn:,}）= {percent(tp / union)}。"
            column.info(example)
            active = np.flatnonzero(matrix.sum(axis=0) + matrix.sum(axis=1))
            if active.size:
                names = [scheme.names[index] for index in active]
                column.dataframe(pd.DataFrame(matrix[np.ix_(active, active)], index=names, columns=names))


def pixel_statistics(predictions, reference, valid, scheme, pixel_area, *, reference_only):
    classes = pd.Index(scheme.names, name="地物")
    visible = np.zeros(len(classes), dtype=bool)
    evaluations = {}
    tables = {}
    pixels = int(valid.sum())
    for model, labels in predictions.items():
        counts = np.bincount(labels[valid], minlength=len(classes))
        visible |= counts > 0
        table = pd.DataFrame({"预测像素": counts}, index=classes)
        if pixel_area is not None:
            table["估算面积（m²）"] = (counts * pixel_area).round(1)
        if pixels:
            table["占比"] = [percent(count / pixels) for count in counts]
        if reference is not None:
            matrix, result = evaluate(labels, reference, valid, scheme, reference_only=reference_only)
            result["building_iou"] = result["iou"][scheme.building]
            evaluations[model] = (matrix, result)
            table["IoU"] = [percent(value) for value in result["iou"]]
        tables[model] = table

    reference_counts = None
    if evaluations:
        matrix, _ = next(iter(evaluations.values()))
        reference_counts = matrix.sum(axis=1)
        visible |= reference_counts > 0
    if len(tables) == 1:
        rows = next(iter(tables.values()))
        if reference_counts is not None:
            rows.insert(len(rows.columns) - 1, "参考像素（评估区）", reference_counts)
    else:
        if reference_counts is not None:
            tables = {"参考标注": pd.DataFrame({"评估区像素": reference_counts}, index=classes), **tables}
        rows = pd.concat(tables, axis=1)
    return rows.loc[visible], evaluations


def render_pixel_stats(predictions, reference, valid, scheme, pixel_area, *, reference_only):
    st.subheader("地物统计与像素精度")
    rows, evaluations = pixel_statistics(predictions, reference, valid, scheme, pixel_area,
                                         reference_only=reference_only)
    if evaluations:
        _, first = next(iter(evaluations.values()))
        if len(evaluations) == 1:
            for column, (title, key) in zip(st.columns(len(ACCURACY_METRICS)), ACCURACY_METRICS):
                column.metric(title, percent(first[key]))
        else:
            summary = {"指标": [title for title, _ in ACCURACY_METRICS]}
            for model, (_, result) in evaluations.items():
                summary[model] = [percent(result[key]) for _, key in ACCURACY_METRICS]
            if len(evaluations) == 2:
                (baseline, (_, first)), (compared, (_, second)) = evaluations.items()
                diffs = []
                for _, key in ACCURACY_METRICS:
                    a, b = first[key], second[key]
                    diffs.append(f"{(b - a) * 100:+.2f} 个百分点"
                                 if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) else "—")
                summary[f"{compared} − {baseline}"] = diffs
            st.markdown("#### 整体精度对照")
            st.dataframe(pd.DataFrame(summary), hide_index=True)
        st.caption(f"图中有 {int(valid.sum()):,} 个像素可用于估算面积，其中 {first['pixels']:,} 个有参考标注，可以核对识别结果。")
    else:
        st.caption("当前影像没有参考标注，可查看预测像素、面积和占比。")
    if len(predictions) > 1:
        st.markdown("#### 各地物类别对照")
    st.dataframe(rows, column_config={"_index": st.column_config.TextColumn("地物", pinned=True)})
    building_counts = {model: int(np.count_nonzero(valid & (labels == scheme.building)))
                       for model, labels in predictions.items()}
    _render_definitions(scheme, evaluations, reference_only, building_counts, int(valid.sum()), pixel_area)
    return {model: {title: percent(result[k]) for title,k in ACCURACY_METRICS} for model,(_,result) in evaluations.items()}
