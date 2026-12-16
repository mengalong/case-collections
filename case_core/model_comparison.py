"""解译页的分组版本选择和跨实验指标对比。"""

from collections import Counter
from html import escape
from math import isfinite

import streamlit as st

from .building_metrics import LOWER_BETTER, SPECIAL
from .forest_v4 import STRATEGIES
from .geoai_metrics import percent
from .model_catalog import STAGES
from .segmentation import FEATURE_GROUPS


# 原生 optgroup 让分组标题不可选，同时保留键盘导航。
_picker = st.components.v2.component(
    "geoai_forest_version",
    html='<label for="version">随机森林版本</label><select id="version"></select>',
    css="""
        :host { font-family: var(--st-font); color: var(--st-text-color); }
        label { display: block; font-size: .875rem; line-height: 1.25rem; margin-bottom: .5rem; }
        select { width: 100%; box-sizing: border-box; height: 2.5rem; padding: 0 .55rem;
                 font: inherit; font-size: .875rem; color: inherit; cursor: pointer;
                 background: var(--st-secondary-background-color); border-radius: .5rem;
                 border: 1px solid color-mix(in srgb, currentColor 16%, transparent); }
        select:focus-visible { outline: 2px solid var(--st-primary-color); }
    """,
    js="""
        export default function({parentElement, data, setStateValue}) {
            const select = parentElement.querySelector("select");
            select.replaceChildren();
            for (const {title, items} of data.groups) {
                const group = document.createElement("optgroup");
                group.label = title;
                for (const [id, label] of items) group.append(new Option(label, id));
                select.append(group);
            }
            select.value = data.selected;
            select.title = select.selectedOptions[0]?.textContent || "";
            select.onchange = () => setStateValue("version", select.value);
        }
    """,
)


def select_version(versions, requested):
    groups = []
    for index, title in enumerate(STAGES, 1):
        items = [(key, v.label) for key, v in versions.items() if v.code.startswith(f"V{index}.")]
        if items:
            groups.append({"title": title, "items": items})
    key = "forest-picker"
    if requested not in versions:
        requested = ""
    if st.session_state.get("forest-link") != requested:
        st.session_state["forest-link"] = requested
        st.session_state["forest-selection"] = requested

    def remember():
        st.session_state["forest-selection"] = st.session_state[key].version

    selected = st.session_state.get("forest-selection", requested)
    if selected not in versions:
        selected = requested
    _picker(key=key, default={"version": selected}, on_version_change=remember,
            data={"groups": groups, "selected": selected})
    return selected


METRICS = {
    "building_f1": ("建筑 F1", "综合看漏掉了多少建筑、又把多少其他地物错认成建筑。"),
    "building_iou": ("建筑 IoU", "预测和标注都认为是建筑的部分，占两者圈出总范围的比例。"),
    "precision": ("建筑查准率 Precision", "模型圈出的建筑像素里，有多少确实是建筑。"),
    "recall": ("建筑召回率 Recall", "标注里的建筑像素，有多少被模型找到了。"),
    "boundary_f1": ("边界 F1", "建筑轮廓和标注有多贴合，允许相差 2 个像素，多张图取平均。"),
    "miou": ("mIoU", "分别算出每类地物的重合比例，再对有标注的类别取平均。"),
    **SPECIAL,
    "accuracy": ("像素准确率", "所有能核对的像素里，模型认对了多少。"),
}


def _valid(value):
    return isinstance(value, (int, float)) and isfinite(value) and 0 <= value <= 1


def _chart(rows, selected, metric):
    baseline = rows.get("")
    delta_header = "<span>比 V1.0（百分点）</span>" if baseline else ""
    lines = [f'<div class="score-row score-head"><span>模型版本</span>'
             '<div class="score-scale"><span>0%</span><span>25%</span><span>50%</span>'
             f'<span>75%</span><span>100%</span></div><span>得分</span>{delta_header}</div>']
    for key, (label, score) in rows.items():
        stage = label[:2] if key != "FasterSeg" else "control"
        css = " is-selected" if key == selected else ""
        delta = ""
        if baseline:
            diff = (score - baseline[1]) * 100
            text = f"{diff:+.2f}" if key and abs(diff) >= .005 else ("0.00" if key else "基准")
            delta = f'<span class="score-delta">{text}</span>'
        lines.append(
            f'<div class="score-row{css}"><span>{escape(label)}</span>'
            f'<div class="score-track" aria-hidden="true"><div class="score-fill {stage}" '
            f'style="width:{score:.5%}"></div></div><strong>{percent(score)}</strong>{delta}</div>'
        )
    style = " with-delta" if baseline else ""
    return f'<section class="model-scores{style}" aria-label="{METRICS[metric][0]}对比">' + "".join(lines) + "</section>"


def _details(model):
    with st.expander(f"查看版本详情 · {model.label}"):
        config = model.config
        features = ["基础特征"] + [FEATURE_GROUPS[group] for group in config.get("groups", ())]
        if config.get("region_size"):
            features.append(f"超像素区域（目标边长 {config['region_size']} 像素）")
        features.extend(STRATEGIES[k] for k in config.get("strategies", []))
        if config.get("feedback"):
            features.append("自动纠错" if "自动反馈" in model.title else "人工纠错")
        if config.get("hard_mining"):
            features.append("困难样本加权")
        st.write(f"训练影像 {model.training} 张 · {model.features} 项特征 · " + "、".join(features))
        if model.path:
            note = f" · 按验证集 {model.winner} 获选" if model.winner else ""
            st.caption(f"训练记录时间（北京时间） {model.created} · 实验编号 {model.path.parent.name}{note}")
            st.json(config, expanded=False)
        else:
            st.caption("巴黎原始随机森林，使用 8 张巴黎影像训练，保留作固定对照。")


@st.fragment
def render_model_comparison(versions, scopes, selected, shanghai):
    if not scopes:
        st.info("还没有可对比的评估记录。请先在算法优化实验室完成一次训练。")
        return
    labels = [scope.label for scope in scopes]
    repeated = Counter(labels)
    batches = Counter()
    for i, label in enumerate(labels):
        if repeated[label] > 1:
            batches[label] += 1
            labels[i] += f" · 第 {batches[label]} 批"
    default = next((i for i, scope in enumerate(scopes) if shanghai and scope.kind == "上海应用测试"), 0)
    if not shanghai:
        default = next((i for i, scope in enumerate(scopes)
                        if selected in scope.scores and scope.kind.endswith("验证")), default)
    dataset, measure, sort = st.columns([1.3, 1, .9])
    index = dataset.selectbox("评估范围", range(len(scopes)), format_func=labels.__getitem__, index=default,
                              key=f"compare-scope:{shanghai}")
    scope = scopes[index]
    metrics = [k for k in METRICS if any(_valid(m.get(k)) for m in scope.scores.values())]
    if not metrics:
        st.info("这组影像没有可用的精度指标。")
        return
    metric = measure.selectbox("对比指标", metrics, format_func=lambda k: METRICS[k][0])
    lower = metric in LOWER_BETTER
    ranked = "按误报率从低到高" if lower else "按得分从高到低"
    order = sort.selectbox("排列方式", [ranked, "按版本分组"])
    names = {key: v.label for key, v in versions.items()}
    names["FasterSeg"] = "FasterSeg"
    rows = {key: (name, scope.scores[key][metric]) for key, name in names.items()
            if _valid(scope.scores.get(key, {}).get(metric))}
    if order == ranked:
        rows = dict(sorted(rows.items(), key=lambda item: item[1][1], reverse=not lower))
    hint = "浅色底纹标出当前版本。" if selected in rows else "当前版本在此范围没有这项得分。"
    direction = "比例越低越好。" if lower else "分数越高越好。"
    st.caption(f"{METRICS[metric][1]} {direction}★ 表示该轮训练的获选版本。{hint}")
    st.html(_chart(rows, selected, metric))
    note = "图中列出有评估记录的模型。上方的模型勾选只影响当前影像的识别结果。"
    if scope.kind == "上海应用测试" or (scope.kind == "单图" and shanghai):
        note += "上海只评建筑，部分影像可能与预训练数据重合。"
    elif scope.kind.endswith("验证") and "FasterSeg" in rows:
        note += "FasterSeg 预训练可能见过这些验证图。"
    st.caption(note)
    with st.expander(f"全部指标与评估影像 · {len(scope.tiles)} 张"):
        st.write("、".join(scope.tiles))
        st.dataframe([{"模型版本": name, **{METRICS[k][0]: percent(scope.scores[key].get(k)) for k in metrics}}
                      for key, name in names.items() if key in scope.scores], hide_index=True)
    _details(versions[selected])
