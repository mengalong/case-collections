"""Configure and inspect the same experiments as scripts.train_forest."""

from importlib.util import find_spec
import json

import pandas as pd
import streamlit as st
from rasterio.errors import RasterioError

from .fasterseg import ASSETS, MODEL_DIR, TEST_DIR, TEST_TILES
from .forest_training import (OBJECTIVES, SAMPLING_NAMES, ForestConfig, experiment_candidates,
                              list_experiments, run_experiment)
from .geoai_metrics import percent
from .oem_data import (CITY_NAMES, DATA_DIR, MULTICITY_TRAIN, MULTICITY_VALIDATION, TRAIN_TILES,
                       VALIDATION_TILES, tile_files)
from .segmentation import FEATURE_GROUPS, OEM_NAMES, feature_names


MODES = {"特征组合对比": "features", "只训练当前组合": False, "参数对比": True}
HELP = {
    "multiscale": "加入 21×21 和 51×51 两种观察范围，比较附近的颜色、纹理和亮度变化。",
    "color": "加入 HSV、Lab 和超绿指数，帮助区分植被、不同颜色的屋顶和地面。",
    "texture": "比较相邻像素的明暗和边缘方向，帮助区分平整屋顶与杂乱树冠。",
}


def _ready(root, tiles):
    return all(path.is_file() for tile in tiles for path in tile_files(root, tile))


def _settings():
    expanded = _ready(DATA_DIR, MULTICITY_TRAIN + MULTICITY_VALIDATION)
    available = find_spec("torch") is not None and all((MODEL_DIR / name).is_file() for name in ASSETS)
    external = _ready(TEST_DIR, TEST_TILES)
    with st.container(border=True):
        first, second, third = st.columns([1.3, 1, 1])
        multi = first.selectbox("训练数据", [True, False], index=0 if expanded else 1,
                                format_func=lambda x: "8 城市 · 50 张训练 / 14 张验证" if x else "巴黎 · 8 张训练 / 7 张验证")
        mode = second.selectbox("实验方式", tuple(MODES))
        objective = third.selectbox("选模指标", tuple(OBJECTIVES), format_func=OBJECTIVES.get,
                                    help="综合地物识别建议用 mIoU。重点提取建筑时，可用建筑 F1 来选模型。")
        train, val = (MULTICITY_TRAIN, MULTICITY_VALIDATION) if multi else (TRAIN_TILES, VALIDATION_TILES)
        if multi:
            st.caption(" · ".join(CITY_NAMES.values()))
        if not expanded:
            st.info("新增城市尚未准备齐全。运行 `conda run -n case python -m scripts.oem_multicity` 可补齐。")
        if not _ready(DATA_DIR, TRAIN_TILES + VALIDATION_TILES):
            st.warning("请先运行 `conda run -n case python -m scripts.oem` 准备巴黎数据。")
        boxes = st.columns(3)
        groups = tuple(key for box, key in zip(boxes, FEATURE_GROUPS)
                       if box.checkbox(FEATURE_GROUPS[key] + "特征", True, help=HELP[key]))
        with st.expander("采样与树参数"):
            first, second, third = st.columns(3)
            sampling = first.selectbox("采样策略", tuple(SAMPLING_NAMES), format_func=SAMPLING_NAMES.get)
            cap = second.number_input("每瓦片每类采样上限", 1, 5000, 600, step=50)
            seed = third.number_input("随机种子", 0, 2**32 - 1, 42)
            trees = first.number_input("树的数量", 1, 256, 48, help="树越多，推理所需时间通常越长。")
            depth = second.number_input("最大树深", 1, 40, 15, help="限制每棵树能连续切分多少层。")
            leaf = third.number_input("叶节点最少样本数", 1, 100, 3, help="提高此值可以减少由极少样本形成的规则。")
            weighting = st.checkbox("按类别频率加权", help="给训练样本较少的类别更高权重。")
        config = ForestConfig(trees, depth, leaf, cap, sampling, weighting, seed, groups)
        compare = MODES[mode]
        candidates = experiment_candidates(config, compare)
        if compare == "features":
            plan = "从基础 8 维开始，逐一尝试勾选特征的所有组合。各组使用同一批训练像素。"
        elif compare:
            plan = "固定特征，分别切换类别权重、采样方式和树的数量。"
        else:
            plan = "将勾选的特征一起用于一个模型。"
        st.caption(f"{plan} 共 {len(candidates)} 个候选，最多 {len(feature_names(groups))} 维。")
        left, right = st.columns(2)
        faster = left.checkbox("加入 FasterSeg 对照", available, disabled=not available)
        holdout = right.checkbox("选模后复测休斯敦和帕卢", external, disabled=not external)
        if not available or not external:
            st.caption("补齐对照模型与外地测试数据的方法见 README 中的 FasterSeg 准备步骤。")
        go, note = st.columns([1, 3], vertical_alignment="center")
        submitted = go.button(f"开始训练 · {len(candidates)} 组", type="primary", width="stretch",
                              disabled=not _ready(DATA_DIR, train + val))
        note.caption("原始巴黎随机森林始终保留。对照模型不参与选模，每次训练独立保存。")
        if submitted:
            return dict(config=config, compare=compare, objective=objective, training_tiles=train,
                        validation_tiles=val, controls=True, fasterseg=faster, holdout=holdout)


def _run(request):
    with st.status("正在训练与验证", expanded=True) as status:
        indicator = st.progress(0.0)
        stage = st.empty()
        messages = []

        def progress(step, total, message):
            messages.append(message)
            indicator.progress(step / total, text=f"进度 {step} / {total}")
            stage.code("\n".join(messages[-5:]), language=None)

        try:
            run = run_experiment(**request, progress=progress)
        except (OSError, ValueError, RuntimeError, RasterioError) as error:
            status.update(label="训练未完成", state="error")
            st.error(str(error))
            return None
        status.update(label=f"已保存实验 {run.name}", state="complete", expanded=False)
        return run.name


def _metrics(score):
    return {
        "mIoU": percent(score["miou"]), "建筑 F1": percent(score["building_f1"]),
        "像素准确率": percent(score["accuracy"]), "建筑 IoU": percent(score["building_iou"]),
        "边界 F1": percent(score.get("boundary_f1")), "建筑查准率": percent(score.get("precision")),
        "建筑召回率": percent(score.get("recall")), "推理秒/张": score.get("inference_seconds"),
    }


def _render_report(run):
    data = (run / "report.json").read_bytes()
    report = json.loads(data)
    results, best = report["experiments"], report["winner"]
    metric = report["objective"]
    controls = report.get("controls", {})
    combined = {**controls, **results}
    scores = results[best]["validation"]
    baseline = next(iter(controls.values()), {}).get("validation", {})
    st.caption(f"{len(report['training_tiles'])} 张训练 · {len(report['validation_tiles'])} 张验证 · "
               f"按 {OBJECTIVES[metric]} 选出「{best}」")
    for cell, key in zip(st.columns(3), ("miou", "building_f1", "accuracy")):
        delta = None
        if baseline.get(key) is not None and scores[key] is not None:
            delta = f"{(scores[key] - baseline[key])*100:+.2f} 个百分点"
        cell.metric(OBJECTIVES[key], percent(scores[key]), delta)
    if controls:
        st.caption("上方变化与原始巴黎随机森林相比。FasterSeg 的预训练可能用过这些验证图，跨城市表现请看留出测试。")
    rows = [{"策略": name, "角色": "对照" if name in controls else ("获选" if name == best else "候选"),
             **_metrics(result["validation"])} for name, result in combined.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={"策略": st.column_config.TextColumn(pinned=True)})
    st.caption("同一批验证图逐格核对后合并计分。边界 F1 按图取平均，允许偏差 2 个像素。推理时间不含读图与模型加载。")
    if len(combined) > 1:
        label = OBJECTIVES[metric] + "（%）"
        chart = pd.DataFrame([{"策略": k.replace(" + ", "+").replace(" · 巴黎", ""), label: v["validation"][metric]*100,
                               "角色": "对照" if k in controls else ("获选" if k == best else "候选")}
                              for k, v in combined.items() if v["validation"][metric] is not None])
        st.bar_chart(chart, x="策略", y=label, color="角色", horizontal=True, sort=f"-{label}",
                     height=max(180, 34 * len(chart) + 60))
    if report.get("holdout"):
        st.markdown("#### 跨城市留出测试")
        st.caption("只在选定模型之后测试。两张影像均未用于本次训练和选模，结果只代表这些样本。")
        original = report["holdout"].get("原始随机森林 · 巴黎", {}).get("summary", {})
        current = report["holdout"][best]["summary"]
        changes = [f"{label} {(current[key]-original[key])*100:+.2f} 个百分点"
                   for key, label in OBJECTIVES.items() if original.get(key) is not None and current.get(key) is not None]
        if changes:
            st.write("获选模型相对原始随机森林的变化为 " + "，".join(changes) + "。")
        table = []
        for name, result in report["holdout"].items():
            for tile, score in {"合并": result["summary"], **result["tiles"]}.items():
                table.append({"影像": tile, "模型": name, **_metrics(score)})
        st.dataframe(pd.DataFrame(table).sort_values("影像", ascending=False, kind="stable"), hide_index=True)
    with st.expander("训练耗时与模型大小"):
        st.dataframe(pd.DataFrame([
            {"策略": name, "特征数": result.get("feature_count", 8),
             "采样像素": result["samples"], "树数量": result["config"]["trees"],
             "建树秒数": result["tree_stages"][-1]["seconds"],
             "模型 MB": round(result["model_bytes"] / 1e6, 2) if "model_bytes" in result else "—"}
            for name, result in results.items()
        ]), hide_index=True)
        st.caption("建树耗时不含生成特征、采样、验证和写文件。模型大小为压缩后的本地文件大小。")
    with st.expander("逐图验证、采样和特征贡献"):
        detail = st.selectbox("查看策略", tuple(combined), index=tuple(combined).index(best), key=f"rf-detail:{run.name}")
        candidate = combined[detail]
        st.dataframe(pd.DataFrame([{"验证瓦片": tile, "有效标注像素": score["pixels"], **_metrics(score)}
                                   for tile, score in candidate["validation_tiles"].items()]), hide_index=True)
        if detail in results:
            sample_table, feature_chart = st.columns([1, 2])
            sample_table.dataframe(pd.DataFrame({"地物类别": OEM_NAMES, "采样像素": candidate["class_counts"]}), hide_index=True)
            importance = candidate.get("feature_importance", report["feature_importance"] if detail == best else {})
            if importance:
                top = pd.Series(importance, name="特征贡献").nlargest(12)
                feature_chart.bar_chart(top, horizontal=True, height=320)
                st.caption("显示建树时贡献最高的 12 项特征。相似特征可能分摊贡献，最终效果请看对比实验。")
    with st.expander("训练日志和实验配置"):
        st.code("\n".join(report["log"]), language=None)
        st.json({name: result["config"] for name, result in results.items()})
    actions = st.columns(2)
    actions[0].link_button("用获选模型解译影像", f"?case=geoai&forest={run.name}")
    actions[1].download_button("下载实验报告 JSON", data, file_name=f"forest_{run.name}.json", mime="application/json")


def render_forest_training():
    request = _settings()
    if request:
        new_run = _run(request)
        if new_run:
            st.session_state["lab-run"] = new_run
    runs = {run.name: run for run in list_experiments()}
    if not runs:
        st.info("首次训练后，这里会显示验证结果和模型对照。")
        return
    title, picker = st.columns([1, 1], vertical_alignment="center")
    title.subheader("实验结果")
    selected = picker.selectbox("实验记录", tuple(runs), key="lab-run", label_visibility="collapsed",
                                format_func=lambda key: f"实验 {key}" + (" · 最新" if key == next(iter(runs)) else ""))
    try:
        _render_report(runs[selected])
    except (OSError, ValueError, KeyError) as error:
        st.error(f"无法读取实验报告：{error}")
