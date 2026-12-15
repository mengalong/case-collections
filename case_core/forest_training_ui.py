"""Streamlit controls and reports for the standalone random-forest trainer."""

import json

import pandas as pd
import streamlit as st

from .forest_training import OBJECTIVES, SAMPLING_NAMES, ForestConfig, list_experiments, run_experiment
from .geoai_metrics import percent
from .oem_data import DATA_DIR, TRAIN_TILES, VALIDATION_TILES, tile_files
from .segmentation import OEM_NAMES


def _training_form(ready):
    with st.form("forest-training"):
        first, second, third = st.columns(3)
        trees = first.number_input("树的数量", 1, 256, 48, help="更多树通常让投票更稳定，也会增加训练和推理耗时。")
        depth = second.number_input("最大树深", 1, 40, 15, help="限制一棵树能连续切分多少层。")
        leaf = third.number_input("叶节点最少样本数", 1, 100, 3, help="提高此值可以减少由极少样本形成的规则。")
        cap = first.number_input("每瓦片每类采样上限", 1, 5000, 600, step=50)
        sampling = second.selectbox("采样策略", tuple(SAMPLING_NAMES), format_func=SAMPLING_NAMES.get)
        seed = third.number_input("随机种子", 0, 2**32 - 1, 42)
        weighting = first.checkbox("按类别频率加权", help="给训练样本较少的类别更高权重。")
        compare = second.checkbox("对比优化策略", help="额外训练三个候选，每次只改变类别权重、采样方式或树数量之一。")
        objective = third.selectbox("选模指标", tuple(OBJECTIVES), format_func=OBJECTIVES.get)
        submitted = st.form_submit_button("开始训练", type="primary", disabled=not ready)
    if submitted:
        return ForestConfig(trees, depth, leaf, cap, sampling, weighting, seed), compare, objective


def _run(config, compare, objective):
    with st.status("正在训练随机森林", expanded=True) as status:
        indicator = st.progress(0.0)
        stage = st.empty()
        messages = []

        def progress(step, total, message):
            messages.append(message)
            indicator.progress(step / total)
            stage.code("\n".join(messages[-7:]), language=None)

        try:
            run = run_experiment(config, compare=compare, objective=objective, progress=progress)
        except (OSError, ValueError) as error:
            status.update(label="训练未完成", state="error")
            st.error(str(error))
        else:
            status.update(label=f"训练完成 · {run.name}", state="complete", expanded=False)


def _render_report(run):
    report_path = run / "report.json"
    data = report_path.read_bytes()
    report = json.loads(data)
    results = report["experiments"]
    best = report["winner"]
    st.subheader("验证结果")
    st.caption(f"按验证集 {OBJECTIVES[report['objective']]} 选出「{best}」。合并各瓦片的混淆矩阵后计算总分。")
    st.dataframe(pd.DataFrame([
        {"策略": name, "采样像素": result["samples"], "树数量": result["config"]["trees"],
         "像素准确率": percent(result["validation"]["accuracy"]), "mIoU": percent(result["validation"]["miou"]),
         "建筑 IoU": percent(result["validation"]["building_iou"]), "建筑 F1": percent(result["validation"]["building_f1"]),
         "训练秒数": result["tree_stages"][-1]["seconds"]}
        for name, result in results.items()
    ]), hide_index=True)
    if len(results) > 1:
        metric = report["objective"]
        chart = pd.DataFrame({"策略": list(results), OBJECTIVES[metric] + "（%）": [
            result["validation"][metric] * 100 if result["validation"][metric] is not None else None
            for result in results.values()
        ]})
        st.bar_chart(chart, x="策略", y=OBJECTIVES[metric] + "（%）", height=240)

    with st.expander("逐瓦片验证、类别采样和特征重要性"):
        detail = st.selectbox("查看策略", tuple(results), index=tuple(results).index(best), key=f"rf-detail:{run.name}")
        candidate = results[detail]
        st.dataframe(pd.DataFrame([
            {"验证瓦片": tile, "有效标注像素": score["pixels"], "像素准确率": percent(score["accuracy"]),
             "mIoU": percent(score["miou"]), "建筑 IoU": percent(score["building_iou"]),
             "建筑 F1": percent(score["building_f1"])}
            for tile, score in candidate["validation_tiles"].items()
        ]), hide_index=True)
        sample_table, feature_chart = st.columns(2)
        sample_table.dataframe(pd.DataFrame({"地物类别": OEM_NAMES, "采样像素": candidate["class_counts"]}), hide_index=True)
        feature_chart.markdown(f"**获选模型的特征重要性 · {best}**")
        feature_chart.bar_chart(pd.Series(report["feature_importance"], name="不纯度下降贡献"), height=250)
        st.caption("特征重要性来自树的分裂统计。相关特征可能分摊贡献，可结合逐瓦片结果阅读。")
    with st.expander("完整训练日志和实验配置"):
        st.code("\n".join(report["log"]), language=None)
        st.json({name: result["config"] for name, result in results.items()})
    actions = st.columns(2)
    actions[0].link_button("在工作台使用这次训练的模型", f"?case=geoai&forest={run.name}")
    actions[1].download_button("下载实验报告 JSON", data, file_name=f"forest_{run.name}.json", mime="application/json")


def render_forest_training():
    st.html(
        '<nav class="case-top" aria-label="面包屑导航">'
        '<a href="./" target="_self">案例集</a><span class="case-divider" aria-hidden="true">/</span>'
        '<a href="?case=geoai" target="_self">GeoAI 工作台</a><span class="case-divider" aria-hidden="true">/</span>'
        '<h1 class="case-title">随机森林训练</h1></nav>'
    )
    st.caption(f"{len(TRAIN_TILES)} 张巴黎训练瓦片用于采样和拟合，{len(VALIDATION_TILES)} 张验证瓦片用于比较策略。留出测试瓦片用于查看模型结果。")
    missing = [tile for tile in (*TRAIN_TILES, *VALIDATION_TILES) if not all(path.is_file() for path in tile_files(DATA_DIR, tile))]
    if missing:
        st.info("请运行 `conda run -n case python -m scripts.oem` 准备训练和验证瓦片。缺少 " + "、".join(missing))
    request = _training_form(not missing)
    if request is not None:
        _run(*request)
    runs = {run.name: run for run in list_experiments()}
    if runs:
        selected = st.selectbox("实验记录", tuple(runs))
        try:
            _render_report(runs[selected])
        except (OSError, ValueError, KeyError) as error:
            st.error(f"无法读取实验报告：{error}")
