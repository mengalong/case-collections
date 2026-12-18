"""两案例共用的 WHU 纠错样本库和独立验证实验。"""

import json
import streamlit as st
import pandas as pd
import joblib
from . import change_feedback as lab
from .llm_ui import Task, explain
from .whu import digest
from .geoai_metrics import percent


def feedback(scene, proposal, decisions, method):
    st.subheader("纠错反馈")
    st.caption(
        "只把确认过的区域转成 2016 年建筑或非建筑标签。未处理、暂缓和未明确为无变化的驳回区域不会进入训练。"
    )
    unchanged = st.checkbox("本批所有驳回区域均已核实没有变化，按历史建筑状态加入样本")
    t = lab.labels(proposal, decisions, unchanged)
    context = {"模型": method, "已确认建筑像素": int((t == 2).sum()), "已确认非建筑像素": int((t == 1).sum())}
    a, b = st.columns(2)
    a.metric("已确认建筑像素", context["已确认建筑像素"])
    b.metric("已确认非建筑像素", context["已确认非建筑像素"])
    st.caption("同一候选集再次提交会更新这份训练样本，已训练的模型不变。")
    if st.button("将本批已确认标签写入纠错库", disabled=not t.any(), type="primary"):
        file = lab.collect(scene.number, proposal, decisions, method, unchanged)
        st.success(f"已保存 {file.name}")
    rows = lab.samples()
    if rows:
        st.dataframe(rows, hide_index=True)
    st.link_button("进入算法优化实验室训练", "?case=geoai&view=training&lab=whu")
    explain(
        Task("building-change", "纠错反馈", "样本分析", "WHU-CD", f"WHU-{scene.number:03}"),
        "纠错分析",
        context,
    )


def experiments():
    return sorted(lab.RUNS.glob("*/report.json"), key=lambda path: path.stat().st_mtime, reverse=True)


def experiment_ui():
    st.subheader("建筑变化反馈实验")
    st.caption(
        "比较两个独立的二分类随机森林。对照组使用训练样区的 2012 年历史地图，实验组额外加入该区 2016 年人工确认的标签。训练区域整区退出验证。"
    )
    rows = lab.samples()
    st.link_button("去变化检测案例复核并收集样本", "?case=building-change")
    if rows:
        st.dataframe(rows, hide_index=True)
        chosen = st.multiselect("训练反馈文件，每个样区选一份", [v["文件"] for v in rows])
        a, b = st.columns(2)
        trees = a.number_input("树的数量", 8, 128, 24)
        weight = b.number_input("确认样本权重", 0.1, 10.0, 2.0)
        if st.button("训练两组并验证", disabled=not chosen):
            status = st.empty()
            try:
                lab.train([lab.LIBRARY / file for file in chosen], trees, weight, status.info)
                status.success("实验完成。保留原始模型，可在变化检测中手动选用新版本。")
            except (OSError, ValueError) as err:
                st.error(str(err))
    else:
        st.info("尚未提交反馈样本。也可以通过命令行运行文档中的两区域示例。")
    runs = experiments()
    if not runs:
        return
    file = st.selectbox("查看实验记录", runs, format_func=lambda p: p.parent.name)
    report = json.loads(file.read_bytes())
    st.write(
        f"训练样区 {report['training']}　验证样区 {report['validation']}　树 {report['trees']}　反馈权重 {report['weight']}"
    )
    from .change_ui import metrics_table

    metrics_table(report["pooled"])
    st.dataframe(
        pd.DataFrame(
            [
                {"样区": k, **{n: percent(v["f1"]) for n, v in row.items()}}
                for k, row in report["scenes"].items()
            ]
        ),
        hide_index=True,
    )
    a, b = (r["f1"] for r in report["pooled"].values())
    if a is not None and b is not None:
        st.info(
            f"加入反馈后，独立验证变化 F1 从 {a:.2%} 到 {b:.2%}，相差 {(b-a)*100:+.2f} 个百分点。仅反映当前划分。"
        )
    st.download_button("下载反馈实验报告", file.read_bytes(), file.parent.name + ".json")
    explain(
        Task("geoai", "算法优化实验室", "反馈对照分析", "WHU-CD", obj=file.parent.name), "训练分析", report
    )


@st.cache_data(show_spinner=False, max_entries=12)
def result(path, checksum, number):
    from .whu import load_scene

    if digest(path) != checksum:
        raise ValueError("实验模型校验失败")
    return lab.detect(joblib.load(path), load_scene(number))


def extras(scene, masks):
    with st.expander("融合策略与反馈模型"):
        st.caption("默认权重为 1、3、2。加权票数严格超过总权重一半才算变化。模型一致不保证判断正确。")
        weights = []
        for col, name, w in zip(st.columns(3), lab.METHODS, lab.WEIGHTS):
            k = "whu-vote-" + name
            weights.append(col.slider(name + " 权重", 1, 10, w, key=k))
        runs = experiments()
        extra = lab.fusion(masks, weights)
        if runs:
            selected = st.selectbox(
                "附加建筑反馈模型", [None, *runs], format_func=lambda f: "不使用" if not f else f.parent.name
            )
            if selected:
                report = json.loads(selected.read_bytes())
                if scene.number in report["training"]:
                    st.warning("这是该模型的训练样区，已排除本区推理评估。")
                else:
                    extra["反馈森林 " + selected.parent.name] = result(
                        selected.parent / "model.joblib", report["sha256"], scene.number
                    )
    return extra, weights
