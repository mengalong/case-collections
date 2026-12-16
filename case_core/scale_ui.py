"""比较固定策略的跨规模表现，并单独展示基于训练标签的反馈实验。"""

from collections import Counter
import json
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from .forest_training import list_experiments
from .scale_data import SIZES, digest, external, pairs
from .scale_experiment import PAIR, AUTO, execute, read

REFERENCE = Path(__file__).with_name("scale_reference.json")
METRICS = {
    "验证 F1": ("validation", "building_f1"),
    "留出 F1": ("holdout", "building_f1"),
    "上海 F1": ("shanghai", "building_f1"),
    "道路误报 ↓": ("validation", "road_fp"),
    "建设空间误报 ↓": ("validation", "developed_fp"),
    "小建筑召回": ("validation", "small_recall"),
    "查准率": ("validation", "precision"),
    "召回率": ("validation", "recall"),
    "mIoU": ("validation", "miou"),
}


def records(auto, sizes, runs):
    """历史值始终可读。只比较正式流程产生的完整报告，不以获选模型替代指定模型。"""
    history = read(REFERENCE)
    rows = []

    def add(source, label, values, run=None, counts=None):
        rows.append(dict(source=source, label=label, values=values, run=run, counts=counts))

    if auto:
        ref = history["feedback"]
        for name in (PAIR, AUTO):
            add(
                "历史",
                name,
                {
                    "validation": ref["validation"][name],
                    **{scope: ref[scope][name]["summary"] for scope in ("holdout", "shanghai")},
                },
                counts=ref["samples"],
            )
    else:
        for size in sizes:
            add("历史", f"{size} 张", history["scale"][str(size)])
    seen = set()
    for path in runs:
        if len(seen) == len(sizes):
            break
        if not (path / "shanghai.json").is_file():
            continue
        report = read(path / "report.json")
        size = len(report["training_tiles"])
        if size in seen or size not in sizes:
            continue
        supplement = path / "scale-evaluation.json"
        if not auto and not report.get("benchmark") and supplement.is_file():
            values = read(supplement)
            if values["report_sha256"] == digest(path / "report.json"):
                add("本机", f"{size} 张", values, path.name)
                seen.add(size)
            continue
        if report.get("benchmark") != ("auto" if auto else "scale"):
            continue
        seen.add(size)
        shanghai = read(path / "shanghai.json")
        for name in (PAIR, AUTO) if auto else (PAIR,):
            val = report["experiments"][name]
            add(
                "本机",
                name if auto else f"{size} 张",
                dict(
                    validation=val["validation"],
                    holdout=report["holdout"][name]["summary"],
                    shanghai=shanghai[name]["summary"],
                    training_regions=val["samples"],
                    max_sampled_regions_per_tile=report["max_sampled_regions_per_tile"],
                ),
                path.name,
                dict(Counter(r["reason"] for r in report["feedback"])),
            )
    if not auto:
        rows.sort(key=lambda row: (int(row["label"].split()[0]), row["source"] == "本机"))
    return rows


def _comparison(rows, auto):
    choices = ["历史"]
    if any(row["run"] for row in rows):
        choices = (
            ["本机", "历史", "同时对照"]
            if sum(bool(r["run"]) for r in rows) * 2 == len(rows)
            else ["同时对照", "本机", "历史"]
        )
    option = st.radio(
        "结果来源",
        choices,
        horizontal=True,
        format_func=lambda x: {
            "历史": "Dot 历史记录",
            "本机": "本机每档最近一次完整实验",
            "同时对照": "历史与本机",
        }[x],
    )
    data = [r for r in rows if option in ("同时对照", r["source"])]
    if option != "本机":
        st.caption("历史记录随代码提供，只用于对照。可用于识别的模型需在本机训练或单独迁移。")
    chart = []
    table = []
    for r in data:
        values = r["values"]
        label = f'{r["label"]} · {r["source"]}' if option == "同时对照" else r["label"]
        scores = {k: values[a][b] for k, (a, b) in METRICS.items()}
        for key in list(METRICS)[:3]:
            if scores[key] is not None:
                chart.append({"训练版本": label, "评估集": key, "建筑 F1（%）": round(scores[key] * 100, 2)})
        table.append(
            {
                "训练版本": label,
                **({} if auto else {"训练区域数": f'{values["training_regions"]:,}'}),
                **{k: "—" if v is None else f"{v:.2%}" for k, v in scores.items()},
            }
        )
    if chart:
        st.bar_chart(
            pd.DataFrame(chart),
            x="训练版本",
            y="建筑 F1（%）",
            color="评估集",
            stack=False,
            sort=False,
            height=235,
        )
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption(
        "建筑 F1 越高，漏掉建筑和把别的东西认成建筑这两类错误总体越少。"
        "验证用 14 张，跨城市留出用休斯敦和帕卢各 1 张，上海用 8 张。后两组不参与选模。"
    )
    st.caption(
        "其余指标都看验证集。道路误报看真正的道路中有多少像素被当成建筑，越低越好。"
        "小建筑召回看小建筑像素中找回了多少，越高越好。"
    )
    if auto:
        for r in data:
            if r["label"] == AUTO:
                st.write(
                    f'{r["source"]}筛出 {sum(r["counts"].values())} 个区域 · '
                    + "　".join(f"{k} {v}" for k, v in r["counts"].items())
                )
    links = {r["run"]: r["label"] for r in data if r["run"]}
    for key, label in links.items():
        st.markdown(
            f"[查看{'自动纠错' if auto else label}的实验报告 · {key}](?case=geoai&view=training&run={key})"
        )
    st.download_button(
        "下载本次对比数据",
        json.dumps(data, ensure_ascii=False, indent=2),
        "feedback.json" if auto else "scale.json",
        mime="application/json",
    )


def render_scale(auto=False):
    if auto:
        st.caption(
            "固定 50 张。先训练 V4.6，再用训练图的参考标注找出错分区域，把这些区域的训练权重提到 4 倍，"
            "与未加权版本对比。不会读取或修改人工纠错库。"
        )
        sizes = [50]
    else:
        sizes = sorted(
            st.multiselect(
                "训练影像数量（可多选，按从小到大依次训练）",
                SIZES,
                default=SIZES,
                format_func=lambda n: f"{n} 张 · {8 if n==50 else 74} 个地区",
            )
        )
        if not sizes:
            st.info("请至少选择一档训练规模。")
            return
        st.caption(
            "固定比较 V4.6 上下文＋几何。50 张扩到 200 张时增加了地区，1000 张版还优先选入部分小建筑较多的图，"
            "并把每张图的总采样量限制在 600 个区域。分数变化不能只归因于图片数量。"
        )
    missing = sum(not p.is_file() for p, _ in (*pairs(max(sizes)), *external()))
    with st.container(border=True):
        left, right = st.columns([3, 1], vertical_alignment="center")
        if missing:
            left.write(f"本机还缺 {missing} 个影像或标注文件。准备数据时会联网补齐并校验。")
            prepare = right.button("准备所选数据", width="stretch")
            launch = False
        else:
            left.write("训练前会校验数据。每档独立保存模型和报告，训练期间请勿切换页面。")
            prepare = False
            launch = right.button(
                "开始自动纠错对照" if auto else f"训练所选 {len(sizes)} 档", type="primary", width="stretch"
            )
        with st.expander("换机复现与后台运行"):
            if not missing:
                prepare = st.button("重新校验并补齐损坏的数据")
            st.write("耗时较长时，建议在项目根目录运行以下命令。已有离线包可在第一条命令末尾添加 --offline。")
            st.code(
                f"python -m scripts.oem_scale --size {max(sizes)}\npython -m scripts.scale_experiment --sizes "
                + " ".join(map(str, sizes))
                + (" --feedback" if auto else ""),
                language="bash",
            )
        if prepare or launch:
            bar = st.progress(0.0)
            try:
                if prepare:
                    from scripts.oem_scale import prepare as download

                    download(max(sizes), progress=lambda msg: bar.progress(0.0, text=msg))
                    st.rerun()
                else:
                    execute(sizes, auto, lambda i, n, msg: bar.progress(min(1.0, i / n), text=msg))
                    st.success("已完成训练、留出测试和上海复测。")
            except (OSError, ValueError, RuntimeError, KeyError, BadZipFile) as error:
                st.error(f"实验未全部完成，已保存的结果仍可查看。{error}")
    try:
        _comparison(records(auto, sizes, list_experiments()), auto)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"读取对比数据失败 · {error}")
