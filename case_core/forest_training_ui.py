"""Configure and inspect the same experiments as scripts.train_forest."""

from importlib.util import find_spec
import json
import re

import numpy as np
import pandas as pd
import streamlit as st
from rasterio.errors import RasterioError

from .building_metrics import SPECIAL
from .feedback import load_corrections
from .forest_v4 import BASE, DEFAULT_WEIGHTS, ERROR_PAIRS, STRATEGIES, columns
from .fasterseg import ASSETS, MODEL_DIR, TEST_DIR, TEST_TILES
from .forest_training import (OBJECTIVES, PIXEL_BASE, SAMPLING_NAMES, ForestConfig, experiment_candidates,
                              list_experiments, load_experiment, run_experiment)
from .geoai_metrics import percent
from .model_catalog import read_catalog
from .oem_data import (CITY_NAMES, DATA_DIR, MULTICITY_TRAIN, MULTICITY_VALIDATION, TRAIN_TILES,
                       VALIDATION_TILES, tile_files)
from .segmentation import (FEATURE_GROUPS, OEM_BUILDING, OEM_NAMES,
                           predict_oem, read_oem_image, read_oem_labels)


MODES = {"V4 空间上下文与建筑精细化": "v4", "建筑专项对比": "building", "特征组合对比": "features", "只训练当前组合": False, "参数对比": True}
HELP = {
    "multiscale": "加入 21×21 和 51×51 两种观察范围，比较附近的颜色、纹理和亮度变化。",
    "color": "加入 HSV、Lab 和超绿指数，帮助区分植被、不同颜色的屋顶和地面。",
    "texture": "比较相邻像素的明暗和边缘方向，帮助区分平整屋顶与杂乱树冠。",
}


def _ready(root, tiles):
    return all(path.is_file() for tile in tiles for path in tile_files(root, tile))


def _v4_options(train, val):
    st.markdown("**优化策略**")
    strategies = tuple(st.multiselect("选择要叠加的策略", list(STRATEGIES), default=list(STRATEGIES),
                                      format_func=STRATEGIES.get, label_visibility="collapsed"))
    strategies = tuple(k for k in STRATEGIES if k in strategies)
    st.caption("每次保留同参数的 OBIA 基线。空间上下文和二次判别用按影像交叉预测的结果训练，避免先看答案。")
    a, b = st.columns(2)
    separate = a.checkbox("同时评估每个单项策略", True, help="取消后只比较区域基线、所选组合及可选的人工反馈版本。")
    size = b.number_input("超像素目标边长（像素）", 6, 48, 14, key="v4-size")
    weights = DEFAULT_WEIGHTS
    if "targeted" in strategies:
        with st.expander("调整五类错分的样本权重"):
            st.caption("按初判出错的区域加权。1 表示保留原权重，过大可能在减少误报时增加漏检。")
            weights = tuple(cell.number_input(title, 1., 20., value, step=.1)
                            for cell, title, value in zip(st.columns(5), ERROR_PAIRS.values(), DEFAULT_WEIGHTS))
    rows = [r for r in load_corrections() if r["tile"] in train + val]
    feedback = st.checkbox(f"加入人工纠错对照 · {len(rows)} 条可用记录", disabled=not rows, key=f"feedback:{bool(rows)}")
    weight = 4.
    if rows:
        with st.expander("查看纠错样本库", expanded=feedback):
            st.dataframe([{"影像": r["tile"], "正确地物": OEM_NAMES[r["category"]], "原因": r["reason"],
                           "像素": r["pixels"], "来源模型": r["model"], "保存时间 UTC": r["created"]} for r in rows],
                         hide_index=True)
            excluded = sorted({r["tile"] for r in rows if r["tile"] in val})
            if excluded:
                st.caption("启用反馈后，本轮所有候选和对照都从验证集移除 " + "、".join(excluded) + "。")
            weight = st.number_input("人工纠错区域权重", 1., 20., 4., step=.5, disabled=not feedback)
    else:
        st.caption("在解译页的「错误分析与纠错」圈选并保存样本，下次训练即可比较反馈前后的结果。")
    return ("v4" if separate else "v4-pair"), size, strategies, weights, feedback, weight


def _settings():
    expanded = _ready(DATA_DIR, MULTICITY_TRAIN + MULTICITY_VALIDATION)
    available = find_spec("torch") is not None and all((MODEL_DIR / name).is_file() for name in ASSETS)
    external = _ready(TEST_DIR, TEST_TILES)
    with st.container(border=True):
        first, second, third = st.columns([1.3, 1, 1])
        multi = first.selectbox("训练数据", [True, False], index=0 if expanded else 1,
                                format_func=lambda x: "8 城市 · 50 张训练 / 14 张验证" if x else "巴黎 · 8 张训练 / 7 张验证")
        mode = second.selectbox("实验方式", tuple(MODES))
        compare = MODES[mode]
        v4 = compare == "v4"
        building = compare == "building"
        objective = third.selectbox("选模指标", tuple(OBJECTIVES), index=1 if building or v4 else 0,
                                    key=f"objective:{mode}", format_func=OBJECTIVES.get,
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
        strategies, weights, feedback, feedback_weight = (), DEFAULT_WEIGHTS, False, 4.
        if v4:
            mining, obia = False, True
            compare, size, strategies, weights, feedback, feedback_weight = _v4_options(train, val)
        else:
            left, middle, right = st.columns(3, vertical_alignment="center")
            mining = left.checkbox("挖掘建筑困难样本", building, key=f"mine:{building}",
                                   help="训练图分组轮流做小测，给漏掉的建筑样本 2 倍权重、误报样本 1.5 倍权重。")
            obia = middle.checkbox("超像素区域识别（OBIA）", building, key=f"obia:{building}",
                                   help="先按颜色和位置把相邻像素组成小区域，再整块判断地物类别。")
            size = right.number_input("超像素目标边长（像素）", 6, 48, 14, disabled=not obia,
                                      help="数值越小，分区越细。实际区域大小和形状随图像变化。")
        with st.expander("采样与树参数"):
            first, second, third = st.columns(3)
            sampling = first.selectbox("采样策略", tuple(SAMPLING_NAMES), format_func=SAMPLING_NAMES.get)
            cap = second.number_input("每瓦片每类采样上限", 1, 5000, 600, step=50,
                                      help="像素模式按像素计数，OBIA 按满足标注条件的区域计数。")
            seed = third.number_input("随机种子", 0, 2**32 - 1, 42)
            trees = first.number_input("树的数量", 1, 256, 48, help="树越多，推理所需时间通常越长。")
            depth = second.number_input("最大树深", 1, 40, 15, help="限制每棵树能连续切分多少层。")
            leaf = third.number_input("叶节点最少样本数", 1, 100, 3, help="提高此值可以减少由极少样本形成的规则。")
            weighting = st.checkbox("按类别频率加权", help="给训练样本较少的类别更高权重。")
        config = ForestConfig(trees, depth, leaf, cap, sampling, weighting, seed, groups, mining, size if obia else 0,
                              strategies, weights, feedback, feedback_weight)
        candidates = experiment_candidates(config, compare)
        if v4:
            plan = "、".join(candidates) + "。"
        elif building:
            plan = "固定上方特征，依次训练" + "、".join(candidates) + "。"
        elif compare == "features":
            plan = "逐一尝试勾选特征的所有组合。各组使用同一批训练样本。"
        elif compare:
            plan = "固定特征，分别切换类别权重、采样方式和树的数量。"
        else:
            plan = "将勾选的特征一起用于一个模型。"
        st.caption(f"{plan} 共 {len(candidates)} 个候选，最多 {len(columns(groups, config.region_size, strategies))} 维。")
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


@st.cache_data(max_entries=8, show_spinner="正在对比同一张验证图…")
def _building_preview(image_file, label_file, base_path, candidate_path, signature):
    from .obia import superpixels
    from skimage.segmentation import find_boundaries

    raster = read_oem_image(image_file)
    labels = read_oem_labels(label_file, raster)
    known = raster.valid & (labels != 0)
    actual = labels == OEM_BUILDING
    candidate = load_experiment(candidate_path)
    size = getattr(candidate, "geoai_region_size_", 0)
    rgb = raster.image
    left = rgb.copy()
    if size:
        ids = superpixels(rgb, raster.valid, size)
        left[find_boundaries(ids, mode="inner") & raster.valid] = (64, 224, 240)
    else:
        left[find_boundaries(actual, mode="inner") & known] = (64, 224, 240)
    views = []
    for model in (load_experiment(base_path), candidate):
        prediction = predict_oem(model, raster)[0] == OEM_BUILDING
        missed = known & actual & ~prediction
        extra = known & ~actual & prediction
        result = (rgb * .55).astype(np.uint8)
        result[known & actual & prediction] = (39, 183, 142)
        result[missed] = (247, 179, 44)
        result[extra] = (225, 75, 96)
        views.append((result, int(missed.sum()), int(extra.sum())))
    return left, bool(size), views


def _show_building_preview(run, report):
    if not st.checkbox("查看超像素分区和建筑错分图", key=f"preview:{run.name}"):
        return
    results = report["experiments"]
    reference = BASE if BASE in results else PIXEL_BASE
    options = [name for name in results if name != reference]
    default = next((name for name in options if results[name]["config"].get("region_size")), options[0])
    first, second = st.columns(2)
    tiles = [t for t in report["validation_tiles"] if t in MULTICITY_VALIDATION]
    if not tiles:
        st.info("当前报告使用自定义验证图，请在原训练目录查看。")
        return
    tile = first.selectbox("验证图", tiles, key=f"preview-image:{run.name}")
    choice = second.selectbox("对比策略", options, index=options.index(default), key=f"preview-model:{run.name}")
    files = [results[name]["model_file"] for name in (reference, choice)]
    if not all(re.fullmatch(r"(forest|candidate-[0-9]+)\.joblib", file) for file in files):
        raise ValueError("实验报告中的模型文件名有误")
    paths = (*tile_files(DATA_DIR, tile), *(run / file for file in files))
    if any(not path.is_file() for path in paths):
        st.warning("缺少本地模型或验证图，仍可查看报告中的分数。")
        return
    left, obia, views = _building_preview(*paths, tuple(path.stat().st_mtime_ns for path in paths))
    st.caption("绿色为认对的建筑，黄色为漏掉的建筑，红色为误报。只给有参考标注的像素上色。")
    columns = st.columns(3)
    columns[0].image(left, caption="青色线为超像素边界" if obia else "青色线为参考建筑轮廓", width="stretch")
    for col, name, (view, missed, extra) in zip(columns[1:], (reference, choice), views):
        col.image(view, caption=f"{name} · 漏检 {missed:,} 像素 · 误报 {extra:,} 像素", width="stretch")


def _shanghai_results(run):
    from scripts.compare_shanghai import compare
    from .spacenet import SAMPLES, sample_files

    st.markdown("#### 上海建筑应用测试")
    st.caption("上海只区分建筑和非建筑。8 张影像中有两张没有参考建筑，能用来检查误报。结果不影响选模。")
    path = run / "shanghai.json"
    if not path.exists():
        if not all(p.is_file() for tile in SAMPLES for p in sample_files(tile)):
            st.info("运行 `conda run -n case python -m scripts.shanghai` 可准备上海测试数据。")
            return
        if not st.button("在上海复测本次实验", key=f"shanghai:{run.name}"):
            return
        with st.status("正在逐组复测上海影像") as status:
            compare(run, progress=status.write)
            status.update(label="上海复测完成", state="complete")
    data = path.read_bytes()
    results = json.loads(data)
    tile = st.selectbox("上海影像", ("全部合并", *SAMPLES), key=f"shanghai-tile:{run.name}")
    rows = []
    for name, result in results.items():
        score = result["summary"] if tile == "全部合并" else result["tiles"][tile]
        rows.append({"策略": name, "建筑 F1": percent(score["building_f1"]), "建筑 IoU": percent(score["building_iou"]),
                     "查准率": percent(score["precision"]), "召回率": percent(score["recall"]),
                     "漏检像素": score["missed"], "误报像素": score["false_positives"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.download_button("下载上海复测结果", data, file_name=f"shanghai_{run.name}.json", mime="application/json")


def _render_report(run):
    data = (run / "report.json").read_bytes()
    report = json.loads(data)
    results, best = report["experiments"], report["winner"]
    metric = report["objective"]
    controls = report.get("controls", {})
    combined = {**controls, **results}
    scores = results[best]["validation"]
    reference = BASE if BASE in results else (PIXEL_BASE if PIXEL_BASE in results else "原始随机森林 · 巴黎")
    baseline = combined.get(reference, {}).get("validation", {})
    st.caption(f"{len(report['training_tiles'])} 张训练 · {len(report['validation_tiles'])} 张验证 · "
               f"按 {OBJECTIVES[metric]} 选出「{best}」")
    metrics = ({"building_f1": "建筑 F1", "precision": "建筑查准率", "recall": "建筑召回率",
                "boundary_f1": "边界 F1"} if reference in results else OBJECTIVES)
    for cell, (key, title) in zip(st.columns(len(metrics)), metrics.items()):
        delta = None
        if baseline.get(key) is not None and scores[key] is not None:
            delta = f"{(scores[key] - baseline[key])*100:+.2f} 个百分点"
        cell.metric(title, percent(scores[key]), delta)
    if baseline:
        note = " FasterSeg 的预训练可能用过这些验证图。" if "FasterSeg" in controls else ""
        st.caption(f"上方变化与「{reference}」相比。{note}")
    rows = [{"策略": name, "角色": "对照" if name in controls else ("获选" if name == best else "候选"),
             **_metrics(result["validation"])} for name, result in combined.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={"策略": st.column_config.TextColumn(pinned=True)})
    st.caption("同一批验证图逐格核对后合并计分。边界 F1 按图取平均，允许偏差 2 个像素。推理时间不含读图与模型加载。")
    from .llm_ui import explain, Task
    explain(Task("geoai","算法优化实验室","训练结果分析","OpenEarthMap",obj=run.name),"训练分析",
            {"结果":rows,"获选":best,"目标":metric,"训练图数":len(report["training_tiles"]),"策略":results[best].get("config",{}).get("strategies",[])})
    if "special_counts" in scores:
        st.markdown("#### 建筑专项指标")
        st.caption("前三列越低越好，小建筑召回率越高越好。分母为对应的参考像素数，缺少该类时显示横线。")
        st.dataframe([{"策略": name, **{title: percent(r["validation"].get(k)) for k, (title, _) in SPECIAL.items()}}
                      for name, r in combined.items()], hide_index=True)
        with st.expander("专项指标的计算方式和样本量"):
            for key, (title, explanation) in SPECIAL.items():
                a, b = scores["special_counts"][key]
                st.write(f"**{title}**　{explanation} 获选模型为 {a:,} / {b:,} 像素。")
        if report.get("feedback"):
            revised = next(r for r in results.values() if r["config"].get("feedback"))
            st.write(f"已读取 {len(report['feedback'])} 条纠错，共使用 {revised['corrected_regions']} 个超像素。"
                     f"本轮退出验证的影像为 {'、'.join(report['excluded_validation']) or '无'}。")
    if reference in results and len(results) > 1:
        _show_building_preview(run, report)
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
        original = report["holdout"].get(reference, {}).get("summary", {})
        current = report["holdout"][best]["summary"]
        changes = [f"{label} {(current[key]-original[key])*100:+.2f} 个百分点"
                   for key, label in OBJECTIVES.items() if original.get(key) is not None and current.get(key) is not None]
        if changes:
            st.write(f"获选模型相对「{reference}」的变化为 " + "，".join(changes) + "。")
        table = []
        for name, result in report["holdout"].items():
            for tile, score in {"合并": result["summary"], **result["tiles"]}.items():
                table.append({"影像": tile, "模型": name, **_metrics(score)})
        st.dataframe(pd.DataFrame(table).sort_values("影像", ascending=False, kind="stable"), hide_index=True)
    if reference in results:
        try:
            _shanghai_results(run)
        except (OSError, RuntimeError, RasterioError, ValueError, KeyError) as error:
            st.error(f"上海复测未完成：{error}")
    mined = {name: item for name, item in results.items() if item.get("mining")}
    if mined:
        st.markdown("#### 困难样本从哪里来？")
        if BASE in results:
            st.caption("按图交叉预测。下表给出五类初判错误的区域数量及相应权重，漏检、误报总计还包含其他错分。")
            st.dataframe([{"策略": name, **{k: f"{v:,} × {w:g}" for (k, v), w in
                             zip(item["mining"]["pairs"].items(), item["config"]["error_weights"])}}
                          for name, item in mined.items()], hide_index=True)
        else:
            st.caption("每张训练图都交给没见过它的临时模型识别。漏掉的建筑按 2 份计算，误报按 1.5 份计算。")
        st.dataframe(pd.DataFrame([
            {"策略": name, "单位": item["sample_unit"], "总样本": item["samples"], "分组数": item["mining"]["folds"],
             "漏检": item["mining"]["missed"], "误报": item["mining"]["false_positives"],
             "挖掘秒数": item["mining"]["seconds"]} for name, item in mined.items()
        ]), hide_index=True)
    with st.expander("训练耗时与模型大小"):
        st.dataframe(pd.DataFrame([
            {"策略": name, "特征数": result.get("feature_count", 8),
             "采样单位": result.get("sample_unit", "像素"), "样本数": result["samples"], "树数量": result["config"]["trees"],
             "建树秒数": result["tree_stages"][-1]["seconds"],
             "模型 MB": round(result["model_bytes"] / 1e6, 2) if "model_bytes" in result else "—"}
            for name, result in results.items()
        ]), hide_index=True)
        st.caption("建树耗时只计主分类器，不含准备特征、交叉预测、二次判别、验证和写文件。模型大小为压缩后的本地文件大小。")
    with st.expander("逐图验证、采样和特征贡献"):
        detail = st.selectbox("查看策略", tuple(combined), index=tuple(combined).index(best), key=f"rf-detail:{run.name}")
        candidate = combined[detail]
        st.dataframe(pd.DataFrame([{"验证瓦片": tile, "有效标注像素": score["pixels"], **_metrics(score)}
                                   for tile, score in candidate["validation_tiles"].items()]), hide_index=True)
        if detail in results:
            sample_table, feature_chart = st.columns([1, 2])
            sample_table.dataframe(pd.DataFrame({"地物类别": OEM_NAMES, "采样" + candidate.get("sample_unit", "像素"): candidate["class_counts"]}), hide_index=True)
            importance = candidate.get("feature_importance", report["feature_importance"] if detail == best else {})
            if importance:
                top = pd.Series(importance, name="特征贡献").nlargest(12)
                feature_chart.bar_chart(top, horizontal=True, height=320)
                st.caption("显示建树时贡献最高的 12 项特征。相似特征可能分摊贡献，最终效果请看对比实验。")
    with st.expander("训练日志和实验配置"):
        st.caption(f"实验编号 {run.name}")
        st.code("\n".join(report["log"]), language=None)
        st.json({name: result["config"] for name, result in results.items()})
    actions = st.columns(4)
    actions[0].link_button("用获选模型解译影像", f"?case=geoai&forest={run.name}")
    actions[1].link_button("对比各版本指标", f"?case=geoai&view=compare&forest={run.name}")
    actions[2].link_button("分析错分并纠错", f"?case=geoai&view=errors&forest={run.name}")
    actions[3].download_button("下载实验报告 JSON", data, file_name=f"forest_{run.name}.json", mime="application/json")


def render_forest_training():
    modes = {"strategy": "策略优化与实验记录", "scale": "训练规模对比", "feedback": "自动纠错实验", "whu": "建筑变化反馈"}
    requested = st.query_params.get("lab", "strategy")
    mode = st.segmented_control("实验类型", list(modes), format_func=modes.get,
                                default=requested if requested in modes else "strategy",
                                label_visibility="collapsed")
    if mode=="whu":
        from .change_lab_ui import experiment_ui
        experiment_ui()
        return
    if mode in ("scale", "feedback"):
        from .scale_ui import render_scale
        render_scale(mode == "feedback")
        return
    try:
        request = _settings()
    except (OSError, KeyError, ValueError) as error:
        st.error(f"检查训练配置或纠错文件：{error}")
        request = None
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
    versions, _ = read_catalog(runs.values())
    labels = {key: f"{v.created[5:16]} · {v.label}" for key, v in versions.items() if key in runs}
    requested = st.query_params.get("run")
    selected = picker.selectbox("实验记录", tuple(runs), key="lab-run", label_visibility="collapsed",
                                index=tuple(runs).index(requested) if requested in runs else 0,
                                format_func=lambda key: labels.get(key, f"实验 {key}"))
    try:
        _render_report(runs[selected])
    except (OSError, ValueError, KeyError) as error:
        st.error(f"无法读取实验报告：{error}")
