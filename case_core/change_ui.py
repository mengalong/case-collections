"""WHU-CD 双期影像、区域复核与增量地图。"""

from io import BytesIO
import json
from zipfile import ZipFile, BadZipFile

import altair as alt
import cv2
import numpy as np
import pandas as pd
from rasterio.io import MemoryFile
import streamlit as st

from . import review_drafts as drafts
from .review_ui import editor, save, aid, inline_review
from .llm_ui import Task, explain
from .change_models import RF, METHODS, counts, scores, forests, predictions
from .geoai_metrics import percent
from .map_updates import ADD, PENDING, KEEP, REJECT, propose, export, archive, save_version, versions
from .whu import SCENES, ROOT, load_scene, digest

GREEN = (28, 225, 164)
RED = (255, 85, 72)
GOLD = (255, 208, 69)
BLUE = (64, 191, 255)


def paint(rgb, *layers):
    view = rgb.copy()
    for mask, color in layers:
        view[mask] = 0.49 * view[mask] + 0.51 * np.array(color)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, contours, -1, color, max(1, len(view) // 460))
    return view


def direction(rgb, mask, old):
    return paint(rgb, (mask & ~old, GREEN), (mask & old, RED))


def gallery(items):
    for col, (caption, img) in zip(st.columns(len(items)), items):
        col.image(img, caption=caption, width="stretch")


CHANGE_SCORE_COLUMNS = {
    "f1": ("变化 F1", "查准率与召回率的调和平均，同时考量误报和漏检；两者都高时 F1 才高。"),
    "iou": ("变化 IoU", "预测与官方变化范围的重叠面积，除以两者覆盖的总面积（并集）。"),
    "precision": ("查准率", "模型报出的变化中，确实属于官方变化的面积占比。越高通常意味着误报越少。"),
    "recall": ("召回率", "官方标出的所有变化中，被模型找回的面积占比。越高通常意味着漏检越少。"),
}
CHANGE_AREA_COLUMNS = {
    "误报面积 (m²)": "模型报有变化，但官方未标变化的面积；此数据每像素 0.04 m²。越小越好。",
    "漏检面积 (m²)": "官方标有变化，但模型未报出的面积；此数据每像素 0.04 m²。越小越好。",
}


def metrics_table(metrics):
    rows = []
    for name, value in metrics.items():
        rows.append(
            {
                "模型": name,
                "变化 F1": value["f1"],
                "变化 IoU": value["iou"],
                "查准率": value["precision"],
                "召回率": value["recall"],
                "误报面积 (m²)": round(value["fp"] * 0.04, 1),
                "漏检面积 (m²)": round(value["fn"] * 0.04, 1),
            }
        )
    frame = pd.DataFrame(rows)
    for name, _ in CHANGE_SCORE_COLUMNS.values():
        frame[name] = frame[name] * 100
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            **{
                name: st.column_config.ProgressColumn(
                    name + " ⓘ", help=help_text, format="%.2f%%", min_value=0, max_value=100,
                )
                for name, help_text in CHANGE_SCORE_COLUMNS.values()
            },
            **{
                name: st.column_config.NumberColumn(name + " ⓘ", help=help_text, format="%.1f")
                for name, help_text in CHANGE_AREA_COLUMNS.items()
            },
        },
    )


def metrics_chart(metrics):
    models = list(metrics)
    names = [name for name, _ in CHANGE_SCORE_COLUMNS.values()]
    data = pd.DataFrame([
        {"模型": model, "指标": name, "得分": values[metric]}
        for model, values in metrics.items()
        for metric, (name, _) in CHANGE_SCORE_COLUMNS.items()
    ])
    base = alt.Chart(data).encode(
        y=alt.Y("指标:N", sort=names, title=None,
                axis=alt.Axis(domain=False, ticks=False, labelPadding=12, labelFontSize=13)),
        yOffset=alt.YOffset("模型:N", sort=models),
    )
    def ruler(field):
        return alt.X(
            field + ":Q", title=None,
            scale=alt.Scale(domain=[0, 1.12], nice=False),
            axis=alt.Axis(values=[0, .25, .5, .75, 1], format=".0%", grid=True,
                          domain=False, labelPadding=6, labelFontSize=12),
        )
    bars = base.mark_bar(size=15, cornerRadiusEnd=3).encode(
        x=ruler("得分"),
        color=alt.Color("模型:N", sort=models, title=None,
                        scale=alt.Scale(scheme="tableau10"),
                        legend=alt.Legend(orient="top", direction="horizontal", columns=3)),
        tooltip=[
            alt.Tooltip("模型:N"), alt.Tooltip("指标:N"),
            alt.Tooltip("得分:Q", format=".2%"),
        ],
    )
    labels = base.mark_text(align="left", dx=6, fontSize=12, fontWeight=500).encode(
        x=ruler("标签位置"),
        text=alt.Text("标签:N"),
    ).transform_calculate(
        标签位置="isValid(datum.得分) ? datum.得分 : 0",
        标签="isValid(datum.得分) ? format(datum.得分, '.2%') : '—'",
    )
    return (bars + labels).properties(height=332).configure_view(stroke=None)


def comparison(scene, masks, metrics, key, forest, extra, weights):
    from .change_board import board

    st.iframe(board(scene, masks, metrics), alt="双期原图、建筑标注、官方变化与模型预测联动对照")
    st.caption("上排看两年的原图和建筑标注，下排对照官方变化与预测。新增和拆除方向按 2012 年建筑范围推断。")
    st.markdown("#### 当前样区 · 检测结果")
    selection = st.multiselect("对比模型", list(masks), default=list(masks), key="compare-whu") or list(masks)
    values = {k: metrics[k] for k in selection}
    metrics_table(values)
    from .directional_metrics import evaluate

    with st.expander("按新增、拆除和稳定区域查看误差"):
        directional = []
        for name, mask in masks.items():
            detail = evaluate(mask, scene.change, scene.history, scene.old.valid & scene.new.valid)
            for direction_name in ("新增", "拆除"):
                v = detail[direction_name]
                directional.append({"模型": name, "方向": direction_name,
                    "查准率": percent(v["precision"]), "召回率": percent(v["recall"]),
                    "F1": percent(v["f1"]), "误报平方米": round(v["fp"] * .04, 2),
                    "漏检平方米": round(v["fn"] * .04, 2)})
            stable = detail["稳定区域"]
            directional.append({"模型": name, "方向": "稳定区域", "误报平方米": round(stable["误报像素"] * .04, 2)})
        st.dataframe(directional, hide_index=True)
        st.caption("按历史建筑范围推断变化方向。稳定区域的误报面积已包含在新增和拆除误报中。")

    objective = st.radio("优先目标", ["综合表现", "少漏检", "少误报"], horizontal=True)
    field = {"综合表现": "f1", "少漏检": "fn", "少误报": "fp"}[objective]
    ranking = [k for k in selection if values[k][field] is not None]
    if ranking:
        best = sorted(ranking, key=lambda k: values[k][field], reverse=field == "f1")[0]
        v = values[best]
        if not scene.change.any():
            st.info("官方未标出建筑变化。请重点看误报面积，无真实变化时召回率不适用。")
        else:
            st.info(
                f"按「{objective}」排序，{best} 排在首位。它找回了 {percent(v['recall'])} 的真实变化，误报 {v['fp']*.04:,.1f} ㎡，漏检 {v['fn']*.04:,.1f} ㎡。这些比例按面积统计，不代表建筑栋数。"
            )
    st.altair_chart(metrics_chart(values), width="stretch")
    st.caption("同一指标下并排比较各模型。四项共用 0%–100% 标尺；分母为零时显示 —。")
    with st.expander("对比融合策略与附加模型"):
        combined = {k: scores(counts(mask, scene.change)) for k, mask in extra.items()}
        metrics_table({**metrics, **combined})
        gallery([(k, direction(scene.new.image, mask, scene.history)) for k, mask in extra.items()])
        st.caption(
            f"当前融合比较使用全部三个基础模型，权重 {weights}。在人工复核中选择同名变化来源即可应用。"
        )
    with st.expander("每个指标怎么算？用本区实际像素解释"):
        st.write(
            "查准率看报出的变化有多少是真的，召回率看实际变化找回了多少。F1 平衡二者，IoU 衡量两块范围重合程度。四项越高越好，分母为零时显示 —。"
        )
        for k, v in values.items():
            a, b, c = v["tp"], v["fp"], v["fn"]
            st.markdown(f"**{k}**　命中 {a:,}，误报 {b:,}，漏检 {c:,} 像素。每像素 0.04 ㎡。")
            st.write(
                f"查准率 {a:,} ÷ {a+b:,} = {percent(v['precision'])}　召回率 {a:,} ÷ {a+c:,} = {percent(v['recall'])}"
            )
            st.write(
                f"F1 {2*a:,} ÷ {2*a+b+c:,} = {percent(v['f1'])}　IoU {a:,} ÷ {a+b+c:,} = {percent(v['iou'])}"
            )
    with st.expander("新增、拆除和误差面积"):
        rows = []
        for k in selection:
            p = propose(scene.history, masks[k], 0.04, 0.04, k)
            row = {"模型": k}
            for kind in (ADD, "疑似拆除"):
                parts = [q.area for q in p.patches if q.kind == kind]
                row[kind + "区域数"] = len(parts)
                row[kind + " (㎡)"] = round(sum(parts), 2)
            row["净增 (㎡)"] = round(row["疑似新增 (㎡)"] - row["疑似拆除 (㎡)"], 2)
            rows.append(row)
        st.dataframe(rows, hide_index=True)
        st.caption("相邻的同方向变化合为一个区域，这里保留全部像素。复核时另按面积过滤。")
        st.bar_chart(
            pd.DataFrame({k: {"误报": v["fp"] * 0.04, "漏检": v["fn"] * 0.04} for k, v in values.items()}).T,
            stack=False,
            y_label="平方米",
        )
    explain(
        Task("building-change", "建筑变化检测", "模型效果解读", "WHU-CD", f"WHU-{scene.number:03}"),
        "变化分析",
        {"年份": "2012—2016", "随机森林": forest.label, "变化像素指标": values, "每像素平方米": 0.04},
        lambda: [
            scene.old.image,
            scene.new.image,
            *[direction(scene.new.image, masks[k], scene.history) for k in selection],
        ],
    )
    with st.expander("查看六个样区的合并成绩与逐区对比"):
        dst = ROOT / f"comparison-{key or 'paris'}.json"
        data = json.loads(dst.read_bytes()) if dst.is_file() else None
        if data and (
            data.get("forest") != forest.label
            or (forest.path and data.get("forest_sha256") != digest(forest.path))
            or data["scenes"].get(str(scene.number)) != metrics
        ):
            data = None
        if st.button("重新评估六个样区" if data else "评估六个样区"):
            from scripts.compare_changes import compare

            with st.spinner("正在逐区计算，请保持页面打开"):
                compare(key)
            data = json.loads(dst.read_bytes())
        if data:
            metrics_table(data["pooled"])
            st.dataframe(
                [
                    {"样区": f"WHU-{int(n):03}", **{m: percent(v["f1"]) for m, v in row.items()}}
                    for n, row in data["scenes"].items()
                ],
                hide_index=True,
                width="stretch",
            )
            st.download_button("下载六区评估 JSON", dst.read_bytes(), dst.name, "application/json")
        st.caption(
            "逐区表展示变化 F1。合并分数先累加各区命中、误报、漏检像素。六区按变化类型选取，不能代表整个官方测试集。"
        )
    with st.expander("识别过程与数据来源"):
        from .change_process import render_process

        render_process(scene, forest)
        st.write(
            "随机森林和 FasterSeg 分别识别两期影像，只在一期被认作建筑的像素记为变化。BIT 同时读取两期影像，按变化概率 ≥ 50% 判断。"
        )
        st.write(
            "三者都不使用标注做预测。官方变化标注用于对照和评分，2016 年建筑标注用于展示和检查地图更新质量。复核和最小面积筛选不改变模型成绩。"
        )
        st.write(
            "每幅图由四块 512 像素测试瓦片拼接。采用 2016 年标注网格 NZTM2000，双期影像原点相差约 5 厘米。视角、配准和屋顶边缘差异都可能造成假变化。"
        )
        st.markdown(
            "[WHU-CD 数据说明](https://gpcv.whu.edu.cn/data/building_dataset.html)　·　[BIT 源码与权重](https://github.com/justchenhao/BIT_CD)"
        )


def crop(p, side):
    x, y, w, h = p.box
    span = min(side, max(200, int(max(w, h) * 1.48)))
    x0 = max(0, min(side - span, x + (w - span) // 2))
    y0 = max(0, min(side - span, y + (h - span) // 2))
    return np.s_[y0 : y0 + span, x0 : x0 + span]


def review(scene, proposal, decisions, base, draft, path, method, model_mask):
    st.caption(
        "对照两年影像，检查预测是否准确。C 编号标识本批候选，按面积展示。仅通过的区域更新地图。复核决定自动保存。"
    )
    if draft.get("undo"):

        def undo_last():
            undo = draft["undo"]
            drafts.persist(path, dict(undo[-1], undo=undo[:-1]))

    patches = proposal.patches
    if not patches:
        st.info("没有达到最小面积的候选。可调低门槛或直接补绘。")
        editor(scene, base, proposal, draft, path, None, None, None, "")
        return
    by_id = {p.code: p for p in patches}
    pending = [p for p in patches if p.code not in decisions]
    st.caption(
        f"共 {len(patches)} 个区域 · 待复核 {len(pending)} · 已通过 {list(decisions.values()).count(KEEP)} · 已驳回 {list(decisions.values()).count(REJECT)}。仅通过的区域写入更新图。"
    )

    st.progress((len(patches) - len(pending) - list(decisions.values()).count(drafts.HOLD)) / len(patches))

    def label(code):
        item = by_id[code]
        op = draft["edits"].get(code, {}).get("operation", "")
        return f"{code}　{op}{item.kind}　{item.area:,.2f} m²　·　{decisions.get(code,PENDING)}"

    token = proposal.signature
    widget = f"patch-{token}"
    category = st.radio(
        "筛选候选", ["全部", PENDING, KEEP, REJECT, drafts.HOLD, ADD, "疑似拆除"], horizontal=True
    )
    visible = [q.code for q in patches if category in ("全部", q.kind, decisions.get(q.code, PENDING))]
    if not visible:
        st.info("没有符合此条件的候选，请选择其他筛选项。")
        visible = list(by_id)
    if st.session_state.get(widget) not in visible:
        st.session_state[widget] = visible[0]
    selection = st.selectbox("选择变化区域（按面积排序）", visible, format_func=label, key=widget)
    p = by_id[selection]
    box = crop(p, len(scene.history))
    focus = proposal.regions[box] == p.number

    def images(q):
        area = crop(q, len(scene.history))
        mask = proposal.regions[area] == q.number
        return [
            paint(scene.old.image[area], (scene.history[area], BLUE)),
            scene.new.image[area],
            paint(scene.new.image[area], (mask, GREEN if q.kind == ADD else RED)),
        ]

    note = st.text_input(
        "复核意见", key="opinion-" + token + selection, placeholder="例如右侧停车场被误圈，已修正"
    )
    inline_review(scene, base, proposal, draft, path, p, box, note, model_mask)

    def decide(status):
        revised = drafts.update(base, draft, selection, "撤回" if status == PENDING else status, note=note)
        save(path, draft, revised)
        if status != PENDING:
            st.session_state[widget] = next(
                (q.code for q in patches if q.code not in revised["decisions"]), selection
            )

    left, right, undo = st.columns(3)
    for col, status, caption in [
        (left, KEEP, "通过并继续"),
        (right, REJECT, "驳回并继续"),
        (undo, PENDING, "撤回复核"),
    ]:
        col.button(
            caption,
            key=f"{status}-{token}",
            on_click=decide,
            args=(status,),
            width="stretch",
            type="primary" if status == KEEP else "secondary",
            disabled=status == PENDING and selection not in decisions,
        )
    skip, rollback = st.columns(2)
    skip.button("暂缓并继续", on_click=decide, args=(drafts.HOLD,), width="stretch")
    if draft.get("undo"):
        rollback.button("撤销上次操作（含轮廓）", on_click=undo_last, width="stretch")
    editor(scene, base, proposal, draft, path, p, box, focus, note)
    aid(scene, proposal, method, p, images)
    with st.expander("复核操作记录"):
        st.write(
            f"候选唯一编号　{token}-{selection}　·　暂缓 {list(decisions.values()).count(drafts.HOLD)} 处"
        )
        st.dataframe(draft["events"], hide_index=True)
    with st.expander("全区定位与候选清单"):
        view = direction(scene.new.image, proposal.regions > 0, scene.history)
        x, y, w, h = p.box
        cv2.rectangle(view, (x, y), (x + w, y + h), GOLD, 5)
        image, table = st.columns(2)
        image.image(view, caption="黄色框为当前区域", width="stretch")
        table.dataframe(
            [
                {"编号": q.code, "类型": q.kind, "面积 (m²)": q.area, "状态": decisions.get(q.code, PENDING)}
                for q in patches
            ],
            hide_index=True,
            width="stretch",
        )


def maps(scene, proposal, decisions, method, forest_label, threshold, metrics, draft, path, weights):
    updated = proposal.apply(decisions) > 0
    before = scores(counts(scene.history, scene.reference))["iou"]
    after = scores(counts(updated, scene.reference))["iou"]
    left, middle, right = st.columns(3)
    left.metric("通过的变化区域", f"{list(decisions.values()).count(KEEP)} / {len(proposal.patches)}")
    middle.metric("建筑净增面积", f"{(int(updated.sum())-int(scene.history.sum()))*.04:+,.1f} m²")
    right.metric(
        "更新图建筑 IoU",
        percent(after),
        None if before is None or after is None else f"{100*(after-before):+.2f} 个百分点",
    )
    layers = [
        ("2012 · 历史建筑", paint(scene.old.image, (scene.history, BLUE))),
        ("通过的增删 · 绿增红减", direction(scene.new.image, updated ^ scene.history, scene.history)),
        ("2016 · 更新后建筑", paint(scene.new.image, (updated, BLUE))),
        ("2016 · 官方建筑标注", paint(scene.new.image, (scene.reference, BLUE))),
    ]
    gallery(layers)
    remaining = len(proposal.patches) - sum(v in (KEEP, REJECT) for v in decisions.values())
    if before is not None and after is not None:
        st.write(
            f"对照 2016 年官方建筑轮廓，更新后重合度从 {before:.2%} 变为 {after:.2%}，变化 {(after-before)*100:+.2f} 个百分点。还有 {remaining} 处未定。"
        )
    st.caption(
        f"更新前建筑 IoU 为 {percent(before)}。两次都和 2016 年参考建筑比较。待复核和驳回区域保留历史状态，地图仅覆盖本样区。"
    )
    if st.checkbox("打开双期地图卷帘对照"):
        from .change_viewer import viewer

        html = viewer(scene, updated)
        st.iframe(html, height=610)
        st.download_button("下载离线卷帘对照", html, f"WHU-{scene.number}-viewer.html", "text/html")
    from .map_quality import assess

    quality = assess(proposal, decisions)
    with st.expander("地图质量检查", expanded=True):
        if quality["面积核算一致"]:
            st.success("增删面积与更新前后面积核算一致。")
        else:
            st.error("面积核算不一致，请检查更新结果。")
        st.write(f"新增 {quality['新增平方米']:,.2f} m² · 移除 {quality['移除平方米']:,.2f} m² · 待处理 {quality['待处理区域']} 处")
        st.caption("以下提醒用于辅助复核。空洞、边缘和小面积区域需要结合原图判断。")
        st.dataframe(quality["候选检查"], hide_index=True)
    files = export(scene, proposal, decisions, method, forest_label, threshold, metrics)
    report = json.loads(files["report.json"])
    report["weights"] = weights
    report["edits"] = draft["edits"]
    report["events"] = draft["events"]
    from .map_updates import encode

    files["report.json"] = encode(report)
    save_col, download, single = st.columns(3)
    if save_col.button("保存为新版本", type="primary", width="stretch", disabled=not decisions):
        saved = save_version(files)
        st.success(f"已保存 {saved.name}，历史底图未改动。")
    download.download_button(
        "下载地图与增量 ZIP",
        archive(files),
        f"WHU-{scene.number}-{method}.zip",
        "application/zip",
        width="stretch",
    )
    single.download_button(
        "下载更新图 GeoJSON",
        files["updated.geojson"],
        f"WHU-{scene.number}-2016.geojson",
        "application/geo+json",
        width="stretch",
    )
    st.caption(
        "压缩包包含历史图、更新图、已通过的增删、完整复核记录、评估报告和带投影的建筑 GeoTIFF。GeoJSON 使用 WGS84。"
    )
    from .deliverables import stats, attributes, package

    with st.expander("建筑属性与更新统计", expanded=True):
        st.dataframe(stats(files), hide_index=True)
        st.caption("统计地图要素和增量块，邻接建筑可能相连。部分拆除沿用历史编号，多面按一个要素统计。")
        features = attributes(files, "updated")
        if features:
            ids = [f["id"] for f in features]
            chosen_id = st.selectbox("按建筑编号定位", ids)
            obj = features[ids.index(chosen_id)]
            values = proposal.apply(decisions)
            value = int(chosen_id.split("-")[-1][1:]) + (
                int(proposal.history.max()) if "-N" in chosen_id else 0
            )
            a, b = st.columns([1, 1.3])
            a.image(
                paint(scene.new.image, (values == value, GOLD)), caption="黄色为所选建筑要素", width="stretch"
            )
            b.write(f"{chosen_id} · {obj['status']} · {obj['area_m2']:,.2f} ㎡")
            b.dataframe(features, hide_index=True)
        if st.button("生成 GIS 与表格成果包"):
            with st.spinner("正在生成四个图层及属性表"):
                st.download_button(
                    "下载 GeoPackage、Shapefile、Excel 和 CSV",
                    package(files),
                    f"WHU-{scene.number}-GIS.zip",
                    "application/zip",
                    on_click="ignore",
                )
    explain(
        Task("building-change", "地图更新", "地图质量分析", "WHU-CD", f"WHU-{scene.number:03}"),
        "地图质量",
        {"来源": method, "复核": decisions, "更新前IoU": before, "更新后IoU": after},
    )
    history = versions(scene.number)
    if history:
        st.markdown("#### 本样区保存的版本")
        chosen = st.selectbox("版本时间（UTC）", history, format_func=lambda p: p.name)
        report = json.loads((chosen / "report.json").read_bytes())
        blob = (chosen / "map.zip").read_bytes()
        st.write(
            f"{report['method']} · 最小面积 {report['minimum_m2']} m² · 通过 {report['counts'][KEEP]} 个区域 · 建筑 IoU {percent(report['updated_on_2016']['iou'])}"
        )
        st.download_button("下载此版本", blob, chosen.name + ".zip", "application/zip")
        if report["signature"] == proposal.signature:

            def restore():
                save(
                    path,
                    draft,
                    dict(
                        decisions=report["decisions"],
                        edits=report.get("edits", {}),
                        events=report.get("events", []),
                    ),
                )

            st.button("用此版本恢复当前复核决定", on_click=restore)
        else:
            st.caption("切换到与此版本相同的模型、面积和候选集后可以恢复决定。")
        with st.expander("比较保存版本与当前草稿"):
            if len(history) > 1:
                other = st.selectbox(
                    "对照版本",
                    [None] + [v for v in history if v != chosen],
                    format_func=lambda v: v.name if v else "当前草稿",
                )
            else:
                other = None
            candidate = updated
            if other:
                with ZipFile(other / "map.zip") as old, MemoryFile(
                    old.read("updated.tif")
                ) as mem, mem.open() as src:
                    candidate = src.read(1) > 0
            with ZipFile(BytesIO(blob)) as z, MemoryFile(z.read("updated.tif")) as mem, mem.open() as src:
                source = src.read(1) > 0
                gallery(
                    [
                        ("选定版本", paint(scene.new.image, (source, BLUE))),
                        ("两者差异", direction(scene.new.image, source ^ candidate, source)),
                        ("对照版本", paint(scene.new.image, (candidate, BLUE))),
                    ]
                )
                st.write(
                    f"从选定版本到对照版本，新增 {(candidate&~source).sum()*.04:,.2f} ㎡，移除 {(source&~candidate).sum()*.04:,.2f} ㎡。"
                )


def render_change_case():
    try:
        options = forests()
        left, right = st.columns([1, 1.4])
        number = left.selectbox(
            "WHU-CD · 新西兰基督城", SCENES, format_func=lambda n: f"WHU-{n:03}　·　2012 → 2016"
        )
        key = right.selectbox("随机森林对照版本", list(options), format_func=lambda k: options[k].label)
        forest = options[key]
        mode = st.segmented_control(
            "工作区",
            ["模型对比", "变化复核", "地图更新与导出", "纠错反馈", "双期数据接入"],
            format_func=lambda k: {
                "模型对比": "建筑变化检测",
                "变化复核": "人工复核与修正",
                "地图更新与导出": "地图更新与成果",
                "纠错反馈": "纠错反馈",
                "双期数据接入": "双期数据接入",
            }[k],
            default="模型对比",
            label_visibility="collapsed",
        )
        if mode == "双期数据接入":
            from .paired_ui import panel
            panel()
            return
        scene = load_scene(number)
        progress = st.empty()
        masks = predictions(
            scene.old, scene.new, forest, lambda name: progress.info(f"正在计算 {name} 的变化范围…")
        )
        progress.empty()
        metrics = {m: scores(counts(mask, scene.change)) for m, mask in masks.items()}
        from .change_lab_ui import extras, feedback

        extra, weights = extras(scene, masks)
        if not mode or mode == "模型对比":
            comparison(scene, masks, metrics, key, forest, extra, weights)
            return
        a, b = st.columns(2)
        last_method, last_area = st.session_state.get("whu-settings", (METHODS[1], 12))
        if "whu-method" not in st.session_state:
            st.session_state["whu-method"] = last_method
            st.session_state["whu-area"] = last_area
        masks.update(extra)
        metrics.update({k: scores(counts(v, scene.change)) for k, v in extra.items()})
        if st.session_state["whu-method"] not in masks:
            st.session_state["whu-method"] = METHODS[1]
        method = a.selectbox("变化来源", list(masks), key="whu-method")
        threshold = b.number_input("最小变化面积 (m²)", 1, 10000, key="whu-area")
        st.session_state["whu-settings"] = (method, threshold)
        model_key = key if method == RF or method in extra else ""
        if method == "加权投票":
            model_key = f"{key}-{weights}"
        proposal = propose(scene.history, masks[method], threshold, 0.04, (number, method, model_key))
        path = ROOT / "drafts" / (proposal.signature + ".json")
        draft = drafts.read(path)
        base = proposal
        proposal = drafts.materialize(base, draft)
        decisions = draft["decisions"]
        if mode == "纠错反馈":
            feedback(scene, proposal, decisions, method)
        elif mode == "变化复核":
            review(scene, proposal, decisions, base, draft, path, method, masks[method])
        else:
            maps(scene, proposal, decisions, method, forest.label, threshold, metrics, draft, path, weights)
    except (ImportError, OSError, ValueError, RuntimeError, BadZipFile) as error:
        st.error(f"当前案例无法完整运行。{error}")
        st.code(
            "python -m pip install -r requirements-change.txt\npython -m scripts.whu\npython -m scripts.oem\npython -m scripts.fasterseg",
            language="bash",
        )
