"""用量按发起案例聚合，分开计算任务、请求与会话缓存。"""

from datetime import date, timedelta
from io import BytesIO
import pandas as pd
import streamlit as st
from . import llm

NAMES = {
    "case_id": "案例",
    "module": "功能模块",
    "kind": "任务类型",
    "task": "任务编号",
    "model": "模型",
    "provider": "服务商",
    "status": "状态",
    "elapsed": "秒",
    "input": "输入",
    "output": "输出",
    "total": "总 Token",
    "cached": "前缀缓存",
    "reasoning": "推理",
    "cost": "预估费用（元）",
    "dataset": "数据集",
    "scene": "样区",
    "object_id": "业务对象",
    "id": "调用编号",
    "created": "北京时间",
    "attempt": "尝试次数",
    "images": "影像数",
    "executor": "执行模块",
    "prompt": "模板版本",
    "request_id": "平台请求号",
    "price": "价格快照",
    "usage": "平台用量",
}


def summary(df):
    remote = df[df.status != "本地缓存"]

    def total(k):
        return df[k].sum(min_count=1)

    return {
        "任务数": df.task.nunique(),
        "请求数": len(remote),
        "本地复用": len(df) - len(remote),
        "输入": total("input"),
        "输出": total("output"),
        "总 Token": total("total"),
        "预估费用（元）": total("cost"),
        "用量未知": int(remote[["input", "output", "total"]].isna().any(axis=1).sum()),
        "未计价": int(remote.cost.isna().sum()),
        "成功率 (%)": round((remote.status == "成功").mean() * 100, 1),
        "平均秒数": remote.elapsed.mean(),
        "单次均价": remote.cost.mean(),
    }


def group(df, keys):
    rows = []
    for name, g in df.groupby(keys, dropna=False, sort=False):
        rows.append(dict(zip(keys, name if isinstance(name, tuple) else (name,))) | summary(g))
    result = pd.DataFrame(rows).sort_values("总 Token", ascending=False)
    if "case_id" in keys:
        result["case_id"] = result.case_id.map(llm.CASES)
    return result.rename(columns=NAMES)


def frame():
    data = pd.DataFrame(llm.records(), columns=list(NAMES))
    for k in ("input", "output", "total", "cost", "elapsed", "cached", "reasoning"):
        data[k] = pd.to_numeric(data[k], errors="coerce")
    return data


def export(df):
    rows = df.copy()
    rows.case_id = rows.case_id.map(llm.CASES)
    rows = rows.rename(columns=NAMES).map(
        lambda s: "'" + s if isinstance(s, str) and s.lstrip().startswith(("=", "+", "-", "@")) else s
    )
    dest = BytesIO()
    rows.to_excel(dest, index=False, engine="openpyxl")
    a, b = st.columns(2)
    a.download_button("导出当前明细 CSV", rows.to_csv(index=False).encode("utf-8-sig"), "usage.csv")
    b.download_button("导出当前明细 Excel", dest.getvalue(), "usage.xlsx")


def billing():
    cfg = llm.config()
    st.subheader("单价与预算")
    st.caption(
        "每百万 Token 人民币单价，以执行时的价格快照计算。未定价显示未知。实际账单受优惠、阶梯和图片计价影响。"
    )
    st.text(cfg["provider"] + " · " + cfg["url"])
    models = list(dict.fromkeys(filter(None, [cfg["text"], cfg["vision"]])))
    if models:
        name = st.selectbox("模型", models)
        price_id = llm.price_key(cfg, name)
        with st.form("price:" + price_id):
            price = cfg["prices"].get(price_id, [0.0, 0.0, 0.0])
            values = [
                a.number_input(t, min_value=0.0, value=float(n), format="%.6f")
                for a, t, n in zip(st.columns(3), ("输入", "输出", "前缀缓存输入"), price)
            ]
            st.caption("不区分缓存价格时填相同输入价。零代表免费。")
            if st.form_submit_button("保存单价"):
                cfg["prices"][price_id] = values
                llm.save("config", cfg)
                st.success("仅对之后的请求生效")
    else:
        st.info("先在大模型配置里保存模型 ID，再设置单价。")
    with st.form("budget"):
        for col, k, n in zip(
            st.columns(3), ["daily", "monthly", "per_task"], ["每日", "每月", "每个业务任务"]
        ):
            cfg[k] = col.number_input(n + "上限（元，0 不限）", 0.0, value=cfg[k], format="%.4f")
        cfg["warning"] = st.slider("提醒阈值（%）", 10, 100, cfg["warning"])
        if st.form_submit_button("保存预算"):
            llm.save("config", cfg)
            st.success("预算已保存")
    st.caption(
        "按北京时间，在每个请求前检查已知费用。单次请求、并发调用或平台未返回用量可能超过目标，无法代替平台硬限额。"
    )
    with st.expander("单价修改历史"):
        st.json({d: v["prices"] for d, v in llm.history("config") if v.get("prices")})
    budget_status(frame(), llm.config())


def budget_status(df, cfg):
    for k, prefix, label in [("daily", llm.now()[:10], "今天"), ("monthly", llm.now()[:7], "本月")]:
        if not cfg[k]:
            continue
        d = df[df.created.astype(str).str.startswith(prefix)]
        used = d.cost.sum()
        rate = used / cfg[k]
        st.progress(
            float(min(rate, 1)),
            text=f"{label}已知费用 ¥{used:.4f} / ¥{cfg[k]:.2f}　{rate:.1%}　未计价 {d.cost.isna().sum()} 条",
        )
        if rate * 100 >= cfg["warning"]:
            st.warning(f"{label}已达提醒阈值，达到预算后暂停新的云端请求。")


def filters(df, detail):
    today = date.fromisoformat(llm.now()[:10])
    a, b, c, d = st.columns(4)
    period = a.selectbox(
        "时间范围", ["今天", "近 7 天", "近 30 天", "本月", "全部", "自定义"], index=4 if detail else 1
    )
    start, end = {
        "今天": (today, today),
        "近 7 天": (today - timedelta(days=6), today),
        "近 30 天": (today - timedelta(days=29), today),
        "本月": (today.replace(day=1), today),
    }.get(period, (None, today))
    if period == "自定义":
        r = st.date_input("起止日期", (today - timedelta(days=6), today))
        if len(r) != 2:
            return df.iloc[:0], None
        start, end = r
    owner = st.query_params.get("owner")
    path = []
    for col, k in zip(
        [b, c, d, *st.columns(6)],
        ["case_id", "module", "kind", "dataset", "scene", "provider", "model", "status", "task"],
    ):
        opts = [""] + sorted(set(df[k].dropna()) - {""})
        default = owner if k == "case_id" else st.query_params.get("task") if k == "task" and detail else None
        val = col.selectbox(
            NAMES[k],
            opts,
            index=opts.index(default) if default in opts else 0,
            format_func=lambda v, k=k: (llm.CASES.get(v, v) if k == "case_id" else v) or "全部",
        )
        if val:
            df = df[df[k] == val]
            path.append(llm.CASES.get(val, val))
    st.caption("全部用量  /  " + "  /  ".join(path or ["所有案例与任务"]))
    if not start:
        return df, None
    dates = df.created.str[:10]
    prev = start - (end - start) - timedelta(days=1)
    return df[dates.between(str(start), str(end))], df[(dates >= str(prev)) & (dates < str(start))]


def fmt(x, unit=""):
    if pd.isna(x):
        return "—"
    if unit == "¥":
        return f"¥{x:,.5f}"
    return f"{x:,.2f}" + unit if unit else f"{int(x):,}"


def example_frame():
    """仅供页面预览，无任何数据库访问或网络调用。"""
    today = date.fromisoformat(llm.now()[:10])
    records = []
    for days in range(14):
        dt = today - timedelta(days=days)
        for k, (owner, module, kind, count) in enumerate(
            [
                ("geoai", "地物分类", "分类结果解读", 1),
                ("geoai", "算法优化实验室", "训练结果分析", 1),
                ("building-change", "人工复核", "批量辅助复核", 2 + days % 4),
                ("building-change", "建筑变化检测", "模型效果解读", 1),
            ]
        ):
            for j in range(count):
                i = 600 + (days * 239 + k * 817 + j * 233) % 3000
                o = 200 + (days * 49 + j * 97 + k * 183) % 620
                task = f"DEMO-{days:02}-{k}"
                records.append(
                    dict(
                        case_id=owner,
                        module=module,
                        kind=kind,
                        task=task,
                        id=f"{task}-{j}",
                        created=f"{dt.isoformat()}T{9+k:02}:{10+j}:00.000000+08:00",
                        input=i,
                        output=o,
                        total=i + o,
                        status="成功",
                        cost=(i + 3 * o) / 1e6,
                        provider="示例",
                        model="示例视觉" if k == 2 else "示例文本",
                        dataset="WHU-CD" if k > 1 else "OpenEarthMap",
                        scene="WHU-092" if k > 1 else "paris_10",
                        object_id=f"C{j+1:03}" if k == 2 else "",
                        attempt=1,
                        elapsed=round((i + o) / 1500, 3),
                    )
                )
    return pd.DataFrame(records, columns=list(NAMES))


def dashboard(detail=False):
    a, b, c = st.columns([3, 1.2, 0.7], vertical_alignment="center")
    a.subheader("调用明细" if detail else "用量与成本分析")
    demo = b.toggle("预览示例数据", value=st.query_params.get("demo") == "1")
    if c.button("刷新记录"):
        st.rerun()
    df = example_frame() if demo else frame()
    if demo:
        st.warning("当前展示模拟调用，仅用于体验筛选和逐级查询，不计入账本或预算。")
    elif not detail:
        budget_status(df, llm.config())
    if df.empty:
        st.info("还没有调用记录。可打开右上角的「预览示例数据」，或在大模型配置中测试连接。")
        return
    df, previous = filters(df, detail)
    if df.empty:
        st.info("所选范围内没有记录。")
        return
    if detail:
        fields = [
            "created",
            "case_id",
            "module",
            "kind",
            "scene",
            "object_id",
            "provider",
            "model",
            "input",
            "output",
            "total",
            "cost",
            "status",
            "attempt",
            "elapsed",
            "task",
            "id",
        ]
        table = df[fields].copy()
        table.case_id = table.case_id.map(llm.CASES)
        event = st.dataframe(
            table.rename(columns=NAMES), hide_index=True, on_select="rerun", selection_mode="single-row"
        )
        if event.selection.rows:
            st.json(df.iloc[event.selection.rows[0]].rename(index=NAMES).to_json(force_ascii=False))
        st.caption("点选一行查看请求编号、任务归属、模板版本、单价快照和平台用量。")
    else:
        vals = summary(df)
        prev = summary(previous) if previous is not None and not previous.empty else {}
        for cols, titles, units in [
            (st.columns(4), ["输入", "输出", "总 Token", "请求数"], ["", "", "", ""]),
            (st.columns(4), ["预估费用（元）", "单次均价", "平均秒数", "成功率 (%)"], ["¥", "¥", "s", "%"]),
        ]:
            for col, k, u in zip(cols, titles, units):
                old = prev.get(k)
                diff = f"{vals[k]/old-1:+.1%}" if old and not pd.isna(old) and not pd.isna(vals[k]) else None
                col.metric(
                    k + " Token" if k in ("输入", "输出") else k,
                    fmt(vals[k], u),
                    diff,
                    delta_color="off",
                    border=True,
                )
        st.caption(
            f"环比上个等长周期 · 业务任务 {vals['任务数']} · 本地复用 {vals['本地复用']} · 用量不全 {vals['用量未知']} · 未计价 {vals['未计价']}。仅累加已知值。失败和重试逐笔记录，缓存不计入远程请求。"
        )
        unit = st.radio("趋势粒度", ["小时", "天", "周", "月"], horizontal=True, index=1)
        trend = df.assign(
            时间=pd.to_datetime(df.created, utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
            .dt.to_period({"小时": "h", "天": "D", "周": "W", "月": "M"}[unit])
            .dt.start_time
        )
        series = trend.groupby("时间")[["input", "output", "cost"]].sum(min_count=1).rename(columns=NAMES)
        series.index = series.index.strftime(
            {"小时": "%m-%d %H时", "天": "%Y-%m-%d", "周": "%Y-%m-%d", "月": "%Y-%m"}[unit]
        )
        a, b = st.columns([1.5, 1])
        a.markdown("**输入与输出 Token**")
        b.markdown("**预估费用（元）**")
        a.bar_chart(series[["输入", "输出"]], stack=True, height=210, color=["#106965", "#f0b354"])
        if series["预估费用（元）"].notna().any():
            b.line_chart(series[["预估费用（元）"]], height=210)
        else:
            b.caption("未返回完整计量或未设置单价，请在预算与单价中配置。")
        by = st.radio("分组层级", ["案例", "功能模块", "任务类型", "任务实例", "模型"], horizontal=True)
        keys = ["case_id", "module", "kind", "task"]
        keys = (
            ["provider", "model"]
            if by == "模型"
            else keys[: ["案例", "功能模块", "任务类型", "任务实例"].index(by) + 1]
        )
        grouped = group(df, keys)
        total = grouped["总 Token"].sum()
        if total:
            grouped["占比 (%)"] = (100 * grouped["总 Token"] / total).round(2)
        st.dataframe(
            grouped,
            hide_index=True,
            column_config={"预估费用（元）": st.column_config.NumberColumn(format="%.6f")},
        )
        if by != "任务实例":
            import altair as alt

            grouped["归属"] = grouped[[NAMES[k] for k in keys]].agg(" / ".join, axis=1)
            plot = grouped.head(12)
            if total:
                left, right = st.columns([2, 1])
                chart = (
                    alt.Chart(
                        plot.melt(
                            id_vars=["归属"], value_vars=["输入", "输出"], var_name="方向", value_name="用量"
                        )
                    )
                    .mark_bar()
                    .encode(
                        y=alt.Y("归属:N", sort="-x", axis=alt.Axis(labelLimit=320), title=None),
                        x=alt.X("用量:Q", title="Token"),
                        color=alt.Color("方向:N", scale=alt.Scale(range=["#116966", "#f0b354"])),
                        tooltip=["归属", "方向", "用量"],
                    )
                    .properties(height=max(136, len(plot) * 35))
                )
                left.altair_chart(chart, width="stretch")
                ring = (
                    alt.Chart(grouped)
                    .mark_arc(innerRadius=52, outerRadius=84)
                    .encode(
                        theta="总 Token:Q",
                        color=alt.Color("归属:N", legend=None, scale=alt.Scale(scheme="tableau10")),
                        tooltip=["归属", "总 Token", "占比 (%)"],
                    )
                    .properties(height=190)
                )
                right.altair_chart(ring, width="stretch")
        top = group(df, ["case_id", "module", "kind"]).iloc[0]
        if total:
            st.info(
                f"用量最高的任务为 {top['案例']} / {top['功能模块']} / {top['任务类型']}，占本次已知用量 {top['总 Token']/total:.1%}。"
            )
        if (df.attempt > 1).any():
            st.caption(f"有 {int((df.attempt>1).sum())} 次重试，建议检查超时和限流记录。")
        st.caption("点击上方筛选框可逐级查看。选择任务实例或使用下方链接检查每次尝试。")
        labels = {
            r.task: f"{llm.CASES[r.case_id]} / {r.module} / {r.kind} / {r.scene} · {r.task}"
            for r in df.itertuples()
        }
        tid = st.selectbox("查看指定任务的请求", list(labels), format_func=labels.get)
        if demo:
            tid = tid + "&demo=1"
        st.markdown(f"[打开该任务的调用明细](?admin=calls&task={tid})")
    if not demo:
        export(df)


def pages():
    return {
        "usage": ("用量与成本", dashboard),
        "calls": ("调用明细", lambda: dashboard(True)),
        "budget": ("预算与单价", billing),
    }
