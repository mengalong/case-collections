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
    models = list(dict.fromkeys(filter(None, [cfg["text"], cfg["vision"], *cfg["prices"]])))
    if models:
        name = st.selectbox("模型", models)
        with st.form("price:" + name):
            price = cfg["prices"].get(name, [0.0, 0.0, 0.0])
            values = [
                a.number_input(t, min_value=0.0, value=float(n), format="%.6f")
                for a, t, n in zip(st.columns(3), ("输入", "输出", "前缀缓存输入"), price)
            ]
            st.caption("不区分缓存价格时填相同输入价。零代表免费。")
            if st.form_submit_button("保存单价"):
                cfg["prices"][name] = values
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
        [b, c, d, *st.columns(5)],
        ["case_id", "module", "kind", "dataset", "scene", "model", "status", "task"],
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


def dashboard(detail=False):
    df = frame()
    st.subheader("调用明细" if detail else "用量与成本分析")
    if st.button("刷新记录"):
        st.rerun()
    if not detail:
        budget_status(df, llm.config())
    if df.empty:
        st.info("还没有调用记录。完成一次千帆连接测试或案例解读后，这里会按发起案例与任务自动统计。")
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
                col.metric(k, fmt(vals[k], u), diff, delta_color="off")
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
        a, b = st.columns([1.5, 1])
        a.bar_chart(series[["输入", "输出"]], stack=True, height=210, color=["#106965", "#f0b354"])
        b.line_chart(series[["预估费用（元）"]], height=210)
        by = st.radio("分组层级", ["案例", "功能模块", "任务类型", "任务实例", "模型"], horizontal=True)
        keys = ["case_id", "module", "kind", "task"]
        keys = (
            ["model"] if by == "模型" else keys[: ["案例", "功能模块", "任务类型", "任务实例"].index(by) + 1]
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
            grouped.index = grouped[[NAMES[k] for k in keys]].agg(" / ".join, axis=1)
            st.bar_chart(
                grouped[["输入", "输出"]].head(12),
                horizontal=True,
                stack=True,
                height=max(140, min(len(grouped), 12) * 44),
            )
        st.caption("点击上方筛选框可逐级查看。选择任务实例或使用下方链接检查每次尝试。")
        tid = st.selectbox("查看指定任务的请求", df.task.unique().tolist())
        st.markdown(f"[打开该任务的调用明细](?admin=calls&task={tid})")
    export(df)


def pages():
    return {
        "usage": ("用量与成本", dashboard),
        "calls": ("调用明细", lambda: dashboard(True)),
        "budget": ("预算与单价", billing),
    }
