"""系统配置与案例内按需解读。"""

import hashlib
import json
import os
from dataclasses import replace
import streamlit as st
from . import llm
from .llm import Task


def settings():
    cfg = llm.config()
    st.subheader("百度千帆")
    st.caption("服务端固定使用千帆国内站  " + llm.URL + "。请使用本机可信环境，保存后再测试。")
    with st.form("provider", clear_on_submit=False):
        cfg["enabled"] = st.toggle("启用千帆", cfg["enabled"])
        a, b = st.columns(2)
        cfg["text"] = a.text_input("文本模型 ID", cfg["text"]).strip()
        cfg["vision"] = b.text_input("视觉模型 ID（可选）", cfg["vision"]).strip()
        a, b, c, d = st.columns(4)
        cfg["timeout"] = a.number_input("超时（秒）", 5, 300, cfg["timeout"])
        cfg["limit"] = b.number_input("最大输出 Token", 32, 65536, cfg["limit"])
        cfg["temperature"] = c.slider("Temperature", 0.01, 1.0, cfg["temperature"])
        cfg["retries"] = d.number_input("失败重试次数", 0, 2, cfg["retries"], help="超时重试可能产生额外费用")
        cfg["cache"] = st.checkbox("复用当前会话中相同问题的回答", cfg["cache"])
        cfg["images"] = st.checkbox("允许选择影像发送至千帆，每次仍需在案例中勾选", cfg["images"])
        if st.form_submit_button("保存模型配置", type="primary"):
            llm.save("config", cfg)
            st.success("模型配置已保存")
    st.markdown("#### API Key")
    if os.getenv("QIANFAN_API_KEY"):
        st.info("当前优先使用环境变量 QIANFAN_API_KEY。")
    with st.form("secret", clear_on_submit=True):
        token = st.text_input("仅存入本机系统凭据库，换机后重新填写", type="password", autocomplete="off")
        if st.form_submit_button("保存密钥"):
            if not token.strip():
                st.warning("密钥不能为空")
            else:
                llm.credential(token.strip())
                st.success("密钥已保存")
    if st.checkbox("确认清除本机凭据库中的千帆密钥") and st.button("清除密钥"):
        llm.credential("")
        st.success("已清除")
    st.caption("测试会发送一条简短请求，可能产生费用。视觉模型测试仅检查文本连通性。")
    a, b = st.columns(2)
    for col, name in [(a, "文本"), (b, "视觉")]:
        if col.button("测试" + name + "模型"):
            _, row = llm.ask(
                Task("system", "模型配置", "连接测试"),
                *llm.messages("系统测试", {}, "请回复正常"),
                vision=name == "视觉",
            )
            st.success(f"{row['model']} 已连接，用时 {row['elapsed']} 秒")
    if st.button("恢复模型参数默认值"):
        llm.save(
            "config",
            {
                **cfg,
                **{
                    k: v
                    for k, v in llm.DEFAULTS.items()
                    if k not in ("prices", "daily", "monthly", "per_task", "warning")
                },
            },
        )
        st.rerun()


def prompts():
    role = st.selectbox("业务模板", list(llm.PROMPTS))
    versions = llm.history(role) + [("初始", llm.PROMPTS[role])]
    stamp, value = st.selectbox("读取版本", versions, format_func=lambda v: v[0], key="prompt:" + role)
    body = st.text_area("提示词", value, height=150, key=role + stamp)
    a, b, c = st.columns(3)
    if a.button("保存为新版本", disabled=not body.strip()):
        llm.save(role, body.strip())
        st.rerun()
    if b.button("恢复默认模板"):
        llm.save(role, llm.PROMPTS[role])
        st.rerun()
    if c.button("用示例数据测试（会调用千帆）"):
        ans, _ = llm.ask(
            Task("system", "模板管理", "提示词测试", obj=role),
            role + " · 草稿",
            [
                {"role": "system", "content": body},
                {"role": "user", "content": "虚拟示例，查准率 80%，召回率 70%，请简短解读。"},
            ],
        )
        st.text(ans)


def admin():
    options = {"settings": ("大模型配置", settings), "prompts": ("提示词管理", prompts)}
    from .usage_ui import pages

    options.update(pages())
    selected = st.query_params.get("admin")
    selected = selected if selected in options else "settings"
    if not st.session_state.get("admin-entry") == selected:
        st.session_state["admin-entry"] = selected
        st.session_state["admin-mode"] = selected
    mode = st.segmented_control(
        "系统管理",
        list(options),
        format_func=lambda k: options[k][0],
        key="admin-mode",
        label_visibility="collapsed",
    )
    try:
        options[mode or selected][1]()
    except ValueError as exc:
        st.error(str(exc))


def explain(task, role, context, images=None):
    cfg = llm.config()
    if not cfg["enabled"]:
        st.caption("大模型解读未启用 · [配置百度千帆](?admin=settings)")
        return
    from .annotation_lab import _image_url

    key = hashlib.sha256((repr(task) + str(context)).encode()).hexdigest()[:20]
    with st.expander("千帆智能解读 · " + task.kind):
        chat = st.session_state.setdefault("dialog:" + key, [])
        for m in chat:
            st.text(("问　" if m["role"] == "user" else "答　") + m["content"])
        question = st.text_input(
            "向千帆提问", key="ask:" + key, placeholder="留空生成当前结果解读，也可以继续追问"
        )
        photos = []
        if images and cfg["images"] and cfg["vision"] and st.checkbox("同时发送下方影像", key="send:" + key):
            photos = list(images())
            st.image(photos, width=165)
        q = question.strip() or "解释当前结果和局限，按优先顺序给出建议。"
        prompt, msgs = llm.messages(role, context, q, chat, [_image_url(p) for p in photos])
        st.caption(
            f"发送至 {cfg['vision' if photos else 'text']} · {len(photos)} 张影像 · 最近 {min(3,len(chat)//2)} 轮对话。请勿输入密钥或敏感信息。"
        )
        if st.checkbox("预览将发送的文本", key="preview:" + key):
            st.json([m if isinstance(m["content"], str) else m["content"][0] for m in msgs])
        a, b, c = st.columns(3)
        send = a.button("发送并解读", key="go:" + key)
        refresh = b.button("重新生成", key="retry:" + key)
        if c.button("清空对话", key="clear:" + key):
            chat.clear()
            st.session_state.pop("last:" + key, None)
            st.rerun()
        if send or refresh:
            try:
                origin = replace(task, kind=task.kind + " · 追问") if question.strip() else task
                with st.spinner("千帆正在分析"):
                    answer, row = llm.ask(
                        origin,
                        prompt,
                        msgs,
                        cache=st.session_state.setdefault("llm-cache", {}),
                        refresh=refresh,
                    )
                chat.extend([{"role": "user", "content": q}, {"role": "assistant", "content": answer}])
                st.session_state["last:" + key] = row
                st.text(answer)
            except ValueError as e:
                st.warning(str(e))
        row = st.session_state.get("last:" + key)
        if row:
            st.caption(
                f"{row['status']} · 输入 {row['input'] if row['input'] is not None else '未知'} · 输出 {row['output'] if row['output'] is not None else '未知'} Token · {row['elapsed']} 秒 · [本次明细](?admin=calls&task={row['task']}) · [案例用量](?admin=usage&owner={task.case})"
            )
