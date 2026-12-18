"""系统配置与案例内按需解读。"""

import hashlib
from inspect import signature
import os
from dataclasses import replace
import streamlit as st
from . import llm
from .llm import Task


def _invalidate():
    st.session_state.pop("connection-proof", None)
    st.session_state.pop("connection-draft", None)


def _reset_editor(message):
    _invalidate()
    st.session_state["connection-version"] = st.session_state.get("connection-version", 0) + 1
    st.session_state["connection-notice"] = message
    st.rerun()


def settings():
    current = llm.config()
    cfg = dict(current, prices=dict(current["prices"]))
    if notice := st.session_state.pop("connection-notice", None):
        st.success(notice)
    prefix = f"connection-{st.session_state.get('connection-version', 0)}-"
    provider = st.selectbox(
        "模型提供方",
        list(llm.PROVIDERS),
        index=list(llm.PROVIDERS).index(current["provider"]),
        key=prefix + "provider",
        on_change=_invalidate,
    )
    cfg["provider"] = provider
    same_provider = current["provider"] == provider
    url = current["url"] if same_provider else llm.PROVIDERS[provider]
    a, b = st.columns([3, 2])
    cfg["url"] = a.text_input(
        "请求 URL",
        url,
        key=prefix + provider + "-url",
        on_change=_invalidate,
        placeholder="https://example.com/v1/chat/completions",
        help="填写完整的 Chat Completions 接口地址。远程使用 HTTPS，密钥请单独填写。",
    ).strip()
    same = same_provider and current["url"] == cfg["url"]
    env = provider == llm.DEFAULT_PROVIDER and cfg["url"] == llm.URL and bool(os.getenv("QIANFAN_API_KEY"))
    target = hashlib.sha256(repr((provider, cfg["url"])).encode()).hexdigest()
    entered = b.text_input(
        "API Key",
        type="password",
        # Tab 可能先进入密码可见性按钮，兼容支持即时提交的新版本。
        **({"live": True} if "live" in signature(st.text_input).parameters else {}),
        autocomplete="off",
        key=prefix + target + "-key",
        placeholder=(
            "使用 QIANFAN_API_KEY"
            if env
            else "留空沿用当前密钥" if same and current["text"] else "输入该地址对应的密钥"
        ),
        disabled=env,
        on_change=_invalidate,
        help="保存时写入本机系统凭据库，不会在页面回显已保存的密钥。",
    ).strip()
    a, b = st.columns(2)
    for col, field, label in [(a, "text", "文本模型 ID"), (b, "vision", "视觉模型 ID（可选）")]:
        cfg[field] = col.text_input(
            label,
            current[field] if same_provider else "",
            key=prefix + provider + field,
            placeholder="填写提供方给出的模型 ID" if field == "text" else "仅使用文本时可留空",
            on_change=_invalidate,
        ).strip()

    with st.expander("高级设置", expanded=bool(current["text"] and not current["enabled"])):
        cfg["enabled"] = st.toggle(
            "保存后启用大模型解读",
            current["enabled"] or not current["text"],
            key=prefix + "enable",
            on_change=_invalidate,
        )
        a, b, c, d = st.columns(4)
        cfg["timeout"] = a.number_input("超时（秒）", 5, 300, cfg["timeout"], on_change=_invalidate)
        cfg["limit"] = b.number_input("最大输出 Token", 32, 65536, cfg["limit"], on_change=_invalidate)
        cfg["temperature"] = c.slider("Temperature", 0.01, 1.0, cfg["temperature"], on_change=_invalidate)
        cfg["retries"] = d.number_input(
            "失败重试次数", 0, 2, cfg["retries"], on_change=_invalidate, help="超时重试可能产生额外费用"
        )
        cfg["cache"] = st.checkbox("复用当前会话中相同问题的回答", cfg["cache"], on_change=_invalidate)
        cfg["images"] = st.checkbox(
            "允许发送案例影像，每次仍需在案例中勾选",
            current["images"] if same else False,
            key=prefix + target + "-images",
            on_change=_invalidate,
        )

    if any(cfg[k] for k in ("daily", "monthly", "per_task")) and cfg["url"]:
        try:
            llm.destination(cfg)
        except ValueError:
            pass
        else:
            for model in dict.fromkeys(filter(None, [cfg["text"], cfg["vision"]])):
                price_key = llm.price_key(cfg, model)
                if price_key not in cfg["prices"]:
                    st.caption(f"已启用预算。请填写 {model} 的单价（元 / 百万 Token），免费填 0。")
                    prices = [
                        col.number_input(
                            label,
                            min_value=0.0,
                            value=None,
                            format="%.6f",
                            key=prefix + price_key + label,
                            on_change=_invalidate,
                        )
                        for col, label in zip(st.columns(3), ("输入", "输出", "前缀缓存输入"))
                    ]
                    if None not in prices:
                        cfg["prices"][price_key] = prices

    st.caption(
        (
            "将分别测试文本和视觉模型，视觉测试只发送一张纯色图。"
            if cfg["vision"]
            else "测试会发送一条简短文本。"
        )
        + "可能产生费用。测试通过后再保存，当前配置在保存前保持不变。"
    )
    a, b = st.columns(2)
    draft = llm.fingerprint(cfg, entered)
    if st.session_state.get("connection-draft") != draft:
        _invalidate()
        st.session_state["connection-draft"] = draft
    if a.button("测试连接", width="stretch"):
        st.session_state.pop("connection-proof", None)
        try:
            with st.spinner("正在调用所填模型…"):
                st.session_state["connection-proof"] = llm.test_connection(cfg, entered)
        except ValueError as exc:
            st.error(str(exc))
    proof = st.session_state.get("connection-proof")
    if b.button("保存配置", type="primary", disabled=not proof, width="stretch"):
        try:
            llm.save_verified(cfg, entered, proof[0])
        except ValueError:
            _invalidate()
            raise
        _reset_editor(
            "配置已保存，已启用大模型解读。" if cfg["enabled"] else "配置已保存，大模型解读已暂停。"
        )
    if proof:
        st.success("连接测试通过 · " + proof[1] + "。点击「保存配置」提交。")

    if current["text"]:
        with st.expander("管理已保存的配置"):
            st.text(
                f"{current['provider']} · {current['text']} · "
                + ("已启用" if current["enabled"] else "已暂停")
            )
            st.text(current["url"])
            if current["enabled"] and st.button("暂停大模型解读"):
                llm.save("config", dict(current, enabled=False))
                _reset_editor("大模型解读已暂停。")
            if st.checkbox("确认清除上述地址的本机密钥（不影响环境变量）") and st.button("清除密钥"):
                llm.credential("", account=llm.account_for(current))
                llm.save("config", dict(current, enabled=False))
                _reset_editor("已清除本机密钥并暂停解读。")
            if st.button("恢复模型参数默认值", help="暂停解读，保留单价、预算和凭据库中的密钥。"):
                llm.save(
                    "config",
                    {
                        **llm.DEFAULTS,
                        **{k: current[k] for k in ("prices", "daily", "monthly", "per_task", "warning")},
                    },
                )
                _reset_editor("已恢复默认值并暂停解读。")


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
    if c.button("用示例数据测试（会调用当前模型）"):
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
        st.caption("大模型解读未启用 · [配置大模型](?admin=settings)")
        return
    from .annotation_lab import _image_url

    key = hashlib.sha256(
        (repr((task, llm.destination(cfg), cfg["text"], cfg["vision"])) + str(context)).encode()
    ).hexdigest()[:20]
    with st.expander(cfg["provider"] + " · 智能解读 · " + task.kind):
        chat = st.session_state.setdefault("dialog:" + key, [])
        for m in chat:
            st.text(("问　" if m["role"] == "user" else "答　") + m["content"])
        question = st.text_input(
            "向模型提问", key="ask:" + key, placeholder="留空生成当前结果解读，也可以继续追问"
        )
        photos = []
        if images and cfg["images"] and cfg["vision"] and st.checkbox("同时发送下方影像", key="send:" + key):
            photos = list(images())
            st.image(photos, width=165)
        q = question.strip() or "解释当前结果和局限，按优先顺序给出建议。"
        prompt, msgs = llm.messages(role, context, q, chat, [_image_url(p) for p in photos])
        st.caption(
            f"发送至 {cfg['url']} · {cfg['vision' if photos else 'text']} · {len(photos)} 张影像 · 最近 {min(3,len(chat)//2)} 轮对话。请勿输入密钥或敏感信息。"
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
                with st.spinner("模型正在分析"):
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
