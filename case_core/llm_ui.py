"""系统配置与案例内按需解读。"""

import hashlib
from inspect import signature
import os
import sqlite3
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
        connection_fields = ("provider", "url", "text", "vision")
        saved_connection = bool(
            current["text"] and not entered
            and all(current[k] == cfg[k] for k in connection_fields)
        )
        if saved_connection:
            with b.form(prefix + "output-limit-form", border=False, enter_to_submit=True):
                value = st.number_input(
                    "最大输出 Token", 32, 65536, cfg["limit"], key=prefix + "saved-output-limit",
                    help="回车或点击下方按钮，仅保存这项参数，不重新发起模型测试。",
                )
                if st.form_submit_button("保存输出上限", width="stretch"):
                    latest = llm.config()
                    if any(latest[k] != current[k] for k in connection_fields):
                        st.warning("已保存的模型配置发生了变化。刷新页面后再修改输出上限。")
                    else:
                        _invalidate()
                        try:
                            if latest["limit"] != value:
                                llm.save("config", dict(latest, limit=value))
                        except (OSError, sqlite3.Error):
                            st.error("未能保存输出上限，请稍后重试。")
                        else:
                            cfg["limit"] = value
                            st.success(f"已保存：{value:,} Token")
        else:
            cfg["limit"] = b.number_input(
                "最大输出 Token", 32, 65536, cfg["limit"], on_change=_invalidate,
                key=prefix + "draft-output-limit", help="更换模型或连接时，随连接配置一起测试并保存。",
            )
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


_DRAWER_CSS = """
<style>
.st-key-geoai_ai_button {
    position: fixed; right: 1.25rem; bottom: 1.25rem; width: auto !important; z-index: 999;
}
.st-key-geoai_ai_button button { box-shadow: 0 4px 16px #10192933; border-radius: 999px; }
:root { --geoai-dock-width: clamp(350px, 24vw, 460px); }
@media (min-width: 860px) {
    [data-testid="stMain"]:has(.st-key-geoai_ai_panel) {
        width: calc(100% - var(--geoai-dock-width));
        flex: 0 0 calc(100% - var(--geoai-dock-width));
        min-width: 0;
    }
}
.st-key-geoai_ai_panel {
    --ai-surface: color-mix(in srgb, var(--text-color, CanvasText) 2%, var(--background-color, Canvas));
    --ai-muted: color-mix(in srgb, var(--text-color, CanvasText) 65%, transparent);
    --ai-line: color-mix(in srgb, var(--text-color, CanvasText) 13%, transparent);
    --ai-soft: color-mix(in srgb, #7589b7 10%, var(--ai-surface));
    position: fixed;
    top: 0;
    right: 0;
    bottom: 0;
    width: var(--geoai-dock-width) !important;
    height: 100dvh;
    box-sizing: border-box;
    padding: .65rem .85rem max(.7rem, env(safe-area-inset-bottom));
    min-height: 0;
    overflow: hidden;
    background: var(--ai-surface);
    border-inline-start: 1px solid var(--ai-line);
    z-index: 999;
    gap: .55rem;
}
.st-key-geoai_ai_header [data-testid="stHorizontalBlock"] {
    display: grid; grid-template-columns: minmax(0, 1fr) repeat(3, 32px);
    gap: .25rem; align-items: center;
}
.st-key-geoai_ai_header [data-testid="stColumn"] { width: auto !important; min-width: 0; }
.st-key-geoai_ai_header { flex: 0 0 auto; border-bottom: 1px solid var(--ai-line); padding-bottom: .35rem; }
.st-key-geoai_ai_header [data-testid="stMarkdownContainer"] p {
    margin: 0; font-size: 1.03rem; font-weight: 650; letter-spacing: .01em;
}
.st-key-geoai_ai_header button {
    min-height: 34px; padding: 2px 6px; border: 0; background: transparent; border-radius: 10px;
}
.st-key-geoai_ai_header button:hover { background: var(--ai-soft); }
.st-key-geoai_ai_header [data-testid="stMarkdownContainer"] strong::before {
    content: "✦"; color: #647ab0; padding-right: .42rem;
}
.st-key-geoai_ai_header [data-testid="stPopoverButton"] [data-testid="stIconMaterial"] { display: none; }
.st-key-geoai_ai_header button:focus-visible { outline: 2px solid #718cc6; }
.st-key-geoai_ai_header button p { white-space: nowrap; font-size: .82rem; }
.st-key-geoai_ai_header [data-testid="stButton"] button [data-testid="stMarkdownContainer"] {
    position: absolute; clip-path: inset(50%); width: 1px; height: 1px; overflow: hidden;
}
.st-key-geoai_ai_header [data-testid="stButton"] button { width: 32px; }
.st-key-geoai_ai_panel > :has(> .st-key-geoai_ai_thread) {
    flex: 1 1 0; min-height: 0; overflow: hidden;
}
.st-key-geoai_ai_panel > :has(> .st-key-geoai_ai_follow) { display: none !important; }
.st-key-geoai_ai_thread {
    min-height: 0;
    height: 100% !important;
    overflow-y: auto;
    overscroll-behavior: contain;
    scrollbar-width: thin;
    gap: .55rem;
}
.st-key-geoai_ai_thread [data-testid="stChatMessage"] {
    padding: .5rem .65rem; border-radius: 15px; gap: .45rem; max-width: 100%; overflow-wrap: anywhere;
}
.st-key-geoai_ai_thread [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    width: fit-content; max-width: 92%; margin-left: auto; background: var(--ai-soft);
}
.st-key-geoai_ai_thread [data-testid="stChatMessageAvatarUser"] { display: none; }
.st-key-geoai_ai_thread [data-testid="stChatMessageContent"] { min-width: 0; overflow-x: auto; }
.ai-intro { padding: .85rem .1rem .3rem; }
.ai-intro strong { font-size: 1.16rem; font-weight: 650; }
.ai-intro p { margin: .25rem 0 0; font-size: .85rem; color: var(--ai-muted); }
.st-key-geoai_ai_thread button {
    width: auto; min-height: 32px; border-radius: 20px; padding: 0 .75rem; border-color: var(--ai-line);
}
.st-key-geoai_ai_thread button p { font-size: .82rem; }
.st-key-geoai_ai_thread [data-testid="stAlert"] { border-radius: 12px; }
.st-key-geoai_ai_thread [data-testid="stAlertContentText"] p { font-size: .85rem; }
.st-key-geoai_ai_follow { display: none !important; }
.st-key-geoai_ai_composer {
    flex: 0 0 auto; border-top: 1px solid var(--ai-line); padding-top: .55rem; gap: .42rem;
}
.st-key-geoai_ai_composer .ai-context {
    display: block; width: fit-content; max-width: 100%; white-space: nowrap; overflow: hidden;
    text-overflow: ellipsis; background: var(--ai-soft); color: var(--ai-muted);
    border-radius: 20px; padding: .22rem .55rem; font-size: .72rem;
}
.st-key-geoai_ai_composer [data-testid="stChatInput"] {
    border-radius: 18px; padding: .12rem .25rem; background: var(--ai-soft);
}
.st-key-geoai_ai_composer [data-testid="stChatInput"] textarea { font-size: .92rem; }
.st-key-geoai_ai_composer [data-testid="stChatInput"] [data-baseweb="textarea"]:focus-within {
    border-color: #718cc6 !important;
}
@media (max-width: 859px) {
    .st-key-geoai_ai_panel { width: min(420px, 100vw) !important; box-shadow: -8px 0 24px #15223820; }
}
@media (max-width: 480px) {
    .st-key-geoai_ai_panel { width: 100vw !important; padding-inline: .75rem; }
}
</style>
"""
_DEFAULT_QUESTION = "解释当前结果和局限，按优先顺序给出建议。"
_FOLLOW_CHAT = st.components.v2.component(
    "geoai_follow_chat",
    html="<span></span>",
    js="""export default function ({parentElement, data}) {
        const panel = parentElement.ownerDocument.querySelector('.st-key-geoai_ai_panel');
        const thread = panel?.querySelector('.st-key-geoai_ai_thread');
        if (!thread || thread.dataset.aiTurn === data.turn) return;
        thread.dataset.aiTurn = data.turn;
        const frame = requestAnimationFrame(() => { thread.scrollTop = thread.scrollHeight; });
        return () => cancelAnimationFrame(frame);
    }""",
)



def explain(task, role, context, images=None):
    """Render a case-aware assistant; open/close never sends requests."""
    cfg = llm.config()
    dock = "ai-open:" + str((task.case, task.module))
    st.html(_DRAWER_CSS)
    if not st.session_state.get(dock):
        with st.container(key="geoai_ai_button"):
            st.button("AI 解读", key=dock + ":open", type="primary",
                      on_click=lambda: st.session_state.__setitem__(dock, True))
        return

    with st.container(key="geoai_ai_panel"):
        # Header controls live outside the scrollable transcript.
        with st.container(key="geoai_ai_header"):
            title, more, fresh, close = st.columns([6, 1, 1, 1], gap="small", vertical_alignment="center")
            title.markdown("**AI 解读**")
            close.button("关闭", icon=":material/close:", key=dock + ":close", help="收起 AI 解读",
                         on_click=lambda: st.session_state.__setitem__(dock, False))
        if not cfg["enabled"]:
            st.info("AI 解读尚未启用。[前往连接设置](?admin=settings)")
            return
        try:
            target = llm.destination(cfg)
        except ValueError as exc:
            st.warning(str(exc))
            st.markdown("[前往连接设置](?admin=settings)")
            return
        key = hashlib.sha256(
            (repr((task, target, cfg["text"], cfg["vision"])) + str(context)).encode()
        ).hexdigest()[:20]
        outgoing_context = {
            "页面": task.module,
            **({"数据集": task.dataset} if task.dataset else {}),
            **({"样区": task.scene} if task.scene else {}),
            **({"对象": task.obj} if task.obj else {}),
            "页面数据": context,
        }
        chat = st.session_state.setdefault("dialog:" + key, [])
        pending_key = "ai-pending:" + key
        pending = st.session_state.get(pending_key)
        photo_key = "send:" + key
        if st.session_state.pop("ai-reset-photo:" + key, False):
            st.session_state.pop(photo_key, None)
        use_photos = False
        if fresh.button("新对话", icon=":material/edit_square:", help="开始新对话",
                        key="clear:" + key, disabled=not (chat or pending)):
            chat.clear()
            st.session_state.pop("last:" + key, None)
            st.session_state.pop(pending_key, None)
            st.session_state["ai-reset-photo:" + key] = True
            st.rerun()
        with more.popover("⋯", help="对话选项与发送范围"):
            st.markdown("**对话选项**")
            with st.expander("发送范围与连接详情"):
                st.write("只在发送时提交页面指标、问题和最近三轮文字。请勿输入密钥或敏感信息。")
                st.text(f"{cfg['provider']} · {cfg['text']}")
                st.text(cfg["url"])
                if st.checkbox("预览将发送的上下文", key="preview:" + key):
                    st.json(outgoing_context, expanded=False)
                if row := st.session_state.get("last:" + key):
                    st.caption(f"{row['status']} · {row['elapsed']} 秒 · [本次明细](?admin=calls&task={row['task']}) · [案例用量](?admin=usage&owner={task.case})")
            if images and cfg["images"] and cfg["vision"]:
                use_photos = st.checkbox("本次同时发送案例影像", key=photo_key)
                if use_photos:
                    st.caption(f"视觉模型：{cfg['vision']}。发送后会取消勾选。")

        explain_click, retry, output_limit = False, False, None
        with st.container(key="geoai_ai_thread"):
            if not chat and not pending:
                st.html('<div class="ai-intro"><strong>想了解当前页面的什么？</strong>'
                        '<p>可以解释检测结果、对比模型，也可以直接提问。</p></div>')
                explain_click = st.button("解读当前结果", key="go:" + key)
            for message in chat:
                with st.chat_message(message["role"]):
                    if message["role"] == "user":
                        st.text(message["content"])
                    else:
                        st.markdown(message["content"], unsafe_allow_html=False)
            if pending:
                with st.chat_message("user"):
                    st.text(pending["q"])
                st.warning(pending["error"])
                cap = llm.recovery_limit(cfg["limit"]) if pending.get("status") == "输出达上限" else None
                if cap:
                    if st.button(f"提高本次输出上限至 {cap:,} Token 并重试", key="retry-with-budget:" + key,
                                 help="仅影响本次重试，用量和费用可能增加。"):
                        output_limit, retry = cap, True
                else:
                    retry = st.button("重试", key="retry:" + key)

        if chat or pending:
            turn = hashlib.sha256(repr((key, len(chat), pending)).encode()).hexdigest()[:16]
            with st.container(key="geoai_ai_follow"):
                _FOLLOW_CHAT(key="follow-chat-" + key, data={"turn": turn})

        from html import escape
        scope = " · ".join(filter(None, (task.scene, task.obj, task.module)))
        share = "本次附图" if use_photos else "仅文字"
        with st.container(key="geoai_ai_composer"):
            st.html(f'<span class="ai-context" title="{escape(scope, quote=True)}">'
                    f'{escape(scope)} · {share}</span>')
            question = st.chat_input("输入问题，按回车发送", key="ask:" + key, max_chars=4000)
        if not (explain_click or retry or question and question.strip()):
            return
        q = pending["q"] if retry else (question.strip() if question else _DEFAULT_QUESTION)
        if retry and pending["photos"] and not use_photos:
            # Retry a visual request as text only if the user explicitly sends a new question.
            st.warning("上次请求使用了影像。若要重试，请重新勾选发送影像；也可以输入新问题，只发送文字。")
            return
        use_photos = use_photos and (not retry or pending["photos"])
        st.session_state["ai-reset-photo:" + key] = True
        try:
            photos = []
            if use_photos:
                from .annotation_lab import _image_url
                photos = [_image_url(photo) for photo in images()]
            prompt, msgs = llm.messages(role, outgoing_context, q, chat, photos)
            origin = replace(task, kind=task.kind + " · 追问") if q != _DEFAULT_QUESTION else task
            with st.spinner("AI 正在分析…"):
                answer, row = llm.ask(
                    origin, prompt, msgs, cache=st.session_state.setdefault("llm-cache", {}),
                    refresh=retry, output_limit=output_limit,
                )
        except ValueError as exc:
            st.session_state[pending_key] = dict(q=q, error=str(exc), photos=use_photos, status=getattr(exc, "status", None))
        else:
            chat.extend([{"role": "user", "content": q}, {"role": "assistant", "content": answer}])
            st.session_state["last:" + key] = row
            st.session_state.pop(pending_key, None)
        st.rerun()
