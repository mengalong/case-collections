from pathlib import Path
from uuid import uuid4
import streamlit as st
from .annotation_lab import _image_url
from .map_updates import ADD, DROP
from .review_drafts import update, persist, geometry
from .llm_ui import explain, Task
from . import llm

_editor = st.components.v2.component(
    "whu_outline",
    html="""<canvas></canvas><div><button id="undo">撤销</button><button id="redo">重做</button><button id="clear">清空重画</button><button id="apply">确认轮廓并通过</button><output></output></div>""",
    css="""canvas{display:block;width:100%;max-width:740px;cursor:crosshair;touch-action:none;border-radius:10px}
button{color:inherit;background:transparent;border:1px solid #8baaaa;border-radius:6px;padding:8px 14px;margin:6px 6px 2px 0}
#apply{color:white;background:#116966}button{cursor:pointer}""",
    js=Path(__file__).with_name("change_editor.js").read_text(),
)


def save(path, draft, new):
    new["undo"] = [*draft.get("undo", [])[-9:], {k: draft[k] for k in ("decisions", "edits", "events")}]
    persist(path, new)


def editor(scene, base, proposal, draft, path, p, box, focus, note):
    with st.expander("编辑轮廓、拆分合并或全区补绘", expanded=p is None):
        actions = ["修正", "规则化", "拆分", "合并", "补绘"] if p else ["补绘"]
        action = st.radio("编辑方式", actions, horizontal=True, key=f"action-{base.signature}")
        token = f"{base.signature}-{p.code if p else 'new'}-{action}-{len(draft['events'])}"

        def commit(**kwargs):
            try:
                new = update(base, draft, p.code if p else None, action, note=note, **kwargs)
                save(path, draft, new)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        if action == "合并":
            opts = [q.code for q in proposal.patches if q != p and q.kind == p.kind]
            if not opts:
                st.info("没有其他同方向候选")
                return
            b = st.selectbox("合并到当前候选的编号", opts)
            if st.button("合并并通过"):
                commit(other=b)
            return
        if action == "规则化":
            st.caption("用最小外接旋转矩形替换当前候选，适用于规则屋顶。")
            if st.button("矩形化并通过"):
                commit()
            return
        manual = action == "补绘"
        kind = st.radio("补绘方向", [ADD, DROP], horizontal=True) if manual else p.kind
        if manual:
            box = (slice(0, len(scene.history)),) * 2
        st.caption(
            "切线从一侧外部画到另一侧外部。"
            if action == "拆分"
            else "拖动顶点，点边插入，Shift＋单击删除。确认后仅保留符合增删方向的像素，面积以栅格化结果为准。"
        )
        if action == "修正":
            st.caption("初始顶点按 1.5 像素简化，编辑仅保留外环。复杂轮廓请核查后再通过。")
        points = []
        if action == "修正":
            g = geometry(focus).simplify(1.5)
            if g.geom_type != "Polygon" or len(g.interiors):
                st.warning("多块或含孔区域请重新绘制单轮廓，或保留原图。")
            else:
                points = list(g.exterior.coords)[:-1]
        key = "edit-" + token + kind
        img = scene.new.image if kind == ADD else scene.old.image
        result = _editor(
            key=key,
            data=dict(size=len(img[box]), photo=_image_url(img[box]), points=points, line=action == "拆分"),
            on_shape_change=lambda: None,
        )
        if result.shape:
            commit(points=[(x + box[1].start, y + box[0].start) for x, y in result.shape], kind=kind)


def aid(scene, proposal, method, p, images):
    code = f"WHU-{scene.number:03d}"
    explain(
        Task("building-change", "人工复核", "单区域辅助复核", "WHU-CD", code, p.code),
        "变化复核",
        dict(来源=method, 编号=p.code, 方向=p.kind, 面积=p.area, 影像顺序="2012底图、2016原图、预测叠加"),
        lambda: images(p),
    )
    cfg = llm.config()
    if not (cfg["enabled"] and cfg["vision"] and cfg["images"]):
        return
    with st.expander("批量视觉辅助复核"):
        lookup = {q.code: q for q in proposal.patches}
        ids = st.multiselect("选择区域", list(lookup))
        st.caption(
            f"向 {cfg['provider']}（{cfg['url']}）发送 {3*len(ids)} 张局部图，最多 {len(ids)*(1+cfg['retries'])} 次请求。只生成建议，不会应用到地图。"
        )
        if ids:
            historical = [
                r["cost"]
                for r in llm.records()
                if r["provider"] == cfg["provider"]
                and r["model"] == cfg["vision"]
                and r["images"] == 3
                and r["status"] == "成功"
                and r["cost"] is not None
            ]
            st.write(
                f"参考同模型三图请求均价，本批预计 ¥{len(ids)*sum(historical)/len(historical):.5f}，不含重试。"
                if historical
                else "暂无已计价的同模型三图请求，无法预估。"
            )
        if ids and st.checkbox("预览待发送影像"):
            for i in ids:
                st.image(images(lookup[i]), width=150, caption=[i + " 历史", i + " 最新", i + " 预测"])
        if ids and st.button("确认发送所选影像"):
            tid = uuid4().hex
            for i in ids:
                q = lookup[i]
                try:
                    msg = llm.messages(
                        "变化复核",
                        dict(来源=method, 方向=q.kind, 面积=q.area),
                        "依次为历史、最新、预测。请简短复核。",
                        images=[_image_url(v) for v in images(q)],
                    )
                    text, _ = llm.ask(
                        Task("building-change", "人工复核", "批量辅助复核", "WHU-CD", code, i), *msg, tid=tid
                    )
                    st.session_state["batch:" + proposal.signature + i] = text
                except ValueError as e:
                    st.warning(str(e))
                    break
            st.markdown(f"[本批请求明细](?admin=calls&task={tid})")
        for i in ids:
            if answer := st.session_state.get("batch:" + proposal.signature + i):
                st.text(i + "　" + answer)
