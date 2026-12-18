from pathlib import Path
from uuid import uuid4
import streamlit as st
from .annotation_lab import _image_url
from .map_updates import ADD, DROP
from .review_drafts import update, persist, geometry
from .llm_ui import explain, Task
from . import llm
from .review_inline import board_data, revised_geometry

_editor = st.components.v2.component(
    "whu_outline",
    html="""<canvas></canvas><div><button id="undo">撤销</button><button id="redo">重做</button><button id="clear">清空重画</button><button id="apply">确认轮廓并通过</button><output></output></div>""",
    css="""canvas{display:block;width:100%;max-width:740px;cursor:crosshair;touch-action:none;border-radius:10px}
button{color:inherit;background:transparent;border:1px solid #8baaaa;border-radius:6px;padding:8px 14px;margin:6px 6px 2px 0}
#apply{color:white;background:#116966}button{cursor:pointer}""",
    js=Path(__file__).with_name("change_editor.js").read_text(),
)


_inline_board = st.components.v2.component(
    "whu_inline_review",
    html="""
<div id="review-root">
  <div class="tools">
    <select id="tool" aria-label="三图编辑工具">
      <option value="browse">浏览／平移</option><option value="fill">填补选中孔洞</option>
      <option value="paint">画笔补漏</option><option value="erase">橡皮擦</option>
      <option value="vertices">移动／增删顶点</option>
      <option value="straighten">局部边线拉直</option><option value="square">边线直角化</option>
    </select>
    <button id="one" disabled>预览填补此孔</button><button id="all">预览全部填孔</button><button id="undo" disabled>撤销</button><button id="redo" disabled>重做</button>
    <label>笔刷 <input id="brush" type="range" min="1" max="36" value="6" aria-label="笔刷半径"></label>
  </div>
  <div class="tools">
    <label><input id="outline" type="checkbox" checked>边界</label>
    <label><input id="reference" type="checkbox">核对官方参考</label>
    <label>叠加 <input id="opacity" type="range" aria-label="叠加透明度" min="0" max="100" value="55"></label>
    <button id="minus" aria-label="缩小">−</button><span id="zoom">1×</span><button id="plus" aria-label="放大">＋</button>
    <button id="extent">全区</button><button id="reset">定位候选</button><button id="full">全屏</button>
  </div>
  <div class="grid">
    <figure><figcaption>2012 · 历史建筑</figcaption><canvas width="640" height="640" aria-label="历史建筑影像"></canvas></figure>
    <figure><figcaption>2016 · 最新影像</figcaption><canvas width="640" height="640" aria-label="最新影像"></canvas></figure>
    <figure><figcaption id="current-title">当前候选</figcaption><canvas width="640" height="640" aria-label="候选编辑画布"></canvas></figure>
  </div>
  <p id="position">正在加载影像…</p>
  <div class="tools position-tools">
    <label>行 <input id="row" type="number" min="0" max="1023" value="0" aria-label="定位行"></label>
    <label>列 <input id="col" type="number" min="0" max="1023" value="0" aria-label="定位列"></label>
    <button id="locate">定位像素</button>
  </div>
  <p id="summary"></p><p id="notice" role="status"></p>
  <button id="apply" disabled>确认轮廓并通过</button>
</div>
""",
    css=Path(__file__).with_name("review_board.css").read_text(),
    js=Path(__file__).with_name("review_board.js").read_text(),
)


def inline_review(scene, base, proposal, draft, path, patch, box, note, model_mask):
    token = f"{base.signature}-{patch.code}-{len(draft['events'])}"
    payload = st.session_state.get("review-inline-payload")
    if payload is None or payload[0] != token:
        payload = token, board_data(scene, base, proposal, patch, box, model_mask)
        st.session_state["review-inline-payload"] = payload
    result = _inline_board(key="review-inline-" + token, data=payload[1], on_commit_change=lambda: None)
    if not result.commit:
        return
    try:
        submitted = result.commit
        if not isinstance(submitted, dict) or not isinstance(submitted.get("ops"), list):
            raise ValueError("修改记录格式不正确")
        geometry = revised_geometry(proposal, patch, submitted.get("runs"))
        revised = update(base, draft, patch.code, "三图修正", note=note,
                         edit_geometry=geometry, operations=submitted["ops"])
        save(path, draft, revised)
        st.session_state.pop("review-inline-payload", None)
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))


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
