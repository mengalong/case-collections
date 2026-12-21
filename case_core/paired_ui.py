"""本机双期影像接入、候选确认和成果下载。"""
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from .paired_rasters import load_pair
from .map_updates import propose, KEEP, REJECT
from .change_models import forests, infer, RF, FS, BIT, _load
from .paired_export import package
from .map_quality import assess


def panel():
    st.subheader("双期数据接入")
    st.caption("输入本机 GeoTIFF 路径。最新影像需使用米制投影。历史建筑栅格中非零值代表建筑。")
    old = st.text_input("历史 RGB 影像路径")
    new = st.text_input("最新 RGB 影像路径")
    buildings = st.text_input("历史建筑栅格路径")
    method = st.selectbox("检测模型", [RF, FS, BIT])
    threshold = st.number_input("最小变化面积（平方米）", min_value=1, value=12)
    if st.button("检查并检测", disabled=not all((old, new, buildings))):
        try:
            pair = load_pair(Path(old), Path(new), Path(buildings))
            with st.spinner("正在检测变化"):
                forest = next(iter(forests().values()))
                model = _load(method, forest.path if method == RF else None, "paired")
                mask = infer(method, model, pair.old, pair.new)
                proposal = propose(pair.history > 0, mask, threshold, pair.checks["单像素平方米"],
                                   (old, new, method, threshold))
            st.session_state["paired-result"] = (pair, proposal)
            st.session_state["paired-source"] = (old, new, buildings, method, threshold)
            st.session_state["paired-decisions"] = {}
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(str(exc))
    if "paired-result" not in st.session_state:
        return
    if st.session_state.get("paired-source") != (old, new, buildings, method, threshold):
        st.info("输入已变化，请重新检查并检测。")
        return
    pair, proposal = st.session_state["paired-result"]
    st.json(pair.checks)
    a, b = st.columns(2)
    a.image(pair.old.image, caption="对齐后的历史影像")
    overlay = pair.new.image.copy()
    selected = proposal.regions > 0
    overlay[selected] = (overlay[selected] * .5 + np.array([0, 220, 150]) * .5).astype("uint8")
    b.image(overlay, caption="最新影像与候选叠加")
    st.caption("核对固定建筑边缘。地理坐标对齐后仍可能有局部偏移。")
    patches = {p.code:p for p in proposal.patches}
    decisions = st.session_state["paired-decisions"]
    if patches:
        code = st.selectbox("选择候选", list(patches), format_func=lambda k: f"{k} · {patches[k].kind} · {patches[k].area:.2f} m²")
        p = patches[code]
        x,y,w,h = p.box
        crop = pair.new.image[y:y+h, x:x+w].copy()
        local = proposal.regions[y:y+h, x:x+w] == p.number
        crop[local] = (crop[local] * .5 + np.array([0, 220, 150]) * .5).astype("uint8")
        st.image(crop, caption=f"{code} · {p.kind} · {decisions.get(code, '待复核')}")
        left,right,reset = st.columns(3)
        if left.button("通过"):
            decisions[code] = KEEP
        if right.button("驳回"):
            decisions[code] = REJECT
        if reset.button("撤回"):
            decisions.pop(code, None)
    quality = assess(proposal, decisions, pair.checks["单像素平方米"])
    st.write(f"已复核 {len(decisions)} / {len(patches)} 处")
    st.download_button("下载确认后的地图", package(pair, proposal, decisions), "paired-map.zip", "application/zip")
