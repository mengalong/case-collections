from __future__ import annotations

import streamlit as st

from case_core.case_registry import get_case, list_cases
from case_core.geoai_demo import render_geoai_case


st.set_page_config(
    page_title="案例集 · GeoAI 实验平台",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --ink: #17212b; --muted: #657383; --line: #dde5ea; --blue: #116466; --sand: #f3f0e8; }
    .block-container { padding-top: 2.2rem; max-width: 1320px; }
    .hero { padding: 2.4rem 2.6rem; border-radius: 24px; background: linear-gradient(120deg,#102f34 0%,#116466 55%,#f0b56a 160%); color: white; margin-bottom: 1.5rem; }
    .hero h1 { font-size: 3.2rem; letter-spacing: -0.04em; margin: 0 0 .6rem; }
    .hero p { color: #d9eeee; font-size: 1.08rem; max-width: 700px; margin: 0; }
    .eyebrow { text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 700; color: #f0b56a; }
    .case-card { border: 1px solid var(--line); border-radius: 18px; padding: 1.2rem; background: #fff; min-height: 190px; }
    .case-card h3 { margin: .3rem 0 .5rem; color: var(--ink); }
    .case-card p { color: var(--muted); line-height: 1.55; }
    .tag { display: inline-block; padding: .22rem .55rem; border-radius: 999px; background: #e3f2ef; color: #116466; font-size: .72rem; margin-right: .3rem; }
    [data-testid="stSidebar"] { background: #f8faf9; }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_portal() -> None:
    st.markdown(
        '<section class="hero"><div class="eyebrow">CASE COLLECTIONS / GEOAI</div>'
        '<h1>把技术原理，变成可体验的案例。</h1>'
        '<p>一个面向 AI、GIS 与测绘业务的案例门户。先从一张真实感遥感场景开始，逐步走完像素计算、地物分类、建筑物提取与 GIS 渲染。</p></section>',
        unsafe_allow_html=True,
    )

    st.subheader("案例目录")
    cols = st.columns(3)
    for column, case in zip(cols, list_cases()):
        with column:
            st.markdown(
                f'<div class="case-card"><span class="tag">{case.stage}</span>'
                f'<h3>{case.icon} {case.name}</h3><p>{case.description}</p></div>',
                unsafe_allow_html=True,
            )
            if st.button("进入案例", key=f"open-{case.case_id}", use_container_width=True):
                st.query_params["case"] = case.case_id
                st.rerun()

    st.divider()
    st.subheader("平台路线")
    st.markdown(
        """
        **V1.0 技术原理演示**  通过 RGB 像素矩阵、灰度转换、Sobel 梯度和 Canny 风格阈值，理解影像如何变成可计算的特征。  
        **V2.0 AI 智能解译**  以可复现的演示模型完成多类别地物分类、建筑物掩膜提取、轮廓矢量化、面积统计与叠加渲染。  
        **后续版本**  接入真实 GeoTIFF、预训练分割模型、人工标注和跨案例工作流。
        """
    )


def main() -> None:
    selected = st.query_params.get("case", "")
    with st.sidebar:
        st.markdown("### 案例集")
        st.caption("面向 AI、GIS 与测绘业务的交互式技术案例")
        if st.button("⌂  案例门户", use_container_width=True):
            st.query_params.clear()
            st.rerun()
        st.divider()
        for case in list_cases():
            if st.button(f"{case.icon}  {case.name}", key=f"nav-{case.case_id}", use_container_width=True):
                st.query_params["case"] = case.case_id
                st.rerun()

    if selected == "geoai":
        render_geoai_case(get_case("geoai"))
    else:
        render_portal()


if __name__ == "__main__":
    main()
