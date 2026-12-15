from __future__ import annotations

import streamlit as st

from case_core.case_registry import get_case, list_cases


st.set_page_config(
    page_title="案例集 · GeoAI 实验平台",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.html(
    """
    <style>
    :root { --ink: #17212b; --muted: #657383; --line: #dde5ea; --blue: #116466; --sand: #f3f0e8; }
    [data-testid="stHeader"] { display: none; }
    .block-container { padding-top: 1.15rem; max-width: 1320px; }
    .hero { padding: 2.4rem 2.6rem; border-radius: 24px; background: linear-gradient(120deg,#102f34 0%,#116466 55%,#f0b56a 160%); color: white; margin-bottom: 1.5rem; }
    .hero h1 { font-size: 3.2rem; letter-spacing: -0.04em; margin: 0 0 .6rem; }
    .hero p { color: #d9eeee; font-size: 1.08rem; max-width: 700px; margin: 0; }
    .eyebrow { text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 700; color: #f0b56a; }
    .case-card { border: 1px solid var(--line); border-radius: 18px; padding: 1.2rem; background: #fff; min-height: 190px; }
    .case-card h3 { margin: .3rem 0 .5rem; color: var(--ink); }
    .case-card p { color: var(--muted); line-height: 1.55; }
    .tag { display: inline-block; padding: .22rem .55rem; border-radius: 999px; background: #e3f2ef; color: #116466; font-size: .72rem; margin-right: .3rem; }
    .case-top { display: flex; flex-wrap: wrap; align-items: baseline; gap: .25rem .55rem;
                padding: .15rem 0 .5rem; border-bottom: 1px solid var(--line); font-size: .875rem; }
    .case-top a, .case-top a:visited { color: var(--blue); font-weight: 600; text-decoration: none; }
    .case-top a:hover, .case-top a:focus-visible { text-decoration: underline; }
    .case-top .case-title { margin: 0; padding: 0; font-size: 1.15rem; font-weight: 700; line-height: 1.35; }
    .case-top .case-location, .case-top .case-divider { color: var(--muted); }
    </style>
    """,
)


def render_portal() -> None:
    st.markdown(
        '<section class="hero"><div class="eyebrow">CASE COLLECTIONS / GEOAI</div>'
        '<h1>把技术原理，变成可体验的案例。</h1>'
        '<p>一个面向 AI、GIS 与测绘业务的案例门户。从遥感影像出发，体验像素计算、地物分类、建筑物提取与 GIS 渲染。</p></section>',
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
            if st.button("进入案例", key=f"open-{case.case_id}", width="stretch"):
                st.query_params["case"] = case.case_id
                st.rerun()

    st.divider()
    st.subheader("GeoAI 工作台")
    st.markdown(
        """
        选择遥感数据集，对照随机森林与 FasterSeg 的识别效果，并在同一张影像上查看像素、标注和建筑轮廓。
        """
    )


def main() -> None:
    selected = st.query_params.get("case", "")
    if selected == "geoai":
        if st.query_params.get("view") == "training":
            from case_core.forest_training_ui import render_forest_training

            render_forest_training()
        else:
            from case_core.geoai_demo import render_geoai_case

            render_geoai_case(get_case("geoai"))
    else:
        st.html(
            '<nav class="case-top" aria-label="顶部导航">'
            '<a href="./" target="_self" aria-current="page">案例集</a>'
            '<span class="case-divider" aria-hidden="true">/</span>'
            '<a href="?case=geoai" target="_self">GeoAI 工作台</a></nav>'
        )
        render_portal()


if __name__ == "__main__":
    main()
