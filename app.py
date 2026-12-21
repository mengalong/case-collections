from __future__ import annotations

import base64
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode

import streamlit as st
from PIL import Image

from case_core.case_registry import CaseDefinition, get_case, list_cases
from case_core.oem_data import DATA_DIR, VALIDATION_TILES, tile_files

SITE_NAME = "AI工作实验台"
TRAINING_TITLE = "算法优化实验室"


def case_url(case: CaseDefinition, **params: str) -> str:
    return "?" + escape(urlencode({"case": case.case_id, **params}))


def render_header(case: CaseDefinition | None, training: bool) -> None:
    titles = [SITE_NAME]
    admin = "admin" in st.query_params
    if admin:
        titles.append("系统管理")
    elif case:
        titles.append(case.name)
    if training:
        titles.append(TRAINING_TITLE)
    st.set_page_config(
        page_title=" · ".join(reversed(titles)),
        page_icon=":material/apps:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.html(Path(__file__).with_name("navigation.css"))

    brand = f'<span class="lab-mark" aria-hidden="true"></span>{SITE_NAME}'
    manage = '<a class="lab-action" href="?admin=settings" target="_self">系统管理</a>'
    if case is None:
        title = (
            f'<a class="lab-brand" href="./" target="_self">{brand}</a> / 系统管理'
            if admin
            else f'<h1 class="lab-brand">{brand}</h1>'
        )
        st.html(
            f'<header class="lab-bar"><div style="display:flex;align-items:center;gap:14px">{title}</div>{"" if admin else manage}</header>'
        )
        return

    # Only ancestors are links in the breadcrumb. Page actions sit outside it.
    parents = [f'<a class="lab-brand" href="./" target="_self">{brand}</a>']
    action = ""
    if training:
        parents.append(f'<a href="{case_url(case)}" target="_self">{escape(case.name)}</a>')
    elif case.case_id == "geoai":
        action = (
            f'<a class="lab-action" href="{case_url(case, view="training")}" target="_self">'
            f'{TRAINING_TITLE}<span aria-hidden="true">→</span></a>'
        )
    crumbs = "".join(f"<li>{parent}</li>" for parent in parents)
    st.html(
        '<header class="lab-bar"><nav aria-label="面包屑导航"><ol>'
        f'{crumbs}<li aria-current="page"><h1>{escape(titles[-1])}</h1></li>'
        f'</ol></nav><div style="display:flex;gap:8px">{action}{manage}</div></header>'
    )


@st.cache_data(show_spinner=False)
def preview_url(path: Path, modified: int) -> str:
    """Encode the local GeoTIFF for display in a browser."""
    with Image.open(path) as image:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def render_portal() -> None:
    cards = []
    for case in list_cases():
        preview = ""
        if case.case_id == "geoai":
            image, _ = tile_files(DATA_DIR, VALIDATION_TILES[0])
            if image.is_file():
                try:
                    src = preview_url(image, image.stat().st_mtime_ns)
                    preview = f'<img src="{src}" alt="巴黎遥感影像">'
                except OSError:
                    pass  # The entry remains usable while local samples are being prepared.
        elif case.case_id == "land-change":
        from case_core.land_ui import render_land

        render_land()
    elif case.case_id == "building-change":
            from case_core.whu import filename

            images = [filename(f"{year}_92") for year in (2012, 2016)]
            if all(p.is_file() for p in images):
                try:
                    pair = "".join(
                        f'<img src="{preview_url(p, p.stat().st_mtime_ns)}" alt="{year} 年基督城">'
                        for year, p in zip((2012, 2016), images)
                    )
                    preview = f'<span class="case-pair">{pair}</span>'
                except OSError:
                    pass
        cards.append(
            f'<a class="case-entry" href="{case_url(case)}" target="_self">'
            f"{preview}<div><h3>{escape(case.name)}</h3><p>{escape(case.description)}</p>"
            '<span class="case-open">进入案例 <span aria-hidden="true">→</span></span></div></a>'
        )
    st.html('<section class="case-catalog"><h2>案例目录</h2>' + "".join(cards) + "</section>")


def main() -> None:
    if "admin" in st.query_params:
        from case_core.llm_ui import admin

        render_header(None, None)
        admin()
        return
    selected = st.query_params.get("case", "")
    case = get_case(selected) if selected in {item.case_id for item in list_cases()} else None
    training = selected == "geoai" and st.query_params.get("view") == "training"
    render_header(case, training)
    if case is None:
        render_portal()
    elif case.case_id == "land-change":
        from case_core.land_ui import render_land

        render_land()
    elif case.case_id == "building-change":
        from case_core.change_ui import render_change_case

        render_change_case()
    elif training:
        from case_core.forest_training_ui import render_forest_training

        render_forest_training()
    else:
        from case_core.geoai_demo import render_geoai_case

        render_geoai_case()


if __name__ == "__main__":
    main()
