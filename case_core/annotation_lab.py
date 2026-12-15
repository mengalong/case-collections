from __future__ import annotations

import base64
import math
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from affine import Affine
from PIL import Image, ImageDraw
from rasterio.features import rasterize
from shapely.geometry import Polygon

from .segmentation import OEM_BUILDING, OEM_COLORS


MAX_VERTICES = 128
BUILDING_COLOR = OEM_COLORS[OEM_BUILDING]
_editor = st.components.v2.component(
    "geoai_polygon_editor",
    html="""
        <svg id="image" role="group" aria-label="建筑标注画布" tabindex="0">
          <image id="photo"></image>
          <polyline id="guide"></polyline>
          <g id="vertices"></g>
          <circle id="cursor" r="4" visibility="hidden"></circle>
        </svg>
        <div class="actions">
          <button type="button" id="finish" disabled>闭合并生成标签</button>
          <button type="button" id="undo" disabled>撤销上一点</button>
          <button type="button" id="clear" disabled>清空重画</button>
        </div>
        <p id="status" role="status"></p>
    """,
    css="""
        :host { font-family: var(--st-font); }
        #image { display: block; width: 100%; max-width: 720px; height: auto;
                 cursor: crosshair; border-radius: .55rem; background: #222; }
        #image:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 3px; }
        #guide { fill: none; stroke: #ffe486; stroke-width: 2; vector-effect: non-scaling-stroke; }
        #guide.closed { fill: #ffe48636; }
        #vertices circle, #cursor { fill: #ffe486; stroke: #24211e; stroke-width: 1.4; }
        .actions { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .75rem; }
        button { font: inherit; padding: .3rem .6rem; border: 1px solid currentColor;
                 border-radius: .45rem; color: var(--st-text-color); background: transparent; }
        button:enabled { cursor: pointer; }
        button:disabled { opacity: .4; }
        #finish:enabled { background: #176454; color: white; }
        #status { font-size: .85rem; margin: .4rem 0 0; }
    """,
    js=Path(__file__).with_name("polygon_editor.js").read_text(encoding="utf-8"),
)


def rasterize_building(vertices, image_shape, building=OEM_BUILDING):
    """将图像坐标中的建筑面烧写到与原图相同大小的类别网格。"""
    height, width = image_shape
    if not isinstance(vertices, list) or not 3 <= len(vertices) <= MAX_VERTICES:
        raise ValueError(f"轮廓需要 3–{MAX_VERTICES} 个顶点。")
    for pair in vertices:
        if not isinstance(pair, list) or len(pair) != 2 or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in pair
        ):
            raise ValueError("顶点坐标无效，请清空后重新点击。")
        x, y = pair
        if not (0 <= x <= width and 0 <= y <= height):
            raise ValueError("顶点超出了影像范围。")
    polygon = Polygon(vertices)
    if not polygon.is_valid or polygon.area == 0:
        raise ValueError("轮廓需要围成一个面，边线不能交叉。请撤销或清空后重画。")
    labels = rasterize(
        [(polygon, building)], out_shape=(height, width), transform=Affine.identity(),
        fill=0, all_touched=False, dtype="uint8",
    )
    return labels


@st.cache_data(show_spinner=False)
def _image_url(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _boundary_detail(labels, vertices, building):
    height, width = labels.shape
    x, y = vertices[0]
    center_col, center_row = min(int(x), width - 1), min(int(y), height - 1)
    rows = range(max(0, center_row - 4), min(height, center_row + 5))
    columns = range(max(0, center_col - 4), min(width, center_col + 5))
    tile = labels[rows.start:rows.stop, columns.start:columns.stop]
    scale = 40
    image = np.full((*tile.shape, 3), (33, 40, 48), dtype=np.uint8)
    image[tile == building] = BUILDING_COLOR
    zoom = Image.fromarray(image).resize((len(columns) * scale, len(rows) * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(zoom)
    for row in range(len(rows)):
        for col in range(len(columns)):
            px, py = col * scale, row * scale
            draw.rectangle((px, py, px + scale, py + scale), outline=(143, 133, 122))
            draw.ellipse((px + 18, py + 18, px + 22, py + 22), fill="white")
    ring = [((vx - columns.start) * scale, (vy - rows.start) * scale) for vx, vy in vertices]
    draw.line([*ring, ring[0]], fill="#ffe486", width=3)
    return zoom, pd.DataFrame(tile, index=rows, columns=columns)


def saved_outline(source):
    return st.session_state.get(f"geoai-draft:{source}", [])


def render_annotation_lab(image, source, building):
    st.subheader("手动标注一栋建筑")
    st.write("沿屋顶边缘依次点击拐角，至少点三处，再按「闭合并生成标签」。")
    st.caption("也可以聚焦画布，用方向键移动光标，按空格添加顶点。按住 Shift 可以加快移动。")
    height, width = image.shape[:2]
    key = f"manual-outline-{source}"
    saved = saved_outline(source)

    def store_outline():
        st.session_state[f"geoai-draft:{source}"] = st.session_state[key].vertices or []

    drawing, result = st.columns(2)
    with drawing:
        editor = _editor(
            key=key, default={"vertices": saved}, on_vertices_change=store_outline,
            data={"image": _image_url(image), "width": width, "height": height,
                  "vertices": saved, "vertexLimit": MAX_VERTICES},
        )
    vertices = editor.vertices
    with result:
        st.markdown("#### 像素标签")
        if not vertices:
            st.info("闭合后会在这里看到栅格化结果。")
            return
        try:
            labels = rasterize_building(vertices, (height, width), building)
        except ValueError as error:
            st.warning(str(error))
            return
        mask = labels == building
        overlay = image.copy()
        overlay[mask] = np.rint(overlay[mask] * 0.4 + np.asarray(BUILDING_COLOR) * 0.6).astype(np.uint8)
        st.image(overlay, caption="手画轮廓生成的建筑标签叠加")
        st.metric(f"标为建筑（编号 {building}）的像素", f"{mask.sum():,}")
        if not mask.any():
            st.warning("这块轮廓太小，没有覆盖任何像素中心。")

    st.markdown("#### 边界放大与实际标签值")
    st.caption(f"以你点下的第一个顶点为中心放大。黄线是手画轮廓，白点是像素中心。中心落在面内的像素写入 {building}，其余像素保留 0（本次未圈选）。")
    zoom, values = _boundary_detail(labels, vertices, building)
    preview, grid = st.columns(2)
    preview.image(zoom, caption="轮廓与像素网格", width="content")
    grid.dataframe(values)
