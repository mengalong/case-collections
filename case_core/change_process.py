"""独立查看单期预测和 BIT 概率，不以人工标注代替推理。"""

from io import BytesIO
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import cv2
import streamlit as st
from . import change_models as models
from .whu import load_scene, filename, sources


@st.cache_data(show_spinner=False, max_entries=9)
def process(number, name, path, signature):
    scene = load_scene(number)
    model = models._load(name, path, signature)
    start = perf_counter()
    if name == models.BIT:
        prob = models.predict_bit(model, scene.old.image, scene.new.image)
        results = (prob, prob >= 0.5)
    else:
        func = models.predict_oem if name == models.RF else models.predict_fasterseg
        results = tuple(func(model, img)[0] == models.OEM_BUILDING for img in (scene.old, scene.new))
    return results, perf_counter() - start


def render_process(scene, forest):
    from .change_ui import gallery, paint, direction, BLUE

    name = st.radio("展开单个模型的计算过程", models.METHODS, horizontal=True)
    if st.toggle("计算并查看中间结果", help="首次计算需要重新执行所选模型。"):
        if name == models.RF:
            path = forest.path
            signature = models.digest(path) if path else "paris"
        else:
            path = None
            signature = repr(models.CHECKSUMS if name == models.BIT else models.ASSETS)
        with st.spinner("正在计算中间图层"):
            (a, b), elapsed = process(scene.number, name, path, signature)
        if name == models.BIT:
            heat = cv2.applyColorMap((a * 255).astype("uint8"), cv2.COLORMAP_INFERNO)
            gallery(
                [
                    ("变化概率 · 越亮越高", cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)),
                    ("概率达到 50% 的像素", b.astype("uint8") * 255),
                    ("叠加历史底图推断方向", direction(scene.new.image, b, scene.history)),
                ]
            )
        else:
            gallery(
                [
                    ("2012 年预测建筑", paint(scene.old.image, (a, BLUE))),
                    ("2016 年预测建筑", paint(scene.new.image, (b, BLUE))),
                    ("只在一期出现的建筑", direction(scene.new.image, a ^ b, scene.history)),
                ]
            )
        st.caption(f"本次结果原始推理用时 {elapsed:.2f} 秒，不含模型加载。重复查看复用计算结果。")
    st.caption("每期四张原始 RGB TIFF。另附相同范围的建筑与变化标注 PNG，白色代表标注区域。")
    if st.button("准备本区原始数据"):
        buf = BytesIO()
        with ZipFile(buf, "w", ZIP_DEFLATED) as z:
            for k in sources(scene.number)[:8]:
                z.write(filename(k), filename(k).name)
            for k, mask in zip(("2012", "2016", "change"), (scene.history, scene.reference, scene.change)):
                z.writestr(k + ".png", cv2.imencode(".png", mask.astype("uint8") * 255)[1].tobytes())
        st.download_button(
            "下载原始影像和标签", buf.getvalue(), f"WHU-{scene.number}-input.zip", on_click="ignore"
        )
