"""查看错分、定位图斑和保存人工纠错。只把用户明确提交的轮廓写进样本库。"""

import cv2
import numpy as np
import streamlit as st

from .annotation_lab import MAX_VERTICES, _editor, _image_url, rasterize_building
from .building_metrics import blue_pixels, small_buildings
from .feedback import ALLOWED, LIBRARY, load_corrections, save_correction
from .forest_v4 import ERROR_PAIRS
from .oem_data import MULTICITY_VALIDATION
from .segmentation import OEM_NAMES


def error_masks(raster, reference, labels, building, multiclass):
    known = raster.valid & (reference != 0) if multiclass else raster.valid
    actual, found = known & (reference == building), known & (labels == building)
    errors = {"全部建筑误报": found & ~actual, "全部建筑漏检": actual & ~found}
    if multiclass:
        for (truth, guess), name in ERROR_PAIRS.items():
            errors[name] = known & (reference == truth) & (labels == guess)
        errors["偏蓝建筑→水体"] = blue_pixels(raster.image) & errors["建筑→水体"]
    errors["小建筑漏检"] = small_buildings(actual, raster.pixel_size()) & ~found
    errors["所有错分"] = known & (labels != reference)
    return errors


def _focus(mask, index, stats):
    if not index:
        return 0, 0, mask.shape[1], mask.shape[0]
    x, y, w, h = stats[index, :4].tolist()
    side = max(160, max(w, h) + 60)
    x = max(0, min(mask.shape[1] - side, x + (w - side) // 2))
    y = max(0, min(mask.shape[0] - side, y + (h - side) // 2))
    return x, y, min(mask.shape[1], x + side), min(mask.shape[0], y + side)


def _draw(image, origin, tile, model, scope):
    key = f"feedback-editor:{scope}:{st.session_state.get('correction-revision', 0)}"
    saved = st.session_state.get(key)
    vertices = saved.vertices if saved else []
    h, w = image.shape[:2]
    editor = _editor(key=key, default={"vertices": []}, on_vertices_change=lambda: None,
                     data={"image": _image_url(image), "width": w, "height": h,
                           "vertices": vertices, "vertexLimit": MAX_VERTICES})
    if not editor.vertices:
        return
    try:
        rasterize_building(editor.vertices, (h, w))
    except ValueError as exc:
        st.warning(str(exc))
        return
    category = st.selectbox("圈内正确类别", range(1, len(OEM_NAMES)), index=None,
                            format_func=OEM_NAMES.__getitem__, placeholder="请核对后选择类别", key=key + ":class")
    reason = st.selectbox("错误原因或场景", ["停放车辆", "蓝色屋顶", "停车场", "光伏屋顶", "建筑阴影",
                                            "施工场地", "温室大棚", "其他"], index=7, key=key + ":reason")
    if st.button("保存到纠错样本库", type="primary", key=key + ":save", disabled=category is None):
        points = [[x + origin[0], y + origin[1]] for x, y in editor.vertices]
        try:
            row = save_correction(tile, points, category, reason, model)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
            return
        st.session_state["correction-notice"] = f"已保存 {row['pixels']:,} 个像素，正确类别为{OEM_NAMES[category]}。"
        st.session_state["correction-revision"] = st.session_state.get("correction-revision", 0) + 1
        st.rerun(scope="fragment")


@st.fragment
def render_errors(raster, reference, outputs, scheme, source, version):
    if reference is None:
        st.info("当前影像没有参考标注。请选择有标注的验证图或训练图来定位错误。")
        return
    if not outputs:
        st.info("请先勾选可用模型。")
        return
    multiclass = scheme.ignore == 0
    left, middle, right = st.columns([1.2, 1, 1.2])
    model = left.selectbox("分析模型", list(outputs), format_func=lambda k: version if k == "随机森林" else k)
    label = version if model == "随机森林" else model
    masks = error_masks(raster, reference, outputs[model][0], scheme.building, multiclass)
    kind = middle.selectbox("错分类型", list(masks))
    mask = masks[kind]
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=4)
    indices = sorted(range(1, count), key=lambda i: -int(stats[i, 4]))[:50]
    number = right.selectbox("定位错分区域", [0, *indices], format_func=lambda i: (
        f"区域 {i} · {stats[i, 4]:,} 像素" if i else "整张影像"))
    scope = f"{source}:{label}:{kind}:{number}"
    x, y, end_x, end_y = _focus(mask, number, stats)
    rgb = raster.image[y:end_y, x:end_x]
    visible = mask[y:end_y, x:end_x]
    overlay = rgb.copy()
    overlay[visible] = .25 * rgb[visible] + .75 * np.array([255, 40, 50])
    note = "道路标注没有区分车辆，请对照原图判断。" if multiclass else ""
    st.caption(f"{source} · 红色标出「{kind}」共 {mask.sum():,} 像素，{count-1:,} 块。可放大最大的 50 块。" + note)
    if notice := st.session_state.pop("correction-notice", None):
        st.success(notice)
    if source in ALLOWED and multiclass:
        note = " 使用本图反馈训练时，整张图会退出当轮验证。" if source in MULTICITY_VALIDATION else ""
        st.caption("在右侧原图圈出同一类地物，至少点三个角，再闭合并确认类别。大于半个超像素的圈选更容易被采用。" + note)
    preview, editor = st.columns(2)
    with preview:
        st.image(overlay, caption="预测与参考标注不一致的位置", width="stretch")
        st.dataframe([{"错分类型": k, "全图像素数": int(v.sum())} for k, v in masks.items()], hide_index=True)
        st.caption("类型之间有重叠，不能相加。小建筑按小于 50 m² 的参考连通区域统计。")
    with editor:
        if source in ALLOWED and multiclass:
            _draw(rgb, (x, y), source, label, scope)
        else:
            st.image(rgb, caption="原图", width="stretch")
            st.caption("留出和上海应用测试仅供分析，不进入反馈训练。")
    if source in ALLOWED:
        rows = [r for r in load_corrections() if r["tile"] == source]
        if rows:
            with st.expander(f"本图已保存的纠错 · {len(rows)} 条"):
                for r in reversed(rows):
                    text, button = st.columns([4, 1])
                    text.write(f"{OEM_NAMES[r['category']]} · {r['reason']} · {r['pixels']:,} 像素 · {r['created'][:19]} UTC")
                    if button.button("撤回", key=f"undo:{r['id']}"):
                        archive = LIBRARY / "withdrawn"
                        archive.mkdir(exist_ok=True)
                        path = LIBRARY / (r["id"] + ".json")
                        path.rename(archive / path.name)
                        st.rerun(scope="fragment")
        st.link_button("去实验室对比反馈前后效果", "?case=geoai&view=training")
