"""独立的本地卷帘图。两期影像、地图和通过的增量共用同一个像素网格。"""

import base64

import cv2
import numpy as np


def _url(array, ext):
    ok, buf = cv2.imencode(ext, array)
    if not ok:
        raise ValueError("影像编码失败")
    return "data:image/" + ("jpeg" if ext == ".jpg" else "png") + ";base64," + base64.b64encode(buf).decode()


def viewer(scene, updated):
    def photo(rgb):
        return _url(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), ".jpg")

    def layer(mask):
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[mask] = (230, 160, 20, 92)
        edge = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8"))
        rgba[edge > 0] = (255, 215, 72, 245)
        return _url(rgba, ".png")

    delta = np.zeros((*updated.shape, 4), dtype=np.uint8)
    delta[scene.history & ~updated] = (72, 85, 255, 200)
    delta[~scene.history & updated] = (164, 225, 28, 200)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WHU-{scene.number:03d} 建筑地图对照</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;color:#e7edf1;background:#13272e;font:14px system-ui}}
main{{margin:auto;max-width:1000px;padding:12px}}header{{display:flex;gap:14px;align-items:center;flex-wrap:wrap}}
strong{{margin-right:auto}}input{{accent-color:#1aaa91}}section{{width:min(100%,calc(100vh - 118px));aspect-ratio:1;
position:relative;margin:12px auto;overflow:hidden;--cut:50%;touch-action:none;cursor:ew-resize}}
img,article{{width:100%;height:100%;position:absolute;inset:0;pointer-events:none}}
article{{clip-path:inset(0 calc(100% - var(--cut)) 0 0)}}b{{position:absolute;top:8px;
background:#091820df;padding:5px 9px;border-radius:4px}}i{{position:absolute;left:var(--cut);
height:100%;border-left:2px solid white;box-shadow:0 0 4px #000}}
#range{{width:100%;margin:0}}.hide .outline,.off .delta{{display:none}}
</style><main><header><strong>WHU-{scene.number:03d} · 基督城</strong>
<label><input type="checkbox" id="buildings" checked>建筑轮廓</label>
<label><input type="checkbox" id="changes" checked>已通过的增删 · 绿增红减</label></header>
<section id="frame"><img src="{photo(scene.new.image)}"><img class="outline" src="{layer(updated)}">
<img class="delta" src="{_url(delta,'.png')}">
<article><img src="{photo(scene.old.image)}"><img class="outline" src="{layer(scene.history)}"></article>
<i></i><b style="left:8px">2012 · 历史</b><b style="right:8px">2016 · 更新</b></section>
<input id="range" type="range" min="0" max="100" value="50" aria-label="移动两期地图分界线">
</main><script>
const box=document.querySelector('section'),slider=document.querySelector('#range');
slider.oninput=()=>box.style.setProperty('--cut',slider.value+'%');
function move(e){{const rect=box.getBoundingClientRect();slider.value=100*(e.clientX-rect.left)/rect.width;slider.oninput()}}
box.onpointerdown=e=>{{box.setPointerCapture(e.pointerId);move(e)}};
box.onpointermove=e=>{{if(box.hasPointerCapture(e.pointerId))move(e)}};
document.querySelector('#buildings').onchange=e=>box.classList.toggle('hide',!e.target.checked);
document.querySelector('#changes').onchange=e=>box.classList.toggle('off',!e.target.checked);
</script></html>"""
