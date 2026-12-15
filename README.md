# 案例集（case-collections）

这是一个面向 AI、GIS 与测绘业务的交互式案例门户。当前首个案例为 GeoAI 遥感智能解译实验平台，覆盖从 RGB 像素计算到地物分类、建筑物轮廓提取和 GIS 风格渲染的完整演示链路。

## 本地运行

项目使用 Conda 环境 `case`。

```bash
conda run -n case python -m pip install -r requirements.txt
conda run -n case streamlit run app.py
```

浏览器打开 Streamlit 输出的本地地址即可进入案例门户。首页的 GeoAI 卡片进入案例详情，详情页包含两个标签页。

- V1.0 技术原理。查看 RGB 像素、灰度转换、Sobel 梯度和阈值边缘检测。
- V2.0 AI 智能解译。查看地物分类、分类叠加、建筑物轮廓、面积统计和 GeoJSON 演示导出。

## 目录结构

```text
app.py                    # 门户入口与页面路由
case_core/case_registry.py # 案例注册、能力声明和跨案例调用入口
case_core/sample_scene.py  # 可复现的遥感演示场景
case_core/image_ops.py     # RGB、灰度、梯度和连通域算法
case_core/geoai_demo.py    # GeoAI V1.0 / V2.0 页面与流程
requirements.txt           # Python 依赖
```

## 案例间调用接口

`case_core.case_registry.invoke_case(case_id, capability, payload)` 是预留的统一调用入口。当前用于校验案例能力和传递结构化 payload，未来可以替换为进程内服务、HTTP API 或事件总线，页面层无需改变调用方式。

新增案例时，在 `CASES` 中注册 `CaseDefinition`，再实现对应的渲染函数即可。能力名称使用稳定的小写标识，便于其他案例发现和调用。

## 当前实现边界

当前 V1.0 和 V2.0 使用固定随机种子的可复现演示场景与可解释分类器，目的是先跑通门户、交互流程和数据接口。后续接入真实 GeoTIFF、OpenEarthMap、LoveDA、SpaceNet 2 数据和预训练模型时，可沿用同一输入输出结构。
