# 案例集（case-collections）

案例门户的首个项目是 GeoAI 遥感智能解译实验平台。它串起 RGB 像素检查、地物语义分割、建筑面提取、精度评估和 GIS 导出。

## 本地运行

在项目目录运行以下命令。已有 `case` 环境可以跳过创建步骤。

```bash
conda create -n case python=3.12
conda run -n case python -m pip install -r requirements.txt
conda run -n case python -m scripts.oem
conda run -n case streamlit run app.py --server.address 127.0.0.1
```

进入门户的 GeoAI 案例，从顶部选择巴黎验证瓦片。第三条命令下载真实样本，约 18 MB。跳过下载也能打开固定随机种子的合成教学样本。首次进入真实影像的 V2 会在本机训练，后续切换展示参数时复用缓存。

- **V1.0 技术原理**：查看影像和波段、投影和覆盖范围、RGB 像素、灰度邻域与 Sobel 计算，调整 Canny 阈值查看边缘。
- **V2.0 智能解译**：比较预测、参考标注、错分区域和类别概率，查看像素准确率、mIoU、建筑 IoU、Precision、Recall、F1 和 2 像素容差的边界 F1。建筑掩膜按四邻域生成轮廓，可过滤小区域、简化轮廓、查看 GIS 图层并导出 WGS84 GeoJSON。GIS 交互地图加载 Leaflet 前端资源时需要联网。

在真实影像的 V2 页面展开「查看原始人工标注」。可以将单个标注类别叠到航拍图上，用行列号查看像素的原始标签及邻域数值，并下载数据集发布的标注 GeoTIFF。

进入「手动标注 · 轮廓转像素」可直接在当前影像上圈一栋建筑。闭合后，系统按像素中心栅格化，结果网格中 `8` 为建筑、`0` 为本次未标注。边界放大图展示原始轮廓、像素中心和对应的实际标签。练习仅生成临时标注。

## 真实影像实验

数据来自 [OpenEarthMap 数据集](https://zenodo.org/records/7223446)的[巴黎子集镜像](https://huggingface.co/datasets/remote-sensing-ense3-grenoble-inp/openearthmap-paris)，影像来源、类别和授权详见 [OpenEarthMap 官方说明](https://open-earth-map.org/overview_oem)。下载脚本固定镜像版本，按文件大小和 SHA-256 校验，数据保存在 Git 忽略的 `.local/oem/`。镜像数据卡标注 CC BY-NC-SA 4.0，使用前以数据来源的授权条件为准。

样本沿用子集附带的训练与验证清单。训练选用 `paris_1`、`paris_2`、`paris_11`、`paris_12`、`paris_13`、`paris_18`、`paris_19`、`paris_20`，验证选用 `paris_10`、`paris_14`、`paris_23`。训练从训练瓦片采样标注像素，使用 RGB、邻域均值、纹理和梯度训练随机森林。验证瓦片的预测函数只接收 RGB 和影像有效像素，精度统计再与对应标注对齐。标签 0 为未标注，排除出训练和评估。

页面给出的是同城小样本的逐瓦片结果。未出现在训练样本的类无法由此模型识别，跨城市效果需要额外验证。建筑输出对应掩膜连通区域，相接的建筑可能合成一个面。地物栅格面积按影像中心像素的测地面积估算，GeoJSON 内的建筑面积和周长按矢量几何计算。合成样本导出的是像素轮廓 JSON。

本地复测（2026-12-15）中，8 张训练瓦片和 3 张验证瓦片的地理范围无重叠。模型学到了草地及灌丛、开发建设空间、道路、树木、水体和建筑物六类。

| 验证瓦片 | 像素准确率 | mIoU | 建筑 IoU | 建筑 F1 |
| --- | ---: | ---: | ---: | ---: |
| paris_10 | 44.51% | 23.99% | 50.45% | 67.06% |
| paris_14 | 46.82% | 25.77% | 43.43% | 60.56% |
| paris_23 | 25.05% | 14.19% | 25.43% | 40.55% |

## 开发

```bash
conda run -n case python -m pytest -q
```

- `app.py` 和 `case_core/case_registry.py` 提供门户、案例注册和能力发现。
- `case_core/geoai_demo.py` 提供交互页面，`case_core/segmentation.py` 负责影像读取、模型训练、推理、评估和矢量化。
- `case_core/oem_data.py` 固定样本划分，`scripts/oem.py` 下载和校验样本。

`case_core.case_registry.invoke_case(case_id, capability, payload)` 是预留的跨案例入口，目前校验能力名并返回请求结构。新增案例时注册 `CaseDefinition` 并接入对应的页面即可。后续可在保持能力名稳定的前提下接入实际处理函数。
