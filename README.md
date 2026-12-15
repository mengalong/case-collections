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

进入门户的 GeoAI 案例，从顶部选择巴黎验证瓦片。第三条命令下载真实样本，约 18 MB。跳过下载也能打开固定随机种子的合成教学样本。首次使用随机森林时系统会在本机训练并保存，后续启动可以直接读取保存的模型。

- **V1.0 技术原理**：查看影像和波段、投影和覆盖范围、RGB 像素、灰度邻域与 Sobel 计算，调整 Canny 阈值查看边缘。
- **V2.0 智能解译**：比较预测、参考标注、错分区域和类别概率，查看像素准确率、mIoU、建筑 IoU、Precision、Recall、F1 和 2 像素容差的边界 F1。建筑掩膜按四邻域生成轮廓，可过滤小区域、简化轮廓、查看 GIS 图层并导出 WGS84 GeoJSON。GIS 交互地图加载 Leaflet 前端资源时需要联网。

在真实影像的 V2 页面展开「查看原始人工标注」。可以将单个标注类别叠到航拍图上，用行列号查看像素的原始标签及邻域数值，并下载数据集发布的标注 GeoTIFF。

进入「手动标注 · 轮廓转像素」可直接在当前影像上圈一栋建筑。闭合后，系统按像素中心栅格化，结果网格中 `8` 为建筑、`0` 为本次未标注。边界放大图展示原始轮廓、像素中心和对应的实际标签。练习仅生成临时标注。

## 真实影像实验

数据来自 [OpenEarthMap 数据集](https://zenodo.org/records/7223446)的[巴黎子集镜像](https://huggingface.co/datasets/remote-sensing-ense3-grenoble-inp/openearthmap-paris)，影像来源、类别和授权详见 [OpenEarthMap 官方说明](https://open-earth-map.org/overview_oem)。下载脚本固定镜像版本，按文件大小和 SHA-256 校验，数据保存在 Git 忽略的 `.local/oem/`。镜像数据卡标注 CC BY-NC-SA 4.0，使用前以数据来源的授权条件为准。

样本沿用子集附带的训练与验证清单。训练选用 `paris_1`、`paris_2`、`paris_11`、`paris_12`、`paris_13`、`paris_18`、`paris_19`、`paris_20`，验证选用 `paris_10`、`paris_14`、`paris_23`。训练从训练瓦片采样标注像素，使用 RGB、邻域均值、纹理和梯度训练随机森林。验证瓦片的预测函数只接收 RGB 和影像有效像素，精度统计再与对应标注对齐。标签 0 为未标注，排除出训练和评估。

随机森林保存在 `.local/models/oem-paris-rf-<指纹>.joblib`。文件包含已训练的树、训练瓦片及其影像和标注的 SHA-256、训练代码指纹和依赖版本。配置与数据一致时复用现有文件。指纹变化时会使用新的文件名，保留原来的基线。可运行 `conda run -n case python -m scripts.save_forest` 主动保存或核对加载，命令会输出模型文件路径。这个目录只用于项目在本机生成的模型。

页面给出的是同城小样本的逐瓦片结果。未出现在训练样本的类无法由此模型识别，跨城市效果需要额外验证。建筑输出对应掩膜连通区域，相接的建筑可能合成一个面。地物栅格面积按影像中心像素的测地面积估算，GeoJSON 内的建筑面积和周长按矢量几何计算。合成样本导出的是像素轮廓 JSON。

本地复测（2026-12-15）中，8 张训练瓦片和 3 张验证瓦片的地理范围无重叠。模型学到了草地及灌丛、开发建设空间、道路、树木、水体和建筑物六类。

| 验证瓦片 | 像素准确率 | mIoU | 建筑 IoU | 建筑 F1 |
| --- | ---: | ---: | ---: | ---: |
| paris_10 | 44.51% | 23.99% | 50.45% | 67.06% |
| paris_14 | 46.82% | 25.77% | 43.43% | 60.56% |
| paris_23 | 25.05% | 14.19% | 25.43% | 40.55% |

## FasterSeg 与随机森林对照

```bash
conda run -n case python -m pip install -r requirements-fasterseg.txt
conda run -n case python -m scripts.oem
conda run -n case python -m scripts.fasterseg
conda run -n case python -m scripts.compare_oem
```

选择 `houston_16` 或 `palu_8` 后进入 V2 的「并排对照」。页面会同时显示原图、人工标注和两种预测，以及同一瓦片上的指标差值。下方可以切换模型查看分类叠加、建筑轮廓和 GeoJSON 导出。仅使用随机森林时可以跳过 PyTorch 和 FasterSeg 下载。

FasterSeg 使用 [OpenEarthMap 官方轻量模型](https://open-earth-map.org/code.html)的预训练权重。准备脚本固定[源码提交、原始架构和权重](https://github.com/cliffbb/oem-lightweight/tree/8b301688b870f0eb8a5b93337ca3bc90a28734c4)，校验 SHA-256，并从同一次发布提取两组影像与标签。本地用 PyTorch 在 CPU 推理，采用官方的 1024 × 1024 RGB 输入、归一化和水平翻转增强。架构、权重和影像存放在 Git 忽略的 `.local/`。先查阅 [OpenEarthMap 影像和标签的来源及授权](https://open-earth-map.org/attribution.html)再使用样本。

休斯敦 `houston_16` 和帕卢 `palu_8` 都在 OpenEarthMap 的[原测试清单](https://huggingface.co/datasets/remote-sensing-ense3-grenoble-inp/openearthmap-paris/raw/13b7511436a327c3d1fde05644e4e3b8140240df/data/test.txt)，与官方 FasterSeg 使用的训练及验证划分、项目随机森林的巴黎训练瓦片均无瓦片重叠。两种模型读取相同的影像，按同一套人工标注评估。排除标签 0，mIoU 对参考标注中出现的类别取平均。汇总指标先合并两张图的混淆矩阵再计算。

本地复测（2026-12-15）：

| 测试瓦片 | 模型 | 像素准确率 | mIoU | 建筑 IoU | 建筑 F1 | 建筑边界 F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| houston_16 | 随机森林 | 27.11% | 10.82% | 17.69% | 30.07% | 12.75% |
| houston_16 | FasterSeg | 75.54% | 62.67% | 75.24% | 85.87% | 52.55% |
| palu_8 | 随机森林 | 20.10% | 10.24% | 21.16% | 34.93% | 21.86% |
| palu_8 | FasterSeg | 82.45% | 66.01% | 61.15% | 75.89% | 40.79% |
| 合并 2,096,969 个有效像素 | 随机森林 | 23.61% | 10.49% | 19.36% | 32.44% | — |
| 合并 2,096,969 个有效像素 | FasterSeg | 79.00% | 65.86% | 69.66% | 82.12% | — |

这两张是作者公开的演示样本，属于瓦片级留出评估。结果比较的是全量预训练方案和 8 张影像训练的基线，适用于本次样本和配置。

## 开发

```bash
conda run -n case python -m pytest -q
```

- `app.py` 和 `case_core/case_registry.py` 提供门户、案例注册和能力发现。
- `case_core/geoai_demo.py` 提供交互页面，`case_core/segmentation.py` 负责影像读取、模型训练、推理、评估和矢量化。
- `case_core/oem_data.py` 固定样本划分，`scripts/oem.py` 下载和校验样本。

`case_core.case_registry.invoke_case(case_id, capability, payload)` 是预留的跨案例入口，目前校验能力名并返回请求结构。新增案例时注册 `CaseDefinition` 并接入对应的页面即可。后续可在保持能力名稳定的前提下接入实际处理函数。
