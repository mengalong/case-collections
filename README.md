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

从首页顶部进入 [GeoAI 工作台](http://127.0.0.1:8501/?case=geoai)。在「数据集」中选择巴黎、休斯敦、帕卢、上海或合成教学样本。有多张影像的数据集可以切换瓦片，页面会自动识别并计算精度。「识别模型」默认勾选所有已准备好的模型，取消任一勾选后只运行保留的模型。调整展示、标注和复核会复用当前推理结果。第三条命令下载巴黎样本，约 18 MB。随机森林会加载已有的本地模型，缺少模型文件时才训练并保存。

- **识别结果**显示分类叠加、错分、模型对照、地物统计与像素精度。勾选两个模型时，整体精度并列显示模型数值与百分点差值。地物表按类别并列展示预测像素、估算面积、占比和 IoU。展开「详细解释」可查看公式、读数方法、各模型的建筑像素计算示例和混淆矩阵。面积表使用影像有效范围，精度使用参考标注覆盖的有效范围。真实数据集的 mIoU 按参考标注中出现的类别取平均，选择几种模型都使用同一口径。上海按建筑与非建筑两类评估。
- **复核与导出**按四邻域提取建筑掩膜的连通区域，支持过滤小区域和简化面。选择编号即可定位轮廓，并标记保留或排除。可下载全部候选，或仅下载标记为保留的建筑面。真实影像导出 WGS84 GeoJSON，合成影像导出像素轮廓 JSON。交互地图加载 Leaflet 前端资源时需要联网。
- **参考与标注**展示真实影像发布的原始标注。OpenEarthMap 可以将选定类别叠到原图上、查看像素标签并下载原始标注 GeoTIFF。上海可以叠加并下载参考建筑 GeoJSON。手动绘制并闭合建筑轮廓后，系统按像素中心生成像素标签，OpenEarthMap 的建筑编号为 `8`，上海和合成样本为 `1`，`0` 表示本次未圈选。手动轮廓可加入本次会话的复核候选，也可以随保留的候选导出。
- **像素检查**保留波段、灰度转换、Sobel 梯度和 Canny 边缘演示，可查看行列号对应的地理坐标和邻域数值。

## 真实影像实验

数据来自 [OpenEarthMap 数据集](https://zenodo.org/records/7223446)的[巴黎子集镜像](https://huggingface.co/datasets/remote-sensing-ense3-grenoble-inp/openearthmap-paris)，影像来源、类别和授权详见 [OpenEarthMap 官方说明](https://open-earth-map.org/overview_oem)。下载脚本固定镜像版本，按文件大小和 SHA-256 校验，数据保存在 Git 忽略的 `.local/oem/`。镜像数据卡标注 CC BY-NC-SA 4.0，使用前以数据来源的授权条件为准。

样本沿用子集附带的训练与验证清单。训练选用 `paris_1`、`paris_2`、`paris_11`、`paris_12`、`paris_13`、`paris_18`、`paris_19`、`paris_20`，验证选用 `paris_10`、`paris_14`、`paris_23`。训练从训练瓦片采样标注像素，使用 RGB、邻域均值、纹理和梯度训练随机森林。验证瓦片的预测函数只接收 RGB 和影像有效像素，精度统计再与对应标注对齐。标签 0 为未标注，排除出训练和评估。

随机森林保存在 `.local/models/oem-paris-rf-<指纹>.joblib`。文件包含已训练的树、训练瓦片及其影像和标注的 SHA-256、训练代码指纹和依赖版本。配置与数据一致时复用现有文件。指纹变化时会使用新的文件名，保留原来的基线。可运行 `conda run -n case python -m scripts.save_forest` 主动保存或核对加载，命令会输出模型文件路径。这个目录只用于项目在本机生成的模型。

页面给出的是同城小样本的逐瓦片结果。未出现在训练样本的类无法由此模型识别，跨城市效果需要额外验证。建筑输出对应掩膜连通区域，相接的建筑可能合成一个面。地物栅格面积按影像中心像素的测地面积估算，GeoJSON 内的建筑面积和周长按矢量几何计算。合成样本导出的是像素轮廓 JSON。

本地复测（2026-12-15）中，8 张训练瓦片和 3 张验证瓦片的地理范围无重叠。模型学到了草地及灌丛、开发建设空间、道路、树木、水体和建筑物六类。

| 验证瓦片 | 像素准确率 | mIoU | 建筑 IoU | 建筑 F1 |
| --- | ---: | ---: | ---: | ---: |
| paris_10 | 44.51% | 28.79% | 50.45% | 67.06% |
| paris_14 | 46.82% | 30.93% | 43.43% | 60.56% |
| paris_23 | 25.05% | 14.19% | 25.43% | 40.55% |

## FasterSeg 与随机森林对照

```bash
conda run -n case python -m pip install -r requirements-fasterseg.txt
conda run -n case python -m scripts.oem
conda run -n case python -m scripts.fasterseg
conda run -n case python -m scripts.compare_oem
```

随机森林作为本地可迭代的基线，FasterSeg 用作固定的预训练参照。选择「休斯敦 · OpenEarthMap」或「帕卢 · OpenEarthMap」并勾选两个模型，识别结果会自动显示原图、人工标注和两种预测，以及同一瓦片上的指标差值。切换「用于图层详情和复核的模型」可以更换分类叠加、轮廓和导出的来源。仅使用随机森林时可以跳过 PyTorch 和 FasterSeg 下载。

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

## 上海建筑提取

```bash
conda run -n case python -m scripts.shanghai
```

脚本从 [SpaceNet 2 上海公开数据](https://spacenet.ai/shanghai/)下载并校验三对原始 TIFF 和建筑 GeoJSON，合计约 7.6 MB，存入 Git 忽略的 `.local/shanghai/`。选择「上海 · SpaceNet 2」可使用 `shanghai_3344`、`shanghai_3347`，以及参考标注为空的 `shanghai_1001`。两种模型使用相同的影像，按每个波段的第 2 至第 98 百分位把 16 位 RGB 拉伸到 8 位。像素检查同时显示选中位置的原始波段值。

预测保留建筑类别，其余类别合并为非建筑。精度统计使用栅格化的原始建筑面，复核地图展示参考矢量轮廓。公开的 [OpenEarthMap 来源说明](https://open-earth-map.org/attribution.html)列出了 SpaceNet 上海影像，因此这三张影像用于应用测试。模型的独立对照使用前文的休斯敦和帕卢瓦片。

## 开发

```bash
conda run -n case python -m pytest -q
```

- `app.py` 和 `case_core/case_registry.py` 提供门户、案例注册和能力发现。
- `case_core/geoai_demo.py` 提供交互页面，`case_core/segmentation.py` 负责影像读取、模型训练、推理、评估和矢量化。
- `case_core/oem_data.py` 固定样本划分，`scripts/oem.py` 下载和校验样本。

`case_core.case_registry.invoke_case(case_id, capability, payload)` 是预留的跨案例入口，目前校验能力名并返回请求结构。新增案例时注册 `CaseDefinition` 并接入对应的页面即可。后续可在保持能力名稳定的前提下接入实际处理函数。
