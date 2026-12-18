# AI工作实验台

首页集中展示实验案例。首个案例「GeoAI遥感智能解译」支持像素检查、地物分类、建筑轮廓提取、精度评估和 GIS 导出。案例页右上角可进入「算法优化实验室」。

第二个独立案例 [城市建筑变化检测与地图更新](http://127.0.0.1:8501/?case=building-change) 使用 WHU-CD 基督城 2012 年与 2016 年航空影像，比较随机森林、FasterSeg 和 BIT，在历史建筑图上逐项复核并导出增量。详见[样区、指标、复现和地图版本说明](docs/building-change.md)。

## 本地运行

在项目目录运行以下命令。已有 `case` 环境可以跳过创建步骤。

```bash
conda create -n case python=3.12
conda run -n case python -m pip install -r requirements.txt
conda run -n case python -m scripts.oem
conda run -n case streamlit run app.py --server.address 127.0.0.1
```

从首页案例目录进入 [GeoAI遥感智能解译](http://127.0.0.1:8501/?case=geoai)。在「数据集」中选择巴黎验证集、多城市验证集、巴黎留出测试、休斯敦、帕卢、上海或合成教学样本。超过四张影像的数据集使用可搜索的瓦片下拉框。页面会自动识别，并在有参考标签时计算精度。「识别模型」默认勾选所有已准备好的模型，取消任一勾选后只运行保留的模型。第三条命令下载和校验巴黎数据，约 46 MB。

- **识别结果**显示分类叠加、错分、模型对照、地物统计与像素精度。勾选两个模型时，整体精度并列显示模型数值与百分点差值。地物表按类别并列展示预测像素、估算面积、占比和 IoU。展开「详细解释」可查看公式、读数方法、各模型的建筑像素计算示例和混淆矩阵。估算面积时，系统数一数模型把多少格认成了建筑、道路等地物。给模型打分时，只核对有参考标注的格子。真实数据集的 mIoU 按参考标注中出现的类别取平均，选择几种模型都使用同一口径。上海按建筑与非建筑两类评估。
- **复核与导出**按四邻域提取建筑掩膜的连通区域，支持过滤小区域和简化面。选择编号即可定位轮廓，并标记保留或排除。可下载全部候选，或仅下载标记为保留的建筑面。真实影像导出 WGS84 GeoJSON，合成影像导出像素轮廓 JSON。交互地图加载 Leaflet 前端资源时需要联网。
- **参考与标注**展示真实影像发布的原始标注。OpenEarthMap 可以将选定类别叠到原图上、查看像素标签并下载原始标注 GeoTIFF。上海可以叠加并下载参考建筑 GeoJSON。手动绘制并闭合建筑轮廓后，系统按像素中心生成像素标签，OpenEarthMap 的建筑编号为 `8`，上海和合成样本为 `1`，`0` 表示本次未圈选。手动轮廓可加入本次会话的复核候选，也可以随保留的候选导出。
- **像素检查**保留波段、灰度转换、Sobel 梯度和 Canny 边缘演示，可查看行列号对应的地理坐标和邻域数值。

## 城市建筑变化检测与地图更新

完成上面的环境创建和巴黎数据准备后，按以下步骤安装第二个案例。已有实验版本也可直接使用，无需训练新模型。程序默认优先选择上下文与几何增强的最大规模随机森林。

```bash
conda run -n case python -m pip install -r requirements-change.txt
conda run -n case python -m scripts.whu
conda run -n case python -m scripts.fasterseg
conda run -n case --no-capture-output python -m scripts.compare_changes
```

第四条命令预计算六区结果。也可在页面直接选择一个样区，查看三模型对比、原始影像和错分图。复核「通过」的区域才会写入更新图。数据、权重、缓存和保存的版本在 Git 忽略的 `.local/` 下，仓库保留固定下载清单和[六区实测结果](docs/whu-results.json)。

## 真实影像实验

数据来自 [OpenEarthMap 数据集](https://zenodo.org/records/7223446)的[巴黎子集镜像](https://huggingface.co/datasets/remote-sensing-ense3-grenoble-inp/openearthmap-paris)，影像来源、类别和授权详见 [OpenEarthMap 官方说明](https://open-earth-map.org/overview_oem)。下载脚本固定镜像版本，按文件大小和 SHA-256 校验，数据保存在 Git 忽略的 `.local/oem/`。镜像数据卡标注 CC BY-NC-SA 4.0，使用前以数据来源的授权条件为准。

巴黎基线沿用子集附带的训练、验证和测试清单。训练使用 8 张影像，按 RGB、邻域均值、纹理和梯度提取像素特征。验证保留 7 张独立瓦片，先整图预测再与标签对齐。标签 0 为未标注，排除出训练和评估。巴黎留出测试提供 8 张公开原图，可以查看分类预测和地物统计。所用数据源未提供这些影像的测试标签。各组瓦片编号和训练细节见[随机森林训练实战](docs/random-forest-training.md)。

随机森林保存在 `.local/models/oem-paris-rf-<指纹>.joblib`。文件包含已训练的树、训练瓦片及其影像和标注的 SHA-256、训练代码指纹和依赖版本。配置与数据一致时复用现有文件。指纹变化时会使用新的文件名，保留原来的基线。可运行 `conda run -n case python -m scripts.save_forest` 主动保存或核对加载，命令会输出模型文件路径。这个目录只用于项目在本机生成的模型。

页面给出的是同城小样本的逐瓦片结果。未出现在训练样本的类无法由此模型识别，跨城市效果需要额外验证。建筑输出对应掩膜连通区域，相接的建筑可能合成一个面。地物栅格面积按影像中心像素的测地面积估算，GeoJSON 内的建筑面积和周长按矢量几何计算。合成样本导出的是像素轮廓 JSON。

本地复测（2026-12-15）中，8 张训练、7 张验证和 8 张留出测试瓦片之间的地理范围无重叠。巴黎基线学到了草地及灌丛、开发建设空间、道路、树木、水体和建筑物六类。下表列出其中三张验证影像的基线结果。

| 验证瓦片 | 像素准确率 | mIoU | 建筑 IoU | 建筑 F1 |
| --- | ---: | ---: | ---: | ---: |
| paris_10 | 44.51% | 28.79% | 50.45% | 67.06% |
| paris_14 | 46.82% | 30.93% | 43.43% | 60.56% |
| paris_23 | 25.05% | 14.19% | 25.43% | 40.55% |

## 算法优化实验室

[训练规模对比](http://127.0.0.1:8501/?case=geoai&view=training&lab=scale)支持单选或批量训练 50、200、1000 张。历史结果随代码提供，本机结果按相同模型、相同评估集并排展示。[自动纠错实验](http://127.0.0.1:8501/?case=geoai&view=training&lab=feedback)只从固定的 50 张训练图中筛选错分区域，不改人工样本。换机请先看[环境、离线迁移和完整复现步骤](docs/scale-experiments.md)。

只跑规模对照时可以直接用下列命令，数据准备会包含两张留出图和八张上海图，无需安装 FasterSeg 权重。

```bash
conda run -n case python -m scripts.oem_scale --size 50
conda run -n case --no-capture-output python -m scripts.scale_experiment --sizes 50
```

### 自选策略与 FasterSeg 对照

先按上文准备巴黎数据。下面的第一条命令补齐 7 个城市的 49 对影像和标注，后两条准备固定的 FasterSeg 对照和外地测试图。已有的校验通过的文件可以复用。

```bash
conda run -n case python -m scripts.oem_multicity
conda run -n case python -m pip install -r requirements-fasterseg.txt
conda run -n case python -m scripts.fasterseg
```

打开[算法优化实验室](http://127.0.0.1:8501/?case=geoai&view=training)，默认进入 V4。选择物理尺寸、空间上下文、几何增强、分类困难样本、建筑二次判别中的任意组合，系统会自动比较区域基线、单项和组合。取消「同时评估每个单项策略」可缩短训练时间。

```bash
conda run -n case python -m scripts.train_forest --v4 --multicity --controls --holdout
conda run -n case python -m scripts.train_forest --v4 --multicity --strategies context geometry --pair-only --controls --holdout
```

2026-12-16 实测，14 张验证图上「上下文＋几何」将建筑 F1 从 63.70% 提高到 66.66%，道路误报率从 20.77% 降至 17.87%。五项全开时道路误报率降至 9.85%，但小建筑召回损失较大。不同范围的完整对比和训练原理见 [V4 实测与使用说明](docs/random-forest-training.md#v4-空间上下文与建筑精细化)。

打开[错误分析与纠错](http://127.0.0.1:8501/?case=geoai&view=errors)，选择错分类型，放大后在原图圈选、选正确类别并保存。回到实验室启用「加入人工纠错对照」，或在 V4 训练命令后加 `--feedback`。样本保存在本机 `.local/feedback/`，可以撤回。反馈使用的验证图整张退出本轮评估，留出与上海测试影像只读。

要复现 V3，选择「建筑专项对比」，用相同的影像划分和树参数训练四组模型。原来的多城市像素模型是本轮基线，另外三组分别开启困难样本挖掘、超像素区域识别（OBIA）和两者组合。首次使用新版本请重新运行 `conda run -n case python -m pip install -r requirements.txt` 安装 scikit-image。

```bash
conda run -n case python -m scripts.train_forest --multicity --building-grid --controls --holdout
```

按验证集建筑 F1 选模型，巴黎原始随机森林和 FasterSeg 仅作参照。选模后使用休斯敦和帕卢复测获选模型和对照，含本轮像素基线。勾选「查看超像素分区和建筑错分图」可查看同一影像的分区、漏检和误报。准备上海数据后，可点击「在上海复测本次实验」检查各组模型的建筑表现。也可以在终端运行 `conda run -n case python -m scripts.compare_shanghai <实验编号>`。

本机首轮建筑专项实验中，OBIA 的建筑 F1 在 14 张验证图上从 59.86% 提高到 63.70%，在上海 8 张应用图上从 32.09% 提高到 41.59%，在休斯敦和帕卢两张留出图上从 24.29% 降至 22.93%。默认解译版本仍保留巴黎基线。数据划分、结果解读和复现步骤见[建筑专项实验](docs/random-forest-training.md#建筑专项实验)。

若想复现上一阶段的八组特征实验，切换到「特征组合对比」，勾选多尺度、颜色和纹理，关闭困难样本和 OBIA。命令行运行 `conda run -n case python -m scripts.train_forest --multicity --grid --controls --holdout`。

50 张训练影像覆盖巴黎、奥斯汀、东京、维也纳、墨尔本、阿克拉、里约热内卢与亚琛。14 张验证图用于选模型。新影像取自 [OpenEarthMap 官方压缩包](https://zenodo.org/records/7223446)，脚本按字节范围读取约 103 MB，校验每个文件的 SHA-256。各城市影像来源与使用条件见[官方署名表](https://open-earth-map.org/attribution.html)。

每次训练都将各候选模型和报告保存到 `.local/models/experiments/<实验编号>/`。解译页的「随机森林版本」按原始模型、多城市特征优化、建筑物专项优化、空间上下文与建筑精细化分组。★ 标出各轮训练的获选版本，新模型不会覆盖基线。

打开[模型对比](http://127.0.0.1:8501/?case=geoai&view=compare)，选择评估范围和指标，就能比较同一批影像上各版随机森林和 FasterSeg 的得分。条形图默认按得分排序，也能按版本分组。实际实验结果、采样方法、特征计算及对照限制见[随机森林训练实战](docs/random-forest-training.md)。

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

脚本从 [SpaceNet 2 上海公开数据](https://spacenet.ai/shanghai/)下载并校验 8 对原始 TIFF 和建筑 GeoJSON，合计约 23 MB，存入 Git 忽略的 `.local/shanghai/`。其中 `shanghai_1001` 和 `shanghai_1671` 的参考建筑标注为空，可用于观察建筑误报。两种模型使用相同的影像，按每个波段的第 2 至第 98 百分位把 16 位 RGB 拉伸到 8 位。像素检查同时显示选中位置的原始波段值。

预测保留建筑类别，其余类别合并为非建筑。精度统计使用栅格化的原始建筑面，复核地图展示参考矢量轮廓。公开的 [OpenEarthMap 来源说明](https://open-earth-map.org/attribution.html)列出了 SpaceNet 上海影像，因此这批影像用于应用测试。模型的独立对照使用前文的休斯敦和帕卢瓦片。

## 开发

```bash
conda run -n case python -m pytest -q
```

- `app.py` 和 `case_core/case_registry.py` 提供门户、案例注册和能力发现。
- `case_core/geoai_demo.py` 提供交互页面，`case_core/segmentation.py` 负责影像读取、模型训练、推理、评估和矢量化。
- `case_core/oem_data.py` 固定样本划分，`scripts/oem.py` 下载和校验样本。

`case_core.case_registry.invoke_case(case_id, capability, payload)` 是预留的跨案例入口，目前校验能力名并返回请求结构。新增案例时注册 `CaseDefinition` 并接入对应的页面即可。后续可在保持能力名稳定的前提下接入实际处理函数。

## 系统管理

[大模型配置](http://127.0.0.1:8501/?admin=settings)支持百度千帆、DeepSeek 和自定义兼容接口。选择提供方，填写完整请求 URL、API Key 和模型 ID，测试通过后再保存。详见[接入说明、提示词管理及用量统计](docs/llm.md)。未配置密钥时两个案例仍可离线分析。

## V2.0 至 V2.5

[建筑变化工作区](http://127.0.0.1:8501/?case=building-change)支持八图联动、精度解读、多模型融合、人工修改与补绘、GIS 成果导出和反馈训练。[操作说明与实测结论](docs/building-change.md)包含复现命令。使用现有环境升级时重新安装 requirements-change.txt，已包含模型配置及表格、GIS 导出依赖。[用量统计](http://127.0.0.1:8501/?admin=usage)按案例、模块、任务类型、实例及单次请求追踪输入和输出。
