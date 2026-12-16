# 训练规模与自动纠错实验

更新于 2026-12-16。进入「AI工作实验台 → GeoAI遥感智能解译 → 算法优化实验室」。

- [训练规模对比](http://127.0.0.1:8501/?case=geoai&view=training&lab=scale)可以单选，也可以一次勾选多档。图表随选择更新，点击训练才会启动计算。每档独立保存，重跑不会覆盖旧模型。
- [自动纠错实验](http://127.0.0.1:8501/?case=geoai&view=training&lab=feedback)从 50 张训练图的参考标注中自动筛选错分区域，比较加权前后效果。
- 「策略优化与实验记录」保留原来的巴黎 8 张、多城市 50 张、手动纠错、参数调整及 FasterSeg 对照。要查看旧轮次、下载模型或检查单张错分，在这里选择相应实验记录。

## 先看结果

表中每行都取 V4.6 空间上下文与几何增强模型。每轮还会训练 V4.0 区域基线。即使基线获选，规模对比也仍用 V4.6。三个 F1 分别在不同的影像上计算，比较时沿同一列向下看。

|训练图|地区|训练区域|验证建筑 F1|留出建筑 F1|上海建筑 F1|验证道路误报率 ↓|验证小建筑召回率 ↑|
|---:|---:|---:|---:|---:|---:|---:|---:|
|50|8|98,530|66.66%|25.70%|41.82%|17.87%|53.52%|
|200|74|399,734|66.24%|27.00%|46.67%|13.53%|42.93%|
|1000|74|599,214|65.33%|29.90%|47.80%|12.40%|40.25%|

从 50 张到 1000 张，上海建筑 F1 提高 5.98 个百分点，道路误报率降低 5.47 个百分点，但小建筑召回率降低 13.27 个百分点。若重点在上海，可先看 1000 张版。若重点是尽量找全小建筑，应同时看 50 张版的错分图。道路标注无法单独区分汽车，不能把道路误报率直接理解成车辆误判率。

三档还改变了地区覆盖、选图偏好和采样上限。这些结果不能单独证明增加图片数量带来了多少收益。验证集固定为 14 张。另用休斯敦和帕卢各 1 张做留出测试，用 SpaceNet 2 的 8 张上海图做建筑应用测试。留出与上海数据均不参与训练和选模，样本少，不能代表整座城市。所有汇总分先合并像素计数再计算，不对各图得分做简单平均。小建筑按参考标注中面积小于 50 平方米的连通区域统计。

## 新电脑从哪里开始

使用 Python 3.12。以下命令在项目根目录执行，先建立独立环境。依赖清单固定本次实测的直接依赖和主要数值计算库。安装依赖需要可访问的软件源，迁移包没有包含 Python 运行环境。规模实验无需 PyTorch。

```bash
conda create -n case python=3.12 -y
conda activate case
python -m pip install -r requirements-scale.txt
```

**有迁移包时**，先在迁移包所在目录核对校验值并克隆项目，再执行上面的环境安装命令。已有项目可跳过克隆，建议用新目录避免旧实验混入。

```bash
shasum -a 256 -c SHA256SUMS
git clone case-collections.bundle case-collections
cd case-collections
```

在新的项目根目录执行以下命令。数据包只含固定影像与标注。模型包可选，只有明确可信的来源才可以解压和加载 joblib 模型。模型包包括三档规模实验和 50 张自动纠错对照。没有复制人工样本库、下载凭据或特征缓存。

```bash
unzip -n ../geoai-data.zip
unzip -n ../geoai-models.zip
python -m scripts.oem_scale --size 1000 --offline
python -m pytest -q
streamlit run app.py --server.address 127.0.0.1
```

**没有迁移包时**，在已有代码和环境中执行以下命令。只想先试小规模，可把 1000 换成 50。下载中断后重复同一命令，已通过 SHA-256 校验的文件会跳过。也可以添加 `--archive /路径/OpenEarthMap.zip` 读取本地官方压缩包，缺少的外部测试影像仍会联网获取。

```bash
python -m scripts.oem_scale --size 1000
```

准备程序读取 [OpenEarthMap 官方归档](https://zenodo.org/records/7223446) 的划分，分段读取需要的文件并先校验再写入。固定清单见 [oem_scale.json](../case_core/oem_scale.json)。外部数据沿用项目已锁定的 [FasterSeg 示例](../scripts/fasterseg.py) 和 [上海影像](../case_core/spacenet.py)。图像与标注存放在 Git 忽略的 `.local/oem-scale/data`、`.local/oem-test`、`.local/shanghai`，同时补齐主案例缺少的基础训练图和验证图。额外的巴黎留出图及 FasterSeg 权重按 [README](../README.md) 单独准备。数据授权以原始来源为准，迁移包供个人换机使用。

## 重训与复核

```bash
# 只跑一档
python -m scripts.scale_experiment --sizes 200
# 从小到大分别训练，另加一次 50 张自动纠错对照
python -m scripts.scale_experiment --sizes 50 200 1000 --feedback
# 用命令输出的具体实验目录复测，也可一次传多个
python -m scripts.verify_scale .local/models/experiments/实验编号
```

命令行与界面调用[同一入口](../case_core/scale_experiment.py)。每档保存到 `.local/models/experiments/<编号>/`，包含模型、候选、训练配置和验证及留出结果 `report.json`、上海复测 `shanghai.json`。新实验不依赖旧编号或软链接。中断后可单独重跑尚未完成的档位。已生成报告但缺少上海结果时，可执行 `python -m scripts.compare_shanghai 实验编号`。完整结果才进入对比页。

[历史对照](../case_core/scale_reference.json)来自 Dot 的原始报告，未安装模型也能查看。「本机」按每档最近一次完整实验取值。旧版规模模型的报告缺少单独计算的留出分，使用 `python -m scripts.verify_scale --register 实验目录` 可在核对清单、配置和复测结果后单独补写 `scale-evaluation.json`，原模型和原报告不变。常规复测不加该参数。跨平台浮点计算可能有细微差异，脚本默认允许汇总指标绝对误差 1e-8，超出时逐项报告。

**重新生成迁移包**可在项目根目录运行以下命令，目标文件需尚不存在。使用 Git bundle 克隆后，默认远端指向本地文件，需要同步原仓库时再自行配置远端。

```bash
git bundle create ../case-collections.bundle main
python -m scripts.scale_pack ../geoai-data.zip --size 1000
python -m scripts.scale_pack ../geoai-models.zip --models .local/models/experiments/实验编号1 .local/models/experiments/实验编号2
(cd .. && shasum -a 256 case-collections.bundle geoai-data.zip geoai-models.zip > SHA256SUMS)
```

## 训练代码导读

1. **选图**。前 50 张沿用原来的八地区清单。以 42 为随机种子，按地区轮流取图补到 200 张。接着用种子 1000 从官方训练划分筛出 1100 张候选，在各地区交替按小建筑像素数和固定随机顺序选取，新增 800 张中有 740 张包含小建筑像素。三档严格按顺序嵌套。运行 `python -m scripts.audit_scale` 可用[候选统计快照](../scripts/oem_screening.json)重放选图，添加 `--remeasure` 会重新读取所有候选标签。日常训练直接读清单，不必重新筛选。
2. **提取与抽样**。[区域训练](../case_core/v4_training.py)把相邻相似像素聚成超像素，目标边长 14 像素，提取多尺度、颜色和纹理特征。每张图每类最多取 600 个区域。1000 张版还要在各类间轮流取样，每图合计最多 600 个，控制内存。训练用 48 棵树、最大深度 15、叶节点至少 3 个样本、随机种子 42。
3. **留折预测**。[磁盘缓存](../case_core/scale_training.py)逐图保存区域编号、特征、抽样索引和随机数状态，中断后能复用特征。每次按训练影像分四折，初判模型对自己没训练过的那一折生成概率，再结合周围区域和几何形状训练最终模型。每轮重新计算这些概率，防止不同训练集间串用。1000 张原始数据约 3 GB，特征缓存另需数 GB，建议预留至少 15 GB。Dot 旧机三档运行约 2、6、24 分钟，仅供估时。
4. **自动反馈**。[筛选脚本](../case_core/auto_feedback.py)在 50 张训练图上对照参考标签，筛选道路或建设空间被当成建筑、小建筑漏检、偏蓝屋顶被判水体等错误。目标类别至少占区域的 80%，错分至少 12 个像素且占比至少 15%。保留可回填且覆盖超像素至少一半的轮廓。每图四类上限依次为 4、3、4、2。样本仅写入该次实验的临时目录与报告，训练权重为 4 倍，不读取或改动人工样本库。用于找错的模型见过这些训练图，效果只用独立数据判断。
5. **看反馈收益**。实际从 49 张图筛出 290 个区域，包括道路误报 122 个、建设空间误报 131 个、小建筑漏检 37 个。没有符合条件的蓝屋顶误判样本。加权后建筑 F1 在验证集从 66.66% 变为 66.22%，留出从 25.70% 变为 26.52%，上海从 41.82% 变为 42.93%。因此保留为可选实验。
