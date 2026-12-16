"""把本地训练记录整理成可加载的版本，以及使用同一批参考图的评估结果。"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from .forest_v4 import BASE, STRATEGIES
from .forest_training import OBJECTIVES, PIXEL_BASE
from .oem_data import TRAIN_TILES
from .segmentation import FEATURE_GROUPS, feature_names


STAGES = ("原始模型", "多城市特征优化", "建筑物专项优化", "空间上下文与建筑精细化")
CONTROLS = {"原始随机森林 · 巴黎": "", "FasterSeg": "FasterSeg"}
FEATURES = {
    (): "多城市基础模型", ("multiscale",): "多尺度增强", ("color",): "颜色增强",
    ("texture",): "纹理增强", ("multiscale", "color"): "多尺度＋颜色",
    ("multiscale", "texture"): "多尺度＋纹理", ("color", "texture"): "颜色＋纹理",
    ("multiscale", "color", "texture"): "综合特征增强",
}
BUILDING = ("像素基线", "困难样本增强", "超像素区域识别（OBIA）", "区域识别＋困难样本")


@dataclass
class Version:
    code: str
    title: str
    path: Path | None = None
    created: str = ""
    winner: str = ""
    training: int = len(TRAIN_TILES)
    features: int = len(feature_names())
    config: dict = field(default_factory=dict)
    feedback_tiles: tuple = ()

    @property
    def label(self):
        return f"{self.code} {self.title}" + (" ★" if self.winner else "")


@dataclass
class Evaluation:
    kind: str
    tiles: tuple
    scores: dict = field(default_factory=dict)

    @property
    def label(self):
        if self.kind == "单图":
            return f"单张影像 · {self.tiles[0]}"
        return f"{self.kind} · {len(self.tiles)} 张"


def _strategy(report, name, config):
    if BASE in report["experiments"]:
        code, title = name.split(" ", 1)
        if code in ("V4.6", "V4.7") and config["strategies"]:
            short = {"metric": "尺寸", "geometry": "几何", "context": "上下文", "targeted": "分类加权", "verify": "二次判别"}
            parts = config["strategies"]
            title = (title + " · " if code == "V4.7" else "") + (
                "五项组合" if len(parts) == len(STRATEGIES) else "＋".join(short[k] for k in parts)
            )
        if code in ("V4.0", "V4.1", "V4.2", "V4.3", "V4.4", "V4.5", "V4.6", "V4.7"):
            title += f" · {len(report['training_tiles'])} 张训练版"
        return code, title
    region, mining = bool(config.get("region_size")), bool(config.get("hard_mining"))
    groups = tuple(key for key in FEATURE_GROUPS if key in config.get("groups", ()))
    paris = all(tile.startswith("paris_") for tile in report["training_tiles"])
    if PIXEL_BASE in report["experiments"] or region or mining:
        index = 2 * region + mining
        code, title = f"V3.{index}", BUILDING[index]
    elif paris and not groups:
        if config.get("sampling") == "proportional":
            return "V1.1", "巴黎比例采样" + (f" · {name}" if name != "切换采样方式" else "")
        return "V1.2", f"巴黎{name}"
    else:
        code, title = f"V2.{tuple(FEATURES).index(groups)}", FEATURES[groups]
    if paris:
        title = "巴黎 · " + title
    if name in ("手动配置", "切换采样方式", "切换类别权重", "调整树的数量"):
        title += f" · {name}"
    elif PIXEL_BASE not in report["experiments"] and (region or mining):
        title += f" · {name}"
    return code, title


def _versions(run, report):
    created = datetime.fromisoformat(report["created_at"]).astimezone(ZoneInfo("Asia/Shanghai"))
    for name, result in report["experiments"].items():
        best = name == report["winner"]
        filename = result.get("model_file", "forest.joblib" if best else "")
        match = re.fullmatch(r"candidate-(\d+)\.joblib", filename)
        if not (match or filename == "forest.joblib") or not (run / filename).is_file():
            continue
        key = f"{run.name}-{match[1]}" if match else run.name
        config = result["config"]
        objective = OBJECTIVES[report["objective"]] if best and len(report["experiments"]) > 1 else ""
        yield name, key, Version(
            *_strategy(report, name, config), path=run / filename, created=created.strftime("%Y-%m-%d %H:%M:%S"),
            winner=objective, training=len(report["training_tiles"]) + (len(report.get("excluded_validation", [])) if config.get("feedback") else 0),
            features=result.get("feature_count", len(feature_names())), config=config,
            feedback_tiles=tuple(report.get("excluded_validation", [])) if config.get("feedback") else (),
        )


def _add_scores(scopes, kind, results, keys, manifest, current):
    # 只比较同一组影像及标注。上海旧报告只记录瓦片名，没有文件摘要。
    validation = kind.endswith("验证")
    for name, result in results.items():
        if name not in keys:
            continue
        details = result["validation_tiles" if validation else "tiles"]
        tiles = tuple(sorted(details))
        if not tiles:
            continue

        def add(group, ids, metrics):
            signature = tuple((tile, tuple(manifest.get(tile, ()))) for tile in ids)
            scope = scopes.setdefault((group, signature), Evaluation(group, ids))
            # 不同实验会重复评测两个固定对照，优先使用最新记录。
            scope.scores.setdefault(keys[name], metrics)

        add(kind, tiles, result["validation" if validation else "summary"])
        if current in details:
            add("单图", (current,), details[current])


def read_catalog(runs, current=None):
    versions = {"": Version("V1.0", "巴黎基础模型")}
    scopes = {}
    for run in runs:
        try:
            report = json.loads((run / "report.json").read_text())
            entries = list(_versions(run, report))
            keys = dict(CONTROLS)
            for name, key, version in entries:
                versions[key] = version
                keys[name] = key
            kind = "巴黎验证" if all(t.startswith("paris_") for t in report["validation_tiles"]) else "多城市验证"
            _add_scores(scopes, kind, {**report["experiments"], **report.get("controls", {})},
                        keys, report["data_sha256_image_then_label"], current)
            _add_scores(scopes, "跨城市留出测试", report.get("holdout", {}), keys,
                        report.get("holdout_sha256", {}), current)
            if (run / "shanghai.json").is_file():
                _add_scores(scopes, "上海应用测试", json.loads((run / "shanghai.json").read_text()), keys, {}, current)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # 缺失或损坏的本地记录不应阻止其他模型解译。
    duplicates = Counter(model.label for model in versions.values())
    for model in versions.values():
        if duplicates[model.label] > 1:
            model.title += " · " + model.created
    versions = dict(sorted(versions.items(), key=lambda pair: pair[1].code))
    order = ("多城市验证", "跨城市留出测试", "上海应用测试", "巴黎验证", "单图")
    return versions, sorted(scopes.values(), key=lambda s: (order.index(s.kind), -len(s.tiles)))
