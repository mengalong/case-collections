"""Train, compare and persist reproducible OpenEarthMap random-forest experiments."""

from __future__ import annotations

import hashlib
import json
import platform
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
from zlib import error as ZlibError

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .oem_data import DATA_DIR, PARIS_TEST_TILES, TRAIN_TILES, VALIDATION_TILES, tile_files
from .segmentation import OEM_BUILDING, OEM_NAMES, confusion, pixel_features, predict_oem, read_oem_image, read_oem_labels, scores


EXPERIMENTS = DATA_DIR.parent / "models" / "experiments"
FEATURE_NAMES = ("红", "绿", "蓝", "邻域红均值", "邻域绿均值", "邻域蓝均值", "灰度标准差", "Sobel 梯度")
SAMPLING_NAMES = {"per-class": "按瓦片给各类设上限", "proportional": "按瓦片内原始像素比例"}
OBJECTIVES = {"miou": "mIoU", "building_f1": "建筑 F1"}
TREE_BATCH = 24


@dataclass(frozen=True)
class ForestConfig:
    trees: int = 48
    depth: int = 15
    min_leaf: int = 3
    pixels_per_class: int = 600
    sampling: str = "per-class"
    class_weight: bool = False
    seed: int = 42

    def __post_init__(self):
        limits = {"trees": (1, 256), "depth": (1, 40), "min_leaf": (1, 100),
                  "pixels_per_class": (1, 5000), "seed": (0, 2**32 - 1)}
        for field, (low, high) in limits.items():
            value = getattr(self, field)
            if not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{field} 必须是 {low} 至 {high} 的整数")
        if self.sampling not in SAMPLING_NAMES:
            raise ValueError(f"未知采样策略：{self.sampling}")


def experiment_candidates(config, compare):
    candidates = {"手动配置": config}
    if compare:
        candidates["切换类别权重"] = replace(config, class_weight=not config.class_weight)
        alternate = "proportional" if config.sampling == "per-class" else "per-class"
        candidates["切换采样方式"] = replace(config, sampling=alternate)
        candidates["调整树的数量"] = replace(config, trees=config.trees * 2 if config.trees <= 128 else config.trees // 2)
    return candidates


def _data_manifest(root, tiles):
    def digest(path):
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    return {tile: [digest(path) for path in tile_files(root, tile)] for tile in tiles}


def _sample_training(root, tiles, sampling, cap, seed, emit):
    """Use identical per-tile sample budgets for both sampling modes."""
    rng = np.random.default_rng(seed)
    features, targets = [], []
    for tile in tiles:
        image, label = tile_files(root, tile)
        raster = read_oem_image(image)
        labels = read_oem_labels(label, raster).ravel()
        eligible = np.flatnonzero(raster.valid.ravel() & (labels != 0))
        sampled = []
        budget = 0
        for category in np.unique(labels[eligible]):
            indices = eligible[labels[eligible] == category]
            count = min(len(indices), cap)
            budget += count
            if sampling == "per-class":
                sampled.append(rng.choice(indices, count, replace=False))
        if budget:
            sample = (np.concatenate(sampled) if sampling == "per-class"
                      else rng.choice(eligible, budget, replace=False))
            features.append(pixel_features(raster.image).reshape(-1, len(FEATURE_NAMES))[sample])
            targets.append(labels[sample])
        emit(f"采样 {tile} · {budget:,} / {len(eligible):,} 个已标注的有效像素")
    if not targets or np.unique(np.concatenate(targets)).size < 2:
        raise ValueError("采样结果至少需要两个有效地物类别，请调整采样上限或策略。")
    return np.concatenate(features), np.concatenate(targets)


def _fit(config, features, targets, emit):
    """Grow a single forest in batches so actual completed tree counts are observable."""
    model = RandomForestClassifier(
        max_depth=config.depth, min_samples_leaf=config.min_leaf, random_state=config.seed,
        n_jobs=4, warm_start=True,
    )
    weights = compute_sample_weight("balanced", targets) if config.class_weight else None
    started = perf_counter()
    stages = []
    for trees in [*range(TREE_BATCH, config.trees, TREE_BATCH), config.trees]:
        model.set_params(n_estimators=trees)
        model.fit(features, targets, sample_weight=weights)
        elapsed = round(perf_counter() - started, 3)
        emit(f"训练 · 已完成 {trees} / {config.trees} 棵树 · 累计 {elapsed:.3f} 秒")
        stages.append({"trees": trees, "seconds": elapsed})
    model.set_params(warm_start=False)
    return model, stages


def _summarize(matrix):
    result = scores(matrix, OEM_BUILDING, ignore=0, reference_only=True)
    iou = result["iou"][OEM_BUILDING]
    return {"pixels": int(result["pixels"]), "accuracy": result["accuracy"], "miou": result["miou"],
            "building_iou": float(iou) if np.isfinite(iou) else None, "building_f1": result["f1"]}


def _validate(model, root, tiles, emit):
    """Predict RGB before using labels, then pool pixel counts across validation tiles."""
    pooled = np.zeros((len(OEM_NAMES), len(OEM_NAMES)), dtype=np.int64)
    results = {}
    for tile in tiles:
        image, label = tile_files(root, tile)
        raster = read_oem_image(image)
        reference = read_oem_labels(label, raster)
        prediction, _ = predict_oem(model, raster)
        matrix = confusion(prediction, reference, raster.valid, len(OEM_NAMES), ignore=0)
        pooled += matrix
        results[tile] = _summarize(matrix)
        value = results[tile]["miou"]
        emit(f"验证 {tile} · mIoU " + (f"{value:.2%}" if value is not None else "无有效标注"))
    return _summarize(pooled), results


def run_experiment(config, *, compare=False, objective="miou", data_dir=DATA_DIR, output_dir=EXPERIMENTS,
                   training_tiles=TRAIN_TILES, validation_tiles=VALIDATION_TILES, progress=None):
    """Fit on training tiles, rank on validation tiles and publish one model plus the full report."""
    if objective not in OBJECTIVES:
        raise ValueError(f"未知优化目标：{objective}")
    tiles = (*training_tiles, *validation_tiles)
    if not training_tiles or not validation_tiles or len(set(tiles)) != len(tiles) or set(tiles) & set(PARIS_TEST_TILES):
        raise ValueError("训练与验证需要各自独立的瓦片，且不能包含巴黎留出测试瓦片。")
    candidates = experiment_candidates(config, compare)
    sample_keys = {(item.sampling, item.pixels_per_class, item.seed) for item in candidates.values()}
    total = 2 + len(training_tiles) * len(sample_keys) + sum(
        (item.trees - 1) // TREE_BATCH + 1 + len(validation_tiles) for item in candidates.values()
    )
    messages = []

    def emit(message):
        messages.append(message)
        if progress is not None:
            progress(len(messages), total, message)

    manifest = _data_manifest(data_dir, tiles)
    emit(f"已记录 {len(training_tiles)} 张训练瓦片和 {len(validation_tiles)} 张验证瓦片的文件摘要")
    samples, experiments = {}, {}
    best_name, best_model, best_score = None, None, -1.0
    for name, item in candidates.items():
        def candidate_progress(message):
            emit(f"{name} · {message}")

        key = (item.sampling, item.pixels_per_class, item.seed)
        if key not in samples:
            samples[key] = _sample_training(data_dir, training_tiles, *key, candidate_progress)
        features, targets = samples[key]
        model, stages = _fit(item, features, targets, candidate_progress)
        aggregate, per_tile = _validate(model, data_dir, validation_tiles, candidate_progress)
        experiments[name] = {"config": asdict(item), "samples": len(targets),
                             "class_counts": np.bincount(targets, minlength=len(OEM_NAMES)).tolist(),
                             "tree_stages": stages, "validation": aggregate, "validation_tiles": per_tile}
        value = aggregate[objective]
        if value is not None and value > best_score:
            best_name, best_model, best_score = name, model, value
    if best_model is None:
        raise ValueError(f"验证集上无法计算 {OBJECTIVES[objective]}，请检查参考标注或选择其他优化目标。")
    if manifest != _data_manifest(data_dir, tiles):
        raise ValueError("训练期间瓦片文件发生变化，请重新运行。")

    run_id = uuid4().hex[:12]
    report = {
        "format": 1, "id": run_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "objective": objective, "winner": best_name, "training_tiles": training_tiles, "validation_tiles": validation_tiles,
        "data_sha256_image_then_label": manifest, "experiments": experiments, "log": messages,
        "pipeline_sha256": hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name("segmentation.py").read_bytes()).hexdigest(),
        "feature_importance": dict(zip(FEATURE_NAMES, best_model.feature_importances_.tolist())),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "joblib": joblib.__version__},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / run_id
    with TemporaryDirectory(dir=output_dir) as temporary:
        staging = Path(temporary) / run_id
        staging.mkdir()
        joblib.dump(best_model, staging / "forest.joblib", compress=3)
        (staging / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        staging.rename(destination)
    emit(f"已保存获选模型和实验报告 · {run_id}")
    return destination


def list_experiments(root=EXPERIMENTS):
    if not root.is_dir():
        return []
    return sorted((entry for entry in root.iterdir() if re.fullmatch(r"[0-9a-f]{12}", entry.name)
                   and (entry / "forest.joblib").is_file() and (entry / "report.json").is_file()),
                  key=lambda entry: (entry / "report.json").stat().st_mtime_ns, reverse=True)


def load_experiment(path):
    try:
        model = joblib.load(path)
    except (OSError, EOFError, ValueError, UnpicklingError, ZlibError) as error:
        raise ValueError(f"实验模型无法读取：{path.parent.name}") from error
    if (not isinstance(model, RandomForestClassifier) or not hasattr(model, "estimators_")
            or model.n_features_in_ != len(FEATURE_NAMES)):
        raise ValueError(f"实验模型格式无效：{path.parent.name}")
    return model
