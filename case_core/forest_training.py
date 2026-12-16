"""Train, compare and persist reproducible OpenEarthMap random-forest experiments."""

from __future__ import annotations

import hashlib
import json
import platform
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import combinations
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
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from .building_metrics import SPECIAL, diagnostic_counts, diagnostic_scores
from .feedback import LIBRARY, load_corrections, split_feedback
from .forest_v4 import BASE, DEFAULT_WEIGHTS, STRATEGIES, columns as v4_columns, stack_needed
from .v4_training import fit_variant, prepare, variants as v4_variants
from .fasterseg import TEST_DIR, TEST_TILES, load_fasterseg, predict_fasterseg
from .forest_checkpoint import load_or_train_forest
from .oem_data import (DATA_DIR, MULTICITY_TRAIN, MULTICITY_VALIDATION, PARIS_TEST_TILES,
                       TRAIN_TILES, VALIDATION_TILES, tile_files)
from .segmentation import (FEATURE_GROUPS, OEM_BUILDING, OEM_NAMES, boundary_f1, confusion,
                           feature_names, forest_features, model_columns, predict_oem, read_oem_image, read_oem_labels, scores)


EXPERIMENTS = DATA_DIR.parent / "models" / "experiments"
SAMPLING_NAMES = {"per-class": "按瓦片给各类设上限", "proportional": "按瓦片内原始像素比例"}
OBJECTIVES = {"miou": "mIoU", "building_f1": "建筑 F1", "accuracy": "像素准确率"}
TREE_BATCH = 24
PIXEL_BASE = "像素基线"


@dataclass(frozen=True)
class ForestConfig:
    trees: int = 48
    depth: int = 15
    min_leaf: int = 3
    pixels_per_class: int = 600
    sampling: str = "per-class"
    class_weight: bool = False
    seed: int = 42
    groups: tuple[str, ...] = ()
    hard_mining: bool = False
    region_size: int = 0
    strategies: tuple[str, ...] = ()
    error_weights: tuple[float, ...] = DEFAULT_WEIGHTS
    feedback: bool = False
    feedback_weight: float = 4.

    def __post_init__(self):
        feature_names(self.groups)
        if tuple(k for k in STRATEGIES if k in self.strategies) != self.strategies:
            raise ValueError("V4 策略名称或顺序无效")
        if len(self.error_weights) != len(DEFAULT_WEIGHTS) or not all(1 <= w <= 20 for w in (*self.error_weights, self.feedback_weight)):
            raise ValueError("各专项与纠错权重需在 1 至 20 之间")
        if type(self.region_size) is not int or (self.region_size != 0 and not 6 <= self.region_size <= 48):
            raise ValueError("超像素目标边长应为 6 至 48 像素，0 表示关闭")
        limits = {"trees": (1, 256), "depth": (1, 40), "min_leaf": (1, 100),
                  "pixels_per_class": (1, 5000), "seed": (0, 2**32 - 1)}
        for field, (low, high) in limits.items():
            value = getattr(self, field)
            if not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{field} 必须是 {low} 至 {high} 的整数")
        if self.sampling not in SAMPLING_NAMES:
            raise ValueError(f"未知采样策略：{self.sampling}")


SCALE_CONFIG = ForestConfig(groups=("multiscale", "color", "texture"),
                            strategies=("context", "geometry"), region_size=14)


def experiment_candidates(config, compare):
    if compare in ("v4", "v4-pair"):
        if not config.region_size or config.hard_mining:
            raise ValueError("V4 需要超像素，困难样本请使用分类挖掘")
        return v4_variants(config, compare == "v4")
    if config.strategies or config.feedback:
        raise ValueError("请使用 V4 实验方式")
    if compare == "building":
        base = replace(config, hard_mining=False, region_size=0)
        variants = {PIXEL_BASE: base}
        if config.hard_mining:
            variants["困难样本"] = replace(base, hard_mining=True)
        if config.region_size:
            variants["OBIA"] = replace(base, region_size=config.region_size)
            if config.hard_mining:
                variants["OBIA + 困难样本"] = config
        return variants
    if compare == "features":
        return {
            " + ".join(FEATURE_GROUPS[key] for key in subset) or "基础特征": replace(config, groups=subset)
            for size in range(len(config.groups) + 1)
            for subset in combinations(config.groups, size)
        }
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


def _sample_training(root, tiles, sampling, cap, seed, emit, groups=(), region_size=0):
    """Use identical per-tile sample budgets for both sampling modes."""
    rng = np.random.default_rng(seed)
    features, targets, tile_ids = [], [], []
    for tile_index, tile in enumerate(tiles):
        image, label = tile_files(root, tile)
        raster = read_oem_image(image)
        labels = read_oem_labels(label, raster)
        cube = forest_features(raster.image, groups)
        if region_size:
            from .obia import describe_regions, superpixels, training_targets
            ids = superpixels(raster.image, raster.valid, region_size)
            labels = training_targets(ids, labels, len(OEM_NAMES))
            lookup = describe_regions(ids, cube, region_size)
            eligible = np.flatnonzero(labels)
        else:
            labels = labels.ravel()
            eligible = np.flatnonzero(raster.valid.ravel() & (labels != 0))
            lookup = cube.reshape(-1, cube.shape[-1])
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
            features.append(lookup[sample])
            targets.append(labels[sample])
            tile_ids.append(np.full(len(sample), tile_index, dtype=np.int32))
        del lookup, cube
        unit = "超像素区域" if region_size else "有效像素"
        emit(f"采样 {tile} · {budget:,} / {len(eligible):,} 个{unit}")
    if not targets or np.unique(np.concatenate(targets)).size < 2:
        raise ValueError("采样结果至少需要两个有效地物类别，请调整采样上限或策略。")
    return np.concatenate(features), np.concatenate(targets), np.concatenate(tile_ids)


def _mine(config, features, targets, tile_ids, emit):
    """Score each training sample with trees that have never seen its source tile."""
    folds = min(4, len(np.unique(tile_ids)))
    if folds < 2:
        raise ValueError("困难样本挖掘至少需要两张有标注的训练图")
    started = perf_counter()
    predictions = np.empty_like(targets)
    for fit, check in GroupKFold(folds).split(features, targets, groups=tile_ids):
        pilot = RandomForestClassifier(
            n_estimators=min(24, config.trees), max_depth=config.depth, min_samples_leaf=config.min_leaf,
            class_weight="balanced" if config.class_weight else None, random_state=config.seed, n_jobs=4,
        )
        pilot.fit(features[fit], targets[fit])
        predictions[check] = pilot.predict(features[check])
    missed = (targets == OEM_BUILDING) & (predictions != OEM_BUILDING)
    extra = (targets != OEM_BUILDING) & (predictions == OEM_BUILDING)
    weights = np.ones(len(targets))
    weights[missed], weights[extra] = 2.0, 1.5
    report = {"folds": folds, "missed": int(missed.sum()), "false_positives": int(extra.sum()),
              "miss_weight": 2.0, "false_positive_weight": 1.5, "seconds": round(perf_counter()-started, 3)}
    emit(f"按训练图分 {folds} 折挖掘 · 建筑漏检 {missed.sum():,}，误报 {extra.sum():,}")
    return weights, report


def _fit(config, features, targets, emit, hard_weights=None):
    """Grow a single forest in batches so actual completed tree counts are observable."""
    model = RandomForestClassifier(
        max_depth=config.depth, min_samples_leaf=config.min_leaf, random_state=config.seed,
        n_jobs=4, warm_start=True,
    )
    weights = compute_sample_weight("balanced", targets) if config.class_weight else None
    if hard_weights is not None:
        weights = hard_weights if weights is None else weights * hard_weights
    started = perf_counter()
    stages = []
    for trees in [*range(TREE_BATCH, config.trees, TREE_BATCH), config.trees]:
        model.set_params(n_estimators=trees)
        model.fit(features, targets, sample_weight=weights)
        elapsed = round(perf_counter() - started, 3)
        emit(f"训练 · 已完成 {trees} / {config.trees} 棵树 · 累计 {elapsed:.3f} 秒")
        stages.append({"trees": trees, "seconds": elapsed})
    model.set_params(warm_start=False)
    model.geoai_groups_ = config.groups
    model.geoai_region_size_ = config.region_size
    model.geoai_feature_names_ = model_columns(config.groups, config.region_size)
    return model, stages


def _summarize(matrix):
    result = scores(matrix, OEM_BUILDING, ignore=0, reference_only=True)
    iou = result["iou"][OEM_BUILDING]
    return {"pixels": int(result["pixels"]), "accuracy": result["accuracy"], "miou": result["miou"],
            "building_iou": float(iou) if np.isfinite(iou) else None, "building_f1": result["f1"],
            "precision": result["precision"], "recall": result["recall"]}


def _validate(model, root, tiles, emit, predict=predict_oem):
    """Predict RGB before using labels, then pool pixel counts across validation tiles."""
    pooled = np.zeros((len(OEM_NAMES), len(OEM_NAMES)), dtype=np.int64)
    counts = np.zeros((len(SPECIAL), 2), dtype=np.int64)
    results = {}
    for tile in tiles:
        image, label = tile_files(root, tile)
        raster = read_oem_image(image)
        reference = read_oem_labels(label, raster)
        start = perf_counter()
        prediction, _ = predict(model, raster)
        elapsed = perf_counter() - start
        matrix = confusion(prediction, reference, raster.valid, len(OEM_NAMES), ignore=0)
        pooled += matrix
        tile_counts = diagnostic_counts(raster, reference, prediction)
        counts += tile_counts
        results[tile] = {**_summarize(matrix), **diagnostic_scores(tile_counts)}
        results[tile]["inference_seconds"] = round(elapsed, 4)
        results[tile]["boundary_f1"] = boundary_f1(
            prediction == OEM_BUILDING, reference == OEM_BUILDING, raster.valid & (reference != 0), tolerance=2,
        )
        value, f1 = results[tile]["miou"], results[tile]["building_f1"]
        details = f"建筑 F1 {f1:.2%} · " if f1 is not None else ""
        emit(f"验证 {tile} · {details}" + (f"mIoU {value:.2%}" if value is not None else "无有效标注"))
    summary = {**_summarize(pooled), **diagnostic_scores(counts)}
    boundaries = [item["boundary_f1"] for item in results.values() if item["boundary_f1"] is not None]
    summary["boundary_f1"] = float(np.mean(boundaries)) if boundaries else None
    summary["inference_seconds"] = sum(row["inference_seconds"] for row in results.values()) / len(results)
    return summary, results


def run_experiment(config, *, compare=False, objective="miou", data_dir=DATA_DIR, output_dir=EXPERIMENTS,
                   training_tiles=TRAIN_TILES, validation_tiles=VALIDATION_TILES, progress=None,
                   controls=False, fasterseg=False, holdout=False, feedback_dir=LIBRARY, benchmark=None, scratch=None):
    """Choose RF candidates on validation only. Run external checks after selection."""
    if objective not in OBJECTIVES:
        raise ValueError(f"未知优化目标：{objective}")
    if fasterseg and not controls:
        raise ValueError("启用 FasterSeg 时也需要保留原始随机森林对照")
    tiles = (*training_tiles, *validation_tiles)
    if (not training_tiles or not validation_tiles or len(set(tiles)) != len(tiles)
            or set(tiles) & set((*PARIS_TEST_TILES, *TEST_TILES))
            or set(training_tiles) & set(MULTICITY_VALIDATION)
            or set(validation_tiles) & set(MULTICITY_TRAIN)):
        raise ValueError("训练与验证需要各自独立，不能混用验证瓦片和留出测试瓦片。")
    candidates = experiment_candidates(config, compare)
    if benchmark:
        if (compare != "v4-pair" or objective != "building_f1" or not holdout
                or config != replace(SCALE_CONFIG, feedback=benchmark == "auto")
                or benchmark == "scale" and scratch is None):
            raise ValueError("规模与自动反馈对照必须使用固定的模型和评估设置")
    if benchmark == "auto":
        candidates["V4.7 自动反馈"] = candidates.pop("V4.7 人工反馈")
    v4 = BASE in candidates
    baseline = BASE if v4 else PIXEL_BASE
    rows, moved = [], ()
    if config.feedback:
        rows, moved, validation_tiles = split_feedback(load_corrections(feedback_dir), training_tiles, validation_tiles)
    sample_keys = {(item.sampling, item.pixels_per_class, item.seed, item.region_size) for item in candidates.values()}
    total = 2 + len(training_tiles) * len(sample_keys) + sum(
        (item.trees - 1) // TREE_BATCH + 1 + len(validation_tiles) + int(item.hard_mining) for item in candidates.values()
    )
    if v4:
        total += len(moved) + sum(int("targeted" in c.strategies) + int("verify" in c.strategies) for c in candidates.values())
        if stack_needed(config.strategies) or "targeted" in config.strategies:
            total += min(4, len(training_tiles))
    total += (int(controls) + int(fasterseg)) * len(validation_tiles)
    if holdout:
        total += ((len(candidates) if benchmark else 1) + int(controls) + int(fasterseg)) * len(TEST_TILES)
    messages = []

    def emit(message):
        messages.append(message)
        if progress is not None:
            progress(len(messages), total, message)

    source_ids = tuple(dict.fromkeys((*tiles, *(TRAIN_TILES if controls else ()))))
    manifest = _data_manifest(data_dir, source_ids)
    cap = 600 if benchmark == "scale" and len(training_tiles) == 1000 else None
    if benchmark:
        from .scale_data import MANIFEST, training
        if (benchmark not in ("scale", "auto") or tuple(training_tiles) != training(len(training_tiles))
                or tuple(validation_tiles) != MULTICITY_VALIDATION or moved
                or (benchmark == "auto" and len(training_tiles) != 50)
                or any(sha != MANIFEST["sha256_image_then_label"][tile] for tile, sha in manifest.items())):
            raise ValueError("规模实验与固定训练、验证清单不一致")
    if any(manifest[row["tile"]][0] != row["image_sha256"] for row in rows):
        raise ValueError("纠错对应的影像已变化，请检查样本库")
    test_manifest = _data_manifest(TEST_DIR, TEST_TILES) if holdout else {}
    if benchmark and test_manifest != MANIFEST["test_sha256"]:
        raise ValueError("留出测试图与固定清单不一致")
    emit(f"已记录 {len(training_tiles)} 张训练瓦片和 {len(validation_tiles)} 张验证瓦片的文件摘要")
    samples, experiments = {}, {}
    if v4:
        if benchmark == "scale":
            from .scale_training import prepare_disk
            prepared = prepare_disk(config, data_dir, training_tiles, emit, scratch, cap)
        else:
            prepared = prepare(config, data_dir, training_tiles, moved, rows, emit)
        if stack_needed(config.strategies) or "targeted" in config.strategies:
            total -= min(4, len(training_tiles)) - prepared[2]
    best_name, best_model, best_score = None, None, -1.0
    run_id = uuid4().hex[:12]
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / run_id
    with TemporaryDirectory(dir=output_dir) as temporary:
        staging = Path(temporary) / run_id
        staging.mkdir()
        for index, (name, item) in enumerate(candidates.items()):
            def candidate_progress(message):
                emit(f"{name} · {message}")

            corrected = 0
            if v4:
                model, stages, targets, mining, corrected = fit_variant(item, prepared, candidate_progress, _fit)
                names = model.geoai_feature_names_
            else:
                key = (item.sampling, item.pixels_per_class, item.seed, item.region_size)
                if key not in samples:
                    samples[key] = _sample_training(data_dir, training_tiles, item.sampling, item.pixels_per_class,
                                                    item.seed, candidate_progress, config.groups, item.region_size)
                # All subsets share the same sampled positions, labels and base features.
                features, targets, tile_ids = samples[key]
                all_columns = model_columns(config.groups, item.region_size)
                names = model_columns(item.groups, item.region_size)
                inputs = features if names == all_columns else features[:, [all_columns.index(col) for col in names]]
                hard_weights, mining = None, None
                if item.hard_mining:
                    hard_weights, mining = _mine(item, inputs, targets, tile_ids, candidate_progress)
                model, stages = _fit(item, inputs, targets, candidate_progress, hard_weights)
            aggregate, per_tile = _validate(model, data_dir, validation_tiles, candidate_progress)
            path = staging / f"candidate-{index}.joblib"
            joblib.dump(model, path, compress=3)
            experiments[name] = {
                "config": asdict(item), "corrected_regions": corrected, "samples": len(targets), "model_file": path.name,
                "sample_unit": "区域" if item.region_size else "像素", "mining": mining,
                "model_bytes": path.stat().st_size, "feature_count": len(names),
                "feature_importance": dict(zip(names, model.feature_importances_.tolist())),
                "class_counts": np.bincount(targets, minlength=len(OEM_NAMES)).tolist(),
                "tree_stages": stages, "validation": aggregate, "validation_tiles": per_tile,
            }
            value = aggregate[objective]
            if value is not None and value > best_score:
                best_name, best_model, best_score = name, model, value
        if best_model is None:
            raise ValueError(f"验证集上无法计算 {OBJECTIVES[objective]}，请检查参考标注或选择其他优化目标。")
        winner = experiments[best_name]
        (staging / winner["model_file"]).rename(staging / "forest.joblib")
        winner["model_file"] = "forest.joblib"
        if holdout and not benchmark and baseline in experiments and best_name != baseline:
            total += len(TEST_TILES)
        references = {}
        if controls:
            references["原始随机森林 · 巴黎"] = (load_or_train_forest(data_dir, TRAIN_TILES).model, predict_oem)
        if fasterseg:
            references["FasterSeg"] = (load_fasterseg(), predict_fasterseg)
        benchmarks, external = {}, {}
        for label, (model, infer) in references.items():
            summary, details = _validate(model, data_dir, validation_tiles, lambda msg: emit(f"{label} · {msg}"), infer)
            benchmarks[label] = {"validation": summary, "validation_tiles": details}
        if holdout:
            checks = {best_name: (best_model, predict_oem), **references}
            if benchmark:
                for key, result in experiments.items():
                    if key != best_name:
                        checks[key] = (load_experiment(staging / result["model_file"]), predict_oem)
            elif baseline in experiments and best_name != baseline:
                checks[baseline] = (load_experiment(staging / experiments[baseline]["model_file"]), predict_oem)
            for label, (model, infer) in checks.items():
                summary, details = _validate(model, TEST_DIR, TEST_TILES, lambda msg: emit(f"留出测试 · {label} · {msg}"), infer)
                external[label] = {"summary": summary, "tiles": details}
        if (manifest != _data_manifest(data_dir, source_ids)
                or (holdout and test_manifest != _data_manifest(TEST_DIR, TEST_TILES))):
            raise ValueError("训练期间瓦片文件发生变化，请重新运行。")
        pipeline = ("forest_training", "segmentation", "obia", "forest_v4", "v4_training", "building_metrics", "feedback")
        if benchmark:
            pipeline += ("scale_training", "scale_data", "scale_experiment", "auto_feedback")
        report = {
            "benchmark": benchmark, "max_sampled_regions_per_tile": cap,
            "feedback": rows, "excluded_validation": moved,
            "format": 4 if v4 else 3, "id": run_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "objective": objective, "winner": best_name, "training_tiles": training_tiles, "validation_tiles": validation_tiles,
            "data_sha256_image_then_label": manifest, "experiments": experiments, "log": messages,
            "controls": benchmarks, "holdout": external, "holdout_sha256": test_manifest,
            "pipeline_sha256": hashlib.sha256(b"".join(
                Path(__file__).with_name(f"{name}.py").read_bytes() for name in pipeline)).hexdigest(),
            "feature_importance": winner["feature_importance"],
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                         "joblib": joblib.__version__, "scikit-image": version("scikit-image") if config.region_size else None},
        }
        (staging / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        staging.rename(destination)
    emit(f"已保存全部候选模型和实验报告 · {run_id}")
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
    columns = model_columns(getattr(model, "geoai_groups_", ()), getattr(model, "geoai_region_size_", 0))
    if hasattr(model, "geoai_strategies_"):
        columns = v4_columns(model.geoai_groups_, model.geoai_region_size_, model.geoai_strategies_)
        if stack_needed(model.geoai_strategies_) and not hasattr(model, "geoai_pilot_"):
            raise ValueError("V4 初判模型缺失")
        if "verify" in model.geoai_strategies_ and not hasattr(model, "geoai_verifier_"):
            raise ValueError("V4 建筑判别模型缺失")
    if (not isinstance(model, RandomForestClassifier) or not hasattr(model, "estimators_")
            or model.n_features_in_ != len(columns) or getattr(model, "geoai_feature_names_", feature_names()) != columns):
        raise ValueError(f"实验模型格式无效：{path.parent.name}")
    return model
