"""共享 V4 区域特征和按影像留折的预测，逐策略训练独立可用的模型。"""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from .feedback import correction_mask
from .forest_v4 import (BASE, ERROR_PAIRS, STRATEGIES, Regions, add_context, aligned_proba, columns,
                        extract, stack_needed)
from .obia import training_targets
from .oem_data import tile_files
from .segmentation import OEM_NAMES, read_oem_image, read_oem_labels


def variants(config, singles=True):
    choices = {BASE: replace(config, strategies=(), feedback=False)}
    if singles or len(config.strategies) == 1:
        for index, (key, title) in enumerate(STRATEGIES.items(), 1):
            if key in config.strategies:
                choices[f"V4.{index} {title}"] = replace(config, strategies=(key,), feedback=False)
    if len(config.strategies) > 1:
        choices["V4.6 综合策略"] = replace(config, feedback=False)
    if config.feedback:
        choices["V4.7 人工反馈"] = config
    return choices


@dataclass
class Sample:
    tile: Regions
    indices: np.ndarray
    labels: np.ndarray
    corrected: np.ndarray


def _sample(config, root, name, rng, corrections, feedback_only):
    image, label = tile_files(root, name)
    raster = read_oem_image(image)
    tile = extract(raster, config.groups, config.region_size, config.strategies)
    labels = np.zeros(len(tile.base), dtype=np.uint8) if feedback_only else training_targets(
        tile.ids, read_oem_labels(label, raster), len(OEM_NAMES))
    picked, budget = [], 0
    for category in np.unique(labels[labels > 0]):
        ids = np.flatnonzero(labels == category)
        count = min(len(ids), config.pixels_per_class)
        budget += count
        if config.sampling == "per-class":
            picked.append(rng.choice(ids, count, replace=False))
    if config.sampling == "proportional" and budget:
        picked.append(rng.choice(np.flatnonzero(labels), budget, replace=False))
    indices = np.concatenate(picked) if picked else np.array([], dtype=int)
    original = Sample(tile, indices, labels[indices], np.zeros(len(indices), bool))
    if not corrections:
        return original, original
    # 只有人工圈选占整个超像素至少一半才覆盖，后保存的标注处理重叠像素。
    revised = np.zeros(tile.ids.shape, dtype=np.uint8)
    for row in corrections:
        revised[correction_mask(row, raster)] = row["category"]
    valid = tile.ids >= 0
    votes = np.bincount(tile.ids[valid] * len(OEM_NAMES) + revised[valid],
                        minlength=len(labels) * len(OEM_NAMES)).reshape(-1, len(OEM_NAMES))
    target = votes[:, 1:].argmax(1) + 1
    chosen = votes[:, 1:].max(1) * 2 >= votes.sum(1)
    labels[chosen] = target[chosen]
    indices = np.concatenate((indices, np.setdiff1d(np.flatnonzero(chosen), indices)))
    return original, Sample(tile, indices, labels[indices], chosen[indices])


def _forest(config):
    return RandomForestClassifier(n_estimators=config.trees, max_depth=config.depth,
                                  min_samples_leaf=config.min_leaf, random_state=config.seed, n_jobs=4,
                                  class_weight="balanced" if config.class_weight else None)


def _context(tile, pilot, strategies):
    add_context(tile, aligned_proba(pilot, tile.base), strategies)


def _stack(config, samples, emit, context_fn=_context):
    """初判模型仅用原始训练样本，反馈地区属于独立折或完全未参与初判训练。"""
    train = [s for s in samples if len(s.indices)]
    folds = min(4, len(train))
    if folds < 2:
        raise ValueError("按图交叉预测至少需要两张有效训练图")
    x = np.concatenate([s.tile.base[s.indices] for s in train])
    y = np.concatenate([s.labels for s in train])
    group = np.repeat(np.arange(len(train)), [len(s.labels) for s in train])
    started = perf_counter()
    for i, (fit, check) in enumerate(GroupKFold(folds).split(x, y, group), 1):
        pilot = _forest(config).fit(x[fit], y[fit])
        for index in np.unique(group[check]):
            tile = train[index].tile
            context_fn(tile, pilot, config.strategies)
        emit(f"按影像交叉预测 {i}/{folds} · 留出 {len(np.unique(group[check]))} 张训练图")
    pilot = _forest(config).fit(x, y)
    for sample in samples:
        if not len(sample.indices):
            tile = sample.tile
            context_fn(tile, pilot, config.strategies)
    return pilot, folds, round(perf_counter() - started, 3)


def prepare(config, root, training, moved, rows, emit):
    rng = np.random.default_rng(config.seed)
    plain, corrected = [], []
    for name in (*training, *moved):
        original, revised = _sample(config, root, name, rng, [r for r in rows if r["tile"] == name], name in moved)
        plain.append(original)
        corrected.append(revised)
        emit(f"区域采样 · {name} · {len(original.indices):,} 个样本，{revised.corrected.sum():,} 个纠错区域")
    if len(np.unique(np.concatenate([s.labels for s in plain]))) < 2:
        raise ValueError("有效区域不足，请检查训练标注")
    if config.feedback and not any(s.corrected.any() for s in corrected):
        raise ValueError("没有覆盖超像素一半的纠错区域，请扩大圈选范围或减小超像素边长。")
    pilot, folds, seconds = _stack(config, plain, emit) if stack_needed(config.strategies) or "targeted" in config.strategies else (None, 0, 0)
    return {False: plain, True: corrected}, pilot, folds, seconds


def fit_variant(config, prepared, emit, fit):
    sets, pilot, folds, seconds = prepared
    samples = [s for s in sets[config.feedback] if len(s.indices)]
    x = np.concatenate([s.tile.matrix(config.strategies)[s.indices] for s in samples])
    y = np.concatenate([s.labels for s in samples])
    corrected = np.concatenate([s.corrected for s in samples])
    weights = np.where(corrected, config.feedback_weight, 1.)
    mining = None
    if "targeted" in config.strategies:
        first = np.concatenate([s.tile.blocks["probs"][s.indices] for s in samples]).argmax(1) + 1
        counts = {}
        for ((actual, predicted), title), weight in zip(ERROR_PAIRS.items(), config.error_weights):
            hit = (y == actual) & (first == predicted)
            weights[hit] *= weight
            counts[title] = int(hit.sum())
        mining = {"folds": folds, "seconds": seconds, "pairs": counts,
                  "missed": int(((y == 8) & (first != 8)).sum()),
                  "false_positives": int(((y != 8) & (first == 8)).sum())}
        emit(f"按错误类型加权 · {counts}")
    model, stages = fit(config, x, y, emit, weights if config.feedback or mining else None)
    model.geoai_strategies_ = config.strategies
    model.geoai_feature_names_ = columns(config.groups, config.region_size, config.strategies)
    if stack_needed(config.strategies):
        model.geoai_pilot_ = pilot
    if "verify" in config.strategies:
        if len(np.unique(y == 8)) != 2:
            raise ValueError("建筑二次判别需要建筑与非建筑两类训练区域")
        model.geoai_verifier_ = _forest(config).fit(x, y == 8, sample_weight=weights)
        emit("已训练独立的建筑二分类森林")
    return model, stages, y, mining, int(corrected.sum())
