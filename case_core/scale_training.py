"""复用 V4 的采样、按图留折和拟合，仅把区域矩阵与留折上下文移到磁盘。"""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import skimage

from . import v4_training as v4
from .forest_v4 import Regions, add_context, aligned_proba
from .scale_data import ROOT, digest
from .oem_data import tile_files


def budget(indices, labels, limit):
    """每类轮流取一个，类内沿用固定种子打乱后的顺序。"""
    if not limit or len(labels) <= limit:
        return indices, labels
    groups = [list(np.flatnonzero(labels == k)[::-1]) for k in np.unique(labels)]
    keep = []
    while len(keep) < limit:
        for group in groups:
            if group and len(keep) < limit:
                keep.append(group.pop())
    keep = np.sort(keep)
    return indices[keep], labels[keep]


class DiskTile:
    def __init__(self, path, context):
        self.path, self.context = path, context

    @property
    def base(self):
        with np.load(self.path, allow_pickle=False) as data:
            return data["base"]

    def matrix(self, strategies):
        if not strategies:
            return self.base
        with np.load(self.path, allow_pickle=False) as data:
            blocks = {"geometry": data["geometry"], "context": np.load(self.context, allow_pickle=False)}
            return Regions(None, data["base"], blocks, None).matrix(strategies)


def _context(proxy, model, strategies):
    with np.load(proxy.path, allow_pickle=False) as data:
        tile = Regions(data["ids"], data["base"], {}, None)
    add_context(tile, aligned_proba(model, tile.base), strategies)
    np.save(proxy.context, tile.blocks["context"], allow_pickle=False)


def prepare_disk(config, root, training, emit, scratch, cap):
    # 缓存只复用单张影像的特征与抽样结果。留折概率与当前训练集有关，必须重新计算。
    if config.feedback or config.strategies != ("context", "geometry"):
        raise ValueError("规模实验固定使用上下文和几何增强")
    code = [
        Path(__file__).with_name(k + ".py")
        for k in ("scale_training", "v4_training", "forest_v4", "segmentation", "obia", "building_metrics")
    ]
    key = [asdict(config), np.__version__, skimage.__version__, cv2.__version__, *map(digest, code)]
    tag = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    cache = ROOT / "features" / tag
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    samples = []
    for name in training:
        key = [name, rng.bit_generator.state, *map(digest, tile_files(root, name))]
        token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        path = cache / f"{name}-{token}.npz"
        if not path.is_file():
            original, _ = v4._sample(config, root, name, rng, [], False)
            with TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp) / path.name
                np.savez(
                    stage,
                    ids=original.tile.ids,
                    base=original.tile.base,
                    geometry=original.tile.blocks["geometry"],
                    indices=original.indices,
                    labels=original.labels,
                    state=json.dumps(rng.bit_generator.state),
                )
                stage.replace(path)
        with np.load(path, allow_pickle=False) as data:
            rng.bit_generator.state = json.loads(str(data["state"]))
            ix, y = budget(data["indices"], data["labels"], cap)
        if len(ix):
            proxy = DiskTile(path, scratch / f"{name}.npy")
            samples.append(v4.Sample(proxy, ix, y, np.zeros(len(ix), bool)))
        emit(f"区域采样 · {name} · {len(ix):,} 个样本")
    if not samples or sum(len(s.labels) for s in samples) > 600_000:
        raise ValueError("规模实验需要 1 至 600,000 个有效区域")
    return {False: samples}, *v4._stack(config, samples, emit, context_fn=_context)
