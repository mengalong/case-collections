"""比较三种方法。预测接口只接收两期 RGB 栅格，不能读取历史底图或标签。"""

import hashlib
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .bit_change import CHECKSUMS, load_bit, predict_bit
from .fasterseg import ASSETS, load_fasterseg, predict_fasterseg
from .forest_checkpoint import load_or_train_forest
from .forest_training import list_experiments, load_experiment
from .model_catalog import read_catalog
from .oem_data import DATA_DIR, TRAIN_TILES
from .segmentation import OEM_BUILDING, predict_oem
from .whu import ROOT, digest

RF = "随机森林"
FS = "FasterSeg"
BIT = "BIT"
METHODS = (RF, FS, BIT)


def forests():
    versions, _ = read_catalog(list_experiments())
    # 按策略和训练规模定位，不依赖某台机器的实验编号。
    ordered = sorted(
        versions.items(),
        key=lambda pair: (
            pair[1].code == "V4.6" and tuple(pair[1].config.get("strategies", ())) == ("context", "geometry"),
            pair[1].training,
            pair[1].created,
        ),
        reverse=True,
    )
    return dict(ordered)


@lru_cache(maxsize=3)
def _load(method, path, signature):
    if method == RF:
        if path is None:
            return load_or_train_forest(DATA_DIR, TRAIN_TILES).model
        return load_experiment(path)
    if method == FS:
        return load_fasterseg()
    return load_bit()


def infer(method, model, old, new):
    if old.valid.shape != new.valid.shape or old.crs != new.crs or old.transform != new.transform:
        raise ValueError("两期影像需要对齐后才能比较")
    if method == BIT:
        changed = predict_bit(model, old.image, new.image) >= 0.5
    elif method in (RF, FS):
        predict = predict_oem if method == RF else predict_fasterseg
        a = predict(model, old)[0] == OEM_BUILDING
        b = predict(model, new)[0] == OEM_BUILDING
        changed = a ^ b
    else:
        raise ValueError("未知模型")
    return changed & old.valid & new.valid


def predictions(old, new, forest, progress=lambda _: None):
    """缓存与输入像素、有效范围、模型、推理代码绑定。改变复核决定不触发重新推理。"""
    cache = ROOT / "predictions"
    cache.mkdir(parents=True, exist_ok=True)
    state = hashlib.sha256()
    for data in (old.image, new.image, old.valid, new.valid):
        state.update(data.tobytes())
    for module in (
        "change_models",
        "segmentation",
        "forest_v4",
        "obia",
        "fasterseg",
        "bit_change",
        "building_metrics",
    ):
        state.update(Path(__file__).with_name(module + ".py").read_bytes())
    state.update(str((cv2.__version__, np.__version__, version("torch"), version("scikit-learn"))).encode())
    path = forest.path
    if path is None:
        path = load_or_train_forest(DATA_DIR, TRAIN_TILES).path
    assets = {RF: digest(path), FS: repr(ASSETS), BIT: repr(CHECKSUMS)}
    result = {}
    for method in METHODS:
        key = hashlib.sha256((state.hexdigest() + method + assets[method]).encode()).hexdigest()
        target = cache / (key + ".npz")
        if target.is_file():
            with np.load(target, allow_pickle=False) as data:
                result[method] = data["mask"]
        else:
            progress(method)
            model = _load(method, forest.path if method == RF else None, assets[method])
            result[method] = infer(method, model, old, new)
            with TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp) / target.name
                np.savez_compressed(stage, mask=result[method])
                stage.replace(target)
    return result


def counts(pred, ref):
    return np.array(
        [np.count_nonzero(pred & ref), np.count_nonzero(pred & ~ref), np.count_nonzero(~pred & ref)],
        dtype=np.int64,
    )


def scores(values):
    tp, fp, fn = map(int, values)

    def ratio(a, b):
        return a / b if b else None

    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        iou=ratio(tp, tp + fp + fn),
    )
