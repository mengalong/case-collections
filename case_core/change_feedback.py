"""双时相实验的反馈训练。只在训练样区读历史底图和经人确认的单期像素。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import json
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
from .change_models import METHODS, counts, scores
from .map_updates import KEEP, REJECT, encode
from .segmentation import pixel_features
from .whu import SCENES, ROOT, load_scene, digest

LIBRARY = ROOT / "feedback"
RUNS = ROOT / "experiments"
WEIGHTS = (1, 3, 2)


def fusion(masks, weights=WEIGHTS):
    if len(weights) != 3 or min(weights) < 0 or not np.isfinite(weights).all() or sum(weights) <= 0:
        raise ValueError("三项权重应非负，至少一项大于零")
    stack = np.stack([masks[k] for k in METHODS])
    votes = stack.sum(axis=0)
    weighted = sum(float(v) * m for v, m in zip(weights, stack))
    return {
        "并集": votes >= 1,
        "交集": votes == 3,
        "多数投票": votes >= 2,
        "加权投票": weighted > sum(weights) / 2,
    }


def labels(proposal, decisions, unchanged=False):
    """0 未确认，1 非建筑，2 建筑。驳回只有再次明确确认后才能用作未变化。"""
    updated = proposal.apply(decisions)
    codes = [
        p.number
        for p in proposal.patches
        if decisions.get(p.code) == KEEP or (unchanged and decisions.get(p.code) == REJECT)
    ]
    valid = np.isin(proposal.regions, codes)
    return np.where(valid, 1 + (updated > 0).astype("uint8"), 0).astype("uint8")


def collect(number, proposal, decisions, source, unchanged=False, library=LIBRARY):
    target = labels(proposal, decisions, unchanged)
    if not target.any():
        raise ValueError("没有可用确认区域")
    library.mkdir(parents=True, exist_ok=True)
    file = library / f"{number:03d}-{proposal.signature}.npz"
    with TemporaryDirectory(dir=library) as tmp:
        stage = Path(tmp) / file.name
        np.savez_compressed(
            stage,
            target=target,
            number=number,
            source=source,
            signature=proposal.signature,
            decisions=json.dumps(decisions, ensure_ascii=False),
            rejected_confirmed=unchanged,
        )
        stage.replace(file)
    return file


def samples(library=LIBRARY):
    rows = []
    for f in sorted(library.glob("*.npz")):
        with np.load(f, allow_pickle=False) as data:
            t = data["target"]
            rows.append(
                {
                    "样区": int(data["number"]),
                    "来源": str(data["source"]),
                    "建筑像素": int((t == 2).sum()),
                    "非建筑像素": int((t == 1).sum()),
                    "文件": f.name,
                }
            )
    return rows


def select_pixels(img, labels, rng, cap=6000):
    features = pixel_features(img).reshape(-1, 8)
    used = []
    for v in (1, 2):
        ix = np.flatnonzero(labels.ravel() == v)
        used.extend(rng.choice(ix, min(cap, len(ix)), replace=False))
    return features[used], labels.ravel()[used] - 1


def detect(model, scene):
    def predict(raster):
        x = pixel_features(raster.image)
        return model.predict(x.reshape(-1, 8)).reshape(scene.history.shape) == 1

    return predict(scene.old) ^ predict(scene.new)


def train(files, trees=24, weight=2.0, progress=lambda _: None, root=RUNS):
    training = {}
    inputs = {}
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            number = int(data["number"])
            if number not in SCENES or number in training:
                raise ValueError("每个训练样区请选择一份反馈")
            training[number] = data["target"]
            inputs[file.name] = digest(file)
    validation = sorted(set(SCENES) - training.keys())
    if not training or not validation:
        raise ValueError("需要训练反馈和至少一个独立样区")
    rng = np.random.default_rng(42)
    prior = []
    extra = []
    for n, target in sorted(training.items()):
        s = load_scene(n)
        if target.shape != s.history.shape or not np.isin(target, [0, 1, 2]).all() or not target.any():
            raise ValueError("反馈标签或尺寸异常")
        progress(f"采样 WHU-{n:03} 历史底图与已确认像素")
        prior.append(select_pixels(s.old.image, s.history.astype("uint8") + 1, rng))
        extra.append(select_pixels(s.new.image, target, rng))
    models = {}
    for name, pairs in [("仅历史", prior), ("加入反馈", prior + extra)]:
        progress(f"拟合 {name}，{trees} 棵树")
        x, y = (np.concatenate(seq) for seq in zip(*pairs))
        w = np.ones(len(y))
        if name == "加入反馈":
            w[sum(len(t) for _, t in prior) :] = weight
        models[name] = RandomForestClassifier(
            n_estimators=trees, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=2
        ).fit(x, y, sample_weight=w)
    totals = {k: np.zeros(3, np.int64) for k in models}
    rows = {}
    for n in validation:
        progress(f"独立验证 WHU-{n:03}")
        s = load_scene(n)
        rows[n] = {}
        for name, model in models.items():
            raw = counts(detect(model, s), s.change)
            totals[name] += raw
            rows[n][name] = scores(raw)
    root.mkdir(parents=True, exist_ok=True)
    result = root / uuid4().hex[:12]
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir()
        joblib.dump(models["加入反馈"], folder / "model.joblib", compress=2)
        report = dict(
            training=sorted(training),
            validation=validation,
            inputs=inputs,
            trees=trees,
            weight=weight,
            sha256=digest(folder / "model.joblib"),
            scenes=rows,
            pooled={k: scores(v) for k, v in totals.items()},
        )
        (folder / "report.json").write_bytes(encode(report))
        folder.rename(result)
    return result
