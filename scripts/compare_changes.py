"""同批 WHU-CD 测试区逐图及合并评估，不写入人工复核结果。"""

import argparse
from pathlib import Path
import json
from tempfile import TemporaryDirectory

import numpy as np

from case_core.whu import SCENES, ROOT, load_scene, digest
from case_core.change_models import METHODS, forests, predictions, counts, scores


def compare(version=None):
    options = forests()
    key = next(iter(options)) if version is None else version
    if key not in options:
        raise ValueError("本机没有指定的随机森林版本")
    forest = options[key]
    result = {"forest": forest.label, "version": key, "data": "WHU-CD test 2012–2016", "scenes": {}}
    if forest.path:
        result["forest_sha256"] = digest(forest.path)
    pooled = {name: np.zeros(3, dtype=np.int64) for name in METHODS}
    for number in SCENES:
        scene = load_scene(number)
        masks = predictions(scene.old, scene.new, forest, lambda method: print(number, method, flush=True))
        row = {}
        for name, mask in masks.items():
            value = counts(mask, scene.change)
            row[name] = scores(value)
            pooled[name] += value
        result["scenes"][number] = row
        print(number, {k: v["f1"] for k, v in row.items()}, flush=True)
    result["pooled"] = {k: scores(v) for k, v in pooled.items()}
    dst = ROOT / f"comparison-{key or 'paris'}.json"
    with TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp) / dst.name
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        path.replace(dst)
    print(dst, result["pooled"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forest", help="已有实验版本编号，默认优先上下文＋几何的大规模版本")
    compare(parser.parse_args().forest)
