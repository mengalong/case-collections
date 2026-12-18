"""python -m scripts.change_lab [--example] [--train FILE ...]"""

import argparse, json
from pathlib import Path
import numpy as np
from case_core.change_models import forests, predictions, counts, scores
from case_core.change_feedback import collect, fusion, train
from case_core.map_updates import propose, encode
from case_core.whu import SCENES, ROOT, load_scene


def run(example=False):
    key, forest = next(iter(forests().items()))
    rows = {}
    totals = {}
    for n in SCENES:
        scene = load_scene(n)
        masks = predictions(scene.old, scene.new, forest)
        rows[n] = {}
        for method, mask in {**masks, **fusion(masks)}.items():
            values = counts(mask, scene.change)
            totals[method] = totals.get(method, np.zeros(3, dtype=np.int64)) + values
            rows[n][method] = scores(values)
        if n == 92 and example:
            p = propose(scene.history, masks["FasterSeg"], 12, 0.04, (92, "FasterSeg", ""))
            if p.signature != "f57f7e2d20b307e80bc7":
                raise ValueError("示例候选集不匹配，停止使用旧编号")
            f = collect(
                n, p, {"C015": "通过", "C027": "通过"}, "FasterSeg", library=ROOT / "example-feedback"
            )
            print(train([f], progress=print))
    result = dict(forest=key, scenes=rows, pooled={k: scores(v) for k, v in totals.items()})
    (ROOT / "fusion.json").write_bytes(encode(result))
    for k, v in result["pooled"].items():
        print(k, v["f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--train", nargs="+", type=Path)
    args = parser.parse_args()
    if args.train:
        print(train(args.train, progress=print))
    else:
        run(args.example)
