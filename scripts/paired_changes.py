"""双期影像变化检测。输入历史影像、最新影像和历史建筑栅格。"""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from case_core.paired_rasters import load_pair
from case_core.change_models import forests, infer, RF, FS, BIT, _load
from case_core.map_updates import propose


def run(old, new, buildings, output, method=RF):
    pair = load_pair(old, new, buildings)
    output.mkdir(parents=True, exist_ok=True)
    forest = next(iter(forests().values()))
    model = _load(method, forest.path if method == RF else None, "paired")
    mask = infer(method, model, pair.old, pair.new)
    proposal = propose(pair.history > 0, mask, 12, pair.checks["单像素平方米"], (str(old), str(new), method))
    with rasterio.open(new) as src:
        profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                       dtype="uint8", crs=src.crs, transform=src.transform, compress="deflate")
        with rasterio.open(output / "change.tif", "w", **profile) as dst:
            dst.write(mask.astype("uint8"), 1)
    report = dict(接入检查=pair.checks, 模型=method, 候选数=len(proposal.patches),
                  候选=[dict(编号=p.code, 类型=p.kind, 像素框=p.box) for p in proposal.patches],
                  说明="候选面积阈值为 12 平方米。请结合原图复核候选边界。")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "buildings", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", choices=[RF, FS, BIT], default=RF)
    args = parser.parse_args()
    print(run(args.old, args.new, args.buildings, args.output, args.model)["接入检查"])
