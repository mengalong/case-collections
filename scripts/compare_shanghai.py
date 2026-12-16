"""对已选定的实验做上海建筑应用测试，不改变选模结果。"""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from case_core.fasterseg import load_fasterseg, predict_fasterseg
from case_core.forest_checkpoint import load_or_train_forest
from case_core.forest_training import list_experiments, load_experiment
from case_core.oem_data import DATA_DIR, TRAIN_TILES
from case_core.segmentation import OEM_BUILDING, confusion, predict_oem, scores
from case_core.spacenet import SAMPLES, read_footprints, read_shanghai_image, sample_files


def _metrics(matrix):
    stats = scores(matrix, 1)
    return {
        "building_f1": stats["f1"], "precision": stats["precision"], "recall": stats["recall"],
        "building_iou": float(stats["iou"][1]) if np.isfinite(stats["iou"][1]) else None,
        "missed": int(matrix[1, 0]), "false_positives": int(matrix[0, 1]), "correct": int(matrix[1, 1]),
    }


def _models(run, report):
    for name, result in report["experiments"].items():
        filename = result.get("model_file", "forest.joblib" if name == report["winner"] else "")
        if re.fullmatch(r"(forest|candidate-[0-9]+)\.joblib", filename):
            yield name, load_experiment(run / filename), predict_oem
    if "原始随机森林 · 巴黎" in report.get("controls", {}):
        yield "原始随机森林 · 巴黎", load_or_train_forest(DATA_DIR, TRAIN_TILES).model, predict_oem
    if "FasterSeg" in report.get("controls", {}):
        yield "FasterSeg", load_fasterseg(), predict_fasterseg


def evaluate(run, progress=print):
    report = json.loads((run / "report.json").read_text())
    tiles = {}
    for tile in SAMPLES:
        image, labels = sample_files(tile)
        raster = read_shanghai_image(image)
        tiles[tile] = raster, read_footprints(labels, raster)[0]
    results = {}
    for name, model, predict in _models(run, report):
        progress(f"上海建筑测试 · {name}")
        pooled = np.zeros((2, 2), dtype=np.int64)
        details = {}
        for tile, (raster, reference) in tiles.items():
            building = predict(model, raster)[0] == OEM_BUILDING
            matrix = confusion(building, reference, raster.valid, 2)
            pooled += matrix
            details[tile] = _metrics(matrix)
        results[name] = {"summary": _metrics(pooled), "tiles": details}
    return results


def compare(run, progress=print):
    results = evaluate(run, progress)
    target = run / "shanghai.json"
    with TemporaryDirectory(dir=run) as temp:
        stage = Path(temp) / target.name
        stage.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
        stage.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="要复测的本地实验编号")
    args = parser.parse_args()
    runs = {run.name: run for run in list_experiments()}
    if args.run not in runs:
        parser.error("本地未找到该实验")
    print(compare(runs[args.run]))
