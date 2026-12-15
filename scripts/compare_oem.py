"""Reproduce the two-model comparison on the untouched OpenEarthMap demo test tiles."""

import json

import numpy as np

from case_core.fasterseg import TEST_DIR, TEST_TILES, load_fasterseg, predict_fasterseg
from case_core.forest_checkpoint import load_or_train_forest
from case_core.oem_data import DATA_DIR, TRAIN_TILES, tile_files
from case_core.segmentation import (
    OEM_BUILDING, OEM_NAMES, boundary_f1, confusion, predict_oem, read_oem_image,
    read_oem_labels, scores,
)


def metrics(matrix):
    results = scores(matrix, OEM_BUILDING, ignore=0, reference_only=True)
    return {
        "pixels": int(results["pixels"]),
        "accuracy": results["accuracy"], "miou": results["miou"],
        "building_iou": float(results["iou"][OEM_BUILDING]),
        "building_precision": results["precision"], "building_recall": results["recall"],
        "building_f1": results["f1"],
    }


def compare():
    models = {
        "random_forest": (predict_oem, load_or_train_forest(DATA_DIR, TRAIN_TILES).model),
        "fasterseg": (predict_fasterseg, load_fasterseg()),
    }
    tiles = {tile: {} for tile in TEST_TILES}
    pooled = {name: np.zeros((len(OEM_NAMES), len(OEM_NAMES)), dtype=np.int64) for name in models}
    for tile in TEST_TILES:
        image_path, label_path = tile_files(TEST_DIR, tile)
        raster = read_oem_image(image_path)
        reference = read_oem_labels(label_path, raster)
        for name, (infer, model) in models.items():
            predicted, _ = infer(model, raster)
            matrix = confusion(predicted, reference, raster.valid, len(OEM_NAMES), ignore=0)
            pooled[name] += matrix
            tiles[tile][name] = {
                **metrics(matrix),
                "building_boundary_f1": boundary_f1(
                    predicted == OEM_BUILDING, reference == OEM_BUILDING, raster.valid & (reference != 0),
                ),
            }
    return {"tiles": tiles, "pooled": {name: metrics(matrix) for name, matrix in pooled.items()}}


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
