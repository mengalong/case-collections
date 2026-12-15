"""Local, versioned checkpoints for the OpenEarthMap random forest."""

import hashlib
import inspect
import json
import platform
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from typing import NamedTuple
from zlib import error as ZlibError

import cv2
import joblib
import numpy as np
import rasterio
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier

from .oem_data import DATA_DIR, tile_files
from .segmentation import pixel_features, read_oem_image, read_oem_labels, train_oem


MODEL_DIR = DATA_DIR.parent / "models"


class ForestCheckpoint(NamedTuple):
    model: RandomForestClassifier
    path: Path
    reused: bool


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _training_manifest(root: Path, tile_ids: tuple[str, ...]) -> dict:
    pipeline = (read_oem_image, read_oem_labels, pixel_features, train_oem)
    source = "".join(inspect.getsource(function) for function in pipeline)
    tiles = []
    for tile in tile_ids:
        image, labels = tile_files(root, tile)
        tiles.append({"id": tile, "image_sha256": _sha256(image), "labels_sha256": _sha256(labels)})
    return {
        "format": 1,
        "training_tiles": tiles,
        "pipeline_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "opencv": cv2.__version__,
            "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }


def load_or_train_forest(root: Path, tile_ids: tuple[str, ...], *, model_dir: Path = MODEL_DIR) -> ForestCheckpoint:
    manifest = _training_manifest(root, tile_ids)
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    path = model_dir / f"oem-paris-rf-{fingerprint[:16]}.joblib"
    if path.is_file():
        try:
            checkpoint = joblib.load(path)
        except (OSError, EOFError, ValueError, UnpicklingError, ZlibError) as error:
            raise ValueError(f"本地随机森林模型无法读取：{path.name}") from error
        if not isinstance(checkpoint, dict) or checkpoint.get("manifest") != manifest:
            raise ValueError(f"本地模型的训练记录与当前配置不一致：{path.name}")
        model = checkpoint.get("model")
        if not isinstance(model, RandomForestClassifier) or not hasattr(model, "estimators_"):
            raise ValueError(f"本地文件缺少已训练的随机森林：{path.name}")
        return ForestCheckpoint(model, path, True)

    model = train_oem(root, tile_ids)
    if _training_manifest(root, tile_ids) != manifest:
        raise ValueError("训练期间影像或标注发生变化，请重新运行。")
    model_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_dir) as temporary:
        staged = Path(temporary) / path.name
        joblib.dump({"manifest": manifest, "model": model}, staged, compress=3)
        staged.replace(path)
    return ForestCheckpoint(model, path, False)
