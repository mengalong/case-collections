"""Inference adapter for the OpenEarthMap authors' FasterSeg release."""

from __future__ import annotations

import hashlib
import re
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import cv2
import numpy as np

from .oem_data import DATA_DIR
from .segmentation import OEM_NAMES, Raster


REVISION = "8b301688b870f0eb8a5b93337ca3bc90a28734c4"
ARCHIVE_PREFIX = f"oem-lightweight-{REVISION}/"
MODEL_DIR = DATA_DIR.parent / "fasterseg"
TEST_DIR = DATA_DIR.parent / "oem-test"
TEST_TILES = ("houston_16", "palu_8")
ASSETS = {
    "oem-lightweight.zip": (
        f"https://codeload.github.com/cliffbb/oem-lightweight/zip/{REVISION}",
        "9ccb5e1c8bd782793aea5fff227b2634a11bea1cb387932a2a8ad169c97cc72c",
    ),
    "arch_1.pt": (
        "https://drive.usercontent.google.com/download?id=12oDzi-sDnD_Y4CBONei_g2SZBMZ6cx-2&export=download&confirm=t",
        "8e8a78306fb6e9852a11f504ea13511e6c94611dc174f8e3c8c5d49580a444bd",
    ),
    "weights1.pt": (
        "https://drive.usercontent.google.com/download?id=1BgCu1Rz2PvTPJzI_J97hNkr4HvlvI-pE&export=download&confirm=t",
        "7fc946103594e37da51cb8be87623acb0875059c979730564c5ea7da13507b39",
    ),
}


def verify_asset(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == ASSETS[path.name][1]


@lru_cache(maxsize=1)
def _network_definition(archive_path: Path):
    """Load the pinned MIT-licensed network in a private package namespace."""
    namespace = "case_core._oem_fasterseg"
    package = ModuleType(namespace)
    package.__path__ = []
    package.__package__ = namespace
    modules = ("genotypes", "slimmable_ops", "operations", "seg_oprs", "model_seg")
    imports = re.compile(r"^from (" + "|".join(modules) + r") import ", re.MULTILINE)
    sys.modules[namespace] = package
    with ZipFile(archive_path) as bundle:
        for name in modules:
            path = f"{ARCHIVE_PREFIX}fasterseg_api/{name}.py"
            source = bundle.read(path).decode("utf-8")
            # The upstream demo modifies sys.path; relative imports avoid that global side effect.
            source = imports.sub(r"from .\1 import ", source)
            module = ModuleType(f"{namespace}.{name}")
            module.__package__ = namespace
            module.__file__ = f"{archive_path}!/{path}"
            sys.modules[module.__name__] = module
            exec(compile(source, module.__file__, "exec"), module.__dict__)
    return sys.modules[f"{namespace}.model_seg"].Network_Multi_Path_Infer


def load_fasterseg():
    try:
        import torch
    except ImportError as error:
        raise ValueError("请先在 case 环境安装 PyTorch，命令见 README。") from error

    for name in ASSETS:
        if not verify_asset(MODEL_DIR / name):
            raise ValueError(f"{name} 缺失或校验失败。请运行 python -m scripts.fasterseg。")

    network = _network_definition(MODEL_DIR / "oem-lightweight.zip")
    # This pinned 2022 file also records NumPy scalar search metadata.
    # Keep weights-only loading and scope the legacy names to that file.
    numpy_types = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(numpy_types):
        architecture = torch.load(MODEL_DIR / "arch_1.pt", map_location="cpu", weights_only=True)
    model = network(
        [architecture[f"alpha_1_{index}"].detach() for index in range(3)],
        [None, architecture["beta_1_1"].detach(), architecture["beta_1_2"].detach()],
        [architecture[f"ratio_1_{index}"].detach() for index in range(3)],
        num_classes=len(OEM_NAMES) - 1, layers=16, Fch=12,
        width_mult_list=[4 / 12, 6 / 12, 8 / 12, 10 / 12, 1.0], stem_head_width=(8 / 12, 8 / 12),
    )
    model.build_structure([2, 1])
    weights = torch.load(MODEL_DIR / "weights1.pt", map_location="cpu", weights_only=True)
    # Release weights also contain training-only heads. All inference keys must match.
    state = model.state_dict()
    model.load_state_dict({key: value for key, value in weights.items() if key in state}, strict=True)
    return model.eval()


def predict_fasterseg(model, raster: Raster) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from torch.nn import functional as F

    # Match the authors' 1024-square RGB input, normalization and flip-logit averaging.
    image = cv2.resize(raster.image, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    rgb = torch.from_numpy(image.transpose(2, 0, 1)).float()[None] / 255
    mean = rgb.new_tensor([0.4325, 0.4483, 0.3879]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.0195, 0.0169, 0.0179]).view(1, 3, 1, 1)
    inputs = (rgb - mean) / std
    with torch.inference_mode():
        logits = (model(inputs) + model(inputs.flip(-1)).flip(-1)) * 0.5
        if logits.shape[-2:] != raster.valid.shape:
            logits = F.interpolate(logits, size=raster.valid.shape, mode="bilinear", align_corners=True)
        confidence, classes = logits.softmax(dim=1).max(dim=1)
    labels = classes[0].numpy().astype(np.uint8) + 1
    probability = confidence[0].numpy()
    labels[~raster.valid] = 0
    probability[~raster.valid] = 0
    return labels, probability
