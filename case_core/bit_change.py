"""BIT-CD 作者发布的 LEVIR-CD 权重，CPU 双时相推理。"""

from functools import lru_cache
import sys
from types import ModuleType

import cv2
import numpy as np

from .whu import ROOT, digest

REVISION = "adcd7aea6f234586ffffdd4e9959404f96271711"
CHECKSUMS = {
    "bit/resnet.py": "c306949839ae411bfe472904fd06ad7bab117f19953f84c352466df233e62de2",
    "bit/help_funcs.py": "7f9cb1f860a7568099b4f92d222f47f9f0206d12a08704839cda86fd7b975dd8",
    "bit/networks.py": "a501801eee4d82410db6d188cb814cb92c5fcee7cfc3c9a95c87202c822881d5",
    "bit.pt": "c159ba76143447f58c9f367ce8126a0014f2e4ba218cdb97cca173952c38cb3b",
}


def asset_url(name):
    if name == "bit.pt":
        return "https://drive.usercontent.google.com/download?id=1IVdF5a3e1_7DiSndtMkhpZuCSgDLLFcg&export=download&confirm=t"
    return f"https://raw.githubusercontent.com/justchenhao/BIT_CD/{REVISION}/models/{name.split('/')[-1]}"


@lru_cache(maxsize=1)
def load_bit():
    import torch

    for key, sha in CHECKSUMS.items():
        if not (ROOT / key).is_file() or digest(ROOT / key) != sha:
            raise ValueError(f"请运行 python -m scripts.whu 准备或修复 {key}")
    # 上游代码使用全局 models 包及旧 torchvision 接口。仅加载核对过的三个模块，
    # 完整检查点已经包含 backbone，无需再次下载 ImageNet 参数。
    package = __package__ + "._bit_cd"
    module = ModuleType(package)
    module.__path__ = []
    sys.modules[package] = module
    for name in ("resnet", "help_funcs", "networks"):
        path = ROOT / "bit" / (name + ".py")
        source = path.read_text(encoding="utf-8").replace(
            "from torchvision.models.utils import", "from torch.hub import"
        )
        source = source.replace("import models\n", "from . import resnet as models\n").replace(
            "from models.help_funcs", "from .help_funcs"
        )
        source = source.replace("pretrained=True", "pretrained=False")
        source = source.replace(" is '", " == '")
        part = ModuleType(package + "." + name)
        part.__package__ = package
        part.__file__ = str(path)
        sys.modules[part.__name__] = part
        setattr(module, name, part)
        exec(compile(source, str(path), "exec"), part.__dict__)
    model = module.networks.BASE_Transformer(
        input_nc=3,
        output_nc=2,
        token_len=4,
        resnet_stages_num=4,
        with_pos="learned",
        enc_depth=1,
        dec_depth=8,
        decoder_dim_head=8,
    )
    allowed = [
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
    ]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(ROOT / "bit.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_G_state_dict"], strict=True)
    return model.eval()


def predict_bit(model, before, after):
    """0.2 m 转 0.4 m，256 窗口重叠推理，平均重叠处的变化概率。"""
    import torch

    if before.shape != after.shape or before.shape != (1024, 1024, 3):
        raise ValueError("BIT 需要同一网格的两期 1024 像素 RGB 图")

    def tensor(image):
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(image.transpose(2, 0, 1)).float()[None] / 127.5 - 1

    old, new = map(tensor, (before, after))
    sums = np.zeros((512, 512), np.float32)
    weights = np.zeros_like(sums)
    window = np.outer(np.hanning(256), np.hanning(256)).clip(0.05)
    with torch.inference_mode():
        for y in (0, 128, 256):
            for x in (0, 128, 256):
                box = np.s_[y : y + 256, x : x + 256]
                prob = model(old[(..., *box)], new[(..., *box)]).softmax(1)[0, 1].numpy()
                sums[box] += prob * window
                weights[box] += window
    return cv2.resize(sums / weights, (1024, 1024), interpolation=cv2.INTER_LINEAR)
