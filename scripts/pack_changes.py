"""为个人换机打包建筑变化案例数据和已选模型，不含推理缓存或用户复核记录。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from case_core.bit_change import CHECKSUMS
from case_core.change_models import forests
from case_core.fasterseg import ASSETS, MODEL_DIR, verify_asset
from case_core.whu import ROOT, INDEX, filename
from scripts.whu import prepare


def pack(target, version=None):
    if target.exists():
        raise FileExistsError(target)
    options = forests()
    forest = options[version if version is not None else next(iter(options))]
    if not forest.path:
        raise ValueError("迁移包需选择已训练的实验版本，巴黎基线可用 scripts.oem 在新机器重建")
    prepare(offline=True)
    if not all(verify_asset(MODEL_DIR / k) for k in ASSETS):
        raise ValueError("请先准备 FasterSeg")
    files = (
        [filename(k) for k in INDEX["files"]]
        + [ROOT / k for k in CHECKSUMS]
        + [MODEL_DIR / k for k in ASSETS]
    )
    report = forest.path.parent / "report.json"
    files.extend([report, *report.parent.glob("*.joblib")])
    for name in ("shanghai.json", "scale-evaluation.json"):
        if (report.parent / name).is_file():
            files.append(report.parent / name)
    with TemporaryDirectory(dir=target.parent) as tmp:
        part = Path(tmp) / target.name
        with ZipFile(part, "x", ZIP_DEFLATED, compresslevel=1) as z:
            for path in files:
                z.write(path, path.relative_to(ROOT.parents[1]))
        part.rename(target)
    print(f"{forest.label} · {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--forest", help="随机森林实验版本编号")
    args = parser.parse_args()
    pack(args.target, args.forest)
