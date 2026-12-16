"""只打包已核验的原始影像和标注，保留项目相对路径。"""

import argparse
import re
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from case_core.scale_data import ROOT, SIZES, external, pairs, verify


def pack_models(target, runs):
    """单独打包用户明确选择的可信模型，跨设备解压时无需保留软链接。"""
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        partial = Path(tmp) / target.name
        with ZipFile(partial, "x", ZIP_DEFLATED, compresslevel=1) as archive:
            for run in runs:
                if not re.fullmatch(r"[a-f0-9]{12}", run.name):
                    raise ValueError(f"无效的实验目录 {run}")
                for path in run.iterdir():
                    if re.fullmatch(
                        r"report\.json|scale-evaluation\.json|shanghai\.json|(?:forest|candidate-\d+)\.joblib",
                        path.name,
                    ):
                        archive.write(path, f".local/models/experiments/{run.name}/{path.name}")
        partial.rename(target)


def pack(target, size):
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        partial = Path(tmp) / target.name
        with ZipFile(partial, "x", ZIP_DEFLATED, compresslevel=1) as archive:
            for path, sha in chain(pairs(size), external()):
                verify([(path, sha)])
                archive.write(path, path.relative_to(ROOT.parents[1]))
        partial.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--size", type=int, choices=SIZES, default=1000)
    parser.add_argument("--models", nargs="+", type=Path, help="只打包指定实验，不含训练数据")
    args = parser.parse_args()
    if args.models:
        pack_models(args.target, args.models)
    else:
        pack(args.target, args.size)
