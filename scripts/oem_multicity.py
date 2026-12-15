"""只下载 OpenEarthMap 官方 ZIP 中选中的 49 对新增影像和标签。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import requests

from case_core.oem_data import DATA_DIR, EXTRA_VALIDATION, MULTICITY_TRAIN, TRAIN_TILES
from scripts.oem import session, verified


URL = "https://zenodo.org/records/7223446/files/OpenEarthMap.zip"
ARCHIVE_SIZE = 9099481727
INDEX = Path(__file__).with_name("oem_multicity.json")


def pending(target):
    # Each entry pins the raw DEFLATE payload offset, compressed bytes,
    # uncompressed bytes and SHA-256 of one TIFF in Zenodo record 7223446.
    manifest = json.loads(INDEX.read_text())
    expected = set(MULTICITY_TRAIN[len(TRAIN_TILES):]) | set(EXTRA_VALIDATION)
    if set(manifest) != expected:
        raise ValueError("多城市清单与项目划分不一致")
    files = []
    for tile, record in manifest.items():
        if record["split"] != ("val" if tile in EXTRA_VALIDATION else "train"):
            raise ValueError(f"{tile} 的数据划分不一致")
        for folder in ("images", "labels"):
            start, length, size, digest = record[folder]
            path = target / folder / f"{tile}.tif"
            if not verified(path, size, digest):
                files.append((start, start + length, path, size, digest))
    groups = []
    for item in sorted(files):
        if not groups or item[0] - groups[-1][-1][1] > 150_000 or item[1] - groups[-1][0][0] > 6_000_000:
            groups.append([])
        groups[-1].append(item)
    return groups


def fetch(group):
    start, end = group[0][0], group[-1][1]
    headers = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
    with session() as client, client.get(URL, headers=headers, stream=True, timeout=(12, 75)) as response:
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{ARCHIVE_SIZE}":
            raise ValueError("服务器未返回指定的 ZIP 片段，已停止以免下载整个压缩包")
        raw = response.content
    if len(raw) != end - start:
        raise ValueError("ZIP 片段下载不完整")
    for left, right, path, size, digest in group:
        content = zlib.decompress(raw[left-start:right-start], -15)
        if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"{path.name} 未通过 SHA-256 校验")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            partial = Path(temp) / path.name
            partial.write_bytes(content)
            partial.replace(path)
    return len(group)


def prepare(target=DATA_DIR, progress=print):
    groups = pending(target)
    done = 0
    total = sum(map(len, groups))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count in pool.map(fetch, groups):
            done += count
            progress(f"已下载并校验 {done}/{total} 个新增文件")
    if pending(target):
        raise ValueError("校验未通过，请重新执行下载")
    progress(f"新增 42 张训练、7 张验证影像及对应标签已就绪 · {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DATA_DIR)
    try:
        prepare(parser.parse_args().target)
    except (requests.RequestException, OSError, ValueError, zlib.error) as error:
        parser.exit(1, f"准备数据失败：{error}。重新运行可续传。\n")
