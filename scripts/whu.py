"""分段下载 WHU-CD 固定测试区和 BIT，支持离线归档和校验。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

from case_core.bit_change import CHECKSUMS, asset_url
from case_core.whu import ROOT, INDEX, filename, verified, digest, SCENES, load_scene
from scripts.oem import session


def download(url, limit, start=None):
    headers = {"Accept-Encoding": "identity", "User-Agent": "GeoAI-Workbench/1.0 (WHU-CD research sample)"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start+limit-1}"
    with session() as client, client.get(url, headers=headers, stream=True, timeout=(15, 75)) as response:
        response.raise_for_status()
        if start is not None and (
            response.status_code != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{start+limit-1}/{INDEX['length']}"
        ):
            raise ValueError("WHU 服务器没有返回指定字节段，可使用 --archive 读取官方 ZIP")
        buf = bytearray()
        for block in response.iter_content(128 * 1024):
            buf.extend(block)
            if len(buf) > limit:
                raise ValueError("下载超出预期大小")
        return buf


def save(path, data, sha):
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"{path.name} 摘要不匹配")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        part.write_bytes(data)
        part.replace(path)


def prepare(archive=None, offline=False):
    def item(key):
        if verified(key):
            return
        if offline:
            raise ValueError(f"{key} 缺失或损坏")
        start, length, size, sha = INDEX["files"][key]
        if archive:
            with archive.open("rb") as f:
                f.seek(start)
                raw = f.read(length)
        else:
            raw = download(INDEX["url"], length, start)
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(raw, size + 1)
        if len(raw) != length or not decoder.eof or len(data) != size:
            raise ValueError(f"{key} ZIP 数据不完整")
        save(filename(key), data, sha)

    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(item, INDEX["files"]), 1):
            if i % 10 == 0:
                print("已核验 WHU 文件", i, flush=True)
    for name, sha in CHECKSUMS.items():
        path = ROOT / name
        if path.is_file() and digest(path) == sha:
            continue
        if offline:
            raise ValueError(f"{name} 缺失或损坏")
        save(path, download(asset_url(name), 65 * 1024**2), sha)
    for scene in SCENES:
        load_scene(scene)
    print("已校验 WHU-CD 六组影像、两期建筑标注、变化标签及 BIT 模型。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--offline", action="store_true")
    prepare(**vars(parser.parse_args()))
