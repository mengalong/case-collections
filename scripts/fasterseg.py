"""Download pinned FasterSeg assets and extract the two published test pairs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests

from case_core.fasterseg import ARCHIVE_PREFIX, ASSETS, MODEL_DIR, TEST_DIR, TEST_TILES, verify_asset
from case_core.oem_data import tile_files
from scripts.oem import session


def _download(name):
    target = MODEL_DIR / name
    if verify_asset(target):
        return
    url, _ = ASSETS[name]
    with TemporaryDirectory(dir=MODEL_DIR) as temporary:
        partial = Path(temporary) / name
        with session() as client, client.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            with partial.open("wb") as file:
                total = 0
                for block in response.iter_content(chunk_size=128 * 1024):
                    total += len(block)
                    if total > 32 * 1024**2:
                        raise ValueError(f"{name} 超出预期文件大小")
                    file.write(block)
        if not verify_asset(partial):
            raise ValueError(f"{name} 的 SHA-256 校验失败")
        partial.replace(target)


def prepare():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        _download(name)
    prepare_tests()
    print(f"FasterSeg 权重已校验，已准备 {len(TEST_TILES)} 张独立测试瓦片。")


def prepare_tests():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _download("oem-lightweight.zip")
    with ZipFile(MODEL_DIR / "oem-lightweight.zip") as bundle:
        for tile in TEST_TILES:
            for path in tile_files(TEST_DIR, tile):
                data = bundle.read(f"{ARCHIVE_PREFIX}demo_data/{path.parent.name}/{path.name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.is_file() and path.read_bytes() == data:
                    continue
                with TemporaryDirectory(dir=path.parent) as temporary:
                    partial = Path(temporary) / path.name
                    partial.write_bytes(data)
                    partial.replace(path)


if __name__ == "__main__":
    try:
        prepare()
    except (requests.RequestException, OSError, ValueError) as error:
        raise SystemExit(f"准备 FasterSeg 失败：{error}") from error
