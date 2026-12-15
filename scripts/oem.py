"""下载固定版本的 OpenEarthMap 巴黎子集。"""

import argparse
import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from case_core.oem_data import DATA_DIR, PARIS_TEST_TILES, TRAIN_TILES, VALIDATION_TILES


REPOSITORY = "remote-sensing-ense3-grenoble-inp/openearthmap-paris"
REVISION = "13b7511436a327c3d1fde05644e4e3b8140240df"
ROOT = "https://huggingface.co"


def session():
    client = requests.Session()
    retry = Retry(
        total=2, backoff_factor=1, backoff_max=5,
        status_forcelist=(429, 500, 502, 503, 504), respect_retry_after_header=False,
    )
    client.mount("https://", HTTPAdapter(max_retries=retry))
    return client


def verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == digest


def download(target, entry):
    remote_path = entry["path"]
    path = target / Path(remote_path).parent.name / Path(remote_path).name
    size = entry["size"]
    digest = entry["lfs"]["oid"]
    if verified(path, size, digest):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ROOT}/datasets/{REPOSITORY}/resolve/{REVISION}/{remote_path}"
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        partial = Path(temp) / path.name
        with session() as client, client.get(url, stream=True, timeout=(10, 25)) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                total = 0
                for block in response.iter_content(chunk_size=128 * 1024):
                    total += len(block)
                    if total > size:
                        raise ValueError(f"{remote_path} 超出预期文件大小")
                    handle.write(block)
        if not verified(partial, size, digest):
            raise ValueError(f"{remote_path} 的大小或 SHA-256 校验失败")
        partial.replace(path)


def prepare(target):
    entries = []
    with session() as client:
        for folder in ("images", "labels"):
            directory = f"data/paris/{folder}"
            url = f"{ROOT}/api/datasets/{REPOSITORY}/tree/{REVISION}/{directory}"
            response = client.get(url, timeout=(10, 25))
            response.raise_for_status()
            files = {Path(item["path"]).stem: item for item in response.json()}
            tiles = (*TRAIN_TILES, *VALIDATION_TILES)
            if folder == "images":
                tiles += PARIS_TEST_TILES
            entries.extend(files[tile] for tile in tiles)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda entry: download(target, entry), entries))
    print(f"已校验 {len(entries)} 个文件，位置 {target.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DATA_DIR, help="本地数据目录")
    args = parser.parse_args()
    try:
        prepare(args.target)
    except (requests.RequestException, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"准备数据失败：{error}\n")
