"""Download the small pinned set of Shanghai SpaceNet 2 samples."""

import hashlib
import tempfile
from pathlib import Path

import requests

from case_core.spacenet import BUCKET, SAMPLES, SHANGHAI_DIR, sample_files
from scripts.oem import session


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare():
    SHANGHAI_DIR.mkdir(parents=True, exist_ok=True)
    with session() as client:
        for tile, digests in SAMPLES.items():
            image_id = tile.split("_")[1]
            for path, digest, kind in zip(sample_files(tile), digests, ("PS-RGB", "geojson_buildings")):
                if path.is_file() and _sha256(path) == digest:
                    continue
                url = f"{BUCKET}/{kind}/SN2_buildings_train_AOI_4_Shanghai_{kind}_img{image_id}{path.suffix}"
                with tempfile.TemporaryDirectory(dir=SHANGHAI_DIR) as temporary:
                    partial = Path(temporary) / path.name
                    with client.get(url, stream=True, timeout=(12, 45)) as response:
                        response.raise_for_status()
                        with partial.open("wb") as file:
                            total = 0
                            for block in response.iter_content(chunk_size=128 * 1024):
                                total += len(block)
                                if total > 5 * 1024**2:
                                    raise ValueError(f"{path.name} 超出预期文件大小")
                                file.write(block)
                    if _sha256(partial) != digest:
                        raise ValueError(f"{path.name} 的 SHA-256 校验失败")
                    partial.replace(path)
    print(f"已校验 {len(SAMPLES)} 组 SpaceNet 2 上海影像和建筑标注：{SHANGHAI_DIR}")


if __name__ == "__main__":
    try:
        prepare()
    except (OSError, requests.RequestException, ValueError) as error:
        raise SystemExit(f"准备上海影像失败：{error}") from error
