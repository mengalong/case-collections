"""校验并补齐固定规模实验数据，支持本地官方 ZIP 和按需分段读取。"""

import argparse
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

from case_core.oem_data import DATA_DIR
from case_core.scale_data import DATA, SIZES, MANIFEST, digest, pairs, external, verify
from scripts.oem import session
from scripts.oem_multicity import URL, ARCHIVE_SIZE


def fetch(a, b):
    if not 0 <= a < b <= ARCHIVE_SIZE or b - a > 16_000_000:
        raise ValueError(f"Bad range {a}:{b}")
    expected = f"bytes {a}-{b-1}/{ARCHIVE_SIZE}"
    for url in (URL, URL + f"?oem_range={a}-{b-1}"):
        with session() as client, client.get(
            url,
            headers={"Range": f"bytes={a}-{b-1}", "Accept-Encoding": "identity"},
            stream=True,
            timeout=(12, 65),
        ) as r:
            if r.status_code != 206 or r.headers.get("Content-Range") != expected:
                continue
            data = r.content
            if len(data) == b - a:
                return data
    raise OSError(f"Could not verify ZIP range {a}:{b}")


class Remote(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.a = -1
        self.buf = b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, ARCHIVE_SIZE)[whence] + offset
        if self.pos < 0:
            raise OSError("negative seek")
        return self.pos

    def read(self, n=-1):
        a = self.pos
        b = min(ARCHIVE_SIZE, a + n) if n >= 0 else ARCHIVE_SIZE
        if b <= a:
            return b""
        if not (self.a <= a < b <= self.a + len(self.buf)):
            end = min(ARCHIVE_SIZE, max(b, a + 262144))
            self.buf, self.a = fetch(a, end), a
        self.pos = b
        return self.buf[a - self.a : b - self.a]


def grouped(tasks):
    """相邻 ZIP 条目合并请求，给每组最后一个本地文件头留出余量。"""
    batch = []
    end = 0
    for task in sorted(tasks, key=lambda x: x[0].header_offset):
        item = task[0]
        offset = item.header_offset
        stop = offset + item.compress_size + 4096
        if batch and (offset > end + 250_000 or stop - start > 15_000_000):
            yield start, min(ARCHIVE_SIZE, end), batch
            batch = []
        if not batch:
            start = offset
        end = stop
        batch.append(task)
    if batch:
        yield start, min(ARCHIVE_SIZE, end), batch


def split(z, which):
    hits = [e for e in z.namelist() if Path(e).name == which + ".txt" and "__MACOSX" not in e]
    if len(hits) != 1:
        raise ValueError((which, hits))
    return {Path(row.strip()).stem for row in z.read(hits[0]).decode("utf-8-sig").splitlines() if row.strip()}


def catalog(z):
    train, val, test = (split(z, part) for part in ("train", "val", "test"))
    if (
        [len(train), len(val), len(test)] != MANIFEST["official_counts"]
        or train & val
        or train & test
        or val & test
        or not set(MANIFEST["training_1000"]) <= train
        or not set(MANIFEST["validation"]) <= val
        or not set(MANIFEST["external_held_out"]) <= test
    ):
        raise ValueError("官方数据划分和实验记录不一致")
    members = {}
    for item in z.infolist():
        path = Path(item.filename)
        if (
            path.suffix.lower() not in (".tif", ".tiff")
            or path.parent.name not in ("images", "labels")
            or "__MACOSX" in path.parts
        ):
            continue
        key = (path.stem, path.parent.name)
        if key in members:
            raise ValueError(f"ZIP 中文件重复 {key}")
        members[key] = item
    return train, members


def store(path, content, expected):
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{path} 与固定版本的 SHA-256 不符")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        part.write_bytes(content)
        part.replace(path)


def prepare(size, offline=False, archive=None, progress=print):
    pending = []
    for path, sha in pairs(size):
        if path.is_file() and digest(path) == sha:
            continue
        base = DATA_DIR / path.relative_to(DATA)
        if base.is_file() and digest(base) == sha:
            store(path, base.read_bytes(), sha)
        else:
            pending.append((path, sha))
    if pending and offline:
        raise ValueError(f"有 {len(pending)} 个文件缺失或校验失败，首个为 {pending[0][0]}")
    if pending:
        progress(f"还需补齐 {len(pending)} 个文件，正在核对官方训练和验证划分")
        with zipfile.ZipFile(archive or Remote()) as z:
            _, members = catalog(z)
            tasks = [(members[p.stem, p.parent.name], p, sha) for p, sha in pending]
            done = 0
            for start, end, batch in grouped(tasks):
                if isinstance(z.fp, Remote):
                    z.fp.a, z.fp.buf = start, fetch(start, end)
                for entry, path, sha in batch:
                    store(path, z.read(entry), sha)
                    done += 1
                progress(f"下载并校验 {done}/{len(tasks)}")
    if not offline:
        from scripts.fasterseg import prepare_tests
        from scripts.shanghai import prepare as prepare_shanghai

        if any(not p.is_file() or digest(p) != sha for p, sha in external()):
            if any(not p.is_file() or digest(p) != sha for p, sha in external() if "oem-test" in p.parts):
                prepare_tests()
            prepare_shanghai()
    verify(external())
    # 新电脑上的案例页也可以直接使用相同的基础数据，不覆盖用户自备文件。
    for path, sha in pairs(50):
        base = DATA_DIR / path.relative_to(DATA)
        if not base.exists():
            store(base, path.read_bytes(), sha)
    progress(f"校验完成 · {size} 张训练、14 张验证、2 张留出、8 张上海影像及其标注")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=SIZES, default=50)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline", action="store_true", help="仅使用本地数据，完全禁止下载")
    group.add_argument("--archive", type=Path, help="本地官方 OpenEarthMap.zip")
    args = parser.parse_args()
    prepare(**vars(args))
