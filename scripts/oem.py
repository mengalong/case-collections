"""按范围读取 OpenEarthMap 的 ZIP64 文件，逐个校验样本 CRC。"""
import io
import zipfile
from pathlib import Path

import requests

URL = "https://zenodo.org/api/records/7223446/files/OpenEarthMap.zip/content"
SIZE = 9099481727
CACHE = Path(".local/oem")


class Archive(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.session = requests.Session()
        self.start = 0
        self.block = b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        return self.pos

    def read(self, size=-1):
        end = SIZE if size < 0 else min(SIZE, self.pos + size)
        if end <= self.pos:
            return b""
        if self.pos < self.start or end > self.start + len(self.block):
            self.start = SIZE - 2_000_000 if self.pos >= SIZE - 2_000_000 else self.pos
            last = min(SIZE, max(end, self.start + 4_000_000)) - 1
            header = {"Range": f"bytes={self.start}-{last}"}
            with self.session.get(URL, headers=header, stream=True, timeout=60) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != f"bytes {self.start}-{last}/{SIZE}":
                    raise ValueError("远程文件大小或分段响应异常")
                self.block = response.content
        part = self.block[self.pos - self.start:end - self.start]
        self.pos = end
        return part
