"""Stream a split .tar.gz (image.tar.gz.part00 ... partNN) as ONE sequential byte stream.

The parts are pieces of a single gzip stream, so they must be read in order from part 00. Each part is
downloaded, consumed and (optionally) deleted, so disk usage stays at about one part. Raw images are never
written to disk by this module.
"""
from __future__ import annotations

import gzip
import io
import os
import tarfile
from typing import Callable, Iterable, Iterator


class PartStream(io.RawIOBase):
    def __init__(self, fetch: Callable[[int], str], part_ids: Iterable[int], delete_after: bool = True):
        self.fetch, self.parts, self.delete_after = fetch, list(part_ids), delete_after
        self.idx, self.f, self.path = -1, None, None
        self._next()

    def _next(self) -> bool:
        if self.f:
            self.f.close()
            if self.delete_after and self.path and os.path.exists(self.path):
                os.remove(self.path)
        self.idx += 1
        if self.idx >= len(self.parts):
            self.f = self.path = None
            return False
        self.path = self.fetch(self.parts[self.idx])
        self.f = open(self.path, "rb")
        return True

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while self.f is not None:
            n = self.f.readinto(b)
            if n:
                return n
            if not self._next():
                return 0
        return 0


def iter_tar_members(fetch: Callable[[int], str], part_ids: Iterable[int], keep_parts: bool = False) -> Iterator[tuple[str, bytes]]:
    """Yield (member_name, file_bytes) for every regular file in the concatenated archive."""
    raw = io.BufferedReader(PartStream(fetch, part_ids, delete_after=not keep_parts), buffer_size=1 << 20)
    try:
        with tarfile.open(fileobj=gzip.GzipFile(fileobj=raw, mode="rb"), mode="r|") as tf:
            for m in tf:
                if m.isfile():
                    yield m.name, tf.extractfile(m).read()
    except EOFError:  # only when a prefix of the parts is read on purpose
        return


def hf_fetcher(repo_id: str, local_dir, prefix: str = "image.tar.gz") -> Callable[[int], str]:
    """fetch(i) -> local path of archives/<prefix>.part<i:02d> downloaded from a Hugging Face dataset repo."""
    from huggingface_hub import hf_hub_download

    def fetch(i: int) -> str:
        return hf_hub_download(repo_id, f"archives/{prefix}.part{i:02d}", repo_type="dataset", local_dir=str(local_dir))

    return fetch