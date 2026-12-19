"""Append-only, hash-chained trial ledger (JSON lines).

Each record stores the hash of the previous record, so any later edit breaks the chain.
"""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

GENESIS = "0" * 64


def _digest(record: dict) -> str:
    body = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last = self._tail_hash()

    def _tail_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = GENESIS
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = json.loads(line)["hash"]
        return last

    def append(self, record: dict) -> dict:
        entry = {**record, "prev_hash": self._last}
        entry["hash"] = _digest(entry)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        self._last = entry["hash"]
        return entry


def read(path: Path) -> list[dict]:
    """All complete records. A truncated last line (a run still writing) is ignored."""
    with Path(path).open(encoding="utf-8") as fh:
        lines = [line for line in fh if line.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
    return rows


def verify(path: Path, series_dir: Path | None = None) -> bool:
    """True if every record's hash and back-link are intact and, if given, series files match."""
    prev = GENESIS
    for entry in read(path):
        body = {k: v for k, v in entry.items() if k != "hash"}
        if entry.get("prev_hash") != prev or _digest(body) != entry.get("hash"):
            return False
        if series_dir is not None and entry.get("series_file"):
            f = Path(series_dir) / entry["series_file"]
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != entry.get("series_sha256"):
                return False
        prev = entry["hash"]
    return True


def head(path: Path) -> tuple[str, int]:
    """Hash of the last record and the number of records (publish these to anchor the chain)."""
    rows = read(path)
    return (rows[-1]["hash"] if rows else GENESIS), len(rows)


class Locked(RuntimeError):
    pass


@contextmanager
def exclusive(path: Path):
    """Hold an OS lock on `path` for the block, so two processes never write one search.

    Raises Locked if another process holds it. The OS releases the lock when its holder exits,
    even if the holder is killed, so a crash leaves nothing to clean up.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Locked(f"{path} is held by another process") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
