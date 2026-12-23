from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import stat
import tempfile
import time
from contextvars import ContextVar
from operator import itemgetter
from pathlib import Path
from uuid import uuid4

from nonebot import logger
from pallas.api.paths import plugin_data_dir

_ARCHIVE_SUBDIR = "draw_archive"
_INDEX_NAME = "index.json"
_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
_RETENTION_SEC = 30 * 86400
_ARCHIVE_NAME = re.compile(
    r"([0-9]{10,16})_[0-9]{1,20}_[0-9]{1,20}(?:_[0-9]{1,20}_(?:[0-9a-f]{64}|none)_[0-9a-f]{32})?\.png"
)
_lock = asyncio.Lock()
archive_identity: ContextVar[tuple[int, str, float] | None] = ContextVar("draw_archive_identity", default=None)


def archive_dir() -> Path:
    return plugin_data_dir("draw") / _ARCHIVE_SUBDIR


def index_path() -> Path:
    return archive_dir() / _INDEX_NAME


def archive_entries() -> list[dict]:
    """Rebuild from regular archive files, including relocated and legacy files."""
    directory = archive_dir()
    if (
        not directory.is_dir()
        or directory.is_symlink()
        or directory.parent.is_symlink()
        or directory.parent.parent.is_symlink()
    ):
        return []
    out: list[dict] = []
    for path in directory.iterdir():
        match = _ARCHIVE_NAME.fullmatch(path.name)
        if not match:
            continue
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode):
            out.append({"path": str(path.absolute()), "size": info.st_size, "ts": int(match[1]) // 1000})
    return out


def _save_index_sync(entries: list[dict]) -> None:
    # Retain the legacy index format for older plugin versions. Atomic write
    # avoids leaving a partially written index on interruption.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=archive_dir(), delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(entries, stream, ensure_ascii=False)
    try:
        temporary.replace(index_path())
    finally:
        temporary.unlink(missing_ok=True)


def _cleanup_index_sync(entries: list[dict]) -> list[dict]:
    cutoff = int(time.time()) - _RETENTION_SEC
    alive = []
    for entry in entries:
        if entry["ts"] < cutoff:
            try:
                Path(entry["path"]).unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("绘图归档删除过期文件失败：{}", exc)
                alive.append(entry)
        else:
            alive.append(entry)

    total = sum(item["size"] for item in alive)
    alive.sort(key=itemgetter("ts"))
    kept = []
    for entry in alive:
        if total > _MAX_TOTAL_BYTES:
            try:
                Path(entry["path"]).unlink(missing_ok=True)
                total -= entry["size"]
                continue
            except OSError as exc:
                logger.debug("绘图归档删除文件失败：{}", exc)
        kept.append(entry)
    return kept


def _task_key(request_id: str | None, bot_id: int, group_id: int, user_id: int, submitted_at: float | None) -> str:
    # Use the same identity as the Bot's scoped ledger. No cleartext request
    # ID or user message is present in filenames or exposed by the gallery.
    if (
        not isinstance(request_id, str)
        or not request_id
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id)
        or submitted_at is None
    ):
        return "none"
    try:
        raw = json.dumps(
            [request_id, bot_id, group_id, user_id, float(submitted_at)], separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError, OverflowError):
        return "none"
    return hashlib.sha256(raw.encode()).hexdigest()


def _persist_sync(
    data: bytes,
    group_id: int,
    user_id: int,
    bot_id: int = 0,
    request_id: str | None = None,
    submitted_at: float | None = None,
) -> None:
    if any(not 0 <= value < 10**20 for value in (bot_id, group_id, user_id)):
        return
    directory = archive_dir()
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink() or directory.parent.is_symlink() or directory.parent.parent.is_symlink():
        return
    task_key = _task_key(request_id, bot_id, group_id, user_id, submitted_at)
    name = f"{int(time.time() * 1000)}_{group_id}_{user_id}_{bot_id}_{task_key}_{uuid4().hex}.png"
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        temporary.replace(directory / name)
    finally:
        temporary.unlink(missing_ok=True)
    _save_index_sync(_cleanup_index_sync(archive_entries()))


async def persist_generated_draw(
    data: bytes,
    group_id: int,
    user_id: int,
    *,
    bot_id: int = 0,
    request_id: str | None = None,
    submitted_at: float | None = None,
) -> None:
    if not data:
        return
    async with _lock:
        try:
            await asyncio.to_thread(_persist_sync, data, group_id, user_id, bot_id, request_id, submitted_at)
        except Exception as exc:
            logger.warning("绘图归档持久化失败：{}", exc)


async def random_archived_png_bytes() -> bytes | None:
    async with _lock:

        def _pick() -> bytes | None:
            entries = _cleanup_index_sync(archive_entries())
            if not entries:
                return None
            try:
                return Path(random.choice(entries)["path"]).read_bytes()
            except OSError as exc:
                logger.debug("绘图归档读取失败：{}", exc)
                return None

        return await asyncio.to_thread(_pick)
