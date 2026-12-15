"""Validate Windows path components before using user-controlled paths."""

import os
import re
import tempfile
import time
import shutil
from pathlib import Path, PureWindowsPath
from typing import Optional

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")


def valid_name(value: str) -> bool:
    return bool(
        value and len(value) <= 200 and value == value.strip().rstrip(".")
        and not _UNSAFE.search(value) and not PureWindowsPath(value).is_reserved()
        and not re.match(r"^(?:CONIN\$|CONOUT\$|(?:COM|LPT)[¹²³])(?:\.|$)", value, re.I)
    )


def valid_id(value: str) -> bool:
    return bool(value and _ID.fullmatch(value) and valid_name(value))


def child_path(parent: Path, name: str) -> Optional[Path]:
    """Reject alternate streams, device names, short-name aliases and redirected children."""
    if not valid_name(name):
        return None
    child = parent / name
    try:
        if child.resolve() != parent.resolve() / name or child.is_symlink():
            return None
        if child.exists() and getattr(child.lstat(), "st_file_attributes", 0) & 0x400:
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    return child


def atomic_text(path: Path, text: str) -> None:
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(path.parent), mode="w", encoding="utf-8",
                                         suffix=".tmp", delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(text)
        os.replace(str(tmp), str(path))
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def remove_private_tree(path: Path) -> None:
    """Retry only temporary Windows sharing and directory deletion errors."""
    for attempt in range(4):
        try:
            if path.is_symlink() or (getattr(path.lstat(), "st_file_attributes", 0) & 0x400):
                raise ValueError("拒绝清理重定向目录")
            shutil.rmtree(str(path))
            return
        except FileNotFoundError:
            if not path.exists():
                return
            if attempt == 3:
                raise
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33, 145) or attempt == 3:
                raise
        time.sleep(0.05 * (attempt + 1))
