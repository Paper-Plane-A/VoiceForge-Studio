"""Bounded uploads and path validation shared by the local API."""

import re
import tempfile
from pathlib import Path

from fastapi import HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from studio.core.file_safety import child_path, valid_id

MEDIA_LIMIT = 8 * 1024 ** 3
SRT_LIMIT = 16 * 1024 ** 2


def safe_suffix(suffix: str) -> str:
    if not re.fullmatch(r"\.[a-zA-Z0-9]{1,12}", suffix):
        raise HTTPException(400, detail="无效的文件扩展名")
    return suffix.lower()


def checked_child(parent: Path, name: str) -> Path:
    path = child_path(parent, name)
    if not path:
        raise HTTPException(400, detail="无效的路径或文件名")
    return path


def checked_folder(parent: Path, value: str) -> Path:
    if not valid_id(value):
        raise HTTPException(400, detail="无效的任务 ID")
    return checked_child(parent, value)


def checked_wav(folder: Path, name: str) -> Path:
    if not name.lower().endswith(".wav"):
        raise HTTPException(400, detail="无效的音频文件名")
    return checked_child(folder, name)


async def save_upload_to_path(upload: UploadFile, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    limit = SRT_LIMIT if dest.suffix.lower() == ".srt" else MEDIA_LIMIT
    total = 0
    try:
        if chunk_size < 1:
            raise ValueError("无效的分块大小")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as out_f:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, detail=f"上传文件超过 {limit // 1048576} MB")
                await run_in_threadpool(out_f.write, chunk)
        if not total:
            raise HTTPException(400, detail="上传文件为空")
        return dest
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


async def save_upload_to_tempfile(upload: UploadFile, suffix: str = ".wav", chunk_size: int = 1024 * 1024) -> Path:
    with tempfile.NamedTemporaryFile(suffix=safe_suffix(suffix), delete=False) as tf:
        tmp_path = Path(tf.name)
    return await save_upload_to_path(upload, tmp_path, chunk_size=chunk_size)


class ZipResponse(StreamingResponse):
    """Own the spool until the last byte has been sent, even on disconnect."""

    def __init__(self, build, headers):
        self.spool = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
        try:
            build(self.spool)
            headers["Content-Length"] = str(self.spool.tell())
            self.spool.seek(0)
            super().__init__(self._chunks(), media_type="application/zip", headers=headers)
        except BaseException:
            self.spool.close()
            raise

    def _chunks(self):
        while True:
            data = self.spool.read(256 * 1024)
            if not data:
                return
            yield data

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.spool.close()
