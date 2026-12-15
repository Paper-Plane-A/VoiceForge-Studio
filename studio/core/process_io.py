"""Bounded streaming of worker output with cancellation and process-tree cleanup."""

import os
import queue
import subprocess
import threading
import time
from typing import Callable, Optional


def kill_proc_tree(pid: int) -> None:
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/t", "/f", "/pid", str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    kill_proc_tree(proc.pid)
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def stream_process(proc: subprocess.Popen, on_line: Callable[[bytes, bool], None],
                   check: Optional[Callable[[], None]] = None, timeout: float = 1800,
                   idle_timeout: Optional[float] = None) -> int:
    """Keep checking the deadline even on Windows with a silent, stalled pipe."""
    output = proc.stdout
    assert output is not None
    chunks: queue.Queue = queue.Queue(maxsize=128)
    stop = threading.Event()

    def send(item) -> None:
        while not stop.is_set():
            try:
                chunks.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def pump() -> None:
        try:
            with output:
                read = getattr(output, "read1", output.read)
                while not stop.is_set():
                    chunk = read(8192)
                    if not chunk:
                        break
                    send(chunk)
        except Exception as exc:
            send(exc)
        finally:
            send(None)

    reader = threading.Thread(target=pump, daemon=True)
    started = last = time.monotonic()
    eof = False
    pending = b""
    try:
        reader.start()
        while True:
            if check:
                check()
            now = time.monotonic()
            if now - started > timeout or (idle_timeout and now - last > idle_timeout):
                raise TimeoutError("子进程运行超时或长时间无输出，已请求停止。")
            if eof:
                if proc.poll() is not None:
                    return proc.wait(timeout=2)
                time.sleep(0.1)
                continue
            try:
                chunk = chunks.get(timeout=0.15)
            except queue.Empty:
                continue
            if isinstance(chunk, Exception):
                raise chunk
            if chunk is None:
                eof = True
                if pending:
                    on_line(pending, False)
                continue
            last = time.monotonic()
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", "replace")
            # splitlines accepts both tqdm's carriage returns and normal CRLF.
            for part in (pending + chunk).splitlines(keepends=True):
                if part.endswith((b"\n", b"\r")):
                    line = part.rstrip(b"\r\n")
                    if line:
                        on_line(line[-16384:], part.endswith(b"\r"))
                    pending = b""
                else:
                    pending = part[-16384:]
    finally:
        stop.set()
        try:
            stop_process(proc)
        finally:
            if reader.ident is not None:
                reader.join(timeout=1)
            else:
                output.close()
