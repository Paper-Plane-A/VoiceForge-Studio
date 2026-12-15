# -*- coding: utf-8 -*-
"""Portable entrypoint launcher for VoiceForge Studio."""

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from contextlib import contextmanager
from pathlib import Path


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


@contextmanager
def _claim_data_directory(data_dir: Path):
    """A second launcher sharing the same jobs cannot safely own a separate engine lock."""
    with (data_dir / ".studio.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                # Windows allows locking a single byte past EOF. Close releases the lock on crashes.
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("工作台数据目录已被占用，请检查是否已开启另一个窗口。") from exc
        yield


def _bind_studio_socket(start_port: int = 9876, max_tries: int = 20, reserved=()) -> socket.socket:
    if not 1 <= start_port <= 65535:
        raise ValueError("端口须在 1 到 65535 之间")
    for p in range(start_port, min(65536, start_port + max_tries)):
        if p in reserved:
            continue
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", p))
            return sock
        except OSError:
            sock.close()
    raise RuntimeError("未找到可用的工作台端口，请检查是否已启动。")


def _open_browser_later(url: str) -> None:
    time.sleep(1.6)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> int:
    _configure_stdio_utf8()
    parser = argparse.ArgumentParser(description="VoiceForge Studio Launcher")
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    studio_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(studio_root))
    os.environ["VOICEFORGE_ROOT"] = str(studio_root)

    from studio.core.env_bootstrap import sync_users_pth
    from studio.core.process_guard import install_kill_on_close_job
    from studio.main import app
    import uvicorn

    guard_active = install_kill_on_close_job()
    settings = app.state.settings
    start_port = args.port if args.port is not None else settings.studio_port
    reserved = (settings.gsv_api_port, settings.indextts2_port)
    with _claim_data_directory(settings.data_dir), _bind_studio_socket(start_port, reserved=reserved) as sock:
        if settings.gsv_root == studio_root:
            sync_users_pth(settings.gsv_root)

        port = sock.getsockname()[1]
        url = f"http://{args.host}:{port}"
        print("=" * 60)
        print(f"VoiceForge Studio 正在启动: {url}")
        print(f"Studio 根目录: {settings.studio_root}")
        print(f"GPT-SoVITS 目录: {settings.gsv_root or '未检测到 (请在网页端绑定)'}")
        print(f"进程树显存保护: {'已开启 (退出时回收受管子进程)' if guard_active else '未支持'}")
        print("=" * 60)

        if not args.no_browser:
            threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info", proxy_headers=False)
        uvicorn.Server(config).run(sockets=[sock])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"VoiceForge 启动失败：{exc}", file=sys.stderr)
        sys.exit(1)
