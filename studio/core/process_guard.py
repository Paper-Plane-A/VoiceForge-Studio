# -*- coding: utf-8 -*-
"""Windows kernel Job Object & console close guard to prevent orphaned GPU child processes."""

import atexit
import ctypes
import os
import threading
from typing import Callable, List, Optional

_JOB_HANDLE: Optional[int] = None
_LOCK = threading.Lock()
_CALLBACKS: List[Callable[[], None]] = []
_ATEIXT_REGISTERED = False
_CTRL_HANDLER_REF = None
_CLEANUP_RAN = False

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
JobObjectExtendedLimitInformation = 9


def _run_all_callbacks() -> None:
    global _CLEANUP_RAN
    with _LOCK:
        if _CLEANUP_RAN:
            return
        _CLEANUP_RAN = True
        cbs = list(_CALLBACKS)
    for cb in cbs:
        try:
            cb()
        except Exception:
            pass


def install_kill_on_close_job() -> bool:
    """Bind current process to a Win32 Job Object with KILL_ON_JOB_CLOSE.

    When the console window is closed via X, Ctrl+C, or Task Manager, the Windows kernel
    immediately terminates every child/grandchild process assigned to this job, freeing GPU VRAM.
    """
    global _JOB_HANDLE
    if os.name != "nt":
        return False
    with _LOCK:
        if _JOB_HANDLE is not None:
            return True

        try:
            from ctypes import wintypes

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

            h_job = kernel32.CreateJobObjectW(None, None)
            if not h_job:
                return False

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = (
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK
            )

            ok_info = kernel32.SetInformationJobObject(
                h_job,
                JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok_info:
                kernel32.CloseHandle(h_job)
                return False

            h_proc = kernel32.GetCurrentProcess()
            ok_assign = kernel32.AssignProcessToJobObject(h_job, h_proc)
            if not ok_assign:
                kernel32.CloseHandle(h_job)
                return False

            # Keep handle alive until this process exits so kernel destroys job only then
            _JOB_HANDLE = int(h_job)
            return True
        except Exception:
            return False


def register_shutdown_callback(cb: Callable[[], None]) -> None:
    """Register cleanup callbacks invoked on atexit and Win32 console close signals."""
    global _ATEIXT_REGISTERED, _CTRL_HANDLER_REF
    with _LOCK:
        if cb not in _CALLBACKS:
            _CALLBACKS.append(cb)
        if not _ATEIXT_REGISTERED:
            atexit.register(_run_all_callbacks)
            _ATEIXT_REGISTERED = True
        if os.name == "nt" and _CTRL_HANDLER_REF is None:
            try:
                from ctypes import wintypes

                HandlerType = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

                def _console_ctrl_handler(ctrl_type: int) -> bool:
                    # 0=CTRL_C, 1=CTRL_BREAK, 2=CTRL_CLOSE(X), 5=LOGOFF, 6=SHUTDOWN
                    if ctrl_type in (0, 1, 2, 5, 6):
                        _run_all_callbacks()
                    return False

                handler = HandlerType(_console_ctrl_handler)
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.SetConsoleCtrlHandler.argtypes = [HandlerType, wintypes.BOOL]
                kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL
                if kernel32.SetConsoleCtrlHandler(handler, True):
                    _CTRL_HANDLER_REF = handler
            except Exception:
                pass


def unregister_shutdown_callback(cb: Callable[[], None]) -> None:
    """Release application objects after a normal ASGI shutdown."""
    with _LOCK:
        if cb in _CALLBACKS:
            _CALLBACKS.remove(cb)
