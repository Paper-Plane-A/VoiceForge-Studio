# -*- coding: utf-8 -*-
"""Tests for Win32 Job Object kill-on-close process-tree guard."""

import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))



def _is_pid_alive_windows(pid: int) -> bool:
    import ctypes

    SYNCHRONIZE = 0x00100000
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    h = kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return False
    try:
        # Wait 0ms: WAIT_TIMEOUT (258) means process is still running
        res = kernel32.WaitForSingleObject(h, 0)
        return res == 258
    finally:
        kernel32.CloseHandle(h)


class TestProcessGuard(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows Job Object test only runs on Windows")
    def test_kernel_kills_grandchild_when_parent_killed(self):
        # Launch an isolated child Python process that installs the Job Object and spawns a grandchild
        studio_root = str(Path(__file__).resolve().parent.parent)
        child_code = (
            f"import sys, subprocess, time; "
            f"sys.path.insert(0, r'{studio_root}'); "
            "from studio.core.process_guard import install_kill_on_close_job; "
            "ok = install_kill_on_close_job(); "
            "gp = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(60)']); "
            "print(f'GUARD:{ok}:{gp.pid}', flush=True); "
            "time.sleep(60)"
        )
        parent = subprocess.Popen(
            [sys.executable, "-B", "-c", child_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        grandchild_pid = None
        try:
            assert parent.stdout is not None
            line = parent.stdout.readline().strip()
            self.assertTrue(line.startswith("GUARD:"), f"Unexpected output: {line!r}")
            _, ok_str, pid_str = line.split(":")
            self.assertEqual(ok_str, "True")
            grandchild_pid = int(pid_str)
            self.assertTrue(_is_pid_alive_windows(grandchild_pid))

            # Hard-kill ONLY parent (simulating window X force close)
            parent.kill()
            parent.wait(timeout=5)

            # Windows kernel must immediately terminate the grandchild assigned to the parent's Job Object
            dead = False
            for _ in range(25):
                if not _is_pid_alive_windows(grandchild_pid):
                    dead = True
                    break
                time.sleep(0.1)
            self.assertTrue(dead, f"Grandchild PID {grandchild_pid} survived parent kill!")
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=3)
            if parent.stdout is not None:
                parent.stdout.close()
            if parent.stderr is not None:
                parent.stderr.close()
            if grandchild_pid and _is_pid_alive_windows(grandchild_pid):
                subprocess.run(["taskkill", "/f", "/pid", str(grandchild_pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    unittest.main()
