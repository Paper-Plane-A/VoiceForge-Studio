# -*- coding: utf-8 -*-
"""Verify Python 3.9 syntax compatibility and Windows .bat / .ps1 encoding rules."""

import ast
import re
import sys
import unittest
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))


class TestPython39SyntaxCompatibility(unittest.TestCase):
    def test_all_python_files_parse_under_py39(self):
        py_files = []
        for folder in ("studio", "engines", "scripts", "tests"):
            base = STUDIO_ROOT / folder
            if base.is_dir():
                py_files.extend(base.rglob("*.py"))

        self.assertGreater(len(py_files), 10)
        for path in py_files:
            # Skip any downloaded third-party checkout or portable runtime inside engines/
            parts_lower = {p.lower() for p in path.parts}
            if ".venv" in parts_lower or "repo" in parts_lower or "runtime" in parts_lower:
                continue
            source = path.read_text(encoding="utf-8")
            with self.subTest(file=str(path.relative_to(STUDIO_ROOT))):
                try:
                    ast.parse(source, filename=str(path), feature_version=(3, 9))
                except SyntaxError as exc:
                    self.fail(f"{path} uses syntax incompatible with Python 3.9: {exc}")

    def test_bat_files_use_crlf_pure_ascii_and_no_path_in_parens(self):
        bat_files = list(STUDIO_ROOT.glob("*.bat"))
        self.assertGreaterEqual(len(bat_files), 3)
        for path in bat_files:
            raw = path.read_bytes()
            with self.subTest(file=path.name):
                self.assertIn(b"\r\n", raw, f"{path.name} must use CRLF line endings")
                # Check for bare LF without preceding CR
                bare_lf = re.findall(rb"(?<!\r)\n", raw)
                self.assertEqual(len(bare_lf), 0, f"{path.name} contains bare LF line endings")
                try:
                    text = raw.decode("ascii")
                except UnicodeDecodeError as exc:
                    self.fail(f"{path.name} contains non-ASCII bytes unsafe for Windows cmd.exe: {exc}")
                # Ensure %PATH% is never referenced inside an `if (...)` block
                in_parens = False
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped.lower().startswith("if ") and stripped.endswith("("):
                        in_parens = True
                    if in_parens and "%PATH%" in stripped.upper():
                        self.fail(f"{path.name} sets %PATH% inside an if (...) block: {stripped}")
                    if stripped == ")":
                        in_parens = False

    def test_ps1_files_have_utf8_bom_and_crlf(self):
        ps1_files = list((STUDIO_ROOT / "scripts").glob("*.ps1"))
        self.assertGreaterEqual(len(ps1_files), 2)
        for path in ps1_files:
            raw = path.read_bytes()
            with self.subTest(file=path.name):
                self.assertTrue(raw.startswith(b"\xef\xbb\xbf"), f"{path.name} must start with UTF-8 BOM for PS 5.1")
                bare_lf = re.findall(rb"(?<!\r)\n", raw)
                self.assertEqual(len(bare_lf), 0, f"{path.name} contains bare LF line endings")


if __name__ == "__main__":
    unittest.main()
