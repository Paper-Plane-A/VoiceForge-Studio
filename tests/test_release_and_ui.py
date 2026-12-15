"""Pure release inventory checks and browser state tests. Never invoke the packager."""

import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import launch_studio
import release_privacy as privacy
sys.path.pop(0)


class TestReleaseFiltering(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "基础 包"
        self.studio = self.root / "工作台"
        self.base.mkdir()
        self.studio.mkdir()

    def test_allowlist_drops_private_assets_even_beside_models(self):
        blocked = (
            "studio_data/voices/me/profile.json", "logs/actor/train.txt", "SoVITS_weights_v2Pro/abc.pth",
            "GPT_SoVITS/configs/tts_infer_演员.yaml", "GPT_SoVITS/configs/tts_infer.yaml.bak",
            "GPT_SoVITS/configs/train.yaml", "GPT_SoVITS/configs/studio_s1_me.yaml",
            "GPT_SoVITS/configs/custom.json", "GPT_SoVITS/pretrained_models/extra.pth",
            "tools/me/voice.ckpt", "tools/temp/track.txt", "tools/backup.zip", "tools/actor.srt",
            "tools/logs_s1_v2/run", "tools/session.log.2", "tools/actor.tmp.json", "tools/.env.local",
            "scripts/old_dump.py", "models/faster-whisper-large-v3-turbo/.cache/huggingface/secret",
            "runtime/Lib/site-packages/users.pth", "runtime/Lib/site-packages/test/direct_url.json",
            "runtime/Scripts/pip.exe", "GAG_config.json", "GAG_config.json.bak",
            privacy.CKPT + "hf_cache/custom.safetensors", privacy.CKPT + "actor.pth.bak",
        )
        for item in blocked:
            self.assertFalse(privacy.allowed(Path(item)), item)
        for item in ("runtime/python39.zip", "GPT_SoVITS/configs/s1longer-v2.yaml", "scripts/release_privacy.py",
                     "models/faster-whisper-large-v3-turbo/tokenizer.json", "studio/core/file_safety.py",
                     privacy.CKPT + "qwen0.6bemo4-merge/tokenizer.json", *privacy.MODELS):
            self.assertTrue(privacy.allowed(Path(item)), item)

    def test_inventory_is_read_only_and_only_reports_approved_files(self):
        items = ["tools/model.py", "tools/output/tmp.py", "tools/take.wav", "tools/voice.ckpt",
                 "tools/uvr5/uvr5_weights/HP2_all_vocals.pth", "api_v2.py", "GAG_config.json"]
        for name in items:
            p = self.base / name
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(b"content")
        for _ in range(2):
            files = {rel.as_posix() for _, rel in privacy.inventory(self.base, ("tools",), privacy.BASE_FILES)}
            self.assertEqual(files, {items[0], items[4], items[5]})
        self.assertTrue(all((self.base / name).read_bytes() == b"content" for name in items))

    def test_output_archive_overlap_and_existing_target_rejected(self):
        new = self.root / "out"
        for output, archive in ((self.base, None), (self.studio / "x", None), (self.base / "x", None),
                                (new, new / "x.7z"), (new, self.base / "x.7z"),
                                (new, self.studio / "x.7z"), (new, self.root / "x.zip")):
            with self.assertRaises(ValueError):
                privacy.validate_targets(self.base, self.studio, output, archive)
        archive = self.root / "share.7z"
        privacy.validate_targets(self.base, self.studio, new, archive)
        archive.write_bytes(b"preserved")
        with self.assertRaises(ValueError):
            privacy.validate_targets(self.base, self.studio, new, archive)
        self.assertEqual(archive.read_bytes(), b"preserved")

    def test_path_scan_detects_encodings_and_chunk_boundaries(self):
        doc = self.root / "readme.txt"
        for encoding in ("utf-8", "utf-16-le", "gb18030"):
            value = str(self.base).replace("\\", "\\\\")
            doc.write_bytes(b"x" * (512 * 1024 - 3) + value.encode(encoding))
            with self.assertRaises(ValueError):
                privacy.check_local_paths(doc, (self.base,))
        cfg = self.root / "config.json"
        cfg.write_text(r'{"path":"Z:\\other\\source"}', encoding="utf-16")
        with self.assertRaises(ValueError):
            privacy.check_local_paths(cfg, ())
        cfg.write_text(r'{"path":"models/example"}', encoding="utf-8")
        privacy.check_local_paths(cfg, (self.base,))

    def test_no_unsafe_cleanup_or_hardcoded_package_path(self):
        for path in list((ROOT / "scripts").glob("*.ps1")) + list(ROOT.glob("*.bat")):
            txt = path.read_text(encoding="utf-8-sig")
            self.assertNotRegex(txt, r"(?i)\b(?:Remove-Item|rmdir|del)\b|[A-Za-z]:[\\/]GPT-SoVITS")
            if path.suffix == ".bat":
                self.assertIn("DisableDelayedExpansion", txt)
                if not path.name.startswith("一键"):
                    self.assertIn("Multiple packages found", txt)
        self.assertIn("/XJ", (ROOT / "scripts/deploy_to_package.ps1").read_text(encoding="utf-8-sig"))

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_powershell51_parses_scripts_without_executing(self):
        command = ("Get-ChildItem -LiteralPath scripts -Filter *.ps1 | ForEach-Object {"
                   "$t=$null; $e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile("
                   "$_.FullName,[ref]$t,[ref]$e); if ($e.Count) { Write-Output $e; exit 1 } }")
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                       cwd=str(ROOT), timeout=20, check=True)

    def test_uvicorn_serves_loopback_using_prebound_socket(self):
        import http.client
        import threading
        import time
        import uvicorn
        from studio.config import StudioSettings
        from studio.main import create_app

        app = create_app(StudioSettings(studio_root=self.studio, gsv_root=self.base))
        with socket.socket() as ephemeral:
            ephemeral.bind(("127.0.0.1", 0))
            initial = ephemeral.getsockname()[1]
        with launch_studio._bind_studio_socket(initial) as sock:
            host, port = sock.getsockname()
            self.assertEqual(host, "127.0.0.1")
            config = uvicorn.Config(app, host=host, port=port, log_config=None, proxy_headers=False)
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            client = http.client.HTTPConnection(host, port, timeout=3)
            thread.start()
            try:
                deadline = time.monotonic() + 5
                while not server.started and time.monotonic() < deadline and thread.is_alive():
                    time.sleep(0.03)
                self.assertTrue(server.started)
                client.request("GET", "/api/health")
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(b"VoiceForge", response.read())
                client.request("GET", "/api/health", headers={"Host": "testserver"})
                response = client.getresponse()
                self.assertEqual(response.status, 403)
                response.read()
            finally:
                client.close()
                server.should_exit = True
                thread.join(5)
                self.assertFalse(thread.is_alive())

    def test_launcher_owns_data_until_close(self):
        with launch_studio._claim_data_directory(self.root):
            with self.assertRaises(RuntimeError):
                with launch_studio._claim_data_directory(self.root):
                    self.fail("second launcher entered same data directory")
        with launch_studio._claim_data_directory(self.root):
            self.assertTrue((self.root / ".studio.lock").is_file())

    def test_launcher_rejects_invalid_reserved_and_busy_ports(self):
        with self.assertRaises(ValueError):
            launch_studio._bind_studio_socket(0)
        with self.assertRaises(RuntimeError):
            launch_studio._bind_studio_socket(65535, reserved=(65535,))
        with socket.socket(socket.AF_INET) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            with self.assertRaises(RuntimeError):
                launch_studio._bind_studio_socket(sock.getsockname()[1], max_tries=1)


class TestFrontend(unittest.TestCase):
    def test_dom_ids_are_unique_and_exist(self):
        ids = []

        class Parser(HTMLParser):
            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if "id" in attrs:
                    ids.append(attrs["id"])

        html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
        Parser().feed(html)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertGreater(len(ids), 100)
        self.assertNotRegex(html, r'<(?:script|link)\b[^>]*(?:src|href)="(?:https?:)?//')
        for js in (ROOT / "frontend/js").glob("*.js"):
            used = re.findall(r"""getElementById\(["']([^"']+)["']\)""", js.read_text(encoding="utf-8"))
            self.assertFalse(set(used) - set(ids), js.name)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for JS checks")
    def test_js_syntax_and_async_reentry_blob_and_sse(self):
        for js in (ROOT / "frontend/js").glob("*.js"):
            subprocess.run(["node", "--check", str(js)], check=True, timeout=10)
        subprocess.run(["node", str(ROOT / "tests/frontend_regressions.js")], check=True, timeout=10)
